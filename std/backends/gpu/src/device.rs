//! **One SIMT GPU, driven from one host thread**: open (after the GPU lease check), allocate device
//! memory and pinned host staging slots, load a pinned kernel, launch, copy, and the event slots
//! behind tickets. This is the device side of the backend: `impl Backend` (the submission log,
//! tickets as evidence, waits) calls it, one method per vendor step.
//!
//! A device is named by its vendor's ordinal. Which vendor's it is, its type says: `Gpu<V>` over
//! the driver `V`.
//!
//! A [`Ticket`] names one recorded event slot of one device. It is not `Clone`, and only
//! [`Gpu::recycle`], which takes it by value, gives it back. A slot returns to the pool once no
//! ticket names it, so a slot is never recorded again while a ticket of it is out. Every call
//! refuses a ticket of another device. A ticket is a handle for this device code, not evidence for
//! the proofs: the completion tokens that the `Backend` half returns are made only in
//! `backend/vendor.rs`, beside the device call.
//!
//! A loaded kernel ([`KernelHandle`]), a captured graph ([`GraphHandle`]) and a joined communicator
//! ([`comm::Comm`]) each carry, as a private field, the serial of the runtime that made them. Every
//! call refuses another handle's by name, before any vendor call, and one kind where another is
//! meant does not compile:
//!
//! ```compile_fail,E0308
//! use coral_backend_gpu::device::{comm::Comm, Gpu};
//! use coral_backend_gpu::backend::VendorDriver;
//! fn wrong<V: VendorDriver>(dev: &mut Gpu<V>, c: Comm<V>) {
//!     dev.destroy_graph(c).unwrap();
//! }
//! ```
//!
//! ```compile_fail,E0308
//! use coral_backend_gpu::device::{Gpu, GraphHandle};
//! use coral_backend_gpu::backend::VendorDriver;
//! fn wrong<V: VendorDriver>(dev: &mut Gpu<V>, g: GraphHandle) {
//!     assert!(dev.end_comm(g).is_ok());
//! }
//! ```
//!
//! ```compile_fail,E0308
//! use coral_backend_gpu::device::{Gpu, KernelHandle};
//! use coral_backend_gpu::backend::VendorDriver;
//! fn wrong<V: VendorDriver>(dev: &mut Gpu<V>, k: KernelHandle) {
//!     dev.replay(k, false).unwrap();
//! }
//! ```
//!
//! Control: each in its place compiles.
//!
//! ```
//! use coral_backend_gpu::device::{comm::Comm, Gpu, GraphHandle, KernelHandle};
//! use coral_backend_gpu::backend::VendorDriver;
//! fn right<V: VendorDriver>(dev: &mut Gpu<V>, k: KernelHandle, g: GraphHandle, c: Comm<V>) {
//!     assert!(dev.kernel_sizes(k).is_some());
//!     dev.replay(g, false).unwrap();
//!     dev.destroy_graph(g).unwrap();
//!     assert!(dev.end_comm(c).is_ok());
//! }
//! ```
//!
//! None of the three frees anything when dropped. The device's life keeps, for each live graph, the
//! communicators whose collectives it captured, so destroying the graph takes it off every one of
//! them.
//!
//! Dropping a device drops its runtime first, which waits for both of its streams. Its allocations
//! and host slots drop after it, so they are freed only after a wait that succeeded, and leaked
//! (logged) after one that failed: no allocation is freed under running work.
use std::collections::HashMap;
use std::ffi::CStr;

use crate::backend::VendorDriver;
#[cfg(coral_fake_driver)]
use coral_driver_ffi::blaslt::LtHandle;
use coral_driver_ffi::{
    DeviceBuffer, EventHandle, FfiErr, MappedHostAlloc, PinnedBytes, Ring, DriverRuntime,
    VendorError,
};

use crate::capture::order::GraphRead;
use crate::layout::MapAt;
use crate::pack::PackedArgs;
pub use coral_driver_ffi::{GraphHandle, KernelHandle, RawAddr};

mod blaslt;
mod capturing;
pub mod comm;
mod events;
mod gathered;
mod graphs;
mod lanes;
mod leaf;
pub mod libs;
#[allow(
    dead_code,
    reason = "the machines of the slots and of the start of a group are proved, and the files beside this one do not ask them yet"
)]
mod life;
mod once;
pub use once::RING_BYTES;
#[cfg(coral_graph_probe)]
pub mod probe;
mod teardown;
#[cfg(test)]
mod tests;
mod watch;

pub use blaslt::{MatrixLibraryFiles, MatrixLibraryRefusal};
pub use watch::{a_step_is_late, SessionAbort, WaitLimits};

/// The variable that a GPU lease job sets to its own job id, which the scheduler gives in
/// [`JOB_ENV`].
pub const LEASE_ENV: &str = "CORAL_GPU_LEASE";
/// The scheduler's job id variable.
pub const JOB_ENV: &str = "SLURM_JOB_ID";

/// Why a device did not open.
#[derive(Debug)]
pub enum DeviceOpenRefusal {
    /// No GPU lease: [`LEASE_ENV`] is unset or empty.
    NoLease,
    /// The lease names another job than this process's ([`JOB_ENV`], `None` when unset).
    OtherJob {
        /// The lease's job id.
        lease: String,
        /// This process's job id.
        job: Option<String>,
    },
    /// The vendor runtime, or the pinned libraries it opens from, did not open.
    Ffi(FfiErr),
}

/// **The GPU lease check, as a pure function**: a process may open a GPU only inside its lease job,
/// where the job script sets [`LEASE_ENV`] to the scheduler's job id ([`JOB_ENV`]). Anything else
/// (unset, empty, another id) is refused.
pub fn lease_refusal(lease: Option<&str>, job: Option<&str>) -> Option<DeviceOpenRefusal> {
    match lease.filter(|l| !l.is_empty()) {
        None => Some(DeviceOpenRefusal::NoLease),
        Some(l) if job != Some(l) => Some(DeviceOpenRefusal::OtherJob {
            lease: l.into(),
            job: job.map(Into::into),
        }),
        Some(_) => None,
    }
}

/// The flags of every event that this backend records. On HIP a record of such an event sends the
/// GPU a barrier that acquires and releases for the whole system, so the caches are written out and
/// emptied there; `hipEventDisableSystemFence` would leave that out. On CUDA it is the default
/// event.
const FENCED: u32 = 0;

/// One event slot of one device, recorded before it is asked for: it completes when the work
/// enqueued before it on its stream has finished. Copies that went together each have a ticket of
/// the same slot. Not `Clone`; a handle, not proof evidence (module doc).
#[derive(Debug, PartialEq, Eq)]
pub struct Ticket {
    /// The GPU's ordinal.
    ordinal: i32,
    slot: usize,
    /// The stream it was recorded on: work enqueued later on the same stream is already ordered
    /// after it.
    stream: u32,
    /// The serial of the runtime that recorded it (`Gpu::serial`): two handles over one device have
    /// two runtimes, so a slot index of one names nothing of the other's.
    serial: u64,
}

impl Ticket {
    /// The ordinal of the GPU whose event this is.
    pub fn ordinal(&self) -> i32 {
        self.ordinal
    }
    /// The stream this ticket was recorded on.
    pub fn stream(&self) -> u32 {
        self.stream
    }
    /// Whether this is a ticket of the runtime `serial` of GPU `ordinal`. No other runtime of the
    /// process, of either vendor, has that serial. Every device call refuses another device's
    /// ticket, and another handle's over the same device, whose slot indexes that handle's events,
    /// not these.
    fn is_of(&self, ordinal: i32, serial: u64) -> bool {
        self.ordinal == ordinal && self.serial == serial
    }
}

/// The cluster of a launch that runs in no cluster: one block.
pub const NO_CLUSTER: [u32; 3] = [1; 3];

/// What makes a loaded kernel one launch shape: its code object's digest, its entry name, its
/// block, its dynamic shared memory and the cluster of its launches. One code object can hold
/// several entries, and one entry registered with another block is another kernel.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct KernelKey {
    digest: [u8; 32],
    name: Vec<u8>,
    block: [u32; 3],
    shared_mem_bytes: u32,
    cluster: [u32; 3],
}

/// Why a launch failed, and whether its work may be on the device: `in_flight` when the launch was
/// enqueued and only the ticket's event record after it failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaunchFailed {
    /// The vendor's error.
    pub err: VendorError,
    /// The launch was enqueued: its work may run.
    pub in_flight: bool,
}

/// One call of a capture: a kernel with its packed arguments and grid, the run of an admitted
/// BLASLt pick, or one rank's part of a collective.
pub enum CaptureCall<'a, V: VendorDriver> {
    /// A kernel launch.
    Kernel {
        /// The kernel.
        id: KernelHandle,
        /// Its packed arguments.
        args: &'a PackedArgs,
        /// Its grid.
        grid: [u32; 3],
    },
    /// A BLASLt pick's run.
    Pick(coral_driver_ffi::LibRun),
    /// One rank's part of a collective.
    Coll(&'a comm::Collectives<V>, &'a comm::Comm<V>, comm::CollCall),
}

/// Why a capture was refused: a vendor call failed, or the read-back is not the calls (one line for
/// each difference).
#[derive(Debug)]
pub enum CaptureRefusal {
    /// A vendor call failed.
    Vendor(VendorError),
    /// The read-back differs from the calls captured.
    ReadBack(Vec<String>),
}

/// Why a copy of several steps failed: the vendor's error, and how many pairs had been enqueued
/// before it. When that is not zero, all of the call's pairs are possibly in flight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyFailed {
    /// The vendor's error.
    pub err: VendorError,
    /// The pairs enqueued before the failing one.
    pub enqueued: usize,
}

/// An error of a driver call, which may be able to say that work of the call may run.
trait MayRun {
    /// The same error, for a call after which something may run.
    fn may_run(self) -> Self;
}

impl MayRun for VendorError {
    /// This error has no field that says what may run.
    fn may_run(self) -> Self {
        self
    }
}

impl MayRun for LaunchFailed {
    fn may_run(self) -> Self {
        LaunchFailed {
            in_flight: true,
            ..self
        }
    }
}

impl MayRun for CopyFailed {
    /// As if one copy of the call had been enqueued.
    fn may_run(self) -> Self {
        CopyFailed {
            enqueued: self.enqueued.max(1),
            ..self
        }
    }
}

/// Buffers alike, side by side in one allocation of the driver, of which `left` are still to be
/// given out.
struct StoreRow {
    /// The length of each.
    len: usize,
    /// Where the next one begins.
    next: u64,
    left: usize,
}

/// A pinned host staging slot of one device, mapped into its address space. The host writes and
/// reads its bytes by copy only ([`Gpu::write_host`], [`Gpu::read_host`]), and device copies reach
/// it at [`HostSlot::addr`]. Not `Copy`: a slot has one name, so its holder knows who else may
/// touch it.
#[derive(Debug, PartialEq, Eq)]
pub struct HostSlot {
    /// The serial of the runtime that allocated it: `index` counts that handle's slots, no other's.
    serial: u64,
    index: usize,
    addr: u64,
    len: usize,
}

impl HostSlot {
    /// The device address of the slot's first byte (for the pairs of [`Gpu::copy`]).
    pub fn addr(&self) -> u64 {
        self.addr
    }
    /// Its length in bytes.
    pub fn len(&self) -> usize {
        self.len
    }
    /// Whether it holds no byte.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// **A runtime and what was allocated from it, in drop order: the runtime first.** Its drop waits
/// for both streams. When a wait fails (a sticky fault, a hung kernel), it leaks its streams,
/// graphs and modules, logs that, and marks the device abandoned, so every buffer and host slot
/// dropped after it is leaked too (the guard of `coral-driver-ffi`; its control is
/// `teardown_with_failed_sync_frees_nothing`). So nothing that still runs loses its memory. In the
/// other order, the allocations would be freed before any wait. The type is generic so that the CPU
/// control can drop one over stand-ins that record the order (`device/tests.rs`).
struct Owned<R, B, H> {
    /// The runtime.
    rt: R,
    /// Every allocation, freed (or leaked, as above) when the device closes.
    buffers: Vec<B>,
    /// Every pinned host staging slot, likewise.
    host: Vec<H>,
}

/// **One open GPU of the vendor whose driver is `V`.** It names no vendor: `V` answers for all that
/// differs.
pub struct Gpu<V: VendorDriver> {
    /// The runtime, the allocations and the host slots: declared first, so they drop first
    /// (`Owned`).
    owned: Owned<V, DeviceBuffer, MappedHostAlloc>,
    ordinal: i32,
    /// The pinned set that the device's runtime came from (kept open for the process); `None` on a
    /// fake driver only.
    files: Option<V::Files>,
    /// The loaded kernels, by what makes each one launch shape.
    kernels: HashMap<KernelKey, KernelHandle>,
    /// **The live graphs**: each graph a capture gave and no destroy took, with its number in
    /// `life`, which knows the communicators it captured a collective on. A graph of another
    /// handle, or one already destroyed, is not here.
    graphs: HashMap<GraphHandle, u64>,
    /// The pinned BLASLt library and the picks it admitted, by pick index (`device/blaslt.rs`). It
    /// is declared after the runtime, so it drops after it: the runtime's drop destroys its graphs
    /// first (trust assumption `graph-buffer-liveness`).
    lt: Option<blaslt::OpenMatrixLibrary<V>>,
    /// The runtime's event of each event slot, by the slot's number.
    events: Vec<EventHandle>,
    /// Where each slot is: in the pool, waiting with copies, or recorded, and how many tickets name
    /// it.
    slots: life::slots::Slots,
    /// The copies that wait to be handed to the driver together (`device/gathered.rs`).
    gathered: Option<gathered::Gathered>,
    /// The most copies in that list.
    most_copies: usize,
    /// The emptied memory of the last such list, kept for the next one, so that a step allocates
    /// none on the heap.
    kept_list: Vec<coral_driver_ffi::TakenCopy>,
    /// The rows of buffers alike of which some were not asked for yet ([`Gpu::alloc_alike`]).
    rows: Vec<StoreRow>,
    /// What this device may still do, by verified code: whether it lost copies that have tickets,
    /// and whether it was given up ([`Gpu::abandon`]), after which no wait says that it came to
    /// rest.
    life: life::Life,
    /// The read-back of the last capture that got that far (nodes, then edges between them), kept
    /// whether its check passed or refused, for a run's record and the witness of assumption
    /// `graph-edges`.
    read_back: Option<GraphRead>,
    /// The aborts of the groups it joined (`device/comm.rs`).
    aborts: comm::Aborts,
    /// Its place in its session (`device/watch.rs`). It is declared after the runtime, so the watch
    /// sees the runtime's drop to its end.
    watch: watch::Watched,
    /// The driver's encoder of tensor maps, open from the first kernel that takes one.
    maps: Option<V::Maps>,
    /// The ring that uploads slots for one copy (`device/once.rs`), from the first such upload
    /// until one of them is freed.
    ring: Option<Ring>,
    /// What a graph probe asked to keep: a test build only.
    #[cfg(coral_graph_probe)]
    probe: probe::ProbeLog,
}

/// **This crate's own refusal `code`, made before any vendor call, as a vendor error.** `code` is
/// negative (a `backend::REFUSED_*` kind, or `kind * 1000 - index`) and a vendor's status is
/// positive, so a logged code names this crate's cause (`backend::refusal` reads it back) and never
/// reads as the vendor's.
pub(crate) fn own_refusal(code: i32) -> VendorError {
    VendorError::check(code)
        .err()
        .unwrap_or(VendorError::INVALID_VALUE)
}

/// The refusal of a call that [`life::Life`] did not let through.
fn stopped_refusal(why: life::health::NotLetThrough) -> VendorError {
    own_refusal(match why {
        life::health::NotLetThrough::GivenUp => crate::backend::REFUSED_GIVEN_UP,
        life::health::NotLetThrough::Aborted => crate::backend::REFUSED_ABORTED,
    })
}

/// **A failed call that can queue work** (a stream wait, a kernel launch, a copy, a graph launch, a
/// BLASLt product, a collective). No vendor text says that an error means nothing was queued, and
/// an error may even belong to earlier asynchronous work. So every error with a vendor's or a
/// binding's code is `in_flight`. Only this crate's own refusals before the call (negative codes,
/// [`own_refusal`]) enqueue nothing. The cost is a session that ends where the driver might have
/// gone on, which is the safe side.
pub(crate) fn queuing_failed(err: VendorError) -> LaunchFailed {
    LaunchFailed {
        err,
        in_flight: err.code().cast_signed() > 0,
    }
}

/// Refuses outside this job's GPU lease ([`lease_refusal`] on the process environment), before any
/// vendor library loads.
fn check_lease() -> Result<(), DeviceOpenRefusal> {
    let (lease, job) = (std::env::var(LEASE_ENV).ok(), std::env::var(JOB_ENV).ok());
    lease_refusal(lease.as_deref(), job.as_deref()).map_or(Ok(()), Err)
}

/// The most copies in one call of a GPU on fake entry points, as the pins of both cards have it.
#[cfg(coral_fake_driver)]
const FAKE_MOST_COPIES: usize = 1_280;

impl<V: VendorDriver> Gpu<V> {
    /// **Opens GPU `ordinal` of `V`'s vendor by `open`, inside this job's GPU lease.** The lease is
    /// checked first: outside it nothing of `open` runs, so no vendor library loads. `open` is the
    /// vendor's own (`vendor.rs` of `std/backends/hip` and `std/backends/cuda`): it opens the
    /// pinned files, each checked against its pin, and then the runtime of this GPU from them.
    /// There is no open by library name. A second GPU of the process passes the same files and
    /// shares the open set. At most `most_copies` copies between the host and this GPU go to the
    /// driver by one call; the device's pins say how many.
    pub fn open_leased(
        ordinal: i32,
        most_copies: usize,
        open: impl FnOnce() -> Result<(V, V::Files), FfiErr>,
    ) -> Result<Self, DeviceOpenRefusal> {
        check_lease()?;
        let (rt, files) = open().map_err(DeviceOpenRefusal::Ffi)?;
        Ok(Gpu::of(ordinal, most_copies, rt, Some(files), None))
    }

    /// **GPU `ordinal` on a runtime and BLASLt library built from fake entry points** (the recorder
    /// in `tests/ffi-fakes`, through the drivers' `with_syms` and `with_entries`), for CPU runs of
    /// the real backend. Every call after this one is the served code's; the fakes record it and
    /// write nothing. It needs no lease and no pinned files, since nothing is loaded. It is only in
    /// a build with `--cfg coral_fake_driver`, which no served build sets
    /// (`tools/served_build_guard.sh`). Nothing run on it is evidence about a kernel or about a
    /// vendor's library.
    #[cfg(coral_fake_driver)]
    pub fn open_fake(ordinal: i32, rt: V, lt: Option<LtHandle<V::Library>>) -> Self {
        Gpu::of(
            ordinal,
            FAKE_MOST_COPIES,
            rt,
            None,
            lt.map(|lib| blaslt::OpenMatrixLibrary {
                lib,
                picks: Vec::new(),
            }),
        )
    }
}

impl<V: VendorDriver> Gpu<V> {
    /// A GPU over the open runtime `rt`, with nothing loaded.
    fn of(
        ordinal: i32,
        most_copies: usize,
        rt: V,
        files: Option<V::Files>,
        lt: Option<blaslt::OpenMatrixLibrary<V>>,
    ) -> Self {
        let life = life::Life::new(rt.rt().serial());
        Gpu {
            owned: Owned {
                rt,
                buffers: Vec::new(),
                host: Vec::new(),
            },
            files,
            ordinal,
            kernels: HashMap::new(),
            graphs: HashMap::new(),
            lt,
            events: Vec::new(),
            slots: life::slots::Slots::new(),
            gathered: None,
            most_copies,
            kept_list: Vec::new(),
            rows: Vec::new(),
            life,
            read_back: None,
            aborts: comm::Aborts::default(),
            watch: watch::Watched::alone(WaitLimits::DEFAULT, ordinal),
            maps: None,
            ring: None,
            #[cfg(coral_graph_probe)]
            probe: probe::ProbeLog::default(),
        }
    }

    /// Whether a kernel of this GPU may take a parameter by value.
    pub fn takes_structs(&self) -> bool {
        V::TENSOR_MAPS
    }

    /// **Opens the driver's encoder of tensor maps**, once, for a kernel about to be loaded that
    /// takes one.
    ///
    /// # Errors
    /// [`crate::backend::REFUSED_BY_VALUE_HERE`] for a vendor that has no tensor maps;
    /// [`crate::backend::UNFIT`] when the driver's encoder does not open.
    pub fn open_maps(&mut self) -> Result<(), i32> {
        if self.maps.is_none() {
            let opened = V::open_maps().ok_or(crate::backend::REFUSED_BY_VALUE_HERE)?;
            self.maps = Some(opened.map_err(|_| crate::backend::UNFIT)?);
        }
        Ok(())
    }

    /// Puts the fake encoder `maps` in the place of the driver's: only in a build with `--cfg
    /// coral_fake_driver`.
    #[cfg(coral_fake_driver)]
    pub fn fake_maps(&mut self, maps: V::Maps) {
        self.maps = Some(maps);
    }

    /// **The driver's 128 bytes of map `m`.**
    ///
    /// # Errors
    /// `INVALID_VALUE` when no encoder is open, or for a map that the driver may not be asked for;
    /// else the driver's refusal.
    pub fn encode_map(&self, m: &MapAt) -> Result<[u8; 128], VendorError> {
        crate::pack::tensormap::encode::<V>(
            self.maps.as_ref().ok_or(VendorError::INVALID_VALUE)?,
            m,
        )
    }

    /// **The read-back of the last capture that got that far** (nodes and edges as the vendor
    /// listed them), whether its check passed or refused; `None` before the first capture.
    pub fn last_read_back(&self) -> Option<&GraphRead> {
        self.read_back.as_ref()
    }

    /// The ordinal that this GPU was opened by.
    pub fn ordinal(&self) -> i32 {
        self.ordinal
    }

    /// The digest of the pinned library set that this device's runtime came from (the SHA-256 of
    /// its file list), for a run's record; `None` on a fake driver only.
    pub fn libraries_digest(&self) -> Option<[u8; 32]> {
        self.files.as_ref().map(V::files_digest)
    }

    /// **The serial of this device's runtime**: no other runtime of the process has it
    /// (`DriverRuntime::serial`).
    pub fn serial(&self) -> u64 {
        self.owned.rt.rt().serial()
    }

    /// **The device's name as its driver reports it** (such as `AMD Instinct MI210`), read at open,
    /// for a run's record beside [`Gpu::target`]; `None` when the driver gave none. No check rests
    /// on it.
    pub fn device_name(&self) -> Option<String> {
        self.owned.rt.device_name().map(str::to_owned)
    }

    /// **The device's own target id**, read at open and spelled as the backend ids of the device
    /// table are: `hip:gfx90a` for an AMD GPU (its `gcnArchName` before the first `:`),
    /// `cuda:sm_90` for an NVIDIA GPU (its compute capability).
    pub fn target(&self) -> String {
        V::target_name(self.owned.rt.rt().device_target())
    }

    /// **Makes this GPU number `at` of `session`**, from here on. It is called before the GPU
    /// joins, captures or waits for anything.
    ///
    /// # Errors
    /// `REFUSED_OTHER_DEVICE` when the session has no such place, or once this GPU has joined a
    /// communicator, since that one's abort belongs to another session.
    pub fn in_session(
        &mut self,
        session: &std::sync::Arc<SessionAbort>,
        at: usize,
    ) -> Result<(), VendorError> {
        let refused = own_refusal(crate::backend::REFUSED_OTHER_DEVICE);
        if self.aborts.joined_any() {
            return Err(refused);
        }
        self.watch = watch::Watched::of(session, at, self.ordinal).ok_or(refused)?;
        Ok(())
    }

    /// Its limits, but with a step limit of `secs` seconds. A step limit that a test gave this GPU
    /// stays.
    pub(crate) fn limits_with(&self, secs: u32) -> WaitLimits {
        let limits = self.limits();
        #[cfg(coral_fake_driver)]
        if limits.step != WaitLimits::DEFAULT.step {
            return limits;
        }
        WaitLimits {
            step: std::time::Duration::from_secs(u64::from(secs)),
            ..limits
        }
    }

    /// The limits of its calls, which are its session's.
    pub fn limits(&self) -> WaitLimits {
        self.watch.session().limits()
    }

    /// Refuses with `REFUSED_ABORTED` once the aborts of the session, or of a group that this
    /// device joined, have begun, and with `REFUSED_GIVEN_UP` once this device answers nothing more
    /// ([`life::Life`] decides).
    fn none_began(&self) -> Result<(), VendorError> {
        self.life
            .may_ask(&leaf::seen_now(self))
            .map_err(stopped_refusal)
    }

    /// [`Gpu::none_began`], asked after the driver said that work is done, or after the host read a
    /// slot. Evidence, and the tokens that reach a client, rest on this read.
    pub(crate) fn none_began_by_now(&self) -> Result<(), VendorError> {
        self.life
            .may_believe(&leaf::seen_after(self))
            .map_err(stopped_refusal)
    }

    /// **Runs `call` under the step's limit**, its event record included. The copies that wait go
    /// first (`Gpu::hands_over`), so whatever `call` hands to the driver comes after them.
    /// `refused` makes the error of a call that was not made. If the waiting copies failed to go,
    /// that error says that work may run, since theirs may.
    fn watched<T, E: MayRun>(
        &mut self,
        refused: impl FnOnce(VendorError) -> E,
        call: impl FnOnce(&mut Self) -> Result<T, E>,
    ) -> Result<T, E> {
        let ours = match self.watch.go_in(watch::Kind::Step) {
            Ok(ours) => ours,
            Err(e) => return Err(refused(e)),
        };
        let r = match self.hands_over() {
            Ok(()) => call(self),
            Err(e) => Err(refused(e).may_run()),
        };
        if ours {
            self.watch.come_out();
        }
        r
    }

    fn rt(&mut self) -> &mut DriverRuntime {
        self.owned.rt.rt_mut()
    }

    /// **Allocates `len` device bytes**, and gives the allocation's first address. It lives until
    /// the device closes.
    pub fn alloc(&mut self, len: usize) -> Result<u64, VendorError> {
        let b = self.rt().malloc(len)?;
        let addr = b.addr();
        self.owned.buffers.push(b);
        self.given_out(addr, len)
    }

    /// **[`alloc`](Gpu::alloc) for one of `alike` buffers of `len` bytes that are still asked
    /// for**, this one among them, and that copies between the host and the GPU name together: the
    /// stores of a page, one a layer. Where the driver moves copies at an even distance by one
    /// call, the first asked for brings all of them, side by side in one allocation of the driver,
    /// and each later one is the next of these. Else, and for `alike` 0, as `alloc`.
    pub fn alloc_alike(&mut self, len: usize, alike: u64) -> Result<u64, VendorError> {
        let left = usize::try_from(alike).map_err(|_| VendorError::INVALID_VALUE)?;
        if left == 0 || !self.rt().copies_rows() || !len.is_multiple_of(256) {
            return self.alloc(len);
        }
        let of_row = |r: &StoreRow| r.len == len && r.left == left;
        if !self.rows.iter().any(of_row) {
            let row = self.rt().malloc_row(len, left)?;
            let next = row.first().map(coral_driver_ffi::DeviceBuffer::addr);
            let next = next.ok_or(VendorError::INVALID_VALUE)?;
            self.owned.buffers.extend(row);
            self.rows.push(StoreRow { len, next, left });
        }
        let row = self.rows.iter_mut().find(|r| of_row(r));
        let row = row.ok_or(VendorError::INVALID_VALUE)?;
        let addr = row.next;
        // The row's end is an address: `malloc_row` had it from the driver as one allocation.
        row.next += len as u64;
        row.left -= 1;
        self.rows.retain(|r| r.left > 0);
        self.given_out(addr, len)
    }

    /// The address `addr` of a new buffer of `len` bytes, if it may be given out.
    fn given_out(&mut self, addr: u64, len: usize) -> Result<u64, VendorError> {
        #[cfg(not(coral_graph_probe))]
        let _ = len;
        #[cfg(coral_graph_probe)]
        self.probe.allocs.push((addr, len));
        // The plan verifier's alignment of buffers rests on bases that are multiples of 256 bytes.
        // Any other base is refused, and its buffer is kept and freed at close like every other.
        if !addr.is_multiple_of(256) {
            return Err(own_refusal(crate::backend::REFUSED_ALIGN));
        }
        Ok(addr)
    }

    /// **Allocates a pinned host staging slot of `len` bytes**, mapped into this device's address
    /// space. It lives until the device closes.
    pub fn alloc_host(&mut self, len: usize) -> Result<HostSlot, VendorError> {
        let m = self.rt().host_alloc_mapped(len)?;
        let slot = HostSlot {
            serial: self.serial(),
            index: self.owned.host.len(),
            addr: m.dev_addr(),
            len: m.len(),
        };
        self.owned.host.push(m);
        Ok(slot)
    }

    /// The index of this device's allocation of `s`, or `REFUSED_OTHER_DEVICE` for a slot of
    /// another handle.
    fn host_of(&self, s: &HostSlot) -> Result<usize, VendorError> {
        if s.serial != self.serial() || s.index >= self.owned.host.len() {
            return Err(own_refusal(crate::backend::REFUSED_OTHER_DEVICE));
        }
        Ok(s.index)
    }

    /// **Copies `src` into slot `s` at byte `off`.** Refused, writing nothing, for a range past the
    /// slot's end or a slot of another device. The caller makes sure that no device copy still
    /// reads or writes the slot.
    pub fn write_host(&mut self, s: &HostSlot, off: usize, src: &[u8]) -> Result<(), VendorError> {
        let i = self.host_of(s)?;
        if off
            .checked_add(src.len())
            .is_none_or(|end| end > self.owned.host[i].len())
        {
            return Err(VendorError::INVALID_VALUE);
        }
        self.owned.host[i].write(off, src);
        Ok(())
    }

    /// **Copies slot `s`'s bytes from `off` into `dst`.** Refused, reading nothing, for a range
    /// past the slot's end or a slot of another device. The caller reads only after it has waited
    /// for the copy that filled the slot.
    pub fn read_host(&self, s: &HostSlot, off: usize, dst: &mut [u8]) -> Result<(), VendorError> {
        let i = self.host_of(s)?;
        self.owned.host[i].read(off, dst)
    }

    /// **Loads kernel `name` from a pinned code object.** `code`'s SHA-256 must be `digest`, the
    /// one that its manifest and the plan name. The kernel is then registered with its block and
    /// dynamic shared memory. Loading the same digest, entry, block and shared memory again gives
    /// the first load's kernel; a difference in any of the four gives another kernel. Refused for
    /// other bytes, an entry that the object lacks, or a vendor refusal. A device's first kernel is
    /// also refused when a library from outside the pinned files had been loaded by then (the
    /// driver's `check_later_loads`).
    pub fn load(
        &mut self,
        code: &[u8],
        digest: &[u8; 32],
        name: &CStr,
        block: [u32; 3],
        shared_mem_bytes: u32,
    ) -> Result<KernelHandle, VendorError> {
        self.load_in(code, digest, name, block, shared_mem_bytes, NO_CLUSTER)
    }

    /// **[`load`](Gpu::load) for a kernel whose every launch runs its grid in clusters of `cluster`
    /// blocks** ([`NO_CLUSTER`] for none), also as a node of a graph: a captured node is read back
    /// for it (trust assumption `cluster-launch`). Refused, besides what [`load`](Gpu::load)
    /// refuses: a cluster other than the one that the binary was built for, none for a binary that
    /// needs one, and a cluster on a vendor that has none.
    pub fn load_in(
        &mut self,
        code: &[u8],
        digest: &[u8; 32],
        name: &CStr,
        block: [u32; 3],
        shared_mem_bytes: u32,
        cluster: [u32; 3],
    ) -> Result<KernelHandle, VendorError> {
        let key = KernelKey {
            digest: *digest,
            name: name.to_bytes().to_vec(),
            block,
            shared_mem_bytes,
            cluster,
        };
        if let Some(id) = self.kernels.get(&key) {
            return Ok(*id);
        }
        let checked = PinnedBytes::check(code, digest).map_err(|_| VendorError::INVALID_VALUE)?;
        let id =
            self.rt()
                .register_pinned(&checked, name, [1; 3], block, shared_mem_bytes, false)?;
        if let (true, Some(c)) = (self.kernels.is_empty(), &self.files) {
            V::check_later_loads(c).map_err(|e| {
                coral_driver_ffi::report(format_args!(
                    "coral-backend-simt: after the first kernel load: {e}"
                ));
                VendorError::NOT_SUPPORTED
            })?;
        }
        if cluster != NO_CLUSTER {
            // The runtime refuses a shape other than the binary's own.
            self.rt().set_cluster(id, cluster)?;
        } else if self
            .rt()
            .kernel_cluster_req(id)
            .is_some_and(|r| r.must_set || r.dims.iter().any(|n| *n > 1))
        {
            return Err(VendorError::INVALID_VALUE);
        }
        self.kernels.insert(key, id);
        Ok(id)
    }

    /// `REFUSED_KERNEL` for a kernel that another handle loaded.
    fn own_kernel(&self, id: KernelHandle) -> Result<(), VendorError> {
        if id.is_of(self.serial()) {
            Ok(())
        } else {
            Err(own_refusal(crate::backend::REFUSED_KERNEL))
        }
    }

    /// **Kernel `id`'s parameter sizes**, as registered (the vendor's, or its code object's);
    /// `None` for a kernel that another handle loaded.
    pub fn kernel_sizes(&mut self, id: KernelHandle) -> Option<Vec<usize>> {
        self.rt().kernel_param_sizes(id)
    }

    /// **Launches kernel `id`** with `args` over `grid` on `stream`, then records a ticket after
    /// it. `args` comes only from [`crate::pack`]. Refused, launching nothing, for a kernel that
    /// another handle loaded, and unless the sizes that `args` was checked against are kernel
    /// `id`'s registered parameter sizes. A failed record after an enqueued launch is reported
    /// `in_flight`.
    pub fn launch(
        &mut self,
        stream: u32,
        id: KernelHandle,
        args: &PackedArgs,
        grid: [u32; 3],
    ) -> Result<Ticket, LaunchFailed> {
        let refused = |err| LaunchFailed {
            err,
            in_flight: false,
        };
        self.none_began().map_err(refused)?;
        self.own_kernel(id).map_err(refused)?;
        if self.rt().kernel_param_sizes(id).as_deref() != Some(args.sizes()) {
            return Err(refused(own_refusal(crate::backend::REFUSED_KERNEL_SIZES)));
        }
        self.watched(refused, |gpu| {
            gpu.rt()
                .launch_with_args_on(stream, id, args.args(), Some(grid))
                .map_err(queuing_failed)?;
            gpu.record(stream).map_err(|err| LaunchFailed {
                err,
                in_flight: true,
            })
        })
    }

    /// **Launches each `(id, args, grid)` of one op on `stream`**, in order, with one ticket after
    /// all of them exactly when `record`. Every call's kernel must be this handle's and its sizes
    /// the kernel's. That is checked before any is launched, so a refused call enqueues nothing. A
    /// failure after the first launch was enqueued is reported `in_flight`: the op's earlier
    /// launches may run.
    pub fn launch_op(
        &mut self,
        stream: u32,
        calls: &[(KernelHandle, &PackedArgs, [u32; 3])],
        record: bool,
    ) -> Result<Option<Ticket>, LaunchFailed> {
        let refused = |err| LaunchFailed {
            err,
            in_flight: false,
        };
        self.none_began().map_err(refused)?;
        for (i, &(id, args, _)) in calls.iter().enumerate() {
            let at = |kind: i32| refused(own_refusal(kind * 1000 - i.min(999) as i32));
            self.own_kernel(id)
                .map_err(|_| at(crate::backend::REFUSED_KERNEL))?;
            if self.rt().kernel_param_sizes(id).as_deref() != Some(args.sizes()) {
                return Err(at(crate::backend::REFUSED_KERNEL_SIZES));
            }
        }
        #[cfg(coral_graph_probe)]
        self.probe.op(probe::ProbeOp::Calls(calls.len()));
        self.watched(refused, |gpu| {
            for (i, &(id, args, grid)) in calls.iter().enumerate() {
                gpu.rt()
                    .launch_with_args_on(stream, id, args.args(), Some(grid))
                    .map_err(|err| LaunchFailed {
                        err,
                        in_flight: i > 0 || queuing_failed(err).in_flight,
                    })?;
            }
            gpu.record_if(record, stream).map_err(|err| LaunchFailed {
                err,
                in_flight: !calls.is_empty(),
            })
        })
    }

    /// **Copies each `(dst, src, len)` on `stream`**, in order, with one ticket after all of them
    /// exactly when `record`. Each range must lie inside one live allocation of this device, of the
    /// kind that its address names (the runtime's `copy_raw` refuses any other). A failure after
    /// the first pair reports how many were enqueued; all of the call's pairs are then possibly in
    /// flight.
    ///
    /// **One copy with a ticket between the host and the GPU is not handed to the driver at once**
    /// (`device/gathered.rs`), except a small one to the host. Successive copies in the same
    /// direction go together, with one event behind them, before anything else is handed to the
    /// driver or asked of a ticket.
    ///
    /// **This is the one way from the host's memory to the GPU's while steps run, and nothing but
    /// more uploads comes between an upload and its event.** A call that uploads without `record`,
    /// or together with another pair, is refused before any vendor call. The event (`FENCED`) is
    /// what empties the GPU's caches behind the upload, so no later kernel reads stale bytes (trust
    /// trust assumption `simt-launch`).
    pub fn copy(
        &mut self,
        stream: u32,
        pairs: &[(RawAddr, RawAddr, usize)],
        record: bool,
    ) -> Result<Option<Ticket>, CopyFailed> {
        let uploads = pairs
            .iter()
            .any(|p| matches!(p, (RawAddr::Device(_), RawAddr::MappedHost(_), _)));
        if uploads && (!record || pairs.len() > 1) {
            return Err(CopyFailed {
                err: own_refusal(crate::backend::REFUSED_BARE_UPLOAD),
                enqueued: 0,
            });
        }
        self.none_began()
            .map_err(|err| CopyFailed { err, enqueued: 0 })?;
        if let (true, [piece]) = (record, pairs) {
            if let Some(way) = gathered::Way::of(piece) {
                #[cfg(coral_graph_probe)]
                self.probe.op(probe::ProbeOp::Copy(stream, pairs.to_vec()));
                return self
                    .gathers(stream, way, *piece)
                    .map(Some)
                    .map_err(|err| CopyFailed { err, enqueued: 0 });
            }
        }
        #[cfg(coral_graph_probe)]
        self.probe.op(probe::ProbeOp::Copy(stream, pairs.to_vec()));
        self.watched(
            |err| CopyFailed { err, enqueued: 0 },
            |gpu| {
                for (enqueued, &(dst, src, len)) in pairs.iter().enumerate() {
                    gpu.rt()
                        .copy_raw(stream, dst, src, len)
                        .map_err(|err| CopyFailed { err, enqueued })?;
                }
                gpu.record_if(record, stream).map_err(|err| CopyFailed {
                    err,
                    enqueued: pairs.len(),
                })
            },
        )
    }

    /// **Allocates `len` pinned host bytes that the caller owns** (a backend's staging slot),
    /// mapped into this device's address space at the allocation's `dev_addr`. When dropped, the
    /// allocation waits for nothing and keeps its memory until this device closes, so a copy still
    /// queued keeps its memory. Reuse slots rather than drop one per copy.
    pub fn alloc_host_mem(&mut self, len: usize) -> Result<MappedHostAlloc, VendorError> {
        self.rt().host_alloc_mapped(len)
    }

    /// **Sets the limit of a wait once an abort has begun, for a test** that reaches it: only in a
    /// build with `--cfg coral_fake_driver`.
    #[cfg(coral_fake_driver)]
    pub fn set_abort_limit(&mut self, limit: std::time::Duration) {
        self.alone_with(|l| l.aborts = limit);
    }

    /// **Sets the limit of a drain with no abort begun, for a test** that reaches it: only in a
    /// build with `--cfg coral_fake_driver`.
    #[cfg(coral_fake_driver)]
    pub fn set_drain_limit(&mut self, limit: std::time::Duration) {
        self.alone_with(|l| l.drain = limit);
    }

    /// **Sets the limit of a step, for a test** that reaches it, also one shorter than a target can
    /// give: only in a build with `--cfg coral_fake_driver`.
    #[cfg(coral_fake_driver)]
    pub fn set_step_limit(&mut self, limit: std::time::Duration) {
        self.alone_with(|l| l.step = limit);
    }

    /// Changes the limits of a GPU that is in no session yet.
    #[cfg(coral_fake_driver)]
    fn alone_with(&mut self, change: impl FnOnce(&mut WaitLimits)) {
        let mut limits = self.watch.session().limits();
        change(&mut limits);
        self.watch = watch::Watched::alone(limits, self.ordinal);
    }
}
