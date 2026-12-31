//! **Collectives, and their teardown order.** The process opens its collective library once, in its
//! vendor's crate, under settings that this module takes as data ([`Collectives`],
//! [`CollSettings`]). Each rank's device joins a communicator ([`Gpu::join_group`]) and enqueues
//! its own part of each collective on stream 0 ([`Gpu::collective`]).
//!
//! Teardown, as measured on two MI210s: ending a communicator while a captured graph that used it
//! is alive hangs RCCL (abort and destroy alike), and returns at once when the graphs are destroyed
//! first. So the device's life notes which live graphs captured on a [`Comm`]
//! (`device/life/graphs.rs`), and [`Gpu::end_comm`] refuses by name, before any vendor call, while
//! one may hold it. No `Drop` ends a communicator: a `Comm` dropped without `end_comm` is leaked
//! (and says so), never ended in a destructor that could hang. The verified `Backend` states the
//! same order as a precondition; what `Life` answers is the run-time half, for callers in plain
//! Rust.
//!
//! A fault may leave one half of a collective queued. The other half then never comes, and every
//! wait for that device's work goes on until the watch aborts the group at the step's limit
//! ([`STEP_LIMIT`] outside a session); only a drain has a limit of its own ([`DRAIN_LIMIT`]). In
//! that case each handle of the group begins an abort ([`Gpu::abort_comm`]) before any wait, and
//! drains with a shorter limit ([`ABORT_LIMIT`]); the graphs go after the drain and before the
//! communicators end.
//!
//! An aborted collective's event completes though the collective did not run. So the group has one
//! flag ([`AbortFlag`](coral_driver_ffi::AbortFlag)), raised before any abort of the group reaches
//! the library, the end of a communicator included. Once it is up, every handle of the group
//! refuses to submit, and its waits and queries, which read the flag after the event completed,
//! refuse too.
//!
//! Each communicator has one abort (`AbortRun`), begun with every other of its session
//! (`SessionAbort::abort_all`, `device/watch.rs`): by the thread that drives the devices
//! (`abort_comm` and `end_comm`, for example) or by the watch once a call passed its limit,
//! whichever is first. Whoever begins it raises the flags, and only then starts the thread that
//! makes the library's call; no other code takes an abort handle.
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use coral_driver_ffi::gpu::{CollOp, CollOpened, GROUP_ID_BYTES};
use coral_driver_ffi::coll_lib::{CollComm, CollSet, UncheckedComm};
use coral_driver_ffi::{file_list_digest, FfiErr, VendorError};

use super::life::join_gate::tuned;
use super::{queuing_failed, own_refusal, Gpu, LaunchFailed, Ticket, VendorDriver};

mod end;
mod join;
mod warm;
pub(super) use end::{for_at_most, Aborts};
use end::AbortRun;
pub use join::{JOIN_LIMIT, JOIN_SETTLE};
pub use warm::{FirstCalls, FirstCallBand};
pub use coral_driver_ffi::gpu::{CollCall, RankOf};

/// **What a collective library was opened under**, as a launch digest names it. For an open library
/// the driver gives the settings ([`Collectives::opened_library`]); without one they are made from
/// a list ([`CollSettings::of`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CollSettings {
    /// The number of ranks in a group: the only size that the settings are measured for.
    pub world: u32,
    /// Every variable that the library and its tuner plugin read, sorted by name, with its value
    /// (`None`: unset). A value that is a file's path stands as the file's SHA-256 in lowercase
    /// hex.
    pub env: Vec<(String, Option<String>)>,
    /// The library's codes of the element types that its binding takes.
    pub types: Vec<i32>,
}

impl CollSettings {
    /// The settings of a group of `world` ranks under the list `env`, in which every variable is
    /// set, with the element types `types`.
    #[must_use]
    pub fn of(world: u32, env: Vec<(String, String)>, types: Vec<i32>) -> CollSettings {
        CollSettings {
            world,
            env: env
                .into_iter()
                .map(|(name, value)| (name, Some(value)))
                .collect(),
            types,
        }
    }
}

/// The variables that a group sets: each with its name and its value, sorted by name.
pub type Variables = Vec<(&'static str, String)>;

/// `list` ([`Variables`]) in the form that a vendor's binding takes.
#[must_use]
pub fn words<'a>(list: &'a [(&'static str, String)]) -> Vec<(&'static str, &'a str)> {
    list.iter()
        .map(|(name, value)| (*name, value.as_str()))
        .collect()
}

/// **The launch-digest facts of a collective call** ([`crate::key::CollCode`]): the op code (the
/// place of the [`CollOp`] variant: all-reduce sum 0, all-gather 1, broadcast 2, reduce-scatter sum
/// 3, send/receive 4), the library's own element type code, the peers that the call names (a
/// broadcast's root, a send/receive pair's ends), and the world size and the environment of
/// `under`. So another band table, channel count or algorithm list gives another key. `None` for an
/// element type that `under` does not list, so a key never names a type that no call can run.
#[must_use]
pub fn coll_code(op: CollOp, dtype: i32, under: &CollSettings) -> Option<crate::key::CollCode> {
    let (code, peers) = match op {
        CollOp::AllReduceSum => (0, vec![]),
        CollOp::AllGather => (1, vec![]),
        CollOp::Broadcast { root } => (2, vec![root]),
        CollOp::ReduceScatterSum => (3, vec![]),
        CollOp::SendRecv { src, dst } => (4, vec![src, dst]),
    };
    let dtype = u8::try_from(*under.types.iter().find(|t| **t == dtype)?).ok()?;
    Some(crate::key::CollCode {
        op: code,
        dtype,
        world: under.world,
        peers,
        env: under.env.clone(),
    })
}

/// Why a communicator was not ended.
#[derive(Debug)]
pub enum CommunicatorEndRefusal {
    /// The communicator still has live captured graphs: ending it now would hang RCCL. Destroy them
    /// first.
    LiveGraphs {
        /// How many.
        live: usize,
    },
    /// The communicator is another device's, or another handle's over the same device.
    OtherDevice,
    /// Its abort failed, or has not ended within [`ABORT_LIMIT`]: the library may still use it.
    AbortUnfinished,
}

/// What a test makes a rank do as it enters its first calls ([`Collectives::set_stumble`]).
#[cfg(coral_fake_driver)]
pub type Stumble = fn() -> Result<(), VendorError>;

/// **The process's collective library**: the library and its tuner plugin, open, and what they were
/// opened under. One per process, shared by every rank's thread.
pub struct Collectives<V: VendorDriver> {
    lib: CollSet,
    /// The GPUs that join by it are of this driver.
    of: PhantomData<fn() -> V>,
    /// What it was opened under.
    settings: CollSettings,
    /// Its files, by name and SHA-256, in load order.
    files: [(&'static str, [u8; 32]); 2],
    /// The calls that each new communicator makes before a capture may name it.
    first: FirstCalls,
    /// How many communicators were joined and not ended.
    joined: Arc<AtomicU64>,
    /// The groups that are starting.
    starts: join::Starts<UncheckedComm>,
    /// The count that a test sets for the tuner: in a test build only.
    #[cfg(coral_fake_driver)]
    tuner_counts: Option<u64>,
    /// A rank, and what it does as it enters its first calls.
    #[cfg(coral_fake_driver)]
    stumbles: Option<(u32, Stumble)>,
}

/// **How long a drain waits while no abort began**: 60 s. A close of several GPUs begins with the
/// aborts, so this is the limit of one GPU in no group, and of a drain that is no close. What may
/// rightfully be in flight then is a few records, or the load of the weights when a device
/// initialization fails behind it: on an MI210 a first step took 0.25 s and a load 1.1 s, and
/// filling all 64 GB of its memory from the host takes under 10 s. Only work that never ends, such
/// as half of a collective without the other, reaches the limit. Reaching it frees nothing: the
/// drain is an error (`REFUSED_DRAIN_UNFINISHED`), and the caller gives up every handle of the
/// group.
pub const DRAIN_LIMIT: Duration = Duration::from_secs(60);

/// **How long a step may take on a GPU outside a session**: 60 s, as [`DRAIN_LIMIT`], far more than
/// the longest correct step measured, 1.57 s (a prompt of 32,768 tokens on an MI210). A session's
/// limit comes from its target instead (`step_limit_secs`). Past the limit the watch begins every
/// abort of the session, and a wait that comes back after an abort of its group is an error; a wait
/// that is not back [`ABORT_LIMIT`] later ends the process (`device/watch.rs`).
pub const STEP_LIMIT: Duration = Duration::from_secs(60);

/// **How long a drain waits once an abort began**, and how long the end of an aborted communicator
/// may take: 10 s, far more than the work of a few records already queued on a stream takes, where
/// it ends: on MI210s such work can fault instead, and then the wait gives that error (trust
/// assumption `std/drivers/hip`). Reaching the limit frees nothing: the handle is then given up
/// ([`Gpu::abandon`]).
pub const ABORT_LIMIT: Duration = Duration::from_secs(10);

impl<V: VendorDriver> Collectives<V> {
    /// **The open library `lib`, for groups of `world` ranks**, with no group started, and with the
    /// calls `first` that each new communicator of it makes. The environment and the files that
    /// every launch digest of its collectives names come from the library itself
    /// (`CollSet::opened`).
    ///
    /// `world` is the caller's: a join of another size is refused here, and the tuner refuses a
    /// size that its own table does not name, so a wrong one runs nothing. `first` is the caller's
    /// too: the lint rule `simt-device-makers` lists who may call this.
    pub fn opened_library(lib: CollSet, world: u32, first: FirstCalls) -> Self {
        let CollOpened { env, types, files } = lib.opened();
        Collectives {
            lib,
            of: PhantomData,
            settings: CollSettings::of(world, env, types),
            files,
            first,
            joined: Arc::default(),
            starts: join::Starts::default(),
            #[cfg(coral_fake_driver)]
            tuner_counts: None,
            #[cfg(coral_fake_driver)]
            stumbles: None,
        }
    }

    /// The group size that its environment is tuned for: the only one that a communicator joins
    /// with and that a launch digest may name.
    pub fn world(&self) -> u32 {
        self.settings.world
    }

    /// What it was opened under.
    pub fn settings(&self) -> &CollSettings {
        &self.settings
    }

    /// The calls that each new communicator makes: a capture may name what they cover.
    pub(super) fn first(&self) -> &FirstCalls {
        &self.first
    }

    /// A new communicator's unique id (rank 0 makes it; the other ranks receive it).
    pub fn unique_id(&self) -> Result<[u8; GROUP_ID_BYTES], VendorError> {
        self.lib.library().unique_id()
    }

    /// The digest of the library set that this process opened: the file-list digest of the loaded
    /// files' own digests, by their names. It is computed from what was loaded, never typed by
    /// hand, and is part of the launch digest of every collective.
    pub fn library_set_digest(&self) -> [u8; 32] {
        file_list_digest(self.files)
    }

    /// How many communicators the vendor's collective library has initialized the tuner for and not
    /// torn down (the plugin's own counter).
    pub fn tuner_live(&self) -> Result<u64, FfiErr> {
        #[cfg(coral_fake_driver)]
        if let Some(n) = self.tuner_counts {
            return Ok(n);
        }
        // Where no plugin counts, the answer is our own count of joined communicators.
        Ok(self
            .lib
            .tuner_live()?
            .unwrap_or_else(|| self.joined.load(Ordering::Acquire)))
    }
}

/// **One rank's communicator**, on the device that joined it. Ended only by [`Gpu::end_comm`]; a
/// `Comm` dropped without it is leaked (it says so on stderr), never ended in a destructor.
pub struct Comm<V: VendorDriver> {
    /// `Some` until `end_comm` ends it.
    inner: Option<CollComm>,
    of: PhantomData<fn() -> V>,
    /// The serial of the runtime that joined it (`Gpu::serial`): two handles over one device have
    /// two runtimes, so one's communicator, live graphs and streams are not the other's.
    serial: u64,
    /// Its number in the life of the device that joined it (`Life::joined`).
    number: u64,
    /// Its own abort.
    abort: AbortRun,
}

impl<V: VendorDriver> Comm<V> {
    /// This rank's index and the group size. `None` once it is ended.
    pub fn rank(&self) -> Option<RankOf> {
        self.inner.as_ref().map(CollComm::rank)
    }
    /// Whether the handle whose runtime has serial `serial` joined it.
    pub(super) fn is_of(&self, serial: u64) -> bool {
        self.serial == serial
    }
    /// Its number in the life of the device that joined it.
    pub(super) fn number(&self) -> u64 {
        self.number
    }
}

impl<V: VendorDriver> Drop for Comm<V> {
    fn drop(&mut self) {
        // Leaked, not ended: an end here could hang on a live graph (see the module doc).
        // `end_comm` is the one end.
        if let Some(c) = self.inner.take() {
            std::mem::forget(c);
            coral_driver_ffi::report(format_args!(
                "coral-backend-simt: a communicator was dropped without end_comm and is leaked, not ended"
            ));
        }
    }
}

impl<V: VendorDriver> Gpu<V> {
    /// **Joins this device as one rank of a communicator**: rank `at.rank` of the `at.nranks` ranks
    /// of the group that `id`, made by rank 0, names. Blocks until every rank has joined, without a
    /// limit ([`Gpu::join_group`] has one, and is what a session's device initialization calls).
    ///
    /// Refused for a group of another size than the library was opened for, for a rank outside the
    /// group, and when the tuner plugin counts fewer communicators than were joined (`tuned`): RCCL
    /// would then choose by itself.
    pub fn join_comm(
        &mut self,
        c: &Collectives<V>,
        id: &[u8; GROUP_ID_BYTES],
        at: RankOf,
    ) -> Result<Comm<V>, VendorError> {
        let device = self.may_join(c, at)?;
        let first = self.first_work(c, at.nranks)?;
        let comm = self.joined(c, c.lib.library().join(device, id, at)?)?;
        self.warmed(c, comm, first.as_ref())
    }

    /// `comm` with the library's first calls `first` made ([`FirstCalls`]). If they fail, `comm` is
    /// ended here (`Gpu::end_refused`).
    fn warmed(
        &mut self,
        c: &Collectives<V>,
        comm: Comm<V>,
        first: Option<&warm::FirstWork>,
    ) -> Result<Comm<V>, VendorError> {
        match first.map_or(Ok(()), |work| self.warm(c, &comm, work)) {
            Ok(()) => Ok(comm),
            Err(why) => {
                self.end_refused(comm);
                Err(why)
            }
        }
    }

    /// **The communicator that the library's call gave**, once it passed the later-load check, its
    /// abort is one of the session's and the tuner plugin counts it. One that is refused after it
    /// passed that check is ended here (`Gpu::end_refused`).
    fn joined(&mut self, c: &Collectives<V>, gave: UncheckedComm) -> Result<Comm<V>, VendorError> {
        // A communicator that the check refuses is ended by its own drop, before any collective
        // used it, and every abort of the session begins.
        let inner = gave.checked(c.lib.library()).inspect_err(|_| {
            self.watch.session().abort_all();
        })?;
        let joined = c.joined.fetch_add(1, Ordering::AcqRel) + 1;
        let abort = AbortRun::of(inner.abort_handle(), Arc::clone(&c.joined));
        self.aborts.flags.push(inner.abort_flag());
        self.aborts.runs.push(abort.clone());
        let comm = Comm {
            inner: Some(inner),
            of: PhantomData,
            serial: self.serial(),
            number: self.life.joined(),
            abort: abort.clone(),
        };
        let told = self
            .watch
            .session()
            .add_way(Arc::new(abort))
            .and_then(|()| {
                let live = c.tuner_live();
                if tuned(live.as_ref().ok().copied(), joined) {
                    return Ok(());
                }
                coral_driver_ffi::report(format_args!(
                    "coral-backend-simt: the tuner plugin's count of the library's communicators is {live:?}, the process joined {joined}"
                ));
                Err(own_refusal(crate::backend::REFUSED_UNTUNED))
            });
        match told {
            Ok(()) => Ok(comm),
            Err(why) => {
                self.end_refused(comm);
                Err(why)
            }
        }
    }

    /// **Issues one rank's part of a collective into the open capture** on stream 0, its nodes
    /// attested as one library call, with no event after it. Another handle's communicator or an
    /// ended one is refused, and so is what the bindings refuse in [`Gpu::collective`]; the capture
    /// itself looks for aborts.
    pub(super) fn collective_in_capture(
        &mut self,
        c: &Collectives<V>,
        comm: &Comm<V>,
        call: CollCall,
    ) -> Result<(), VendorError> {
        if !comm.is_of(self.serial()) {
            return Err(own_refusal(crate::backend::REFUSED_COMM));
        }
        let inner = comm
            .inner
            .as_ref()
            .ok_or(own_refusal(crate::backend::REFUSED_COMM))?;
        c.lib
            .library()
            .run_coll(inner, true, &call, self.owned.rt.rt())
    }

    /// **Enqueues this rank's part of collective `call`** on `comm`, on stream 0, where the
    /// bindings issue library calls; a ticket after it exactly when `record`. Every rank must
    /// enqueue the collectives of one communicator in the same order.
    ///
    /// The bindings refuse, before any vendor call, a stream of another device, a type that they do
    /// not take, a null operand, and operands that overlap other than exactly in place. Any error
    /// out of the library call is reported `in_flight`, the bindings' own refusals too, since they
    /// carry a vendor code; simt's refusals before the call are not (`queuing_failed`).
    pub fn collective(
        &mut self,
        stream: u32,
        c: &Collectives<V>,
        comm: &Comm<V>,
        call: CollCall,
        record: bool,
    ) -> Result<Option<Ticket>, LaunchFailed> {
        let refused = |err| LaunchFailed {
            err,
            in_flight: false,
        };
        if stream != 0 {
            return Err(refused(own_refusal(crate::backend::REFUSED_LIB_STREAM)));
        }
        self.none_began().map_err(refused)?;
        if !comm.is_of(self.serial()) {
            return Err(refused(own_refusal(crate::backend::REFUSED_COMM)));
        }
        let inner = comm
            .inner
            .as_ref()
            .ok_or(refused(own_refusal(crate::backend::REFUSED_COMM)))?;
        #[cfg(coral_graph_probe)]
        self.probe.op(super::probe::ProbeOp::Calls(1));
        self.watched(refused, |gpu| {
            let rt = &mut gpu.owned.rt;
            c.lib
                .library()
                .run_coll(inner, false, &call, rt.rt())
                .map_err(queuing_failed)?;
            gpu.record_if(record, stream).map_err(|err| LaunchFailed {
                err,
                in_flight: true,
            })
        })
    }
}
