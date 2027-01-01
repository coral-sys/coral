//! **The `Backend` trait for one SIMT GPU.** Every device call goes through `vendor`, which records
//! each submission right beside its call and returns its token. This file proves the trait's
//! `ensures` from those records. A ticket holds the device's event slot, its `Submitted` token and,
//! for an upload or a readback, the staging slot. A slot owns its host memory: a pinned, mapped
//! allocation, or pages for one copy.
//!
//! A device wait on another GPU's ticket is refused (`REFUSED_TICKET`). A packed op, a captured
//! graph, a slot, a ticket and a communicator token carry the device and number of the handle that
//! made them (in specifications, its session too). Another handle's is refused by name
//! (`REFUSED_OTHER_DEVICE`): at submit, capture, replay and destroy, at `upload` and `read_into`,
//! at a host wait or query of a ticket, and at `end_comms`.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_variables,
        reason = "ghost arguments and the arguments of the methods refused by name, erased by plain cargo"
    )
)]
pub mod comms;
mod codes;
mod cover;
mod host_parts;
mod read_back;
mod open;
pub mod marks;
#[cfg(coral_graph_probe)]
mod probe;
mod refusal;
mod refused_words;
pub mod vendor;

pub use marks::code_marks;
pub use open::{collectives_of, GroupJoinRequest, SimtOpener, PendingGroupJoin};
#[cfg(verus_keep_ghost)]
pub use marks::{lemma_copies_have_one_code, lemma_marks_listed, marks_listed};
use coral_collections::parts::{FillPart, FillWhole, PartRunner};
#[cfg(verus_keep_ghost)]
use vendor::{kernel_content, spec_code_digest, CodeContent};
pub use codes::{
    NOT_WRITTEN, UNKNOWN_KERNEL, UNFIT, REFUSED_BLOCK, REFUSED_PTR_DEVICE, REFUSED_GRID,
    REFUSED_COPY_LENGTH, REFUSED_CODE, REFUSED_SCALAR, REFUSED_WORDS, REFUSED_SIZES, REFUSED_MIXED,
    REFUSED_READBACK, REFUSED_OTHER_DEVICE, REFUSED_TICKET, REFUSED_KERNEL_SIZES, REFUSED_PICK,
    REFUSED_LIB_STREAM, REFUSED_NO_LIBRARY, REFUSED_COMM, REFUSED_ZERO_GRID, REFUSED_ZERO_COPY,
    REFUSED_COPY_OVERLAP, REFUSED_WORKSPACE, REFUSED_NULL_OPERAND, REFUSED_PICK_ROWS,
    REFUSED_WORKSPACE_SHORT, REFUSED_EMPTY_COLL, REFUSED_ALIGN, REFUSED_OVERLAP,
    REFUSED_COPY_DEVICE, REFUSED_ABORTED, REFUSED_ABORT_UNFINISHED, REFUSED_NOT_AS_ASKED,
    REFUSED_GRAPH, REFUSED_KERNEL, REFUSED_OTHER_RANKS_JOIN, REFUSED_JOIN_UNFINISHED,
    REFUSED_DRAIN_UNFINISHED, REFUSED_GIVEN_UP, REFUSED_UNTUNED, REFUSED_COLD_COMM,
    REFUSED_BARE_UPLOAD, REFUSED_ONE_COPY, REFUSED_BY_VALUE, REFUSED_BY_VALUE_HERE,
    REFUSED_NO_WATCH, REFUSED_LANES, REFUSED_BESIDE,
};
pub use refusal::{fault, refusal, refused_at};

use comms::{comm_refusal, rank_kind, JOINED_COMM, REFUSED_COMM_NOT_JOINED};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::held::evidence_of;
#[cfg(verus_keep_ghost)]
use cover::{lemma_live_less, lemma_live_more, lemma_meets_nothing, lemma_none_given, live_given};
#[cfg(verus_keep_ghost)]
use comms::sent_comms;

use crate::device::comm::{Collectives, Comm, RankOf};
use crate::device::Gpu;
pub use vendor::VendorDriver;
use std::sync::Arc;
use crate::files::{KernelFile, PickFile};
use coral_collections::ragged::RaggedRef;
use coral_collections::same::same;
use coral_runtime_plugin::device_order::LaneOrder;
use coral_runtime_plugin::plugin::arena::{AllocPermit, HostGiven};
use coral_runtime_plugin::plugin::backend::{
    Device, DeviceMemory, DeviceStream, DeviceGraph, DeviceCollective, DevRange, Drained, Fault,
    FaultKind, PackIn, Waits,
};
use coral_runtime_plugin::plugin::fill::{HostExecPermit, HostReadPermit};
use coral_runtime_plugin::plugin::held::{SeenEnd, HoldsDone, HoldsSubmitted, SharesCompletion};
use coral_runtime_plugin::plugin::joined::{parts_refusal, Joined, JoinedCommunicators};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::communicators::CommPlace;
use coral_runtime_plugin::plugin::open::RegisteredDevice;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::open::{host_set, opened_new, device_checked};
use coral_runtime_plugin::plugin::resolve::{resolve, ResolvedCall, ResolvedWord};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{
    apart_given, apart_from_other_devices, completes, copies_carry_on, copy_sent, dones_of,
    is_device, kept, known_of, ops_packed, packs, pack_denotation, pushed, same_handle, saw_pushed,
    staged_mem, waits_of, HandleView, SlotView,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::held::{
    done_sets, dones, lemma_held, lemma_kept_pushed, lemma_quarantined_pushed,
    lemma_recorded_pushed, ticket_sets, tokens, waits_in,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::kept_order::lemma_same_calls;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::resolve::sents;
use coral_runtime_plugin::plugin::records::{DeviceRecords, BorrowedRecords};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::records::records_say;
use coral_runtime_submission::grants::Grants;
use coral_runtime_submission::in_flight::record::record_in_flight;
use coral_runtime_submission::in_flight::MaybeRunning;
#[cfg(verus_keep_ghost)]
use coral_runtime_submission::tokens::Done;
use coral_runtime_submission::tokens::{Captures, Log, ReplayShape, Submitted};
#[cfg(verus_keep_ghost)]
use coral_runtime_submission::tokens::{held_in, held_known, recorded};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::is_host;
use coral_spec::execution::plan_verifier::Deployment;
use coral_spec::execution::kernel_contract::CommId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::RankId;
use coral_spec::execution::memory::{Addr, DeviceId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::byte_range;
use coral_spec::execution::run::{EventRef, SessionId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{RecordedGraph, Sent};
use coral_spec::execution::run::Submission;
use vendor::{Captured, Entry, HandleTag, Issued, KernelCall, SlotMem, Submit, VendorFail};
#[cfg(verus_keep_ghost)]
use vendor::{behind_call, calls_sent, for_one_copy, host_bytes, issued_tok};
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

// The build refuses another number than the one that the driver layer cuts by.
const _: () = assert!(SLOT_GRAIN == coral_driver_ffi::PAGE as u64);

verus! {

/// What each staging slot begins at a multiple of: the driver layer cuts them so.
pub const SLOT_GRAIN: u64 = 4096;

/// **Whether a step has passed its time limit**, on any GPU of this process, or a GPU was given up.
/// It is for whoever watches the server, and states nothing to the proofs.
pub fn a_step_is_late() -> bool {
    vendor::a_step_is_late()
}

/// The byte that this backend's copy digest repeats 32 times. That digest is the code of every
/// copy, upload and readback call.
pub const COPY_BYTE: u8 = 0x53;

/// The fault of a branch that is never reached: the proofs show it at each use.
fn not_written() -> (f: Fault)
    ensures
        f.kind is NotEnqueued,
{
    fault(FaultKind::NotEnqueued, NOT_WRITTEN)
}

/// The fault of a failed vendor call: `NotEnqueued` when nothing reached the device.
fn fault_of(f: &VendorFail) -> (r: Fault)
    ensures
        (r.kind is NotEnqueued) == !f.in_flight,
{
    if f.in_flight {
        fault(FaultKind::MaybeEnqueued, f.code)
    } else {
        fault(FaultKind::NotEnqueued, f.code)
    }
}

/// A ticket: the device's event slot, the entry's `Submitted` tokens, and the slot that an upload
/// or a readback holds.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "the tokens are ghost, read by specifications only"))]
pub struct SimtTicket {
    issued: Issued,
    slot: Option<SimtSlot>,
    /// The device and number of the handle that issued it: a host wait or query on another handle
    /// is refused.
    on: (u64, u64),
}

impl HoldsSubmitted for SimtTicket {
    closed spec fn submitted(&self) -> Submitted {
        self.issued.submitted()
    }

    fn held(&self) -> (r: Tracked<&Submitted>) {
        self.issued.held()
    }
}

/// The ticket of an optional issue, holding `slot`.
#[allow(clippy::manual_map, reason = "Verus reads a plain match; Option::map takes a closure it does not specify")]
fn wrap(o: Option<Issued>, slot: Option<SimtSlot>, on: (u64, u64)) -> (r: Option<SimtTicket>)
    ensures
        r is Some <==> o is Some,
        r matches Some(k) ==> k.issued == o->Some_0 && k.slot == slot && k.on == on,
{
    let drop = false;
    match o {
        Some(issued) => Some(
            SimtTicket {
                issued,
                slot: if drop {
                    None
                } else {
                    slot
                },
                on,
            },
        ),
        None => None,
    }
}

/// Evidence of completion: the `Done` of a ticket's entry.
pub tracked struct SimtDone {
    /// The end that the driver reported.
    pub tracked d: SeenEnd,
}

impl HoldsDone for SimtDone {
    closed spec fn done(&self) -> Done {
        self.d.done()
    }

    proof fn held_done(tracked &self) -> (tracked r: &Done) {
        self.d.held()
    }
}

impl SharesCompletion for SimtDone {
    proof fn end(tracked &self) -> (tracked e: SeenEnd) {
        self.d.again()
    }
}

/// The launches of one event on this device, each with its kernel's runtime id and parameter sizes.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "the session is read by specifications only"))]
pub struct SimtPacked {
    calls: Vec<KernelCall>,
    dev_id: u64,
    number: u64,
    sid: Ghost<SessionId>,
}

impl SimtPacked {
    /// Every call of this op is of an entry of `b`'s table (`KernelCall::of`).
    pub closed spec fn from_table<V: VendorDriver>(&self, b: &SimtCore<V>) -> bool {
        forall|j: int| 0 <= j < self.calls@.len() ==> b.holds_entry_of(#[trigger] self.calls@[j])
    }
}

#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost fields, read by specifications only"))]
/// A staging slot: host memory of its own (pinned, or for one copy), its host range (by the address
/// that a copy names), the device it serves, the readback that filled it, and the session, device
/// and number of the handle that made it. Only that handle uploads from it, reads back into it or
/// frees it.
pub struct SimtSlot {
    mem: SlotMem,
    range: DevRange,
    device: Ghost<DeviceId>,
    holds: Ghost<Option<EventRef>>,
    dev_id: u64,
    number: u64,
    sid: Ghost<SessionId>,
}

/// A captured graph: the vendor's pairing of its executable with the id of its read-back.
pub struct SimtGraph {
    cap: Captured,
}

/// The launch digest of kernel `k`, a function of what its file holds. The handle's table lists its
/// code under it.
pub closed spec fn kernel_code(k: KernelFile) -> Option<[u8; 32]> {
    spec_code_digest(kernel_content(k))
}

/// The launch digest of pick `p`, likewise.
pub closed spec fn pick_code(p: PickFile) -> Option<[u8; 32]> {
    spec_code_digest(CodeContent::Pick(p.manifest@))
}

/// A communicator token: `attach_comm` gives it for the handle's one communicator (`JOINED_COMM`).
/// It carries the device and number of the handle that joined it (in specifications its session
/// too: `comm_on`). `end_comms` takes it and refuses another handle's. It takes the token by value,
/// so one handed to the wrong handle is gone. Its own handle, which keeps the communicator itself,
/// can then no longer end it, and it stays open. That is safe: teardown leaks the communicator
/// rather than end it unsynchronized. `end_comms` requires the handle's own token (`comm_on`), so
/// only plain Rust can do this.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "the id is read by specifications only"))]
pub struct SimtComm {
    id: Ghost<nat>,
    dev_id: u64,
    number: u64,
    sid: Ghost<SessionId>,
}

#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost fields, read by specifications only"))]
/// The backend handle of one SIMT GPU.
#[verifier::reject_recursive_types(V)]
pub struct SimtCore<V: VendorDriver> {
    dev: Gpu<V>,
    dev_id: u64,
    host_id: u64,
    kernels: Vec<Entry>,
    /// The index of `kernels` by digest. An entry holds the digest's key (`digest_key`), the place
    /// in `kernels`, and the block that a kernel is registered with: a digest names no block, so
    /// two kernels may differ in it alone. Entries are in rising order of key and, for one key, of
    /// place. It is only a hint for lookups: `kernel_of` checks each entry that it names against
    /// the code, and `call_of` the call's block against the entry's.
    by_digest: Vec<Listed>,
    lt_digest: Option<[u8; 32]>,
    /// Every kernel that the vendor loaded, in order.
    loaded: Ghost<Seq<KernelFile>>,
    loaded_picks: Ghost<Seq<PickFile>>,
    coll: Option<Arc<Collectives<V>>>,
    comm: Option<Comm<V>>,
    /// What the vendor was told at the join, as `grants` has it. It stays after `end_comms`: a
    /// handle joins only once.
    joins: JoinedCommunicators,
    /// Every range of host memory that its slots were ever given.
    host_given: HostGiven,
    hosts: Ghost<ISet<DeviceId>>,
    log: Log,
    caps: Captures,
    /// The memory that it was given and the communicators that it joined.
    grants: Grants,
    next_graph: u64,
    gcomms: Ghost<IMap<nat, ISet<CommId>>>,
    device: Ghost<DeviceId>,
    host: Ghost<DeviceId>,
    sid: Ghost<SessionId>,
    deployment: Ghost<Deployment>,
    usable: bool,
    /// What a failed call may have left on the device.
    in_flight: MaybeRunning,
    number: u64,
    allocs: Vec<(u64, u64)>,
    retired: Ghost<nat>,
    settled: Ghost<bool>,
    live: Ghost<ISet<Addr>>,
}

/// Whether range `[base, base + len)` meets no non-empty range of `allocs`. An empty range meets
/// none.
fn apart_from(allocs: &[(u64, u64)], base: u64, len: u64) -> (r: bool)
    ensures
        r ==> forall|i: int|
            0 <= i < allocs@.len() ==> len == 0 || (#[trigger] allocs@[i]).1 == 0 || allocs@[i].0
                + allocs@[i].1 <= base || base + len <= allocs@[i].0,
{
    let mut i: usize = 0;
    while i < allocs.len()
        invariant
            i <= allocs@.len(),
            forall|j: int|
                0 <= j < i ==> len == 0 || (#[trigger] allocs@[j]).1 == 0 || allocs@[j].0
                    + allocs@[j].1 <= base || base + len <= allocs@[j].0,
        decreases allocs@.len() - i,
    {
        let (b, l) = allocs[i];
        if len != 0 && l != 0 && !((b as u128) + (l as u128) <= base as u128 || (base as u128) + (
        len as u128) <= b as u128) {
            return false;
        }
        i += 1;
    }
    true
}

/// Every captured graph's id is below `next`, so the id that the next capture takes is new.
spec fn ids_below(graphs: IMap<nat, RecordedGraph>, next: u64) -> bool {
    forall|id: nat| #[trigger] graphs.contains_key(id) ==> id < next
}

/// The copy digest: `COPY_BYTE` 32 times.
// verus-lint: allow(no-new-open-spec): open's requires names it; the plan builder's copy contracts carry these bytes
// verus-lint: allow(bytes): a digest is bytes; the trait's copy_code is the same value
pub open spec fn simt_copy_code() -> Seq<u8> {
    Seq::new(32, |i: int| COPY_BYTE)
}

impl<V: VendorDriver> SimtCore<V> {
    /// The handle's view.
    pub closed spec fn hv(&self) -> HandleView {
        HandleView {
            device: self.device@,
            host: self.host@,
            hosts: self.hosts@,
            host_given: self.host_given.given(),
            sid: self.sid@,
            deployment: self.deployment@,
            programs: Seq::empty(),
            log: self.log.entries(),
            captured: self.caps.graphs(),
            graph_comms: self.gcomms@,
            usable: self.usable,
            maybe_in_flight: self.in_flight.entries(),
            live: self.live@,
            number: self.number as nat,
            given: self.grants.given(),
            retired: self.retired@,
            settled: self.settled@,
            joins: self.grants.joins(),
        }
    }

    /// The kernels it loaded, in order.
    pub closed spec fn loaded(&self) -> Seq<KernelFile> {
        self.loaded@
    }

    /// The library picks it admitted, in order.
    pub closed spec fn loaded_picks(&self) -> Seq<PickFile> {
        self.loaded_picks@
    }

    /// It holds the code of launch digest `code`. A launch of any other is refused when it is
    /// packed.
    pub closed spec fn holds_code(&self, code: Vec<u8>) -> bool {
        exists|i: int|
            0 <= i < self.kernels@.len() && (#[trigger] self.kernels@[i]).code()@ == code@
    }

    /// The handle's invariant.
    pub closed spec fn inv(&self) -> bool {
        &&& copies_carry_on(self.deployment@, self.device@, simt_copy_code())
        &&& is_device(self.deployment@, self.device@)
        &&& is_host(self.deployment@.devices, self.host@)
        &&& self.log.wf()
        &&& self.log.sid() == self.sid@
        &&& self.log.dev() == self.device@
        &&& self.caps.sid() == self.sid@ && self.caps.dev() == self.device@
        &&& self.in_flight.sid() == self.sid@ && self.in_flight.dev() == self.device@
        &&& self.usable ==> self.in_flight.entries().len() == 0
        &&& self.grants.sid() == self.sid@ && self.grants.dev() == self.device@
            && self.grants.joins() == self.joins@
        &&& self.dev_id as nat == self.device@.0
        &&& self.host_id as nat == self.host@.0
        &&& self.host_given.wf() && live_given(self.live@, self.host_given.given())
        &&& self.hosts@.contains(self.host@)
        &&& forall|x: DeviceId| #[trigger]
            self.hosts@.contains(x) ==> is_host(self.deployment@.devices, x)
        &&& ids_below(self.caps.graphs(), self.next_graph)
        &&& self.retired@ <= self.log.entries().len()
        &&& self.allocs@.len() == self.grants.given().len()
        &&& forall|i: int|
            0 <= i < self.grants.given().len() ==> #[trigger] self.grants.given()[i] == (
                self.device@,
                self.allocs@[i].0 as int,
                self.allocs@[i].1 as nat,
            )
    }

    /// **This handle's number** (`open` took it from the process's counter).
    pub fn number(&self) -> (r: u64)
        ensures
            r as nat == self.hv().number,
    {
        self.number
    }

    /// The handle over GPU `dev`, registered as `registered`, with no kernel loaded and no group
    /// joined. Its number is the serial of the device's runtime.
    fn open(dev: Gpu<V>, registered: RegisteredDevice<SimtCore<V>>) -> (b: SimtCore<V>)
        ensures
            b.inv(),
            opened_new(
                b.hv(),
                registered.d(),
                registered.at(),
                registered.home(),
                registered.sid(),
                IMap::empty(),
            ),
            b.loaded() == Seq::<KernelFile>::empty() && b.loaded_picks() == Seq::<
                PickFile,
            >::empty(),
    {
        let ghost (d, sid) = (registered.d(), registered.sid());
        let (registration, host_id) = registered.into_registration();
        let dev_id = registration.device_id();
        let ghost at = DeviceId(dev_id as nat);
        let number = vendor::handle_number(&dev);
        let (log, caps, grants, in_flight) = registration.into_records();
        // The device comes with its BLASLt library already open if it is to load picks.
        let lt_digest = vendor::blaslt_digest(&dev);
        proof {
            lemma_none_given();
            reveal(host_set);
            reveal(opened_new);
            reveal(device_checked);
        }
        SimtCore {
            dev,
            dev_id,
            host_id,
            kernels: Vec::new(),
            by_digest: Vec::new(),
            lt_digest,
            loaded: Ghost(Seq::empty()),
            loaded_picks: Ghost(Seq::empty()),
            coll: None,
            comm: None,
            joins: JoinedCommunicators::none(),
            host_given: HostGiven::none(SLOT_GRAIN),
            hosts: Ghost(host_set(d)),
            log,
            caps,
            grants,
            next_graph: 0,
            gcomms: Ghost(IMap::empty()),
            device: Ghost(at),
            host: Ghost(DeviceId(host_id as nat)),
            sid: Ghost(sid),
            deployment: Ghost(d),
            usable: true,
            in_flight,
            live: Ghost(ISet::empty()),
            number,
            allocs: Vec::new(),
            retired: Ghost(0),
            settled: Ghost(true),
        }
    }

    /// **Loads kernel `k`** into this handle's table, under the launch digest computed from what
    /// was opened. A plan's launch whose digest the table lacks is refused at `pack`.
    pub fn load_kernel(&mut self, k: &KernelFile) -> (r: Result<(), i32>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).hv() == old(self).hv(),
            r is Ok ==> final(self).loaded() == old(self).loaded().push(*k)
                && final(self).loaded_picks() == old(self).loaded_picks(),
            r is Ok ==> forall|c: Vec<u8>|
                kernel_code(*k) matches Some(d) && c@ == d@ ==> #[trigger] final(self).holds_code(
                    c,
                ),
    {
        let e = vendor::load_kernel(&mut self.dev, k)?;
        self.loaded = Ghost(self.loaded@.push(*k));
        note_kernel(
            &mut self.by_digest,
            (digest_key(e.digest()), self.kernels.len(), Some(k.block)),
        );
        self.kernels.push(e);
        assert(self.kernels@[self.kernels@.len() - 1] == e);
        Ok(())
    }

    /// **Admits pick `p`** into this handle's table, under its launch digest (of the opened
    /// library's digest and the pick's `coral.simt/blaslt` key). Refused on a device with no
    /// library open, and for a pick of another library.
    pub fn load_pick(&mut self, p: &PickFile) -> (r: Result<(), i32>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).hv() == old(self).hv(),
            r is Ok ==> final(self).loaded_picks() == old(self).loaded_picks().push(*p)
                && final(self).loaded() == old(self).loaded(),
            r is Ok ==> forall|c: Vec<u8>|
                pick_code(*p) matches Some(d) && c@ == d@ ==> #[trigger] final(self).holds_code(c),
    {
        let d = match self.lt_digest {
            Some(d) => d,
            None => return Err(UNFIT),
        };
        let e = vendor::load_pick(&mut self.dev, p, d)?;
        self.loaded_picks = Ghost(self.loaded_picks@.push(*p));
        note_kernel(&mut self.by_digest, (digest_key(e.digest()), self.kernels.len(), None));
        self.kernels.push(e);
        assert(self.kernels@[self.kernels@.len() - 1] == e);
        Ok(())
    }

    /// **Joins communicator `JOINED_COMM` at rank `at`**, with the unique id that rank 0 made
    /// (`Collectives::unique_id`). Refused once a join has succeeded on this handle, also after
    /// `end_comms`. `Err`: the code, and whether the device was given up.
    fn attach_comm(&mut self, c: Arc<Collectives<V>>, id: &[u8], at: RankOf) -> (r: Result<
        SimtComm,
        (i32, bool),
    >)
        requires
            old(self).inv(),
            old(self).hv().joins == IMap::<CommId, CommPlace>::empty(),
        ensures
            final(self).inv(),
            final(self).loaded() == old(self).loaded() && final(self).loaded_picks() == old(
                self,
            ).loaded_picks(),
            r is Err ==> final(self).hv() == old(self).hv(),
            r matches Ok(t) ==> <Self as DeviceCollective>::comm_on(&t) == (
                old(self).hv().sid,
                old(self).hv().device,
                old(self).hv().number,
            ),
            r matches Ok(t) ==> <Self as DeviceCollective>::comm_id(&t) == CommId(
                JOINED_COMM as nat,
            ) && final(self).hv() == (HandleView {
                joins: IMap::<CommId, CommPlace>::empty().insert(
                    CommId(JOINED_COMM as nat),
                    CommPlace { group: id@, rank: RankId(at.rank as nat), world: at.nranks as nat },
                ),
                ..old(self).hv()
            }),
    {
        // A handle has one communicator in its life. `pack` takes a collective only on JOINED_COMM,
        // so a second join (also after `end_comms`) would give two communicators one id. The first
        // join that succeeds sets `coll`, and nothing clears it.
        if self.comm.is_some() || self.coll.is_some() {
            return Err((UNFIT, false));
        }
        let comm = vendor::join_comm(&mut self.dev, &mut self.grants, &c, JOINED_COMM, id, at)?;
        self.coll = Some(c);
        self.comm = Some(comm);
        self.joins = JoinedCommunicators::one(
            Joined {
                comm: JOINED_COMM,
                group: slice_to_vec(id),
                rank: at.rank as u64,
                world: at.nranks as u64,
            },
        );
        Ok(
            SimtComm {
                id: Ghost(JOINED_COMM as nat),
                dev_id: self.dev_id,
                number: self.number,
                sid: self.sid,
            },
        )
    }

    /// Ends the communicator whose token is `c`. The handle is not usable afterwards, whether or
    /// not the end succeeds.
    fn end_one(&mut self, c: SimtComm) -> (r: Result<(), Fault>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).hv() == (HandleView { usable: false, ..old(self).hv() }),
    {
        // Another handle's communicator token: refused by name before anything ends.
        if c.dev_id != self.dev_id || c.number != self.number {
            self.usable = false;
            return Err(fault(FaultKind::NotEnqueued, REFUSED_OTHER_DEVICE));
        }
        let comm = match self.comm.take() {
            Some(m) => m,
            None => {
                self.usable = false;
                return Err(fault(FaultKind::NotEnqueued, REFUSED_COMM));
            },
        };
        // The end counts as an abort in the group, so the handle submits nothing more, whether or
        // not it succeeds.
        self.usable = false;
        match vendor::end_comm(&mut self.dev, comm) {
            Ok(()) => Ok(()),
            Err((code, comm)) => {
                // Refused: the handle keeps the communicator.
                self.comm = Some(comm);
                Err(fault(FaultKind::Device, code))
            },
        }
    }

    /// **Adds collective `e` to the table**, under its launch digest (of the library set's digest
    /// and the collective's `coral.simt/coll-code` key, which names the group's size). The join
    /// adds those that `open` made for the group that it joins, so none is for another group.
    fn add_coll(&mut self, e: Entry)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).hv() == old(self).hv(),
            final(self).loaded() == old(self).loaded() && final(self).loaded_picks() == old(
                self,
            ).loaded_picks(),
    {
        note_kernel(&mut self.by_digest, (digest_key(e.digest()), self.kernels.len(), None));
        self.kernels.push(e);
    }

    /// **Call `k` is of an entry of this handle's table** (`KernelCall::of`).
    spec fn holds_entry_of(&self, k: KernelCall) -> bool {
        exists|i: int| 0 <= i < self.kernels@.len() && k.of(#[trigger] self.kernels@[i])
    }

    /// The kernel calls that `resolved` asks for, each of an entry of this handle's table. It is a
    /// function of its own, apart from `pack`, because it needs nothing of the handle's invariant.
    fn calls_of(&self, resolved: Vec<ResolvedCall>) -> (r: Result<Vec<KernelCall>, Fault>)
        ensures
            r matches Err(f) ==> f.kind is NotEnqueued,
            r matches Ok(c) ==> c@.len() == resolved@.len() && (forall|j: int|
                0 <= j < c@.len() ==> (#[trigger] c@[j]).call() == resolved@[j]),
            r matches Ok(c) ==> forall|j: int|
                0 <= j < c@.len() ==> self.holds_entry_of(#[trigger] c@[j]),
    {
        let ghost rv = resolved@;
        let joined = if self.comm.is_some() {
            Some(JOINED_COMM)
        } else {
            None
        };
        let mut rest = resolved;
        let mut calls: Vec<KernelCall> = Vec::new();
        while !rest.is_empty()
            invariant
                calls@.len() + rest@.len() == rv.len(),
                forall|j: int| 0 <= j < calls@.len() ==> (#[trigger] calls@[j]).call() == rv[j],
                forall|j: int| 0 <= j < calls@.len() ==> self.holds_entry_of(#[trigger] calls@[j]),
                forall|j: int| 0 <= j < rest@.len() ==> #[trigger] rest@[j] == rv[calls@.len() + j],
            decreases rest@.len(),
        {
            let r = rest.remove(0);
            let at = calls.len();
            let k = match self.kernel_of(
                r.code.as_slice(),
                r.block.as_slice(),
                r.words.as_slice(),
            ) {
                Some(k) => k,
                None => return Err(refused_at(UNKNOWN_KERNEL, at)),
            };
            if let Some(kind) = comm_refusal(self.kernels[k].is_coll(), r.comm, joined) {
                return Err(refused_at(kind, at));
            }
            let made = vendor::call_of(&self.kernels[k], r);
            match made {
                Ok(kc) => calls.push(kc),
                Err(kind) => return Err(refused_at(kind, at)),
            }
        }
        Ok(calls)
    }

    /// Whether every op of `ops` was packed on this handle (its device and number).
    fn all_own(&self, ops: &[&SimtPacked]) -> (r: bool) {
        let mut i: usize = 0;
        while i < ops.len()
            invariant
                i <= ops@.len(),
            decreases ops@.len() - i,
        {
            if ops[i].dev_id != self.dev_id || ops[i].number != self.number {
                return false;
            }
            i += 1;
        }
        true
    }

    /// The table entry for a call of code `code`, block `block` and words `words`. Several entries
    /// can share a digest: among kernels it is the one registered with `block`, among picks the one
    /// whose admitted rows hold the call's (`Entry::takes`). If none fits, it is the first entry
    /// with code `code`, and `call_of` or its vendor check then names the refusal. `None` if no
    /// entry has that code. It looks only at the entries that `by_digest` lists under the code's
    /// key, in the order they were loaded, and checks each against `code` itself.
    fn kernel_of(&self, code: &[u8], block: &[u32], words: &[ResolvedWord]) -> (r: Option<usize>)
        ensures
            r matches Some(i) ==> i < self.kernels@.len() && self.kernels@[i as int].code()@
                == code@,
    {
        let key = digest_key(code);
        let mut at = first_at(&self.by_digest, key);
        let mut first: Option<usize> = None;
        while at < self.by_digest.len() && self.by_digest[at].0 == key
            invariant
                at <= self.by_digest@.len(),
                first matches Some(f) ==> f < self.kernels@.len() && self.kernels@[f as int].code()@
                    == code@,
            decreases self.by_digest@.len() - at,
        {
            let i = self.by_digest[at].1;
            if i < self.kernels.len() && same(self.kernels[i].digest(), code) {
                let runs = match &self.by_digest[at].2 {
                    Some(own) => same(own.as_slice(), block),
                    None => true,
                };
                if runs && self.kernels[i].takes(words) {
                    return Some(i);
                }
                if first.is_none() {
                    first = Some(i);
                }
            }
            at += 1;
        }
        first
    }

    /// Whether something this handle loaded has launch digest `code`: what `pack` looks for.
    pub fn has_code(&self, code: &[u8]) -> (r: bool)
        ensures
            r ==> forall|c: Vec<u8>| c@ == code@ ==> #[trigger] self.holds_code(c),
    {
        self.kernel_of(code, &[], &[]).is_some()
    }
}

impl<V: VendorDriver> SimtCore<V> {
    /// **One op of `op`'s calls on `stream` after `waits`**, recorded as `entry` (an op entry of
    /// exactly these calls): the trait's `pushed` for it. `coll`: the op is one collective on this
    /// rank's communicator; otherwise it is kernels or one BLASLt pick. Refused (`NotEnqueued`): an
    /// op packed on another handle, and a collective while the handle holds no communicator.
    fn op_call(
        &mut self,
        stream: u32,
        op: &SimtPacked,
        waits: &Waits<Self>,
        record: bool,
        entry: Ghost<spec_fn(nat) -> Submission>,
        coll: bool,
    ) -> (r: Result<Option<SimtTicket>, Fault>)
        requires
            old(self).inv(),
            old(self).hv().usable,
            waits.sid@ == old(self).hv().sid,
            waits_in(waits.device@, waits.host@, waits.sid@),
            entry@(0) is Op,
            forall|n: nat| #[trigger]
                entry@(n) == (Submission::Op {
                    at: entry@(0)->Op_at,
                    num: n,
                    stream: stream as nat,
                    sent: calls_sent(op.calls@),
                    staged: None,
                    waits: waits_of(waits.sid@, ticket_sets(waits.device@), done_sets(waits.host@)),
                    known: known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                }),
        ensures
            final(self).inv(),
            pushed(
                old(self).hv(),
                final(self).hv(),
                entry@,
                known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                record,
                match r {
                    Ok(Some(t)) => Ok(Some(tokens(&t))),
                    Ok(None) => Ok(None),
                    Err(f) => Err(f.kind),
                },
            ),
            r matches Ok(Some(t)) ==> Self::ticket_on(&t) == (
                old(self).hv().sid,
                old(self).hv().device,
                old(self).hv().number,
            ),
    {
        let ghost v0 = self.hv();
        let ghost at = entry@(0)->Op_at;
        if op.dev_id != self.dev_id || op.number != self.number {
            proof {
                reveal(kept);
                reveal(same_handle);
                lemma_kept_pushed(
                    v0,
                    self.hv(),
                    entry@,
                    known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                    record,
                );
            }
            return Err(fault(FaultKind::NotEnqueued, REFUSED_OTHER_DEVICE));
        }
        if coll && (self.coll.is_none() || self.comm.is_none()) {
            proof {
                reveal(kept);
                reveal(same_handle);
                lemma_kept_pushed(
                    v0,
                    self.hv(),
                    entry@,
                    known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                    record,
                );
            }
            // A collective packed while the handle held its communicator and launched after
            // `end_comms`.
            return Err(fault(FaultKind::NotEnqueued, REFUSED_COMM_NOT_JOINED));
        }
        let ng = vendor::number_after(&self.log, waits);
        let ghost n = ng@;
        let c = Submit { at: Ghost(at), stream, waits, record, dev_id: self.dev_id };
        let ran = if coll {
            match (&self.coll, &self.comm) {
                (Some(cl), Some(cm)) => vendor::launch_op(
                    &mut self.dev,
                    &mut self.log,
                    c,
                    op.calls.as_slice(),
                    Some((&**cl, cm)),
                ),
                _ => vendor::launch_op(&mut self.dev, &mut self.log, c, op.calls.as_slice(), None),
            }
        } else {
            vendor::launch_op(&mut self.dev, &mut self.log, c, op.calls.as_slice(), None)
        };
        match ran {
            Ok(o) => {
                let ghost tk = issued_tok(o);
                let r = wrap(o, None, (self.dev_id, self.number));
                proof {
                    reveal(same_handle);
                    reveal(recorded);
                    assert(record ==> (r is Some && tokens(&r->Some_0) == tk->Some_0.tokens()));
                    assert(!record ==> (r is None && tk is None));
                    lemma_recorded_pushed(
                        v0,
                        self.hv(),
                        &self.log,
                        entry@,
                        known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                        record,
                        tk,
                    );
                }
                Ok(r)
            },
            Err(f) => {
                let fl = fault_of(&f);
                if f.in_flight {
                    self.usable = false;
                    let ghost q = seq![entry@(n)];
                    record_in_flight(&mut self.in_flight, Ghost(q[0]));
                    self.settled = Ghost(false);
                    proof {
                        reveal(same_handle);
                        assert(self.in_flight.entries() =~= q);
                        lemma_quarantined_pushed(
                            v0,
                            self.hv(),
                            entry@,
                            known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                            record,
                            fl.kind,
                            n,
                        );
                    }
                } else {
                    proof {
                        reveal(kept);
                        reveal(same_handle);
                        lemma_kept_pushed(
                            v0,
                            self.hv(),
                            entry@,
                            known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                            record,
                        );
                    }
                }
                Err(fl)
            },
        }
    }

    /// **A refusal before any vendor call**, as of a slot of another handle
    /// (`REFUSED_OTHER_DEVICE`). The handle is as it was, which is the trait's `pushed` for a
    /// refusal of any entry.
    fn refused_before(
        &self,
        code: i32,
        waits: &Waits<Self>,
        entry: Ghost<spec_fn(nat) -> Submission>,
    ) -> (f: Fault)
        ensures
            f.kind is NotEnqueued,
            pushed(
                self.hv(),
                self.hv(),
                entry@,
                known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                true,
                Err(FaultKind::NotEnqueued),
            ),
    {
        proof {
            reveal(kept);
            reveal(same_handle);
            lemma_kept_pushed(
                self.hv(),
                self.hv(),
                entry@,
                known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                true,
            );
        }
        fault(FaultKind::NotEnqueued, code)
    }

    /// **One copy call of the ranges `of.0` on `stream` after `waits`.** Its host side is the slot
    /// of range `of.1` and memory `mem`. It is recorded with a ticket as `entry` (a copy entry of
    /// exactly these ranges, whose staged bytes the call records): the trait's `pushed` for that
    /// entry, however the call ends. A refusal leaves `mem` as it was.
    fn copy_call(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        of: (&[(DevRange, DevRange)], &DevRange),
        mem: &mut SlotMem,
        waits: &Waits<Self>,
        entry: Ghost<spec_fn(nat) -> Submission>,
    ) -> (r: Result<Option<Issued>, Fault>)
        requires
            old(self).inv(),
            old(self).hv().usable,
            waits.sid@ == old(self).hv().sid,
            waits_in(waits.device@, waits.host@, waits.sid@),
            entry@(0) is Op,
            forall|n: nat| #[trigger]
                entry@(n) == (Submission::Op {
                    at: at@,
                    num: n,
                    stream: stream as nat,
                    sent: seq![copy_sent(simt_copy_code(), of.0@)],
                    staged: entry@(0)->Op_staged,
                    waits: waits_of(waits.sid@, ticket_sets(waits.device@), done_sets(waits.host@)),
                    known: known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                }),
        ensures
            final(self).inv(),
            pushed(
                old(self).hv(),
                final(self).hv(),
                entry@,
                known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                true,
                match r {
                    Ok(q) => Ok(
                        match issued_tok(q) {
                            Some(k) => Some(k.tokens()),
                            None => None,
                        },
                    ),
                    Err(f) => Err(f.kind),
                },
            ),
            r matches Ok(q) ==> q is Some,
            behind_call(old(mem), final(mem)),
            r matches Err(f) ==> (f.kind is NotEnqueued ==> *final(mem) == *old(mem)),
            r matches Ok(Some(q)) ==> q.submitted().sid() == old(self).hv().sid
                && q.submitted().dev() == old(self).hv().device,
            final(self).number == old(self).number,
    {
        let ghost v0 = self.hv();
        let ghost staged = entry@(0)->Op_staged;
        let ng = vendor::number_after(&self.log, waits);
        let ghost n = ng@;
        let c = Submit { at, stream, waits, record: true, dev_id: self.dev_id };
        let ghost code = simt_copy_code();
        // The caller holds the slot, so it is a live one of this handle: no list of all slots is
        // needed.
        match vendor::copy_op(
            &mut self.dev,
            &mut self.log,
            c,
            Ghost(code),
            of,
            mem,
            Ghost(staged),
        ) {
            Ok(o) => {
                proof {
                    reveal(same_handle);
                    reveal(recorded);
                    lemma_recorded_pushed(
                        v0,
                        self.hv(),
                        &self.log,
                        entry@,
                        known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                        true,
                        issued_tok(o),
                    );
                }
                Ok(o)
            },
            Err(f) => {
                let fl = fault_of(&f);
                if f.in_flight {
                    self.usable = false;
                    let ghost q = seq![entry@(n)];
                    record_in_flight(&mut self.in_flight, Ghost(q[0]));
                    self.settled = Ghost(false);
                    proof {
                        reveal(same_handle);
                        assert(self.in_flight.entries() =~= q);
                        lemma_quarantined_pushed(
                            v0,
                            self.hv(),
                            entry@,
                            known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                            true,
                            fl.kind,
                            n,
                        );
                    }
                } else {
                    proof {
                        reveal(kept);
                        reveal(same_handle);
                        lemma_kept_pushed(
                            v0,
                            self.hv(),
                            entry@,
                            known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                            true,
                        );
                    }
                }
                Err(fl)
            },
        }
    }
}

impl<V: VendorDriver> Device for SimtCore<V> {
    type Ticket = SimtTicket;

    type Completed = SimtDone;

    type Packed = SimtPacked;

    type Slot = SimtSlot;

    closed spec fn view(&self) -> HandleView {
        self.hv()
    }

    closed spec fn wf(&self) -> bool {
        self.inv()
    }

    closed spec fn ticket_slot(t: &SimtTicket) -> Option<SlotView> {
        match &t.slot {
            Some(s) => Some(SimtSlot::spec_view(s)),
            None => None,
        }
    }

    closed spec fn ticket_on(t: &SimtTicket) -> (SessionId, DeviceId, nat) {
        (t.submitted().sid(), t.submitted().dev(), t.on.1 as nat)
    }

    closed spec fn packed(p: &SimtPacked) -> Seq<Sent> {
        calls_sent(p.calls@)
    }

    closed spec fn packed_comms(p: &SimtPacked) -> ISet<CommId> {
        sent_comms(calls_sent(p.calls@))
    }

    // verus-lint: allow(bytes): the trait's signature; a digest is bytes
    closed spec fn copy_code() -> Seq<u8> {
        simt_copy_code()
    }

    closed spec fn slot(s: &SimtSlot) -> SlotView {
        SimtSlot::spec_view(s)
    }

    closed spec fn packed_on(p: &SimtPacked) -> (SessionId, DeviceId, nat) {
        (p.sid@, DeviceId(p.dev_id as nat), p.number as nat)
    }

    proof fn lemma_wf(&self) {
    }

    fn opened(&self) {
    }

    fn device_id(&self) -> (d: u64) {
        self.dev_id
    }

    fn copy_digest() -> (c: Vec<u8>) {
        let mut c: Vec<u8> = Vec::new();
        let mut k: usize = 0;
        while k < 32
            invariant
                k <= 32,
                c@.len() == k,
                forall|j: int| 0 <= j < k ==> c@[j] == COPY_BYTE,
            decreases 32 - k,
        {
            c.push(COPY_BYTE);
            k += 1;
        }
        proof {
            assert(c@ =~= simt_copy_code());
        }
        c
    }
}

impl<V: VendorDriver> DeviceRecords for SimtCore<V> {
    fn records(&self) -> (r: BorrowedRecords<'_>) {
        proof {
            reveal(records_say);
        }
        BorrowedRecords::of(
            &self.log,
            &self.caps,
            &self.grants,
            &self.in_flight,
            Ghost(self.view()),
        )
    }
}

/// The host's threads that make a weight in its slot, 32 at the most: a load writes into pages that
/// are not in memory yet, and making those takes a thread longer than writing them. On a machine
/// with four MI210s and 64 processors beside them a weight was made and sent 1.2 times as fast as
/// by eight threads and a ring of four, and 1.7 times where Linux gave small pages alone.
struct HostThreads;

impl PartRunner for HostThreads {
    fn threads() -> (n: u64) {
        32
    }

    fn fill_parts<W: FillPart>(work: &W, size: usize, out: &mut [u8]) {
        host_parts::fill_by_threads(work, size, out)
    }
}

impl<V: VendorDriver> DeviceMemory for SimtCore<V> {
    fn slot_grain() -> (n: u64) {
        SLOT_GRAIN
    }

    fn alloc(&mut self, permit: AllocPermit<'_>, len: u64) -> (r: Result<DevRange, Fault>) {
        proof {
            reveal(kept);
            reveal(same_handle);
            reveal(apart_given);
        }
        if len > usize::MAX as u64 {
            self.usable = false;
            return Err(fault(FaultKind::Device, UNFIT));
        }
        match vendor::alloc(&mut self.dev, &mut self.grants, len as usize, permit.alike()) {
            Ok((base, gave)) => {
                if base % 256 != 0 {
                    self.usable = false;
                    return Err(fault(FaultKind::Device, REFUSED_ALIGN));
                }
                if !apart_from(self.allocs.as_slice(), base, len) {
                    self.usable = false;
                    return Err(fault(FaultKind::Device, REFUSED_OVERLAP));
                }
                let d = DevRange::new(self.dev_id, base, len);
                let ghost g0 = self.grants.given();
                proof {
                    assert forall|i: int|
                        0 <= i < g0.len() && (#[trigger] g0[i]).0 == d.device() implies d.len() == 0
                        || g0[i].2 == 0 || g0[i].1 + g0[i].2 <= d.base() || d.base() + d.len()
                        <= g0[i].1 by {
                        assert(g0[i] == (
                            self.device@,
                            self.allocs@[i].0 as int,
                            self.allocs@[i].1 as nat,
                        ));
                    }
                }
                self.allocs.push((base, len));
                self.grants.keep(gave);
                proof {
                    assert forall|i: int|
                        0 <= i < self.grants.given().len() implies #[trigger] self.grants.given()[i]
                        == (self.device@, self.allocs@[i].0 as int, self.allocs@[i].1 as nat) by {
                        if i < g0.len() {
                            assert(self.allocs@[i] == old(self).allocs@[i]);
                        }
                    }
                    assert(self.hv() =~= (HandleView {
                        given: old(self).hv().given.push((d.device(), d.base() as int, d.len())),
                        ..old(self).hv()
                    }));
                }
                Ok(d)
            },
            Err(code) => {
                self.usable = false;
                Err(fault(FaultKind::Device, code))
            },
        }
    }

    fn alloc_slot(&mut self, _permit: AllocPermit<'_>, host: u64, len: u64, one_copy: bool) -> (r:
        Result<SimtSlot, Fault>) {
        proof {
            reveal(same_handle);
        }
        if len > usize::MAX as u64 {
            self.usable = false;
            return Err(fault(FaultKind::Device, UNFIT));
        }
        let (mem, base) = match vendor::alloc_host(&mut self.dev, len as usize, one_copy) {
            Ok(p) => p,
            Err(code) => {
                self.usable = false;
                return Err(fault(FaultKind::Device, code));
            },
        };
        let range = DevRange::new(host, base, len);
        let ghost given = self.host_given.given();
        if len > u64::MAX - base || !self.host_given.add(&range) {
            self.usable = false;
            return Err(fault(FaultKind::Device, UNFIT));
        }
        proof {
            lemma_meets_nothing(given, self.live@, range);
            lemma_live_more(self.live@, given, range);
        }
        self.live = Ghost(self.live@.union(range.addrs()));
        Ok(
            SimtSlot {
                mem,
                range,
                device: self.device,
                holds: Ghost(None),
                dev_id: self.dev_id,
                number: self.number,
                sid: self.sid,
            },
        )
    }

    /// Ends the slot. Its memory goes back once nothing runs on this device, together with the last
    /// slot of its block (`vendor::free_host`). The trait asks for a slot of this handle, so a
    /// verified caller gives no other. From plain Rust, a slot of another handle (another device or
    /// number) is kept and never freed (`vendor::keep_host`): its owner still lists the address,
    /// and freed memory could be allocated there again. This handle's own records stay as they
    /// were.
    fn free_slot(&mut self, s: SimtSlot) {
        proof {
            reveal(same_handle);
            lemma_live_less(self.live@, self.host_given.given(), s.range.addrs());
        }
        self.live = Ghost(self.live@.difference(s.range.addrs()));
        if s.dev_id != self.dev_id || s.number != self.number {
            vendor::keep_host(s.mem);
        } else {
            vendor::free_host(&mut self.dev, s.mem);
        }
    }

    fn fill_slot<'a>(_permit: HostExecPermit<'a>, s: &'a mut SimtSlot, bytes: &[u8]) {
        vendor::host_write(&mut s.mem, bytes);
        s.holds = Ghost(None);
    }

    fn fill_slot_by<'a, W: FillWhole>(
        _permit: HostExecPermit<'a>,
        s: &'a mut SimtSlot,
        _len: usize,
        work: &W,
    ) {
        vendor::host_make::<W, HostThreads>(&mut s.mem, work);
        s.holds = Ghost(None);
    }

    fn slot_read<'a>(_permit: HostReadPermit<'a>, s: &'a SimtSlot) -> (v: Vec<u8>) {
        vendor::host_read(&s.mem)
    }

    fn slot_range(s: &SimtSlot) -> (r: DevRange) {
        s.range
    }
}

impl<V: VendorDriver> DeviceStream for SimtCore<V> {
    /// Beyond the trait's contract: every call of the op is of an entry of this handle's own table,
    /// both before and after the call.
    fn pack(&mut self, x: &PackIn) -> (r: Result<SimtPacked, Fault>)
        ensures
            r matches Ok(p) ==> p.from_table(old(self)) && p.from_table(final(self)),
    {
        proof {
            reveal(kept);
            reveal(same_handle);
        }
        if let Some((why, at)) = parts_refusal(x.launches, self.dev_id, &self.joins) {
            return Err(refused_at(rank_kind(why), at));
        }
        let resolved = match resolve(x, self.dev_id, &self.joins) {
            Ok(v) => v,
            Err(u) => return Err(u.fault()),
        };
        let ghost rv = resolved@;
        let calls = self.calls_of(resolved)?;
        if let Some(code) = vendor::op_refusal(calls.as_slice(), self.dev_id) {
            return Err(fault(FaultKind::NotEnqueued, code));
        }
        proof {
            assert(calls_sent(calls@) =~= sents(rv));
        }
        Ok(SimtPacked { calls, dev_id: self.dev_id, number: self.number, sid: self.sid })
    }

    fn launch(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        op: &SimtPacked,
        waits: &Waits<Self>,
        record: bool,
    ) -> (r: Result<Option<SimtTicket>, Fault>) {
        self.op_call(
            stream,
            op,
            waits,
            record,
            Ghost(
                |n: nat|
                    Submission::Op {
                        at: at@,
                        num: n,
                        stream: stream as nat,
                        sent: Self::packed(op),
                        staged: None,
                        waits: waits_of(
                            waits.sid@,
                            ticket_sets(waits.device@),
                            done_sets(waits.host@),
                        ),
                        known: known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                    },
            ),
            vendor::has_coll(op.calls.as_slice()),
        )
    }

    fn upload(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        slot: SimtSlot,
        dst: &DevRange,
        waits: &Waits<Self>,
    ) -> (r: Result<SimtTicket, (Fault, Option<SimtSlot>)>) {
        let mut slot = slot;
        let ghost was = Self::slot(&slot);
        let ranges = [(slot.range, *dst)];
        proof {
            assert(ranges@ =~= seq![(slot.range, *dst)]);
        }
        if !(slot.dev_id == self.dev_id && slot.number == self.number) {
            let f = self.refused_before(
                REFUSED_OTHER_DEVICE,
                waits,
                Ghost(
                    |n: nat|
                        Submission::Op {
                            at: at@,
                            num: n,
                            stream: stream as nat,
                            sent: seq![
                                copy_sent(Self::copy_code(), seq![(Self::slot(&slot).range, *dst)]),
                            ],
                            staged: Some(staged_mem(*dst, Self::slot(&slot).bytes)),
                            waits: waits_of(
                                waits.sid@,
                                ticket_sets(waits.device@),
                                done_sets(waits.host@),
                            ),
                            known: known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                        },
                ),
            );
            return Err((f, Some(slot)));
        }
        match self.copy_call(
            stream,
            at,
            (&ranges, &slot.range),
            &mut slot.mem,
            waits,
            Ghost(
                |n: nat|
                    Submission::Op {
                        at: at@,
                        num: n,
                        stream: stream as nat,
                        sent: seq![copy_sent(Self::copy_code(), seq![(was.range, *dst)])],
                        staged: Some(staged_mem(*dst, was.bytes)),
                        waits: waits_of(
                            waits.sid@,
                            ticket_sets(waits.device@),
                            done_sets(waits.host@),
                        ),
                        known: known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                    },
            ),
        ) {
            Ok(o) => {
                let ghost tk = issued_tok(o);
                let r = wrap(o, Some(slot), (self.dev_id, self.number));
                let k = match r {
                    Some(k) => k,
                    None => {
                        proof {
                            assert(false);
                        }
                        return Err((not_written(), None));
                    },
                };
                proof {
                    assert(tokens(&k) == tk->Some_0.tokens());
                }
                Ok(k)
            },
            Err(f) => {
                if matches!(f.kind, FaultKind::NotEnqueued) {
                    Err((f, Some(slot)))
                } else {
                    Err((f, None))
                }
            },
        }
    }

    fn read_into(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        src: &DevRange,
        slot: SimtSlot,
        waits: &Waits<Self>,
    ) -> (r: Result<SimtTicket, (Fault, Option<SimtSlot>)>) {
        let mut slot = slot;
        let ghost was = Self::slot(&slot);
        let ranges = [(*src, slot.range)];
        proof {
            assert(ranges@ =~= seq![(*src, slot.range)]);
        }
        if !(slot.dev_id == self.dev_id && slot.number == self.number) {
            let f = self.refused_before(
                REFUSED_OTHER_DEVICE,
                waits,
                Ghost(
                    |n: nat|
                        Submission::Op {
                            at: at@,
                            num: n,
                            stream: stream as nat,
                            sent: seq![
                                copy_sent(Self::copy_code(), seq![(*src, Self::slot(&slot).range)]),
                            ],
                            staged: None,
                            waits: waits_of(
                                waits.sid@,
                                ticket_sets(waits.device@),
                                done_sets(waits.host@),
                            ),
                            known: known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                        },
                ),
            );
            return Err((f, Some(slot)));
        }
        match self.copy_call(
            stream,
            at,
            (&ranges, &slot.range),
            &mut slot.mem,
            waits,
            Ghost(
                |n: nat|
                    Submission::Op {
                        at: at@,
                        num: n,
                        stream: stream as nat,
                        sent: seq![copy_sent(Self::copy_code(), seq![(*src, was.range)])],
                        staged: None,
                        waits: waits_of(
                            waits.sid@,
                            ticket_sets(waits.device@),
                            done_sets(waits.host@),
                        ),
                        known: known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                    },
            ),
        ) {
            Ok(o) => {
                let ghost tk = issued_tok(o);
                let filled = SimtSlot {
                    mem: vendor::readback_target(slot.mem),
                    range: slot.range,
                    device: slot.device,
                    holds: Ghost(Some(at@)),
                    dev_id: slot.dev_id,
                    number: slot.number,
                    sid: slot.sid,
                };
                let r = wrap(o, Some(filled), (self.dev_id, self.number));
                let k = match r {
                    Some(k) => k,
                    None => {
                        proof {
                            assert(false);
                        }
                        return Err((not_written(), None));
                    },
                };
                proof {
                    assert(tokens(&k) == tk->Some_0.tokens());
                }
                Ok(k)
            },
            Err(f) => {
                if matches!(f.kind, FaultKind::NotEnqueued) {
                    Err((f, Some(slot)))
                } else {
                    Err((f, None))
                }
            },
        }
    }

    fn saw(&mut self, done: Tracked<Seq<&SimtDone>>) {
        let tracked ds = coral_runtime_plugin::plugin::held::dones_held(done.borrow(), done@.len());
        proof {
            reveal(held_in);
            assert forall|i: int| 0 <= i < ds.len() implies (#[trigger] ds[i]).sid()
                == self.sid@ by {
                assert(evidence_of(done@, old(self).view().sid));
                assert(done@[i].done().sid() == old(self).view().sid) by {
                    reveal(evidence_of);
                }
            }
        }
        vendor::saw(&mut self.log, Tracked(ds));
        proof {
            reveal(saw_pushed);
            reveal(same_handle);
            reveal(recorded);
            assert(held_known(Seq::empty(), ds) == known_of(
                Seq::empty(),
                Seq::new(done@.len(), |i: int| dones(done@[i])),
            )) by {
                let dsets = Seq::new(done@.len(), |i: int| dones(done@[i]));
                assert forall|i: int| 0 <= i < ds.len() implies (#[trigger] ds[i]).tokens()
                    == dsets[i] && ds[i].sid() == self.sid@ by {
                    assert(evidence_of(done@, old(self).view().sid));
                    assert(done@[i].done().sid() == old(self).view().sid) by {
                        reveal(evidence_of);
                    }
                }
                lemma_held(
                    Seq::empty(),
                    ds,
                    self.sid@,
                    Seq::empty(),
                    Seq::new(done@.len(), |i: int| dones(done@[i])),
                );
            }
        }
    }

    fn host_wait(&mut self, t: &SimtTicket) -> (r: Result<Tracked<SimtDone>, Fault>) {
        proof {
            reveal(kept);
            reveal(same_handle);
            reveal(dones_of);
            reveal(completes);
        }
        // Another handle's ticket: refused by name before any vendor call.
        if t.on.0 != self.dev_id || t.on.1 != self.number {
            self.usable = false;
            return Err(fault(FaultKind::NotEnqueued, REFUSED_OTHER_DEVICE));
        }
        match vendor::wait_done(&mut self.dev, &self.log, &t.issued) {
            Ok(d) => {
                let tracked cd = SimtDone { d: SeenEnd::of(d.get()) };
                Ok(Tracked(cd))
            },
            Err(code) => {
                self.usable = false;
                Err(fault(FaultKind::Device, code))
            },
        }
    }

    fn host_query(&mut self, t: &SimtTicket) -> (r: Result<Option<Tracked<SimtDone>>, Fault>) {
        proof {
            reveal(kept);
            reveal(same_handle);
            reveal(dones_of);
            reveal(completes);
        }
        // Another handle's ticket: refused by name before any vendor call.
        if t.on.0 != self.dev_id || t.on.1 != self.number {
            self.usable = false;
            return Err(fault(FaultKind::NotEnqueued, REFUSED_OTHER_DEVICE));
        }
        match vendor::query_done(&mut self.dev, &self.log, &t.issued) {
            Ok(Some(d)) => {
                let tracked cd = SimtDone { d: SeenEnd::of(d.get()) };
                Ok(Some(Tracked(cd)))
            },
            Ok(None) => Ok(None),
            Err(code) => {
                self.usable = false;
                Err(fault(FaultKind::Device, code))
            },
        }
    }

    fn no_abort_yet(&self) -> (r: Result<(), Fault>) {
        match vendor::no_abort(&self.dev) {
            Ok(()) => Ok(()),
            Err(code) => Err(fault(FaultKind::Device, code)),
        }
    }

    /// From plain Rust, a ticket of another handle leaves this handle's event slots as they were.
    /// The ticket is used up: its staging slot comes back and still names its own handle, the only
    /// one that takes it. Its event slot is lost to its handle, which makes a new one when it needs
    /// one.
    fn recycle_event(&mut self, t: SimtTicket, c: Tracked<&SimtDone>) -> (s: Option<SimtSlot>) {
        proof {
            reveal(kept);
            reveal(same_handle);
        }
        // Another handle's ticket names none of this handle's event slots: nothing is given back.
        if t.on.0 == self.dev_id && t.on.1 == self.number {
            let tracked done: &Done = c.borrow().held_done();
            vendor::recycle(&mut self.dev, t.issued, Tracked(done));
        }
        t.slot
    }

    fn drain(&mut self) -> (r: Result<Drained, Fault>) {
        proof {
            reveal(kept);
            reveal(same_handle);
        }
        match vendor::drain(&mut self.dev) {
            Ok(how) => {
                self.retired = Ghost(self.log.entries().len());
                self.settled = Ghost(true);
                if let Drained::Aborted = how {
                    self.usable = false;
                }
                Ok(how)
            },
            Err(code) => {
                self.usable = false;
                Err(fault(FaultKind::Device, code))
            },
        }
    }

    fn close(self) -> (r: Result<(), Fault>) {
        match vendor::close(self.dev) {
            Ok(()) => Ok(()),
            Err(code) => Err(fault(FaultKind::Device, code)),
        }
    }

    fn abandon(self) {
        vendor::abandon(self.dev, self.coll, self.comm)
    }
}

impl<V: VendorDriver> DeviceGraph for SimtCore<V> {
    type Graph = SimtGraph;

    closed spec fn graph_id(g: &SimtGraph) -> nat {
        g.cap.id()
    }

    closed spec fn graph_on(g: &SimtGraph) -> (SessionId, DeviceId, nat) {
        g.cap.on()
    }

    fn capture(&mut self, ops: &[&SimtPacked], needs: RaggedRef<'_, usize>) -> (r: Result<
        (SimtGraph, LaneOrder),
        Fault,
    >) {
        let id = self.next_graph;
        if !self.all_own(ops) {
            self.usable = false;
            return Err(fault(FaultKind::Device, REFUSED_OTHER_DEVICE));
        }
        if id == u64::MAX {
            self.usable = false;
            return Err(fault(FaultKind::Device, UNFIT));
        }
        let mut groups: Vec<&[KernelCall]> = Vec::new();
        let mut i: usize = 0;
        while i < ops.len()
            invariant
                i <= ops@.len(),
                groups@.len() == i,
                forall|k: int| 0 <= k < i ==> (#[trigger] groups@[k])@ == ops@[k].calls@,
            decreases ops@.len() - i,
        {
            groups.push(ops[i].calls.as_slice());
            i += 1;
        }
        let on = HandleTag { sid: self.sid, dev_id: self.dev_id, number: self.number };
        let ran = match (&self.coll, &self.comm) {
            (Some(cl), Some(cm)) => vendor::capture(
                &mut self.dev,
                &mut self.caps,
                groups.as_slice(),
                needs,
                Some((&**cl, cm)),
                on,
                id,
            ),
            _ => vendor::capture(
                &mut self.dev,
                &mut self.caps,
                groups.as_slice(),
                needs,
                None,
                on,
                id,
            ),
        };
        match ran {
            Ok((cap, order)) => {
                proof {
                    let (given, packed) = (vendor::ops_sent(groups@), ops_packed::<Self>(ops@));
                    assert forall|k: int| 0 <= k < given.n implies #[trigger] given.get(k)
                        == packed.get(k) by {
                        assert(groups@[k]@ == ops@[k].calls@);
                    }
                    lemma_same_calls(self.caps.graphs()[id as nat], given, packed, order.view());
                }
                self.next_graph = id + 1;
                self.gcomms = Ghost(
                    self.gcomms@.insert(
                        id as nat,
                        ISet::new(
                            |c: CommId|
                                exists|i: int|
                                    0 <= i < ops@.len() && #[trigger] Self::packed_comms(
                                        ops@[i],
                                    ).contains(c),
                        ),
                    ),
                );
                Ok((SimtGraph { cap }, order))
            },
            Err(code) => {
                self.usable = false;
                Err(fault(FaultKind::Device, code))
            },
        }
    }

    fn replay(
        &mut self,
        stream: u32,
        g: &SimtGraph,
        shape: Ghost<ReplayShape>,
        waits: &Waits<Self>,
        record: bool,
    ) -> (r: Result<Option<SimtTicket>, Fault>) {
        let ghost v0 = self.hv();
        let ghost known = known_of(ticket_sets(waits.device@), done_sets(waits.host@));
        let ghost entry = |n: nat|
            Submission::Replay {
                launches: shape@.0,
                num: n,
                stream: stream as nat,
                graph: Self::graph_id(g),
                node_of: shape@.1,
                edges: shape@.2,
                waits: waits_of(waits.sid@, ticket_sets(waits.device@), done_sets(waits.host@)),
                known: known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
            };
        if stream != 0 || !g.cap.made_on(self.dev_id, self.number) {
            proof {
                reveal(kept);
                reveal(same_handle);
                lemma_kept_pushed(v0, self.hv(), entry, known, record);
            }
            let code = if stream != 0 {
                REFUSED_LIB_STREAM
            } else {
                REFUSED_OTHER_DEVICE
            };
            return Err(fault(FaultKind::NotEnqueued, code));
        }
        let ng = vendor::number_after(&self.log, waits);
        let ghost n = ng@;
        match vendor::replay_op(&mut self.dev, &mut self.log, waits, &g.cap, shape, record) {
            Ok(o) => {
                let ghost tk = issued_tok(o);
                let r = wrap(o, None, (self.dev_id, self.number));
                proof {
                    reveal(same_handle);
                    reveal(recorded);
                    assert(record ==> (r is Some && tokens(&r->Some_0) == tk->Some_0.tokens()));
                    assert(!record ==> (r is None && tk is None));
                    lemma_recorded_pushed(v0, self.hv(), &self.log, entry, known, record, tk);
                }
                Ok(r)
            },
            Err(f) => {
                let fl = fault_of(&f);
                if f.in_flight {
                    self.usable = false;
                    let ghost q = seq![entry(n)];
                    record_in_flight(&mut self.in_flight, Ghost(q[0]));
                    self.settled = Ghost(false);
                    proof {
                        reveal(same_handle);
                        assert(self.in_flight.entries() =~= q);
                        lemma_quarantined_pushed(v0, self.hv(), entry, known, record, fl.kind, n);
                    }
                } else {
                    proof {
                        reveal(kept);
                        reveal(same_handle);
                        lemma_kept_pushed(v0, self.hv(), entry, known, record);
                    }
                }
                Err(fl)
            },
        }
    }

    fn destroy_graph(&mut self, g: SimtGraph) -> (r: Result<(), Fault>) {
        proof {
            reveal(same_handle);
        }
        // The trait's `requires` rule out another handle's graph. It is refused by name all the
        // same, and the graph list stays as it is.
        if !g.cap.made_on(self.dev_id, self.number) {
            self.usable = false;
            return Err(fault(FaultKind::Device, REFUSED_OTHER_DEVICE));
        }
        let ghost id = g.cap.id();
        match vendor::destroy(&mut self.dev, g.cap) {
            Ok(()) => {
                // The graph leaves the live graphs; its id is never taken again (`next_graph` only
                // grows).
                self.gcomms = Ghost(self.gcomms@.remove(id));
                Ok(())
            },
            Err(code) => {
                // The driver may still hold it: it stays listed, and its communicator's end stays
                // refused.
                self.usable = false;
                Err(fault(FaultKind::Device, code))
            },
        }
    }
}

impl<V: VendorDriver> DeviceCollective for SimtCore<V> {
    type Comm = SimtComm;

    closed spec fn comm_id(c: &SimtComm) -> CommId {
        CommId(c.id@)
    }

    closed spec fn comm_on(c: &SimtComm) -> (SessionId, DeviceId, nat) {
        (c.sid@, DeviceId(c.dev_id as nat), c.number as nat)
    }

    fn joined_at(&self) -> (r: JoinedCommunicators) {
        self.joins.copy()
    }

    fn end_comms(&mut self, all: Vec<SimtComm>) -> (r: Result<(), Fault>) {
        proof {
            reveal(kept);
            reveal(same_handle);
        }
        self.usable = false;
        let mut all = all;
        let mut first: Result<(), Fault> = Ok(());
        while !all.is_empty()
            invariant
                self.inv(),
                self.hv() == (HandleView { usable: false, ..old(self).hv() }),
            decreases all@.len(),
        {
            let one = self.end_one(all.remove(0));
            if first.is_ok() {
                first = one;
            }
        }
        first
    }

    fn abort_comm(&mut self) -> (r: Result<(), Fault>) {
        self.usable = false;
        // A handle that joined no communicator, or ended its own, has no collective that could wait
        // for a peer.
        let mut comm = match self.comm.take() {
            Some(m) => m,
            None => return Ok(()),
        };
        let began = vendor::abort_comm(&mut self.dev, &mut comm);
        self.comm = Some(comm);
        match began {
            Ok(()) => Ok(()),
            Err(code) => Err(fault(FaultKind::Device, code)),
        }
    }
}

impl SimtSlot {
    /// The slot's view: its bytes are its memory's host bytes.
    pub closed spec fn spec_view(&self) -> SlotView {
        SlotView {
            device: self.device@,
            range: self.range,
            bytes: host_bytes(&self.mem),
            holds: self.holds@,
            on: (self.sid@, DeviceId(self.dev_id as nat), self.number as nat),
            one_copy: for_one_copy(&self.mem),
        }
    }
}

/// The key of a launch digest in `SimtCore::by_digest`: its first eight bytes, most significant
/// first (a shorter digest is padded with zeros). Two digests with one key are told apart by their
/// bytes.
fn digest_key(code: &[u8]) -> u64 {
    let mut k: u64 = 0;
    let mut i: usize = 0;
    while i < 8
        invariant
            i <= 8,
        decreases 8 - i,
    {
        let b: u64 = if i < code.len() {
            code[i] as u64
        } else {
            0
        };
        k = (k << 8u64) | b;
        i += 1;
    }
    k
}

/// One entry of `SimtCore::by_digest`: its key, its place in `kernels`, and a kernel's block
/// (`None` for a pick or a collective).
type Listed = (u64, usize, Option<[u32; 3]>);

/// The first place in `index` whose key is not below `key`, for an `index` in rising order of key.
/// For any other `index` it is some place in it or its end.
fn first_at(index: &[Listed], key: u64) -> (r: usize)
    ensures
        r <= index@.len(),
{
    let (mut lo, mut hi) = (0usize, index.len());
    while lo < hi
        invariant
            lo <= hi <= index@.len(),
        decreases hi - lo,
    {
        let mid = lo + (hi - lo) / 2;
        if index[mid].0 < key {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Inserts `one` into `index` after every entry whose key is not above its own, so the entries of
/// one key stay in the order they were loaded.
fn note_kernel(index: &mut Vec<Listed>, one: Listed) {
    let (mut lo, mut hi) = (0usize, index.len());
    while lo < hi
        invariant
            lo <= hi <= index@.len(),
        decreases hi - lo,
    {
        let mid = lo + (hi - lo) / 2;
        if index[mid].0 <= one.0 {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    index.insert(lo, one);
}

} // verus!
#[cfg(test)]
mod by_digest_tests;
