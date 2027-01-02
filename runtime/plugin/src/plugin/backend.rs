//! The device backend: one handle for each device, one submission log for each handle, one submit
//! thread for each handle. A backend never sees another device's handle. For proofs a handle is its
//! view (`HandleView`). Every method's ensures is stated with the free functions below over views,
//! token sets and flags, never with a default body of the trait: an implementation could override
//! one, and a generic caller could not see it. Every method keeps the device, session, deployment
//! and host. Only the submit calls (`launch`, `upload`, `read_into`, `replay`, `saw`) change the
//! log, each by exactly one entry.
//!
//! **Entry numbers.** Each entry carries a ghost number larger than that of every earlier entry in
//! this log and of every token given to its call (`num_after`). The record functions of
//! `coral-runtime-submission` pick it, and a ticket's tokens name it. So no global counter is
//! needed (`tokens_ok`).
//!
//! **A ticket is linear.** While it exists its vendor event slot is recorded for it and for nothing
//! else, and only `recycle_event`, which takes it by value, frees the slot. A ticket and the
//! evidence it gives speak only of this handle's device and session. A call made with `record`
//! false gets no ticket and no vendor event, so no later `Done` token or device wait can name its
//! parts.
//!
//! **Host memory that a device reads or writes is a staging slot** (`Slot`): pinned host bytes of
//! this handle's host, for this device. An upload or a readback takes the slot by value, and its
//! ticket holds the slot until `recycle_event` gives it back. So no caller can refill a slot whose
//! upload may still run, and a slot that was read back is named by the readback that filled it
//! until it is filled again. No call copies between two devices: every copy has one end in this
//! handle's device memory and the other in its host's.
//!
//! **The arguments that carry a claim are the backend's own types**, which only the backend crate
//! makes: a packed launch (`Packed`, made only by `pack`), a slot, and a captured graph (`Graph`).
//! Each names the session, device and number of the handle that made it (`packed_on`, `graph_on`,
//! and the views' `on`). A call that cannot fail (`free_slot`, `end_comms`) requires its own. An
//! upload or a readback refuses another handle's slot by name before anything is queued
//! (`NotEnqueued`), so its Ok says that the slot is of this device and number. It cannot say so of
//! the session, which has no run-time value. Device ranges are plain descriptions (`DevRange`); the
//! right to touch them is a memory token.
//!
//! **Teardown.** Wait for the streams (`drain`: every entry is then retired), destroy every graph
//! that captured a communicator (`destroy_graph`, which requires that everything submitted here is
//! retired), meet every rank at a barrier, then end the communicator (`end_comms`). `end_comms`
//! refuses while such a graph lives, because a vendor's collective library may hang when a
//! communicator is ended while a captured graph still uses it. A backend never ends a communicator
//! in `Drop`: nothing checks the drop order of plain Rust.
//!
//! **After a fault that may have left half of a collective** the teardown begins with `abort_comm`
//! on every handle, before any wait and before any ticket is dropped. Then come the same steps in
//! the same order, each on every handle before the next: `drain`, `destroy_graph`, `end_comms`, and
//! last the tickets and the handles are dropped. If a step fails on any handle of the group, every
//! handle of the group ends by `abandon` (with `abort_comm` first on one that is still usable),
//! none by a plain drop. The reason is that an Ok `drain` speaks only of the calls given to its own
//! device, and the failed handle's half of a collective may still read and write its peers' memory.
//!
//! **What a run is once the session began an abort**: see the trust assumption `device-runs`
//! ("Which runs"). Work queued after the aborted collective still runs, on bytes that no collective
//! wrote, or it faults. So after an abort read nothing back, send nothing on, and only close. The
//! runner must let no host unit run and must note nothing (`Sides::host_unit`, `Sides::saw`) unless
//! every handle is usable; `Sides::live` requires that in every call that writes a log
//! (`runtime/runner/src/runner/sides.rs`). A teardown step that fails, and a call that fails after
//! it may have submitted work, make their own handle unusable. A submit that was refused with
//! nothing submitted (`NotEnqueued`) does not.
//!
//! **The watch.** One thread drives every handle of a group. Once a call has lasted the limit that
//! the backend sets, the session's watch, beside that thread, begins the abort of every
//! communicator of the session: first it raises every flag, then it makes each abort, each once
//! whoever begins it. A wait that returns after a flag of its session is up reads the flag after
//! the vendor's call and gives no `Done`, so nothing that an aborted step left is ever read as its
//! result. A wait that returned before that was not aborted, and its `Done` is good.
//!
//! The flag can still go up before the host reads what that step left, so the host asks again after
//! its read (`DeviceStream::no_abort_yet`): with the flag up nobody gets the bytes, and the session
//! ends. The abandoned step may still write its memory until an Ok drain, so nothing of the session
//! is used again. That an abort makes a running wait return is only about progress. A call that has
//! not returned within a second limit ends the process. The record log then has no time to finish,
//! so its last lines may be missing.
//!
//! What the author of a backend imports: the traits of a device from here, and from
//! [`crate::plugin::open`] how a device is opened. Two whole ones need no GPU, and both are in the
//! repository alone: `tests/external/simulator`, written from outside with
//! [`crate::plugin::eager`], and `tests/simulated-backend`, the pretend one of Coral's tests.
//!
//! ```
//! use coral_runtime_plugin::plugin::backend::{
//!     DevRange, Device, DeviceCollective, DeviceGraph, DeviceMemory, DeviceStream, Drained, Fault, FaultKind, FaultOrigin,
//!     PackIn, Waits,
//! };
//! use coral_runtime_plugin::plugin::open::{BackendOpener, RegisteredDevice, JoinAnswer, DeviceOpenRefused};
//! ```
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::MemRange;
#[cfg(verus_keep_ghost)]
use coral_runtime_submission::tokens::{entry_dones, entry_tokens, num_after};
use coral_runtime_submission::tokens::{Done, ReplayShape};
#[cfg(verus_keep_ghost)]
use coral_runtime_submission::tokens::Submitted;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::is_host;
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{
    entry, ints_hold, item_count, item_inputs, meets, output_nonfinite, views_footprint,
    views_write_bytes, ContractId, KernelContract, Launch, UnitEvent,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::execution::kernel_contract::CommId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Sem;
use coral_spec::execution::memory::DeviceId;
use coral_graph_ir::data::RegisteredSpec;
use coral_plan_ir::data::{ContractData, FrameData, LaunchData};
use coral_collections::parts::{FillWhole, SerialPartRunner};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::operator_semantics_of;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
use coral_plan_ir::plugin::codec::CodecList;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::library::codecs_of;
use crate::device_order::LaneOrder;
use coral_collections::ragged::RaggedRef;
use coral_graph_ir::plugin::op::OpList;
use crate::plugin::arena::AllocPermit;
use crate::plugin::fill::{FillSlot, HostExecPermit, HostReadPermit};
use crate::plugin::host_sources::LiveHostSlice;
#[cfg(verus_keep_ghost)]
use crate::plugin::held::HoldsDone;
use crate::plugin::held::{HoldsSubmitted, SharesCompletion};
use crate::plugin::joined::JoinedCommunicators;
use crate::plugin::records::DeviceRecords;
use coral_spec::execution::communicators::CommPlace;
#[cfg(verus_keep_ghost)]
use crate::plugin::joined::parts_right;
#[cfg(verus_keep_ghost)]
use crate::plugin::kept_order::{keeps_order, OpCalls};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{library_calls_in_line, nothing_beside_a_collective};
#[cfg(verus_keep_ghost)]
use crate::plugin::held::{done_sets, dones, ticket_sets, tokens, waits_in};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{agree_on, byte_range, same_outside, BufferId, Mem, ParamId};
use coral_spec::execution::memory::{Addr, Args};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{
    comm_at, dims_eval, event_writes_buffer, launches_on, received, slot_words_valid, Know, Run,
    Sent, SlotWord, Submission, Wait,
};
use coral_spec::execution::run::{EventRef, RecordedGraph, SessionId, SubmitLog};
use vstd::resource::Loc;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{holds_at, ptr_word};

mod fault;
pub use fault::{Fault, FaultAt, FaultKind, FaultOrigin, DRIVER_FAILED, place_at};

verus! {

/// A contiguous range of one device's memory: the device (the deployment's device id), the first
/// byte's address and the length. Its bytes are computed from those three; it grants nothing by
/// itself, so it is a plain copyable value.
#[derive(Clone, Copy)]
pub struct DevRange {
    device: u64,
    base: u64,
    len: u64,
}

impl DevRange {
    /// The range with the given device, first byte and length, as a value: the ghost twin of `new`.
    pub closed spec fn at(device: u64, base: u64, len: u64) -> DevRange {
        DevRange { device, base, len }
    }

    /// What it is, for proofs that name host work (`HostWorkEntry`).
    pub proof fn lemma_dev_range(device: u64, base: u64, len: u64) -> (r: DevRange)
        ensures
            r.device() == DeviceId(device as nat),
            r.base() == base,
            r.len() == len,
            r == Self::at(device, base, len),
    {
        DevRange { device, base, len }
    }

    /// Two ranges with the same device, first byte and length are equal.
    pub proof fn lemma_ext(self, o: DevRange)
        requires
            self.device() == o.device() && self.base() == o.base() && self.len() == o.len(),
        ensures
            self == o,
    {
    }

    /// The range `[base, base + len)` of device `device`.
    pub fn new(device: u64, base: u64, len: u64) -> (r: DevRange)
        ensures
            r.device() == DeviceId(device as nat),
            r.base() == base,
            r.len() == len,
    {
        DevRange { device, base, len }
    }

    /// The device's id, for the vendor call.
    pub fn device_id(&self) -> (d: u64)
        ensures
            DeviceId(d as nat) == self.device(),
    {
        self.device
    }

    /// The first byte's address, for the vendor call.
    pub fn base_addr(&self) -> (b: u64)
        ensures
            b == self.base(),
    {
        self.base
    }

    /// The length in bytes, for the vendor call.
    pub fn length(&self) -> (n: u64)
        ensures
            n == self.len(),
    {
        self.len
    }

    /// Whether two ranges are the same range.
    pub fn same(&self, o: &DevRange) -> (b: bool)
        ensures
            b == (*self == *o),
    {
        self.device == o.device && self.base == o.base && self.len == o.len
    }

    /// The range as the core speaks of it. Two ranges with one view are one range
    /// (`lemma_view_ext`).
    // verus-lint: allow(no-new-open-spec): the three words of a range, as the core's type has them
    pub open spec fn view(&self) -> MemRange {
        MemRange { device: self.device(), base: self.base(), len: self.len() }
    }

    /// Two ranges with the same view are equal.
    pub proof fn lemma_view_ext(self, o: DevRange)
        requires
            self@ == o@,
        ensures
            self == o,
    {
        assert(self@.device == o@.device && self@.base == o@.base && self@.len == o@.len);
    }

    /// The device.
    pub closed spec fn device(&self) -> DeviceId {
        DeviceId(self.device as nat)
    }

    /// The first byte's address on the device.
    pub closed spec fn base(&self) -> nat {
        self.base as nat
    }

    /// The length in bytes.
    pub closed spec fn len(&self) -> nat {
        self.len as nat
    }

    /// The first byte.
    // verus-lint: allow(no-new-open-spec): a range's first address; every caller states addresses through it
    pub open spec fn addr(&self) -> Addr {
        Addr { device: self.device(), offset: self.base() as int }
    }

    /// The bytes of the range.
    // verus-lint: allow(no-new-open-spec): a range's addresses; impls and callers compare and union them
    pub open spec fn addrs(&self) -> ISet<Addr> {
        byte_range(self.addr(), self.len())
    }
}

/// What a staging slot is: the one device it serves, its host range, its bytes, and the readback
/// whose device bytes it holds (`None` once the host filled it).
pub ghost struct SlotView {
    /// The device it serves; no other device's upload or readback uses it.
    pub device: DeviceId,
    /// The pinned host range.
    pub range: DevRange,
    /// Its bytes.
    pub bytes: Seq<u8>,
    /// The readback that filled it, if one did and nothing wrote it since.
    pub holds: Option<EventRef>,
    /// The session, device and number of the handle that made it: only that handle uploads, reads
    /// back into or frees it.
    pub on: (SessionId, DeviceId, nat),
    /// Whether it is for one copy after each fill. After the copy nothing is said of its bytes, so
    /// a backend may release its memory once the copy is made, and back it again at the next fill.
    /// Its addresses stay its own throughout.
    pub one_copy: bool,
    /// The ghost resource location of the handle's `came` table when the backend speaks for its
    /// readbacks (`None` when `HandleView::came` is `None`).
    pub came_id: Option<Loc>,
}

/// **`v` is slot `s` after an upload of it**: the same slot, with as many bytes, and the same bytes
/// unless it is for one copy.
// verus-lint: allow(no-new-open-spec): the one sentence about a slot behind its copy; upload's ensures and every caller read it
pub open spec fn behind_copy(s: SlotView, v: SlotView) -> bool {
    v == (SlotView { bytes: v.bytes, ..s }) && v.bytes.len() == s.bytes.len() && (!s.one_copy
        ==> v.bytes == s.bytes)
}

/// What a backend handle is, for proofs.
pub ghost struct HandleView {
    /// The device it drives.
    pub device: DeviceId,
    /// Its home host: where its staging slots and its host units' log live.
    pub host: DeviceId,
    /// Every host whose memory its slots may lie in, its home host among them, given at open.
    /// Another one is, for example, the host that reads the outboxes.
    pub hosts: ISet<DeviceId>,
    /// Every slot range that this handle ever gave out, in order, freed ones too; only `alloc_slot`
    /// appends to it. Ranges given on two hosts never share an offset, since the hosts name one
    /// memory.
    pub host_given: Seq<DevRange>,
    /// The session it was opened for.
    pub sid: SessionId,
    /// The deployment it was opened for.
    pub deployment: Deployment,
    /// What was submitted here, in order.
    pub log: SubmitLog,
    /// The graphs captured here, as the backend recorded them, by id.
    pub captured: IMap<nat, RecordedGraph>,
    /// The communicators each captured graph captured.
    pub graph_comms: IMap<nat, ISet<CommId>>,
    /// `false` after any fault or abort of this handle, forever. `true` says no more than that
    /// there was none here: once another handle of the group began an abort, a submit here is
    /// refused with nothing submitted, and a wait gives no evidence.
    pub usable: bool,
    /// What a call that failed part way tried to submit; empty while usable.
    pub maybe_in_flight: SubmitLog,
    /// The host bytes of the slots this handle gave out and has not freed.
    pub live: ISet<Addr>,
    /// The handle's own number, fixed when it was opened, so that a packed op or a graph of one
    /// handle is no other's, also across sessions. The SIMT backend takes it from the process's
    /// counter (its runtime's serial). For the CPU backend the caller gives it, and has to give
    /// each handle of the process another one.
    pub number: nat,
    /// The device memory this handle gave, one `(device, first byte, length)` per allocation in the
    /// order given; only `alloc` appends to it, and nothing is given back during a run.
    pub given: Seq<(DeviceId, int, nat)>,
    /// How many entries, from the start of the log, no longer run and touch no memory. Only an Ok
    /// `drain` raises it, to the whole log. It does not say that they did their work: the evidence
    /// of that is a ticket's `Done`.
    pub retired: nat,
    /// Whether what a call that failed part way may have submitted is retired too. An Ok `drain`
    /// sets it, and a call that adds to `maybe_in_flight` clears it.
    pub settled: bool,
    /// The communicators that this handle joined, and as which rank of which group, as the vendor
    /// was told. A handle joins each once in its life, before it runs a collective.
    pub joins: IMap<CommId, CommPlace>,
    /// **What the backend itself says of its readbacks**: of event `.0`, into the slot's range
    /// `.1`, it brought the bytes `.2`. It only grows. `None`: this backend has no word of its own
    /// on the bytes, as a GPU's has none, and nothing follows from what is asked of it here.
    pub came: Option<ISet<(EventRef, DevRange, Seq<u8>)>>,
    /// The ghost resource location backing `came` (`None` when `came` is `None`). Fixed at open.
    pub came_id: Option<Loc>,
}

/// How a drain that ended found the handle's session. In both cases nothing submitted to the device
/// runs any more.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Drained {
    /// No abort had begun in the session when the wait ended.
    Clean,
    /// An abort had begun: what ran need not have done its work, and the handle is not usable.
    Aborted,
}

/// What one submission waits for, all of session `sid`. `device`: borrowed tickets; each gives a
/// `Wait::Device(e, dev)` and its `Submitted` token for each part it covers. `host`: ghost `Done`s
/// that are already at hand, each part a `Wait::HostObserved(e, dev)`. A backend's evidence lends
/// its own through `held_done`; a host unit's comes from `HostSide::run_host_unit`. A borrowed
/// ticket cannot be recycled, because `recycle_event` takes it by value.
pub struct Waits<'t, B: Device> {
    /// The tickets waited on.
    pub device: &'t [&'t B::Ticket],
    /// The completion evidence waited on.
    pub host: Tracked<Seq<&'t Done>>,
    /// The session all of it is of.
    pub sid: Ghost<SessionId>,
}

/// Same device, host, session, deployment, captures and live host bytes.
// verus-lint: allow(no-new-open-spec): two conjuncts of the trait's ensures, unfolded by every impl and caller
pub open spec fn same(v0: HandleView, v1: HandleView) -> bool {
    &&& same_handle(v0, v1)
    &&& v1.live == v0.live
    &&& v1.host_given == v0.host_given
}

/// Same device, host, session, deployment, captures, number, given memory, retired entries and
/// join; what was said of a readback stays said, and who has no word on the bytes gets none.
#[verifier::opaque]
pub open spec fn same_handle(v0: HandleView, v1: HandleView) -> bool {
    &&& v1.device == v0.device
    &&& v1.host == v0.host
    &&& v1.hosts == v0.hosts
    &&& v1.sid == v0.sid
    &&& v1.deployment == v0.deployment
    &&& v1.captured == v0.captured
    &&& v1.graph_comms == v0.graph_comms
    &&& v1.number == v0.number
    &&& v1.given == v0.given
    &&& v1.retired == v0.retired
    &&& v1.joins == v0.joins
    &&& v0.came is Some <==> v1.came is Some
    &&& v0.came matches Some(said) ==> said.subset_of(v1.came->0)
    &&& v1.came_id == v0.came_id
}

/// A call that submitted nothing: the log is unchanged, and the handle stays usable exactly when it
/// was and the call is `ok`.
#[verifier::opaque]
pub open spec fn kept(v0: HandleView, v1: HandleView, ok: bool) -> bool {
    &&& same(v0, v1)
    &&& v1.log == v0.log
    &&& v1.maybe_in_flight == v0.maybe_in_flight
    &&& v1.settled == v0.settled
    &&& v1.usable == (v0.usable && ok)
}

/// A call that submits `entry(n)` for an entry number `n`, holding `known`, and asks for a ticket
/// when `record`. `r` is its result, with the ticket shown by its tokens. Success appends exactly
/// `entry(n)`, for an `n` after the log and the held tokens, and gives a ticket with the entry's
/// `Submitted` tokens exactly when `record`. `NotEnqueued`: nothing changed. Any other fault: the
/// device may have received the entry, which is in quarantine, and the handle is dead.
#[verifier::opaque]
pub open spec fn pushed(
    v0: HandleView,
    v1: HandleView,
    entry: spec_fn(nat) -> Submission,
    known: ISet<Know>,
    record: bool,
    r: Result<Option<ISet<Know>>, FaultKind>,
) -> bool {
    &&& same(v0, v1)
    &&& r is Ok ==> v1.usable && v1.settled == v0.settled && v1.maybe_in_flight
        == v0.maybe_in_flight && (r->Ok_0 is Some <==> record) && exists|n: nat| #[trigger]
        num_after(v0.log, known, n) && v1.log == v0.log.push(entry(n))
    &&& r matches Ok(Some(ts)) ==> ts == entry_tokens(v0.sid, v0.device, v1.log.last())
    &&& (r matches Err(k) && k is NotEnqueued) ==> kept(v0, v1, true)
    &&& (r matches Err(k) && !(k is NotEnqueued)) ==> !v1.usable && !v1.settled && v1.log == v0.log
        && exists|n: nat| #[trigger]
        num_after(v0.log, known, n) && v1.maybe_in_flight == seq![entry(n)]
}

/// `c` is evidence that ticket `t` finished: it is of `t`'s session, device and entry, and names
/// every occurrence that `t` names. The same number means the same log entry, so a later entry's
/// evidence of the same occurrences is refused. One authority gives a device id only one log
/// (`SessionAuthority::register` gives `None` for a device id that was registered before), and
/// nothing is known about two authorities, so no `Done` of another log can be shown to match. This
/// is stated of the values and not of their tokens, because a ticket that names no occurrence has
/// no token.
#[verifier::opaque]
pub open spec fn completes(t: Submitted, c: Done) -> bool {
    &&& c.sid() == t.sid() && c.dev() == t.dev() && c.num() == t.num()
    &&& t.refs().subset_of(c.refs())
}

/// Evidence `ds` proves done exactly the parts ticket tokens `ts` name.
#[verifier::opaque]
pub open spec fn dones_of(ts: ISet<Know>, ds: ISet<Know>) -> bool {
    &&& forall|k: Know| #[trigger] ds.contains(k) ==> k is Done
    &&& forall|s: SessionId, n: nat, e: EventRef, x: DeviceId| #[trigger]
        ds.contains(Know::Done(s, n, e, x)) <==> ts.contains(Know::Submitted(s, n, e, x))
}

/// The waits that tickets with tokens `ts` and evidence with tokens `ds` back, in session `sid`: a
/// `Device` wait per ticket part, a `HostObserved` wait per evidence part.
#[verifier::opaque]
pub open spec fn waits_of(sid: SessionId, ts: Seq<ISet<Know>>, ds: Seq<ISet<Know>>) -> ISet<Wait> {
    ISet::new(
        |x: Wait|
            match x {
                Wait::Device(e, dev) => exists|i: int, n: nat|
                    0 <= i < ts.len() && #[trigger] ts[i].contains(Know::Submitted(sid, n, e, dev)),
                Wait::HostObserved(e, dev) => exists|i: int, n: nat|
                    0 <= i < ds.len() && #[trigger] ds[i].contains(Know::Done(sid, n, e, dev)),
            },
    )
}

/// Every token those tickets and that evidence hold.
#[verifier::opaque]
pub open spec fn known_of(ts: Seq<ISet<Know>>, ds: Seq<ISet<Know>>) -> ISet<Know> {
    ISet::new(
        |k: Know|
            (exists|i: int| 0 <= i < ts.len() && #[trigger] ts[i].contains(k)) || (exists|i: int|
                0 <= i < ds.len() && #[trigger] ds[i].contains(k)),
    )
}

/// A `saw` call: the log grew by one `Saw` that names no occurrence and holds the evidence tokens
/// `ds`, numbered after the log and them.
#[verifier::opaque]
pub open spec fn saw_pushed(log0: SubmitLog, log1: SubmitLog, ds: Seq<ISet<Know>>) -> bool {
    exists|n: nat| #[trigger]
        num_after(log0, known_of(Seq::empty(), ds), n) && log1 == log0.push(
            Submission::Saw { refs: ISet::empty(), num: n, known: known_of(Seq::empty(), ds) },
        )
}

/// What a copy's one vendor call receives: its code, and source, destination and length of each
/// pair in turn (the form of every copy launch in a plan; an 8-byte length); no grid or block.
#[verifier::opaque]
// verus-lint: allow(bytes): the code is the core's Launch.digest, a Seq<u8>
pub open spec fn copy_sent(code: Seq<u8>, ranges: Seq<(DevRange, DevRange)>) -> Sent {
    Sent {
        code,
        words: Seq::new(
            3 * ranges.len(),
            |i: int|
                if i % 3 == 0 {
                    ptr_word(ranges[i / 3].0.addr())
                } else if i % 3 == 1 {
                    ptr_word(ranges[i / 3].1.addr())
                } else {
                    SlotWord::Scalar(Some(ranges[i / 3].0.len() as int), 8)
                },
        ),
        grid: Seq::empty(),
        block: Seq::empty(),
        comm: None,
    }
}

/// The bytes a staged upload stores: the slot's bytes at the destination's addresses, in order.
// verus-lint: allow(no-new-open-spec): the staged memory an upload's entry holds; the rules read its bytes
// verus-lint: allow(bytes): repeats the core memory model's bytes (Mem.bytes)
pub open spec fn staged_mem(dst: DevRange, bytes: Seq<u8>) -> Mem {
    Mem {
        bytes: IMap::new(|x: Addr| dst.addrs().contains(x), |x: Addr| bytes[x.offset - dst.base()]),
    }
}

/// Every launch of `d` on device `dev` that has a peer (an upload, a readback or a copy between
/// devices) carries `code`. The devices of `d` may be of several backends, each with its own copy
/// code.
#[verifier::opaque]
// verus-lint: allow(bytes): the code is the core's Launch.digest, a Seq<u8>
pub open spec fn copies_carry_on(d: Deployment, dev: DeviceId, code: Seq<u8>) -> bool {
    forall|c: ContractId, j: int, l: int|
        #![trigger d.contracts[c].events[j].launches[l]]
        d.contracts.contains_key(c) && 0 <= j < d.contracts[c].events.len() && 0 <= l
            < d.contracts[c].events[j].launches.len()
            && d.contracts[c].events[j].launches[l].peer is Some
            && d.contracts[c].events[j].launches[l].device == dev
            ==> d.contracts[c].events[j].launches[l].digest == code
}

/// A device of `d` that runs kernels (not a host).
// verus-lint: allow(no-new-open-spec): one comparison with the core's is_host, read in every handle's wf
pub open spec fn is_device(d: Deployment, x: DeviceId) -> bool {
    x.0 < d.devices.len() && !is_host(d.devices, x)
}

/// `ss` are the calls of the launches of `ls` on `dev`, in contract order, at arguments `args` and
/// memory `m`: each its launch's code, its place in its communicator (`comm_at`), the words its
/// slots give, its grid and block, every word defined and fitting.
#[verifier::opaque]
pub open spec fn packs(ls: Seq<Launch>, dev: DeviceId, args: Args, m: Mem, ss: Seq<Sent>) -> bool {
    let idx = launches_on(ls, dev);
    &&& ss.len() == idx.len()
    &&& forall|t: int|
        0 <= t < ss.len() ==> {
            let l = ls[idx[t]];
            &&& (#[trigger] ss[t]).code == l.digest
            &&& ss[t].comm == comm_at(ls, idx[t])
            &&& ss[t].words == received(l, args, m)
            &&& slot_words_valid(ss[t].words)
            &&& dims_eval(m, args, l.grid, ss[t].grid)
            &&& dims_eval(m, args, l.block, ss[t].block)
        }
}

/// An invocation's arguments as the runner holds them: each buffer's base address (buffer index,
/// device, address) and each parameter's value (parameter index, value). A later entry for the same
/// index wins.
pub struct InvocationFrame {
    /// The buffers' bases.
    pub bases: Vec<(u64, u64, u64)>,
    /// The parameters' values.
    pub params: Vec<(u64, i64)>,
}

/// The base of buffer `b` in `bases`, the last entry for it.
// verus-lint: allow(no-new-open-spec): part of frame_args, the denotation of a record frame
pub open spec fn base_of(bases: Seq<(u64, u64, u64)>, b: nat) -> Option<Addr>
    decreases bases.len(),
{
    if bases.len() == 0 {
        None
    } else if bases.last().0 == b {
        Some(Addr { device: DeviceId(bases.last().1 as nat), offset: bases.last().2 as int })
    } else {
        base_of(bases.drop_last(), b)
    }
}

/// The value of parameter `p` in `params`, the last entry for it.
// verus-lint: allow(no-new-open-spec): part of frame_args, the denotation of a record frame
pub open spec fn param_of(params: Seq<(u64, i64)>, p: nat) -> Option<int>
    decreases params.len(),
{
    if params.len() == 0 {
        None
    } else if params.last().0 == p {
        Some(params.last().1 as int)
    } else {
        param_of(params.drop_last(), p)
    }
}

/// The core arguments a frame denotes.
// verus-lint: allow(no-new-open-spec): the denotation of a record frame; resolve's soundness unfolds it
pub open spec fn frame_args(f: InvocationFrame) -> Args {
    Args {
        ints: IMap::new(
            |p: ParamId| param_of(f.params@, p.0) is Some,
            |p: ParamId| param_of(f.params@, p.0)->Some_0,
        ),
        base: IMap::new(
            |b: BufferId| base_of(f.bases@, b.0) is Some,
            |b: BufferId| base_of(f.bases@, b.0)->Some_0,
        ),
    }
}

/// One event's launches, as the sealed plan gives them, and its record's frame: what `pack` packs.
pub struct PackIn<'a> {
    /// The event's launches, in contract order.
    pub launches: &'a [LaunchData],
    /// The record's arguments.
    pub frame: &'a InvocationFrame,
}

/// The core launches and arguments a pack input denotes.
// verus-lint: allow(no-new-open-spec): the denotation of a pack input; pack's ensures unfolds it
pub open spec fn pack_denotation(x: PackIn) -> (Seq<Launch>, Args) {
    (x.launches@.map_values(|l: LaunchData| l.den()), frame_args(*x.frame))
}

/// A range a memory holds stays held in a later memory that agrees with it outside bytes the range
/// does not touch.
pub proof fn lemma_holds_kept(m0: Mem, m1: Mem, s: ISet<Addr>, x: MemRange, b: Seq<u8>)
    requires
        holds_at(m0, x, b),
        same_outside(m0, m1, s),
        x.addrs().disjoint(s),
    ensures
        holds_at(m1, x, b),
{
    reveal(holds_at);
    assert forall|i: int| 0 <= i < b.len() implies #[trigger] m1.bytes.contains_key(
        Addr { device: x.device(), offset: x.base() + i },
    ) by {
        let y = Addr { device: x.device(), offset: x.base() + i };
        assert(x.addrs().contains(y));
        assert(s.complement().contains(y));
        assert(m0.bytes[y] == b[i]);
    }
    assert forall|i: int| 0 <= i < b.len() implies m1.bytes[Addr {
        device: x.device(),
        offset: x.base() + i,
    }] == #[trigger] b[i] by {
        let y = Addr { device: x.device(), offset: x.base() + i };
        assert(x.addrs().contains(y));
        assert(s.complement().contains(y));
        assert(m0.bytes[y] == b[i]);
    }
}

/// A memory that agrees with `m0` on range `x` holds there what `m0` holds.
// verus-lint: allow(bytes): what `holds_at` says of the range
pub proof fn lemma_holds_agree(m0: Mem, m1: Mem, x: MemRange, b: Seq<u8>)
    requires
        holds_at(m0, x, b),
        agree_on(m0, m1, x.addrs()),
    ensures
        holds_at(m1, x, b),
{
    reveal(holds_at);
    assert forall|i: int| 0 <= i < b.len() implies #[trigger] m1.bytes.contains_key(
        Addr { device: x.device(), offset: x.base() + i },
    ) by {
        let y = Addr { device: x.device(), offset: x.base() + i };
        assert(x.addrs().contains(y));
        assert(m0.bytes[y] == b[i]);
    }
    assert forall|i: int| 0 <= i < b.len() implies m1.bytes[Addr {
        device: x.device(),
        offset: x.base() + i,
    }] == #[trigger] b[i] by {
        let y = Addr { device: x.device(), offset: x.base() + i };
        assert(x.addrs().contains(y));
        assert(m0.bytes[y] == b[i]);
    }
}

/// The bytes a readback brought: in run `r`, slot `s` holds what occurrence `at`'s event left at
/// the slot's range (`at` an occurrence of `r`'s records). Assumption `record-op`: a slot that
/// comes back with `holds == Some(at)` satisfies this once `at`'s `Done` is in hand, the slot
/// having been held by the ticket the whole time.
#[verifier::opaque]
pub open spec fn readback_bytes(r: Run, at: EventRef, s: SlotView) -> bool {
    holds_at(
        r.invocations[at.step as int].units[at.unit as int].events[at.local as int].m1,
        s.range@,
        s.bytes,
    )
}

/// Range `d` shares no offset with any range of `given` on another host (an empty range shares
/// none). The hosts name one memory, so a range given on one host never comes back on another.
// verus-lint: allow(no-new-open-spec): alloc_slot's ensures is stated over it; the core's addresses_apart reads it
#[verifier::opaque]
pub open spec fn apart_from_other_devices(given: Seq<DevRange>, d: DevRange) -> bool {
    forall|i: int|
        0 <= i < given.len() && (#[trigger] given[i]).device() != d.device() ==> d.len() == 0
            || given[i].len() == 0 || given[i].base() + given[i].len() <= d.base() || d.base()
            + d.len() <= given[i].base()
}

/// Range `d` shares no byte with any range of `given` on its device (an empty range shares none).
// verus-lint: allow(no-new-open-spec): alloc's ensures is stated over it; the core's buffers_aligned_in_allocations reads the same list
#[verifier::opaque]
pub open spec fn apart_given(given: Seq<(DeviceId, int, nat)>, d: DevRange) -> bool {
    forall|i: int|
        0 <= i < given.len() && (#[trigger] given[i]).0 == d.device() ==> d.len() == 0 || given[i].2
            == 0 || given[i].1 + given[i].2 <= d.base() || d.base() + d.len() <= given[i].1
}

/// One handle of one device: its types, its view, and what its open checked.
pub trait Device: Sized {
    /// Linear, no `Clone`: one use of one vendor event slot. An upload's or a readback's ticket
    /// holds its slot, and every ticket its `Submitted` (`tokens`).
    type Ticket: HoldsSubmitted;

    /// Ghost evidence that work finished, holding its `Done` (`dones`). Only the records crate can
    /// make one. Its end can be held by more than one (`SharesCompletion`).
    ///
    /// **All-before-good completion duty (`completion_prefix_good`):** GPU backends (and, as a
    /// documented duty, compiled backends such as replay-based accelerators) mint `Completed` only
    /// when the ticket's work and every earlier step in its device/stream dependency prefix
    /// finished good. If any earlier step failed or was aborted, waits and queries return `Err`,
    /// marking the handle unusable so callers poison the session (`note_broken`) and release
    /// nothing after the fault.
    type Completed: SharesCompletion;

    /// One event's launches on this device, made only by `pack`.
    type Packed;

    /// A pinned host staging slot of this handle's host, serving this device. Linear, no `Clone`: a
    /// copy could be filled while an upload of the first still runs. Rust has no bound that says
    /// so: it is a duty of each backend, and its tests assert it.
    type Slot;

    /// The handle.
    spec fn view(&self) -> HandleView;

    /// The backend's own invariant: what its methods keep and need (its log, memory and open
    /// check). Every method needs it and keeps it.
    spec fn wf(&self) -> bool;

    /// The slot that a ticket holds, as it will be when the ticket's work is done. An upload's slot
    /// is unchanged, except that nothing is said of the bytes of a slot for one copy. A readback's
    /// slot is named by its readback and holds the bytes that the readback op stored (the device
    /// premises say which).
    spec fn ticket_slot(t: &Self::Ticket) -> Option<SlotView>;

    /// The session, device and number of the handle that issued `t` (every call that gives a ticket
    /// ensures it is its own); a wait, a query and a recycle take only their own.
    spec fn ticket_on(t: &Self::Ticket) -> (SessionId, DeviceId, nat);

    /// The vendor calls a packed op makes, one per launch of this device, in contract order.
    spec fn packed(p: &Self::Packed) -> Seq<Sent>;

    /// The communicators a packed op's calls use.
    spec fn packed_comms(p: &Self::Packed) -> ISet<CommId>;

    /// The digest of this backend's copy launch: the code of every copy, upload and readback call.
    // verus-lint: allow(bytes): the code is the core's Launch.digest, a Seq<u8>
    spec fn copy_code() -> Seq<u8>;

    /// A slot.
    spec fn slot(s: &Self::Slot) -> SlotView;

    /// The session, device and number of the handle that packed `p` (`pack` ensures it is its own).
    spec fn packed_on(p: &Self::Packed) -> (SessionId, DeviceId, nat);

    /// What a well-formed handle keeps: no more entries are retired than the log has.
    proof fn lemma_wf(&self)
        requires
            self.wf(),
        ensures
            self.view().retired <= self.view().log.len(),
            self.view().hosts.contains(self.view().host),
    ;

    /// **Of a backend with a word on its readbacks: a slot that one of them filled has bytes that
    /// it speaks for** (`came`), for as long as nothing wrote it since. A handle and a slot of its
    /// own are in one hand when the host reads the slot, and never again.
    proof fn lemma_slot_came(tracked &self, tracked s: &Self::Slot)
        requires
            self.wf(),
            Self::slot(s).on == (self.view().sid, self.view().device, self.view().number),
            Self::slot(s).came_id == self.view().came_id,
        ensures
            self.view().came matches Some(said) ==> Self::slot(s).holds matches Some(at)
                ==> said.contains((at, Self::slot(s).range, Self::slot(s).bytes)),
    ;

    /// What the check at open showed: every copy launch on this device carries this backend's copy
    /// digest, this device is a device of the deployment, and the slots' host is its host. A
    /// backend refuses, by name, a deployment that fails the check, and keeps these facts as its
    /// own invariant. A caller asks for them here; it is an exec call, so that the handle's
    /// invariant is available.
    fn opened(&self)
        requires
            self.wf(),
        ensures
            copies_carry_on(self.view().deployment, self.view().device, Self::copy_code()),
            is_device(self.view().deployment, self.view().device),
            is_host(self.view().deployment.devices, self.view().host),
            forall|x: DeviceId| #[trigger]
                self.view().hosts.contains(x) ==> is_host(self.view().deployment.devices, x),
    ;

    /// This handle's device, by index of the deployment's table (for the sides' row map).
    fn device_id(&self) -> (d: u64)
        requires
            self.wf(),
        ensures
            DeviceId(d as nat) == self.view().device,
    ;

    /// The digest of this backend's copy launch, for the plan builder's copy contracts.
    fn copy_digest() -> (c: Vec<u8>)
        ensures
            c@ == Self::copy_code(),
    ;
}

/// Device memory and the pinned host slots beside it.
pub trait DeviceMemory: Device {
    /// The bytes that each of this backend's slots begins at a multiple of. By it the arena and the
    /// session compare a new slot with the blocks that the slots are cut from and not with every
    /// slot before it. It decides their speed alone. 1: a slot may begin anywhere.
    fn slot_grain() -> (n: u64) {
        1
    }

    /// Allocates `len` bytes on this device: new memory, apart from every range that this handle
    /// gave before, with a first byte that is a multiple of 256. The range is appended to the given
    /// memory (`given`, which the core's `buffers_aligned_in_allocations` reads). A backend whose
    /// driver returns another address refuses. Only the startup arena has the right to ask, and the
    /// call uses it up.
    fn alloc(&mut self, permit: AllocPermit<'_>, len: u64) -> (r: Result<DevRange, Fault>)
        requires
            old(self).wf(),
            permit.for_buffer(old(self).view(), len as nat),
        ensures
            final(self).wf(),
            r is Err ==> kept(old(self).view(), final(self).view(), false),
            final(self).view().came == old(self).view().came && final(self).view().came_id == old(
                self,
            ).view().came_id,
            r matches Ok(d) ==> d.len() == len && d.device() == old(self).view().device && d.base()
                % 256 == 0 && apart_given(old(self).view().given, d) && final(self).view() == (
            HandleView {
                given: old(self).view().given.push((d.device(), d.base() as int, d.len())),
                ..old(self).view()
            }),
    ;

    /// One slot of `len` bytes in the memory of host `host`, one of the hosts that this handle
    /// serves, for this device: a staging slot on the home host, or an outbox on the host that
    /// reads it. The hosts name one memory, so no live slot of any host has a byte at an offset
    /// inside the new range.
    ///
    /// `one_copy`: a slot for one copy after each fill, which needs memory only from a fill to the
    /// end of the copy after it. Only the startup arena has the right to ask, and the call uses it
    /// up.
    fn alloc_slot(&mut self, permit: AllocPermit<'_>, host: u64, len: u64, one_copy: bool) -> (r:
        Result<Self::Slot, Fault>)
        requires
            old(self).wf(),
            permit.for_slot(old(self).view(), DeviceId(host as nat), len as nat),
            old(self).view().hosts.contains(DeviceId(host as nat)),
        ensures
            final(self).wf(),
            same_handle(old(self).view(), final(self).view()),
            final(self).view().log == old(self).view().log && final(self).view().maybe_in_flight
                == old(self).view().maybe_in_flight,
            final(self).view().usable == (old(self).view().usable && r is Ok)
                && final(self).view().settled == old(self).view().settled,
            final(self).view().came == old(self).view().came && final(self).view().came_id == old(
                self,
            ).view().came_id,
            r is Err ==> final(self).view().live == old(self).view().live
                && final(self).view().host_given == old(self).view().host_given,
            r matches Ok(s) ==> final(self).view().host_given == old(self).view().host_given.push(
                Self::slot(&s).range,
            ) && apart_from_other_devices(old(self).view().host_given, Self::slot(&s).range),
            r matches Ok(s) ==> Self::slot(&s).range.addrs().disjoint(old(self).view().live)
                && final(self).view().live == old(self).view().live.union(
                Self::slot(&s).range.addrs(),
            ),
            r matches Ok(s) ==> forall|a: Addr| #[trigger]
                old(self).view().live.contains(a) ==> !(Self::slot(&s).range.base() <= a.offset
                    < Self::slot(&s).range.base() + Self::slot(&s).range.len()),
            r matches Ok(s) ==> Self::slot(&s).device == old(self).view().device && Self::slot(
                &s,
            ).range.len() == len && Self::slot(&s).range.device() == DeviceId(host as nat)
                && Self::slot(&s).bytes.len() == len && Self::slot(&s).holds is None,
            r matches Ok(s) ==> Self::slot(&s).on == (
                old(self).view().sid,
                old(self).view().device,
                old(self).view().number,
            ) && Self::slot(&s).came_id == old(self).view().came_id,
            r matches Ok(s) ==> Self::slot(&s).one_copy == one_copy,
    ;

    /// Gives a slot of this handle back: its host bytes are no longer live. This is the only way
    /// out of `live`: a slot that an upload or readback kept, after a fault when it may already
    /// have been submitted, stays live.
    fn free_slot(&mut self, s: Self::Slot)
        requires
            old(self).wf(),
            Self::slot(&s).on == (
                old(self).view().sid,
                old(self).view().device,
                old(self).view().number,
            ),
        ensures
            final(self).wf(),
            same_handle(old(self).view(), final(self).view()),
            final(self).view().log == old(self).view().log && final(self).view().maybe_in_flight
                == old(self).view().maybe_in_flight,
            final(self).view().usable == old(self).view().usable && final(self).view().settled
                == old(self).view().settled,
            final(self).view().live == old(self).view().live.difference(
                Self::slot(&s).range.addrs(),
            ),
            final(self).view().host_given == old(self).view().host_given,
    ;

    /// The host writes `bytes` into a slot it holds, with the right to fill it, which the fill uses
    /// up: only this crate makes one, for a host unit it logs. A host kernel calls
    /// `FillSlot::fill`.
    fn fill_slot<'a>(permit: HostExecPermit<'a>, s: &'a mut Self::Slot, bytes: &[u8])
        requires
            permit.fills(Self::slot(old(s))),
            bytes@.len() == Self::slot(old(s)).bytes.len(),
        ensures
            Self::slot(final(s)) == (SlotView {
                device: Self::slot(old(s)).device,
                range: Self::slot(old(s)).range,
                bytes: bytes@,
                holds: None,
                on: Self::slot(old(s)).on,
                one_copy: Self::slot(old(s)).one_copy,
                came_id: Self::slot(old(s)).came_id,
            }),
    ;

    /// The host lets `work` fill a slot it holds, with the right to fill it, which this uses up as
    /// [`DeviceMemory::fill_slot`] does. A host kernel calls `FillSlot::fill_by`. By default the
    /// bytes are made beside the slot, on this thread, and copied; a backend whose slot is the
    /// process's own memory lets `work` write there. `len`: how many bytes the slot has.
    fn fill_slot_by<'a, W: FillWhole>(
        permit: HostExecPermit<'a>,
        s: &'a mut Self::Slot,
        len: usize,
        work: &W,
    )
        requires
            permit.fills(Self::slot(old(s))),
            Self::slot(old(s)).bytes.len() == len,
            work.takes(len as int),
        ensures
            Self::slot(final(s)) == (SlotView {
                device: Self::slot(old(s)).device,
                range: Self::slot(old(s)).range,
                bytes: Self::slot(final(s)).bytes,
                holds: None,
                on: Self::slot(old(s)).on,
                one_copy: Self::slot(old(s)).one_copy,
                came_id: Self::slot(old(s)).came_id,
            }),
            Self::slot(final(s)).bytes.len() == Self::slot(old(s)).bytes.len(),
            work.made(Self::slot(final(s)).bytes),
    {
        let mut made: Vec<u8> = vec![0u8; len];
        work.make::<SerialPartRunner>(made.as_mut_slice());
        Self::fill_slot(permit, s, made.as_slice())
    }

    /// A slot's bytes, read by the host, with the right to read it, which the read uses up. Only
    /// this crate makes that right, for a host read that it logs (`HostSide::run_host_read`).
    fn slot_read<'a>(permit: HostReadPermit<'a>, s: &'a Self::Slot) -> (v: Vec<u8>)
        requires
            permit.reads(Self::slot(s)),
        ensures
            v@ == Self::slot(s).bytes,
    ;

    /// A slot's host range.
    fn slot_range(s: &Self::Slot) -> (r: DevRange)
        ensures
            r == Self::slot(s).range,
    ;
}

/// Packing, submission, evidence and teardown of one handle's streams.
pub trait DeviceStream: Device {
    /// Packs this device's launches of one event; nothing else makes a `Packed`. The calls depend
    /// on no memory (no scalar, grid or block reads a table word), so they are right whatever
    /// memory the event starts in. It calls no vendor. A refusal is `NotEnqueued` and changes
    /// nothing: a slot count or a size other than the manifest's, a value that does not fit its
    /// width, or a pointer past its buffer.
    ///
    /// A launch on a communicator that is not this device's own part of it is refused too: another
    /// rank than it joined at, or an event without one launch for each rank (`parts_right`). A
    /// captured graph holds packed calls, so for a replay the rank rests on this check as well,
    /// since a graph's read-back cannot show it.
    fn pack(&mut self, x: &PackIn) -> (r: Result<Self::Packed, Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            kept(old(self).view(), final(self).view(), true),
            r matches Err(f) ==> f.kind is NotEnqueued,
            r matches Ok(p) ==> forall|m: Mem| #[trigger]
                packs(
                    pack_denotation(*x).0,
                    old(self).view().device,
                    pack_denotation(*x).1,
                    m,
                    Self::packed(&p),
                ),
            r matches Ok(p) ==> Self::packed_on(&p) == (
                old(self).view().sid,
                old(self).view().device,
                old(self).view().number,
            ),
            r is Ok ==> parts_right(
                pack_denotation(*x).0,
                old(self).view().device,
                old(self).view().joins,
            ),
    ;

    /// Submits this device's launches of one event occurrence `at`, on `stream`, after `waits`. A
    /// packed call that names a joint event (a collective) is this device's part of it, sent
    /// through this one call like every other kind of work. The event happens once, when every
    /// participant's log holds its part. The ticket proves that this device's part is done, not the
    /// other participants'.
    fn launch(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        op: &Self::Packed,
        waits: &Waits<Self>,
        record: bool,
    ) -> (r: Result<Option<Self::Ticket>, Fault>)
        requires
            old(self).wf(),
            old(self).view().usable,
            waits.sid@ == old(self).view().sid,
            waits_in(waits.device@, waits.host@, waits.sid@),
            Self::packed_on(op) == (
                old(self).view().sid,
                old(self).view().device,
                old(self).view().number,
            ),
        ensures
            final(self).wf(),
            pushed(
                old(self).view(),
                final(self).view(),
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
                known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                record,
                match r {
                    Ok(Some(t)) => Ok(Some(tokens(&t))),
                    Ok(None) => Ok(None),
                    Err(f) => Err(f.kind),
                },
            ),
            r matches Ok(Some(t)) ==> Self::ticket_on(&t) == (
                old(self).view().sid,
                old(self).view().device,
                old(self).view().number,
            ),
    ;

    /// Submits one upload of a slot into `dst` on this device. The entry carries the slot's bytes
    /// as they are at the call, and the op stores exactly those: the ticket holds the slot until
    /// its work is done, so nothing writes it meanwhile. After an `Err` the slot comes back only on
    /// `NotEnqueued`, unchanged, since such a refusal comes before any byte is copied. After the
    /// call nothing is said of the bytes of a slot for one copy.
    fn upload(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        slot: Self::Slot,
        dst: &DevRange,
        waits: &Waits<Self>,
    ) -> (r: Result<Self::Ticket, (Fault, Option<Self::Slot>)>)
        requires
            old(self).wf(),
            old(self).view().usable,
            waits.sid@ == old(self).view().sid,
            waits_in(waits.device@, waits.host@, waits.sid@),
            Self::slot(&slot).device == old(self).view().device,
            Self::slot(&slot).on == (
                old(self).view().sid,
                old(self).view().device,
                old(self).view().number,
            ),
            Self::slot(&slot).range.len() == dst.len(),
            old(self).view().hosts.contains(Self::slot(&slot).range.device()),
            dst.device() == old(self).view().device,
        ensures
            final(self).wf(),
            pushed(
                old(self).view(),
                final(self).view(),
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
                known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                true,
                match r {
                    Ok(t) => Ok(Some(tokens(&t))),
                    Err(f) => Err(f.0.kind),
                },
            ),
            r matches Ok(t) ==> Self::ticket_slot(&t) matches Some(v) && behind_copy(
                Self::slot(&slot),
                v,
            ),
            r matches Err(f) ==> (f.1 is Some <==> f.0.kind is NotEnqueued) && (f.1 matches Some(s)
                ==> Self::slot(&s) == Self::slot(&slot)),
            r matches Ok(t) ==> Self::ticket_on(&t) == (
                old(self).view().sid,
                old(self).view().device,
                old(self).view().number,
            ),
            r is Ok ==> (Self::slot(&slot).on.1, Self::slot(&slot).on.2) == (
                old(self).view().device,
                old(self).view().number,
            ),
    ;

    /// Submits one readback of `src` on this device into a slot. The ticket holds the slot, which
    /// comes back named by `at` (`holds == Some(at)`). Once `at`'s `Done` is at hand, the slot
    /// holds the bytes that `at`'s event stored at its range, `readback_bytes(r, at, slot)`
    /// (assumption `record-op`: a premise, since the bytes exist only after the op ran). The slot
    /// comes back early only on `NotEnqueued`, unchanged. It must not be a slot for one copy.
    fn read_into(
        &mut self,
        stream: u32,
        at: Ghost<EventRef>,
        src: &DevRange,
        slot: Self::Slot,
        waits: &Waits<Self>,
    ) -> (r: Result<Self::Ticket, (Fault, Option<Self::Slot>)>)
        requires
            old(self).wf(),
            old(self).view().usable,
            waits.sid@ == old(self).view().sid,
            waits_in(waits.device@, waits.host@, waits.sid@),
            Self::slot(&slot).device == old(self).view().device,
            Self::slot(&slot).on == (
                old(self).view().sid,
                old(self).view().device,
                old(self).view().number,
            ),
            Self::slot(&slot).range.len() == src.len(),
            !Self::slot(&slot).one_copy,
            old(self).view().hosts.contains(Self::slot(&slot).range.device()),
            src.device() == old(self).view().device,
        ensures
            final(self).wf(),
            pushed(
                old(self).view(),
                final(self).view(),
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
                known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                true,
                match r {
                    Ok(t) => Ok(Some(tokens(&t))),
                    Err(f) => Err(f.0.kind),
                },
            ),
            r matches Ok(t) ==> Self::ticket_slot(&t) matches Some(v) && v.device == Self::slot(
                &slot,
            ).device && v.range == Self::slot(&slot).range && v.holds == Some(at@) && v.on
                == Self::slot(&slot).on && v.one_copy == Self::slot(&slot).one_copy && v.came_id
                == old(self).view().came_id,
            r matches Err(f) ==> (f.1 is Some <==> f.0.kind is NotEnqueued) && (f.1 matches Some(s)
                ==> Self::slot(&s) == Self::slot(&slot)),
            r matches Ok(t) ==> Self::ticket_on(&t) == (
                old(self).view().sid,
                old(self).view().device,
                old(self).view().number,
            ),
            r is Ok ==> (Self::slot(&slot).on.1, Self::slot(&slot).on.2) == (
                old(self).view().device,
                old(self).view().number,
            ),
    ;

    /// Notes that the host held the evidence `done` at this point of the log. Nothing is submitted
    /// to the device.
    fn saw(&mut self, done: Tracked<Seq<&Self::Completed>>)
        requires
            old(self).wf(),
            old(self).view().usable,
            crate::plugin::held::evidence_of(done@, old(self).view().sid),
        ensures
            final(self).wf(),
            same(old(self).view(), final(self).view()) && final(self).view().usable
                && final(self).view().maybe_in_flight == old(self).view().maybe_in_flight
                && final(self).view().settled == old(self).view().settled,
            saw_pushed(
                old(self).view().log,
                final(self).view().log,
                Seq::new(done@.len(), |i: int| dones(done@[i])),
            ),
    ;

    /// Waits for the ticket's parts to finish under the all-before-good completion duty
    /// (`completion_prefix_good` / `completion_reports_truthful`): `Ok` is returned only when the
    /// ticket's parts and every earlier step in their device/stream dependency prefix finished
    /// good. Refused by name once an abort began in the handle's session or an earlier step
    /// failed: the event of an aborted collective or a later stream entry may complete though
    /// earlier work did not finish good, so the session's abort/fault state is checked after the
    /// event completed. On `Err`, the handle becomes unusable (`usable == false`) and the caller
    /// stops the session (`note_broken`) before releasing any later output.
    fn host_wait(&mut self, t: &Self::Ticket) -> (r: Result<Tracked<Self::Completed>, Fault>)
        requires
            old(self).wf(),
            Self::ticket_on(t) == (
                old(self).view().sid,
                old(self).view().device,
                old(self).view().number,
            ),
        ensures
            final(self).wf(),
            kept(old(self).view(), final(self).view(), r is Ok),
            r matches Ok(c) ==> dones_of(tokens(t), dones(&c@)) && completes(
                t.submitted(),
                c@.done(),
            ),
    ;

    /// Asks whether the ticket's parts finished under the same all-before-good completion duty as
    /// `host_wait`. Refused once an abort began or an earlier step on the stream/dependency prefix
    /// failed, never minting `Self::Completed` after a fault.
    fn host_query(&mut self, t: &Self::Ticket) -> (r: Result<
        Option<Tracked<Self::Completed>>,
        Fault,
    >)
        requires
            old(self).wf(),
            Self::ticket_on(t) == (
                old(self).view().sid,
                old(self).view().device,
                old(self).view().number,
            ),
        ensures
            final(self).wf(),
            kept(old(self).view(), final(self).view(), r is Ok),
            r matches Ok(Some(c)) ==> dones_of(tokens(t), dones(&c@)) && completes(
                t.submitted(),
                c@.done(),
            ),
    ;

    /// **Whether no abort has begun in the handle's session** so far: `Err` once one has, on
    /// whatever handle and thread. What was queued after an aborted collective still runs or
    /// faults. So the host asks this after it read a slot, and believes the bytes only on `Ok`
    /// (`HostSide::run_host_read`). `Ok` is about an instant that no log holds, so nothing is
    /// ensured of it here. One handle speaks for the whole session.
    fn no_abort_yet(&self) -> (r: Result<(), Fault>);

    /// Ends a ticket, which nothing else does: its event slot goes back to the pool and may be
    /// recorded again, and the staging slot that it held comes back as its work left it.
    /// `completes` names the ticket's own entry, so the ticket's own event was seen complete, also
    /// for a ticket that names no occurrence. So no event is recorded again while its last record
    /// is pending, and a wait on it that another stream already submitted has no work left to wait
    /// for.
    fn recycle_event(&mut self, t: Self::Ticket, c: Tracked<&Self::Completed>) -> (s: Option<
        Self::Slot,
    >)
        requires
            old(self).wf(),
            Self::ticket_on(&t) == (
                old(self).view().sid,
                old(self).view().device,
                old(self).view().number,
            ),
            completes(t.submitted(), c@.done()),
        ensures
            final(self).wf(),
            kept(old(self).view(), final(self).view(), true),
            s is Some <==> Self::ticket_slot(&t) is Some,
            s matches Some(s) ==> Some(Self::slot(&s)) == Self::ticket_slot(&t),
    ;

    /// Waits until nothing that was ever submitted here still runs, also after a fault. On Ok every
    /// entry of the log is retired, and so is what a fault may have submitted (`settled`); the
    /// in-flight list itself stays, for the claim about a stopped run. The call gives no evidence
    /// and may be repeated. The backend limits the wait, more tightly once an abort began in the
    /// handle's session. Past the limit the drain ends with an `Err`, as it does when this handle's
    /// abort failed. The session's flag is read after the wait.
    ///
    /// Trusted (the backend's row): after an Ok drain of either kind, every call submitted to this
    /// device before it no longer runs and touches no memory. That says nothing of a peer's half of
    /// a collective, which may touch this device's memory until the peer's own drain is Ok too.
    ///
    /// What a caller does then: on `Clean` it goes on or closes; on `Aborted` it closes
    /// (`destroy_graph`, `end_comms`); on any `Err`, which raises neither `retired` nor `settled`,
    /// it calls `abandon` on every handle of the group.
    fn drain(&mut self) -> (r: Result<Drained, Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            r matches Ok(d) ==> final(self).view() == (HandleView {
                retired: old(self).view().log.len(),
                settled: true,
                usable: old(self).view().usable && d is Clean,
                ..old(self).view()
            }),
            r is Err ==> kept(old(self).view(), final(self).view(), false),
    ;

    /// **Closes a handle at rest**, the last step of a clean teardown. It waits once more for
    /// whatever may still run here, then ends and frees everything of the handle. `Ok`: nothing
    /// runs. If ending something failed after that wait, the device stays claimed until the process
    /// ends, and this call does not report it. `Err`: the wait failed; the handle was given up, as
    /// by `abandon`, and there is nothing left to give up.
    fn close(self) -> (r: Result<(), Fault>)
        requires
            self.wf(),
            self.view().retired == self.view().log.len() && self.view().settled
                && self.view().graph_comms.dom().is_empty(),
    ;

    /// Gives up a handle after `abort_comm`, the `drain` after it, or a later step of the teardown
    /// gave a fault on it or on any other handle of its group: work of either may still touch its
    /// memory. It waits for nothing. Everything that such work may still touch is leaked on purpose
    /// and never freed: the device's memory, and every slot, ticket and graph of the handle, also
    /// one that is dropped later. A usable handle has the clean teardown instead.
    fn abandon(self)
        requires
            self.wf(),
            !self.view().usable,
    ;
}

/// The calls of each of the packed ops.
// verus-lint: allow(no-new-open-spec): `DeviceGraph::capture`'s ensures names it, and every backend shows that its own list is this one
pub open spec fn ops_packed<D: Device>(ops: Seq<&D::Packed>) -> OpCalls {
    OpCalls { n: ops.len(), of: |i: int| D::packed(ops[i]) }
}

/// Captured graphs. `BackendOpener` requires this trait. The author of a device without them does
/// not implement it: `super::eager::EagerBackend` makes a whole backend of the device, whose
/// `capture` refuses.
pub trait DeviceGraph: DeviceStream {
    /// A captured graph on this device.
    type Graph;

    /// A graph's id in this handle's captures.
    spec fn graph_id(g: &Self::Graph) -> nat;

    /// The session, device and number of the handle that captured `g` (`capture` ensures it is its
    /// own).
    spec fn graph_on(g: &Self::Graph) -> (SessionId, DeviceId, nat);

    /// Captures `ops` on this device as one graph. It joins the captures as the backend records it,
    /// with the communicators that its calls use. Its nodes are the packed calls of `ops`, in
    /// order.
    ///
    /// **The backend chooses the order, and says which.** Row `j` of `needs` lists the earlier ops
    /// of this graph that op `j` must come behind, by their number in `ops`. The answer is one
    /// entry an op: its lane, and the ops that it waits for. The graph's edges keep that order
    /// (`keeps_order`): where it puts one op before another, the calls of the one run before those
    /// of the other. Nothing is said of two ops that it leaves unordered: they may run at once.
    /// Whoever captures compares the order with `needs`; the backend promises nothing about them.
    /// What no plan asks for it promises itself: nothing of the graph runs beside a collective
    /// (`nothing_beside_a_collective`), and the calls that go into a vendor's library run one after
    /// the other (`library_calls_in_line`). The graph marks those (`RecordedGraph::library`).
    ///
    /// A backend compares the vendor's read-back with its order, as far as trust assumption
    /// `record-capture` says, and refuses a graph that differs.
    fn capture(&mut self, ops: &[&Self::Packed], needs: RaggedRef<'_, usize>) -> (r: Result<
        (Self::Graph, LaneOrder),
        Fault,
    >)
        requires
            old(self).wf(),
            old(self).view().usable,
            needs@.len() == ops@.len(),
            forall|i: int|
                0 <= i < ops@.len() ==> #[trigger] Self::packed_on(ops@[i]) == (
                    old(self).view().sid,
                    old(self).view().device,
                    old(self).view().number,
                ),
        ensures
            final(self).wf(),
            final(self).view().device == old(self).view().device && final(self).view().sid == old(
                self,
            ).view().sid && final(self).view().deployment == old(self).view().deployment
                && final(self).view().host == old(self).view().host && final(self).view().hosts
                == old(self).view().hosts,
            final(self).view().joins == old(self).view().joins,
            final(self).view().number == old(self).view().number && final(self).view().given == old(
                self,
            ).view().given && final(self).view().retired == old(self).view().retired
                && final(self).view().settled == old(self).view().settled,
            final(self).view().log == old(self).view().log && final(self).view().maybe_in_flight
                == old(self).view().maybe_in_flight,
            final(self).view().live == old(self).view().live && final(self).view().host_given
                == old(self).view().host_given,
            final(self).view().came == old(self).view().came && final(self).view().came_id == old(
                self,
            ).view().came_id,
            final(self).view().usable == (old(self).view().usable && r is Ok),
            r matches Ok(g) ==> Self::graph_on(&g.0) == (
                old(self).view().sid,
                old(self).view().device,
                old(self).view().number,
            ),
            r is Err ==> final(self).view().captured == old(self).view().captured
                && final(self).view().graph_comms == old(self).view().graph_comms,
            r matches Ok(g) ==> g.1.wf() && g.1.view().len() == ops@.len() && keeps_order(
                final(self).view().captured[Self::graph_id(&g.0)],
                ops_packed::<Self>(ops@),
                g.1.view(),
            ) && nothing_beside_a_collective(final(self).view().captured[Self::graph_id(&g.0)])
                && library_calls_in_line(final(self).view().captured[Self::graph_id(&g.0)]),
            r matches Ok(g) ==> !old(self).view().captured.contains_key(Self::graph_id(&g.0))
                && final(self).view().captured == old(self).view().captured.insert(
                Self::graph_id(&g.0),
                final(self).view().captured[Self::graph_id(&g.0)],
            ) && final(self).view().graph_comms == old(self).view().graph_comms.insert(
                Self::graph_id(&g.0),
                ISet::new(
                    |c: CommId|
                        exists|i: int|
                            0 <= i < ops@.len() && #[trigger] Self::packed_comms(ops@[i]).contains(
                                c,
                            ),
                ),
            ),
    ;

    /// Submits one run of captured graph `g` on `stream`, after `waits`, and gives a ticket exactly
    /// when `record`, as a launch does. Without a ticket nobody can wait for this run by itself,
    /// but a later ticket on the same stream comes after it under the all-before-good completion
    /// duty (`completion_prefix_good`). Its graph is not freed while it runs, since
    /// `destroy_graph` requires that everything is retired and settled. Both GPU captured graphs
    /// and compiled-device step programs enter execution through this boundary, decoupled from
    /// session memory ownership.
    ///
    /// `shape` is what the entry says of the run: launch `j` of `shape.0` (its occurrence and
    /// index) runs as node `shape.1[j]`, and `shape.2` is the order claimed between occurrences.
    /// The caller shows `replays_match` against the captures. There may be no launch: a run whose
    /// events launch nothing gives a ticket that names no occurrence, and its graph may still run.
    /// So a ticket's owner and its end are stated of the ticket (`ticket_on`, `completes`), never
    /// of its tokens.
    fn replay(
        &mut self,
        stream: u32,
        g: &Self::Graph,
        shape: Ghost<ReplayShape>,
        waits: &Waits<Self>,
        record: bool,
    ) -> (r: Result<Option<Self::Ticket>, Fault>)
        requires
            old(self).wf(),
            old(self).view().usable,
            waits.sid@ == old(self).view().sid,
            waits_in(waits.device@, waits.host@, waits.sid@),
            old(self).view().captured.contains_key(Self::graph_id(g)),
            Self::graph_on(g) == (
                old(self).view().sid,
                old(self).view().device,
                old(self).view().number,
            ),
        ensures
            final(self).wf(),
            pushed(
                old(self).view(),
                final(self).view(),
                |n: nat|
                    Submission::Replay {
                        launches: shape@.0,
                        num: n,
                        stream: stream as nat,
                        graph: Self::graph_id(g),
                        node_of: shape@.1,
                        edges: shape@.2,
                        waits: waits_of(
                            waits.sid@,
                            ticket_sets(waits.device@),
                            done_sets(waits.host@),
                        ),
                        known: known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                    },
                known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                record,
                match r {
                    Ok(Some(t)) => Ok(Some(tokens(&t))),
                    Ok(None) => Ok(None),
                    Err(f) => Err(f.kind),
                },
            ),
            r matches Ok(Some(t)) ==> Self::ticket_on(&t) == (
                old(self).view().sid,
                old(self).view().device,
                old(self).view().number,
            ),
    ;

    /// Destroys captured graph `g` once nothing submitted here still runs (an Ok `drain` since the
    /// last submit), nor what a fault may have submitted. Once an abort began, the destroy itself
    /// waits for nothing without a limit. The graph's read-back stays in the captures, since an
    /// earlier replay entry names it, and its id is never used again. On Ok it leaves the live
    /// graphs (`graph_comms`). On an error it stays listed, since the driver may still hold it, and
    /// the handle is unusable. That is the safe side, as `end_comms` then stays refused for its
    /// communicators.
    fn destroy_graph(&mut self, g: Self::Graph) -> (r: Result<(), Fault>)
        requires
            old(self).wf(),
            old(self).view().maybe_in_flight.len() == 0 || old(self).view().settled,
            Self::graph_on(&g) == (
                old(self).view().sid,
                old(self).view().device,
                old(self).view().number,
            ),
            old(self).view().retired == old(self).view().log.len(),
        ensures
            final(self).wf(),
            same(
                old(self).view(),
                HandleView { graph_comms: old(self).view().graph_comms, ..final(self).view() },
            ),
            final(self).view().log == old(self).view().log && final(self).view().maybe_in_flight
                == old(self).view().maybe_in_flight,
            final(self).view().settled == old(self).view().settled,
            final(self).view().came == old(self).view().came && final(self).view().came_id == old(
                self,
            ).view().came_id,
            r is Ok ==> final(self).view().graph_comms == old(self).view().graph_comms.remove(
                Self::graph_id(&g),
            ) && final(self).view().usable == old(self).view().usable,
            r is Err ==> final(self).view().graph_comms == old(self).view().graph_comms
                && !final(self).view().usable,
    ;
}

/// Communicators. `BackendOpener` requires this trait. The author of a device without them does not
/// implement it: `super::eager::EagerBackend` makes a whole backend of the device, which joins
/// nothing.
pub trait DeviceCollective: DeviceStream {
    /// A communicator this device takes part in.
    type Comm;

    /// A communicator's id (the contracts' `CommId`).
    spec fn comm_id(c: &Self::Comm) -> CommId;

    /// The session, device and number of the handle that joined communicator `c` (the backend's
    /// join ensures it is its own); `end_comms` takes only its own.
    spec fn comm_on(c: &Self::Comm) -> (SessionId, DeviceId, nat);

    /// What this handle told the vendor when it joined each of its communicators. Code that opens
    /// several devices checks that each communicator is one whole group (`joined::groups_refusal`).
    fn joined_at(&self) -> (r: JoinedCommunicators)
        requires
            self.wf(),
        ensures
            r@ == self.view().joins,
    ;

    /// Ends this handle's communicators, each of `all`, once no call submitted here still runs (an
    /// Ok `drain` since the last submit, so no collective on one still runs). No live captured
    /// graph may have captured one. Every handle of the session was asked to abort before
    /// (`joined::begin_all`, which alone opens the tokens' seal), so this call only waits for what
    /// has begun, and no rank waits here for one that has not.
    ///
    /// Afterwards no handle of a group submits or gives evidence, so each takes its evidence
    /// before, and this one is not usable, whether the end succeeds or fails. The call ends every
    /// communicator, also after one that failed. `Err`: the first fault.
    fn end_comms(&mut self, all: Vec<Self::Comm>) -> (r: Result<(), Fault>)
        requires
            old(self).wf(),
            forall|k: int|
                0 <= k < all@.len() ==> Self::comm_on(&#[trigger] all@[k]) == (
                    old(self).view().sid,
                    old(self).view().device,
                    old(self).view().number,
                ),
            old(self).view().retired == old(self).view().log.len(),
            old(self).view().maybe_in_flight.len() == 0 || old(self).view().settled,
            forall|id: nat, k: int|
                #![trigger old(self).view().graph_comms.contains_key(id), all@[k]]
                old(self).view().graph_comms.contains_key(id) && 0 <= k < all@.len() ==> !old(
                    self,
                ).view().graph_comms[id].contains(Self::comm_id(&all@[k])),
        ensures
            final(self).wf(),
            kept(old(self).view(), final(self).view(), false),
    ;

    /// Begins the abort of **every** communicator of this handle, without waiting. This is the
    /// first step of every close, taken on every handle of the session before any wait or drop. It
    /// does not stop at the first one that fails, and returns that error at the end;
    /// `joined::AllAbortsBegun` rests on this sentence.
    ///
    /// An abort is the whole session's. From the moment the first abort of any communicator of the
    /// session begins, every submit is refused on every handle of the session, and no handle of it
    /// gives evidence, also one that joined no communicator. One flag goes up before any vendor's
    /// call, also when the call then gives an `Err`. On a handle that joined none this begins
    /// nothing. Evidence taken before stays good.
    ///
    /// The call shows nothing about the work, so the view keeps everything but `usable`, whether it
    /// succeeds, fails, is the second one, or the handle joined no communicator. That the device's
    /// work then ends is tested, not proved, and is only about progress.
    fn abort_comm(&mut self) -> (r: Result<(), Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).view() == (HandleView { usable: false, ..old(self).view() }),
    ;
}

/// Everything that the standard engine uses of a device, without a method of its own.
pub trait Backend: DeviceMemory + DeviceGraph + DeviceCollective + DeviceRecords {

}

impl<T: DeviceMemory + DeviceGraph + DeviceCollective + DeviceRecords> Backend for T {

}

/// A kernel whose device is the host, such as a load slice or a table builder. It reads a record's
/// inbox or a weight's bytes and writes a staging slot. The runner runs it only through
/// `coral_runtime_submission::tokens::run_host`, which records it in the host's log and returns its
/// `Done`; an upload of that slot waits on that `Done`. A start may ask it of several plans at
/// once, each on a thread of its own.
pub trait HostKernel<B: Backend>: Send + Sync + 'static {
    /// The kernel's own description of one unit: its buffers and their offsets, op row, codec,
    /// kernel id, rank and digest.
    type Unit: Send;

    /// The contract a unit runs, as the plan names it (a check at open shows `contract_of(d, plan,
    /// u)` equals it).
    spec fn contract(&self, u: Self::Unit) -> KernelContract;

    /// What is known of the unit that `unit_of` gave for a contract that means `k`. A kernel whose
    /// unit is a guess says always `true`; a kernel whose unit is the plan's own contract says that
    /// it is that contract.
    spec fn from(&self, u: Self::Unit, k: KernelContract) -> bool;

    /// The unit that a plan's contract describes, in the plan's frame `f`, if this kernel claims
    /// it. The open check (`coral_runtime_runner::host_units`) then asks `is_contract`, so a wrong
    /// guess is refused and never run. A kernel that needs what the plan verifier showed in the
    /// frame (a host copy's leaves inside its block) reads it from `f`.
    fn unit_of(&self, c: &ContractData, f: &FrameData) -> (r: Option<Self::Unit>)
        ensures
            r matches Some(u) ==> self.from(u, c.den()),
    ;

    /// Whether `c` is the plan data of `contract(u)`; true only when it is. A kernel that builds
    /// its contract compares the build with `c` whole.
    fn is_contract(&self, u: &Self::Unit, c: &ContractData) -> (r: bool)
        requires
            self.from(*u, c.den()),
        ensures
            r ==> c.den() == self.contract(*u),
    ;

    /// The unit's two buffers start at `src` and `dst` under arguments `args`.
    spec fn binds(&self, u: Self::Unit, args: Args, src: DevRange, dst: DevRange) -> bool;

    /// The host ranges unit `u` reads and writes at the record's arguments, which bind. `None` when
    /// it does not run there: a buffer without a base, an address or a length that does not fit, no
    /// byte to move, or whatever else the kernel asks of the arguments.
    fn bind(&self, u: &Self::Unit, frame: &InvocationFrame) -> (r: Option<(DevRange, DevRange)>)
        ensures
            r matches Some((src, dst)) ==> self.binds(*u, frame_args(*frame), src, dst),
    ;

    /// The body values the unit's contract claims, from its entry memory under arguments `args`
    /// (decoding an input reads its cells at the buffer bases `args` gives).
    spec fn body(&self, u: Self::Unit, sem: Sem, m0: Mem, args: Args) -> IMap<(int, int), Tensor>;

    /// The call unit `u` receives when it reads host range `src` and writes `dst`: what its entry
    /// records (the digest of the kernel's id and words, the two addresses, the bytes).
    /// `run_host_unit` records exactly this.
    spec fn sent(&self, u: Self::Unit, src: DevRange, dst: DevRange) -> Seq<Sent>;

    /// The recorded call is the contract's: with the unit's buffers at `src` and `dst` under
    /// `args`, the contract's one event has one launch, and `sent(u, src, dst)` is that launch's
    /// call at every memory: its digest, the words its slots give, its grid and its block, every
    /// word defined and fitting. The event writes one buffer, and may store to the bytes of `dst`
    /// and to no other, whatever memory it starts from.
    proof fn lemma_sent(&self, u: Self::Unit, args: Args, src: DevRange, dst: DevRange, m: Mem)
        requires
            self.binds(u, args, src, dst),
        ensures
            self.contract(u).events.len() == 1 && self.contract(u).events[0].launches.len() == 1,
            self.sent(u, src, dst).len() == 1,
            self.sent(u, src, dst)[0].code == self.contract(u).events[0].launches[0].digest,
            self.sent(u, src, dst)[0].comm == comm_at(self.contract(u).events[0].launches, 0),
            self.sent(u, src, dst)[0].words == received(
                self.contract(u).events[0].launches[0],
                args,
                m,
            ),
            slot_words_valid(self.sent(u, src, dst)[0].words),
            dims_eval(
                m,
                args,
                self.contract(u).events[0].launches[0].grid,
                self.sent(u, src, dst)[0].grid,
            ),
            dims_eval(
                m,
                args,
                self.contract(u).events[0].launches[0].block,
                self.sent(u, src, dst)[0].block,
            ),
            dst.addrs() == views_write_bytes(m, args, self.contract(u).events[0].writes),
            forall|b: BufferId, b2: BufferId| #[trigger]
                event_writes_buffer(self.contract(u).events[0], b)
                    && #[trigger] event_writes_buffer(self.contract(u).events[0], b2) ==> b == b2,
    ;

    /// What a run does: from the bytes `from` at host range `src`, the slot's bytes after.
    // verus-lint: allow(bytes): the source is host bytes, as the core memory model's Mem.bytes holds them
    spec fn runs(&self, u: Self::Unit, from: Seq<u8>, src: DevRange, after: SlotView) -> bool;

    /// What this kernel needs of the meaning of the op rows its contract names; the runner proves
    /// it from the sealed deployment.
    spec fn means(&self, u: Self::Unit, sem: Sem) -> bool;

    /// A run meets its contract: an event that read the bytes `from` at `src` (and loaded nothing
    /// else), left the slot's bytes at `dst` (and stored nothing else), with the unit's buffers at
    /// those ranges and its body values, meets `contract(u)` in the core's sense.
    // verus-lint: allow(bytes): the source is host bytes, as the core memory model's Mem.bytes holds them
    proof fn lemma_meets(
        &self,
        u: Self::Unit,
        from: Seq<u8>,
        src: DevRange,
        after: SlotView,
        sem: Sem,
        ev: UnitEvent,
    )
        requires
            self.runs(u, from, src, after),
            self.binds(u, ev.args, src, after.range),
            ev.events.len() == 1,
            holds_at(ev.events[0].m0, src@, from),
            holds_at(ev.events[0].m1, after.range@, after.bytes),
            ev.events[0].loads.subset_of(src.addrs()),
            ev.events[0].stores.subset_of(after.range.addrs()),
            same_outside(ev.events[0].m0, ev.events[0].m1, ev.events[0].stores),
            ev.body_values == self.body(u, sem, ev.events[0].m0, ev.args),
            self.means(u, sem),
        ensures
            meets(self.contract(u), sem, ev),
    ;

    /// **A run turns numbers into numbers**: an item of a unit that computes something from inputs
    /// that were numbers stored no NaN and no infinity. `lemma_meets` does not say this, since a
    /// contract excuses an item that stored one. A unit without a body, which is a copy, computes
    /// nothing.
    // verus-lint: allow(bytes): the source is host bytes, as the core memory model's Mem.bytes holds them
    proof fn lemma_numbers(
        &self,
        u: Self::Unit,
        from: Seq<u8>,
        src: DevRange,
        after: SlotView,
        sem: Sem,
        ev: UnitEvent,
        i: int,
    )
        requires
            self.runs(u, from, src, after),
            self.binds(u, ev.args, src, after.range),
            ev.events.len() == 1,
            holds_at(ev.events[0].m0, src@, from),
            holds_at(ev.events[0].m1, after.range@, after.bytes),
            ev.events[0].loads.subset_of(src.addrs()),
            ev.events[0].stores.subset_of(after.range.addrs()),
            same_outside(ev.events[0].m0, ev.events[0].m1, ev.events[0].stores),
            ev.body_values == self.body(u, sem, ev.events[0].m0, ev.args),
            self.means(u, sem),
            self.contract(u).body.len() > 0,
            0 <= i < item_count(entry(ev), ev.args, self.contract(u)),
            item_inputs(sem.codecs, entry(ev), ev.args, self.contract(u), i) is Some,
        ensures
            !output_nonfinite(sem.codecs, self.contract(u), ev, i),
    ;

    /// The physical half of a run, without the body's values (row 26): with the unit bound at `src`
    /// and its slot under `args`, its one event, from a memory `m0` where its integer precondition
    /// holds, reads inside its read views at `src`, writes exactly its write extent (the slot's
    /// range), and its integer postcondition holds at every memory that is `m0` outside the slot,
    /// holds the bytes the run left there, and holds `from` at `src` (a fill's word pairs read both
    /// ends). Each kernel proves it once; the session's proof of row 26 never names a kernel.
    // verus-lint: allow(bytes): the source is host bytes, as the core memory model's Mem.bytes holds them
    proof fn lemma_fits(
        &self,
        u: Self::Unit,
        args: Args,
        src: DevRange,
        from: Seq<u8>,
        after: SlotView,
        m0: Mem,
    )
        requires
            self.binds(u, args, src, after.range),
            self.runs(u, from, src, after),
            from.len() == src.len(),
            after.bytes.len() == after.range.len(),
        ensures
            self.contract(u).events.len() == 1,
            ints_hold(self.contract(u).events[0].int_pre, m0, args) ==> {
                &&& src.addrs().subset_of(
                    views_footprint(m0, args, self.contract(u).events[0].reads),
                )
                &&& after.range.addrs() == views_write_bytes(
                    m0,
                    args,
                    self.contract(u).events[0].writes,
                )
                &&& forall|m1: Mem|
                    same_outside(m0, m1, after.range.addrs()) && #[trigger] holds_at(
                        m1,
                        after.range@,
                        after.bytes,
                    ) && holds_at(m1, src@, from) ==> ints_hold(
                        self.contract(u).events[0].int_post,
                        m1,
                        args,
                    )
            },
    ;

    /// Runs unit `u` from the source `from` into `dst`. The source is a block of the engine's heap
    /// (a record's inbox) or a weight's bytes in the checkpoint file. It is borrowed, so nothing
    /// writes it while the unit runs. The unit fits: it binds at the source's range and the slot's
    /// range under the record's arguments `args`, so a unit that does not fit is never run, and the
    /// host's log never says that it ran. `dst` can only be filled, and only once, so `run` reads
    /// nothing of the slot's old bytes and fills no other slot; the promise on `dst.end()` says
    /// that it left the slot it was given.
    fn run(
        &self,
        b: &B,
        u: &Self::Unit,
        from: &LiveHostSlice<'_>,
        args: Ghost<Args>,
        dst: FillSlot<'_, B>,
    )
        requires
            from.range().device() == b.view().host,
            dst.now().bytes.len() == dst.now().range.len(),
            self.binds(*u, args@, from.range(), dst.now().range),
        ensures
            self.runs(*u, from@, from.range(), dst.end()),
            dst.end().device == dst.now().device && dst.end().range == dst.now().range
                && dst.end().holds is None && dst.end().on == dst.now().on,
            dst.end().bytes.len() == dst.now().bytes.len(),
    ;
}

/// **A host kernel under a library whose ops are `O` and whose number formats are `C`.** It
/// decides, from the plan's registered ops, that its unit computes what the contract's body op
/// says. A contract's views say how many bytes a unit moves but not which; the registered op says
/// which. `I` says where in `O` the ops are that the kernel computes.
pub trait HostKernelIn<B: Backend, O: OpList, C: CodecList, I>: HostKernel<B> {
    /// Unit `u` means what the op rows `ops` and the format rows `codecs` say (`means`, under the
    /// policy and the formats those rows denote).
    fn means_by(&self, u: &Self::Unit, ops: &[RegisteredSpec], codecs: &[RegisteredSpec]) -> (r:
        bool)
        ensures
            r && ids_distinct::<O>() ==> forall|sem: Sem|
                sem.policy == operator_semantics_of::<O>(ops@) && sem.codecs == codecs_of::<C>(
                    codecs@,
                ) ==> #[trigger] self.means(*u, sem),
    ;
}

} // verus!
