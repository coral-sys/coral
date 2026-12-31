//! One record on the op-by-op path: the plan's events of one record, in submission order, each
//! handed to the device or to a host by `Sides`. Every copy between a device and a host gives a
//! ticket (it holds its slot); a launch gives one when it is the record's last entry on its device
//! (enough for the record's completion, the core's `lemma_done_covers`).
//!
//! A host unit fills the staging slot that its event names (the top one) from the record's inbox
//! bytes, and the upload after it reads that slot, holding the unit's `Done`. Nothing waits on the
//! device's latest entry, so a record's host work may run while an earlier record runs on the
//! device.
//!
//! This module states what a submitted record gives: `placed`, the log and position of each event's
//! entry, every log grown by exactly the record's own entries in order (`placed_ok`); what each
//! entry says of its event (`entries_match_events`: its waits, the packed call, the upload's staged
//! bytes, the host unit's `sent`); and what the record's tickets and evidence are of
//! (`tickets_named`, `evidence_held`, `host_done_held`). `kept` keeps it over the session's list of
//! records, and `owner_order` gives from it the plan's order in one log. `submit_record` submits
//! one record and proves these statements of it, one step at a time (`submit_next`, from `loop_at`
//! to `loop_at`; a step is one event, `submit_event`, or one slice of launches replayed as one
//! entry); its loop's proof is `loop_proof`.
//!
//! - All host units of a record run on one host, the filling one (`works_fit`).
//! - The reading host is another one than the filling host: on one shared host, record k's host
//!   read after record k + 1's fill would be refused by the order of that host's log.
//! - An upload's length is its slot's, checked when it runs (`SlotLength`); a slot serves one
//!   length for its life.
use crate::runner::sides::Sides;
#[cfg(verus_keep_ghost)]
use crate::runner::graph::{
    edges_at, goes_forward, graph_of_run, run_launches, run_nodes, run_shaped, RunEvent,
};
#[cfg(verus_keep_ghost)]
use crate::runner::sides::{
    STEPS, copies_queue, tokens_before_event, lemma_before_later, lemma_before_push,
    lemma_op_before, run_log,
};
use coral_runtime_plugin::plugin::backend::{
    Backend, Fault, FaultAt, FaultKind, HostKernel, PackIn, InvocationFrame,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::HostSide;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{
    behind_copy, copy_sent, dones_of, frame_args, known_of, packs, same_handle, staged_mem,
    waits_of, DevRange, SlotView,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::held::{done_sets, dones, tokens, HoldsDone};
#[cfg(verus_keep_ghost)]
use coral_runtime_submission::tokens::{entry_dones, entry_tokens};
use coral_runtime_plugin::plugin::held::SeenEnd;
use coral_runtime_submission::tokens::Done;
use coral_spec::execution::run::EventRef;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Args, DeviceId, Mem};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::LaunchData;
#[cfg(verus_keep_ghost)]
use crate::runner::held::known_named;
#[cfg(verus_keep_ghost)]
use owner_ends::{lemma_only_a_launch_ends_an_owner, lemma_owner_ends};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::HostWorkEntry;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{
    entry_has, entry_known, entry_stream, entry_waits, launches_on, ref_lt, Know, SessionId,
    Submission, SubmitLog, Wait,
};
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::RecordedGraph;

pub use parts::{
    SubmissionProgress, HeldSets, TrackedHostCacheSlot, HostCacheSlotEvidence, Outbox,
    InvocationToSubmit, InvocationTickets, TransferSlots, StagingSlot,
};
pub use variants::{Doing, InvocationRefused, LogOwner};

pub mod between;
mod built_controls;
pub mod built_of;
pub mod comm_calls;
mod event_lemmas;
mod events;
pub mod for_path;
pub mod kept;
pub mod kept_slots;
pub mod edges_logged;
pub mod last_use;
pub mod listed;
pub mod live;
pub mod logged_all;
pub mod on_queue;
pub mod reads_planned;
mod outbox;
mod parts;
mod placed;
mod replay_controls;
pub mod replay_slice;
pub mod replay_step;
pub mod replayed;
mod owner_ends;
pub mod owner_order;
pub mod runs_at;
pub mod sent_replayed;
mod variants;
pub mod work_list;
pub mod works_given;
mod loop_lemmas;
mod submits;
pub mod loop_proof;
#[cfg(verus_keep_ghost)]
pub use kept_slots::{kept_good, kept_held, kept_one, kept_so_far};
#[cfg(verus_keep_ghost)]
use kept_slots::{kept_said, kept_same, kept_step, kept_used, lemma_kept_said, lemma_kept_start};
#[cfg(verus_keep_ghost)]
use loop_lemmas::*;
#[cfg(verus_keep_ghost)]
pub use loop_proof::*;
pub use loop_proof::SubmissionInputs;
#[cfg(verus_keep_ghost)]
use outbox::{lemma_reads_empty, lemma_reads_step};
#[cfg(verus_keep_ghost)]
use placed::{lemma_placed_empty, lemma_placed_step};
use runs_at::ReplaySlices;
#[cfg(verus_keep_ghost)]
use sent_replayed::{
    lemma_event_sent, lemma_longer_step, lemma_rest_apart, lemma_sent_kept, lemma_sent_none,
    logs_longer, replays_sent, slices_apart,
};
#[cfg(verus_keep_ghost)]
use work_list::{
    WorkList, at_place, holds_unsliced_events, in_slice, lemma_rest_entry, lemma_rest_len,
    lemma_rest_slice, lemma_slices_order,
};
#[cfg(verus_keep_ghost)]
use runs_at::{lemma_runs_fit_kept, runs_fit, RunAt};

#[cfg(verus_keep_ghost)]
use submits::{lemma_staged_drop, lemma_staged_push};

verus! {

/// One event of a record's plan: its unit, its index in the unit's contract, the log its entry goes
/// to, and what it does. A collective is one occurrence with a part on every device: one event per
/// device, same unit and local.
pub struct EventWork<'a> {
    /// The unit, in plan order.
    pub unit: u32,
    /// The event within the unit's contract.
    pub local: u32,
    /// Where its entry goes: a device's log or a host's.
    pub owner: LogOwner,
    /// What it does.
    pub work: Doing<'a>,
    /// The events of the record's plan that come before it, each by its unit and its index there
    /// (`run_order::plan_before`): a graph that holds it and one of them keeps their order.
    pub after: Ghost<ISet<(nat, nat)>>,
}

/// The occurrence event `w` of record `k` is.
pub closed spec fn occurrence(k: nat, w: EventWork) -> EventRef {
    EventRef { step: k, unit: w.unit as nat, local: w.local as nat }
}

/// The events are in submission order: from one to a later one, the occurrence is later, or the two
/// are on two different devices. Between two GPUs no order is asked: a run of one GPU's launches
/// may come whole before the other's, and one event has at most one entry on a device. So each
/// log's own events are in order, and every host event is in order against all others.
pub closed spec fn events_in_order(k: nat, ws: Seq<EventWork>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < ws.len() ==> ref_lt(
            #[trigger] occurrence(k, ws[i]),
            #[trigger] occurrence(k, ws[j]),
        ) || (ws[i].owner is Device && ws[j].owner is Device && ws[i].owner != ws[j].owner)
}

/// What `log_of`, `owner_id` and `captures_of` are for a device, for a reader outside this module:
/// its log, its id and its captured graphs are its handle's.
pub proof fn lemma_device_owner<B: Backend>(s: Sides<B>, d: usize)
    requires
        d < s.devices().len(),
    ensures
        owner_in(s, LogOwner::Device(d)),
        log_of(s, LogOwner::Device(d)) == run_log(s.devices()[d as int].view()),
        owner_id(s, LogOwner::Device(d)) == s.devices()[d as int].view().device,
        captures_of(s, LogOwner::Device(d)) == s.devices()[d as int].view().captured,
{
}

/// What `log_of`, `owner_id` and `captures_of` are for a host, for a reader outside this module:
/// its log and its id are its side's, and it captured no graph.
pub proof fn lemma_host_owner<B: Backend>(s: Sides<B>, j: usize)
    requires
        j < s.hosts().len(),
    ensures
        owner_in(s, LogOwner::Host(j)),
        log_of(s, LogOwner::Host(j)) == s.hosts()[j as int].log(),
        owner_id(s, LogOwner::Host(j)) == s.hosts()[j as int].host(),
        captures_of(s, LogOwner::Host(j)) == IMap::<nat, RecordedGraph>::empty(),
{
}

/// The log of `s` that `owner` names: a device's run log, or a host's log.
pub closed spec fn log_of<B: Backend>(s: Sides<B>, owner: LogOwner) -> SubmitLog {
    match owner {
        LogOwner::Device(d) => run_log(s.devices()[d as int].view()),
        LogOwner::Host(j) => s.hosts()[j as int].log(),
    }
}

/// `owner` is a device or a host of `s`.
pub closed spec fn owner_in<B: Backend>(s: Sides<B>, owner: LogOwner) -> bool {
    match owner {
        LogOwner::Device(d) => d < s.devices().len(),
        LogOwner::Host(j) => j < s.hosts().len(),
    }
}

/// Every log of `s` holds only occurrences before `e`.
pub closed spec fn all_before<B: Backend>(s: Sides<B>, e: EventRef) -> bool {
    &&& forall|d: int| 0 <= d < s.devices().len() ==> s.next_on_device(d, e)
    &&& forall|j: int| 0 <= j < s.hosts().len() ==> s.next_on_host(j, e)
}

/// Every event of `ws` from `i` on may come next on its own log of `s`: that log holds only earlier
/// occurrences.
pub closed spec fn ready_from<B: Backend>(s: Sides<B>, k: nat, ws: Seq<EventWork>, i: int) -> bool {
    forall|i2: int|
        i <= i2 < ws.len() ==> match (#[trigger] ws[i2]).owner {
            LogOwner::Device(d) => s.next_on_device(d as int, occurrence(k, ws[i2])),
            LogOwner::Host(j) => s.next_on_host(j as int, occurrence(k, ws[i2])),
        }
}

/// Every event of `ws` names a device or a host of `s`.
pub closed spec fn owners_in<B: Backend>(s: Sides<B>, ws: Seq<EventWork>) -> bool {
    forall|i: int| 0 <= i < ws.len() ==> owner_in(s, (#[trigger] ws[i]).owner)
}

/// One event's entry: the log that `owner` names gained exactly one entry, an `Op` of occurrence
/// `at`, and every other log of the devices and the hosts is as it was.
pub closed spec fn stepped<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    at: EventRef,
    owner: LogOwner,
) -> bool {
    let l1 = log_of(s1, owner);
    &&& s1.devices().len() == s0.devices().len() && s1.hosts().len() == s0.hosts().len()
    &&& owner_in(s0, owner)
    &&& l1 == log_of(s0, owner).push(l1.last())
    &&& l1.last() is Op && l1.last()->Op_at == at
    &&& forall|d: int|
        0 <= d < s0.devices().len() && owner != LogOwner::Device(d as usize) ==> run_log(
            (#[trigger] s1.devices()[d]).view(),
        ) == run_log(s0.devices()[d].view())
    &&& forall|j: int|
        0 <= j < s0.hosts().len() && owner != LogOwner::Host(j as usize) ==> (
        #[trigger] s1.hosts()[j]).log() == s0.hosts()[j].log()
}

/// No log moved from `s0` to `s1`: every device's run log and every host's log is as it was.
pub closed spec fn logs_kept<B: Backend>(s0: Sides<B>, s1: Sides<B>) -> bool {
    &&& s1.devices().len() == s0.devices().len() && s1.hosts().len() == s0.hosts().len()
    &&& forall|d: int|
        0 <= d < s0.devices().len() ==> run_log((#[trigger] s1.devices()[d]).view()) == run_log(
            s0.devices()[d].view(),
        )
    &&& forall|j: int|
        0 <= j < s0.hosts().len() ==> (#[trigger] s1.hosts()[j]).log() == s0.hosts()[j].log()
}

/// **An event that failed** left every log as it was, or added one `Op` of its occurrence `at` to
/// the log of `owner`: a device call that faulted after queueing leaves its entry in the run log
/// (`maybe_in_flight`), as on success.
pub closed spec fn failed_event_logged<B: Backend, T>(
    s0: Sides<B>,
    s1: Sides<B>,
    at: EventRef,
    owner: LogOwner,
    r: Result<T, InvocationRefused>,
) -> bool {
    r is Err ==> logs_kept(s0, s1) || stepped(s0, s1, at, owner)
}

/// The token sets of the end that a record's next entry holds: that of its latest host unit, or
/// before the first one the end that the record was given, if any.
pub closed spec fn seen_sets(seen: Option<SeenEnd>) -> Seq<ISet<Know>> {
    match seen {
        Some(d) => seq![d.tokens()],
        None => Seq::empty(),
    }
}

/// The token set of an outbox's last host read, if any.
pub closed spec fn box_sets(last: Option<Done>) -> Seq<ISet<Know>> {
    match last {
        Some(d) => seq![d.tokens()],
        None => Seq::empty(),
    }
}

/// The token set of a staging slot's last-upload evidence, if any.
pub closed spec fn last_sets<B: Backend>(last: Option<B::Completed>) -> Seq<ISet<Know>> {
    match last {
        Some(c) => seq![c.done().tokens()],
        None => Seq::empty(),
    }
}

/// The token sets a host unit of a record holds: those of the end that the record was given, or of
/// the unit before it, and after them the evidence that the last upload from its slot finished.
pub closed spec fn fill_sets<B: Backend>(seen: Option<SeenEnd>, last: Option<B::Completed>) -> Seq<
    ISet<Know>,
> {
    seen_sets(seen) + last_sets::<B>(last)
}

/// A call that held the sets `ts` held its slot's evidence `last`, if there is one, as the last of
/// them.
pub closed spec fn holds_last<B: Backend>(ts: Seq<ISet<Know>>, last: Option<B::Completed>) -> bool {
    last matches Some(c) ==> ts.len() >= 1 && ts.last() == c.done().tokens()
}

/// The token sets that a device entry of a record holds: those of `seen`; and of the slot on top
/// that it uses, for an upload the evidence that the last upload from it finished, for a readback
/// the `Done` of the last host read of it, and for a copy into a kept slot or out of one both of
/// the slot's (`kept_sets`).
pub closed spec fn entry_sets<B: Backend>(
    seen: Option<SeenEnd>,
    work: Doing,
    sl: TransferSlots<B>,
) -> Seq<ISet<Know>> {
    if work is Upload && sl.stage@.len() > 0 {
        seen_sets(seen) + last_sets::<B>(sl.stage@.last().last@)
    } else if work is Read && sl.reads@.len() > 0 {
        seen_sets(seen) + box_sets(sl.reads@.last().last@)
    } else if is_host_cache_copy(work) && sl.kept@.len() > 0 {
        seen_sets(seen) + kept_sets(sl.kept@.last())
    } else {
        seen_sets(seen)
    }
}

/// The bytes that a device entry of a record leaves on record as its slot's: for a copy out of a
/// kept slot those that the slot held; for any other nothing.
pub closed spec fn entry_left<B: Backend>(work: Doing, sl: TransferSlots<B>) -> Seq<u8> {
    if work is RestoreCopy && sl.kept@.len() > 0 {
        B::slot(&sl.kept@.last().slot).bytes
    } else {
        Seq::empty()
    }
}

/// The last of the first `n` places that is on log `owner`, or -1.
pub closed spec fn prev_on(placed: Seq<(LogOwner, nat)>, owner: LogOwner, n: int) -> int
    decreases n,
{
    if n <= 0 || n > placed.len() {
        -1
    } else if placed[n - 1].0 == owner {
        n - 1
    } else {
        prev_on(placed, owner, n - 1)
    }
}

/// Place `i` starts a new entry: it is the first on its log, or not the same as the place before it
/// ON THAT LOG. One entry may cover a run of a device's events, a replayed graph; an `Op` covers
/// one. Only places of one log are compared, so the count is right whatever events of other logs
/// lie between. Opaque: it names an earlier place, whose own `starts_entry` names one more.
#[verifier::opaque]
pub closed spec fn starts_entry(placed: Seq<(LogOwner, nat)>, i: int) -> bool {
    let j = prev_on(placed, placed[i].0, i);
    j < 0 || placed[i] != placed[j]
}

/// The number of entries started on log `owner` among the first `n` places of a record.
pub closed spec fn entries_started_on(placed: Seq<(LogOwner, nat)>, owner: LogOwner, n: int) -> nat
    decreases n,
{
    if n <= 0 || n > placed.len() {
        0
    } else {
        entries_started_on(placed, owner, n - 1) + if placed[n - 1].0 == owner && starts_entry(
            placed,
            n - 1,
        ) {
            1nat
        } else {
            0nat
        }
    }
}

/// Log `owner` grew from `s0` to `s1` by exactly the entries started on it among the first `n`
/// places, its old entries kept.
pub closed spec fn grew_by<B: Backend>(
    s: (Sides<B>, Sides<B>),
    owner: LogOwner,
    placed: Seq<(LogOwner, nat)>,
    n: int,
) -> bool {
    let (l0, l1) = (log_of(s.0, owner), log_of(s.1, owner));
    l1.len() == l0.len() + entries_started_on(placed, owner, n) && l1.subrange(0, l0.len() as int)
        == l0
}

/// **Where the first `n` events of record `k` went**, from `s0` to `s1`: `placed[i]` is the log (a
/// device's or a host's) and the position in it of the entry that holds event `i`'s occurrence. An
/// entry starts at its log's old length plus the entries started on that log before it; a run of
/// events in one entry (a replay) shares its place. Every log grew by exactly its own entries, in
/// order.
pub closed spec fn placed_ok<B: Backend>(
    s: (Sides<B>, Sides<B>),
    k: nat,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    n: int,
) -> bool {
    let (s0, s1) = s;
    &&& 0 <= n <= ws.len() && placed.len() == n
    &&& s1.devices().len() == s0.devices().len() && s1.hosts().len() == s0.hosts().len()
    &&& forall|d: int|
        0 <= d < s0.devices().len() ==> #[trigger] grew_by(
            s,
            LogOwner::Device(d as usize),
            placed,
            n,
        )
    &&& forall|j: int|
        0 <= j < s0.hosts().len() ==> #[trigger] grew_by(s, LogOwner::Host(j as usize), placed, n)
    &&& forall|i: int|
        0 <= i < n ==> (#[trigger] placed[i]).0 == ws[i].owner && owner_in(s0, placed[i].0) && (
        starts_entry(placed, i) ==> placed[i].1 == log_of(s0, placed[i].0).len()
            + entries_started_on(placed, placed[i].0, i)) && placed[i].1 < log_of(
            s1,
            placed[i].0,
        ).len() && entry_has(log_of(s1, placed[i].0)[placed[i].1 as int], occurrence(k, ws[i]))
}

/// `placed_ok` over `n` events places `n` of them, for a reader outside this module.
pub proof fn lemma_placed_len<B: Backend>(
    s: (Sides<B>, Sides<B>),
    k: nat,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    n: int,
)
    requires
        placed_ok(s, k, ws, placed, n),
    ensures
        0 <= n <= ws.len() && placed.len() == n,
{
}

/// `entries_match_events` speaks of one held set and one left slot an event, for a reader outside
/// this module.
pub proof fn lemma_held_len<B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    s1: Sides<B>,
    placed: Seq<(LogOwner, nat)>,
    held: (Seq<HeldSets>, SlotBytesLeft),
)
    requires
        entries_match_events(k, rec, s1, placed, held),
    ensures
        held.0.len() == placed.len() && held.1.len() == placed.len(),
{
}

/// What each event of a record left on record for its slot: a host unit the slot's bytes after its
/// run, a copy out of a kept slot the bytes that the slot held (`entry_left`), any other event
/// nothing. `get(i)` is event `i`'s bytes. Two are the same when they have one length and the same
/// bytes at every index (`lemma_left_ext`).
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost fields, erased by plain cargo"))]
pub ghost struct SlotBytesLeft {
    n: nat,
    at: spec_fn(int) -> Seq<u8>,
}

impl SlotBytesLeft {
    /// How many events.
    pub closed spec fn len(&self) -> nat {
        self.n
    }

    /// What event `i` left.
    pub closed spec fn get(&self, i: int) -> Seq<u8> {
        (self.at)(i)
    }

    /// No event yet.
    pub closed spec fn empty() -> SlotBytesLeft {
        SlotBytesLeft { n: 0, at: |i: int| Seq::<u8>::empty() }
    }

    /// One event more, which left `b`.
    pub closed spec fn push(&self, b: Seq<u8>) -> SlotBytesLeft {
        SlotBytesLeft {
            n: self.n + 1,
            at: |i: int|
                if i == self.n as int {
                    b
                } else {
                    (self.at)(i)
                },
        }
    }

    /// The empty one has no event.
    pub proof fn lemma_empty()
        ensures
            SlotBytesLeft::empty().len() == 0,
    {
    }

    /// One more: its length is one more, the new event left `b`, every other event what it left
    /// before.
    pub proof fn lemma_push(&self, b: Seq<u8>)
        ensures
            self.push(b).len() == self.len() + 1,
            self.push(b).get(self.len() as int) == b,
            forall|i: int| i != self.len() ==> #[trigger] self.push(b).get(i) == self.get(i),
    {
    }

    /// Equal length and equal bytes at every index: the same.
    pub proof fn lemma_left_ext(a: SlotBytesLeft, b: SlotBytesLeft)
        requires
            a.len() == b.len(),
            forall|i: int| #[trigger] a.get(i) == b.get(i),
        ensures
            a == b,
    {
        assert forall|i: int| #[trigger] (a.at)(i) == (b.at)(i) by {
            assert(a.get(i) == b.get(i));
        }
        assert(a.at =~= b.at);
    }
}

/// **What entry `s` of event `i` of record `rec.0` holds**, where its call held the token sets
/// `held` (of tickets, and of `Done`s): it is an entry of the event's occurrence, on the queue of
/// its kind (`queue_of`), and its waits are exactly those that the held tokens back. Its call is
/// the event's work at the record's frame:
///
/// - a launch's packed calls;
/// - an upload's copy from its slot, staging `left.get(fill)`, the bytes that its fill left there,
///   as many as the upload's range (a staging slot holds as many bytes as its range, and the upload
///   takes a slot of its range's length);
/// - a readback's copy or a copy into a kept slot, staging nothing;
/// - a copy out of a kept slot, staging `left.get(i)`, the bytes that the slot held;
/// - a host unit's kernel call: the unit binds at its source and slot under the record's arguments
///   and leaves `left.get(i)` in the slot (one value, so the upload's staged bytes are what the
///   fill's run left).
///
/// What a replay entry holds is said apart, by `replay_covers_event` (it reads the handle's
/// captures and the evidence of the whole run).
#[verifier::opaque]
pub open spec fn entry_matches_event<B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    i: int,
    who: (SessionId, DeviceId, bool),
    s: Submission,
    held: (Seq<ISet<Know>>, Seq<ISet<Know>>),
    left: SlotBytesLeft,
) -> bool {
    let w = rec.2[i];
    &&& entry_has(s, occurrence(rec.0, w)) && entry_stream(s) == Some(queue_of(who.2, w.work))
    &&& entry_waits(s) == waits_of(who.0, held.0, held.1)
    &&& entry_known(s) == known_of(held.0, held.1)
    &&& s is Op ==> match w.work {
        Doing::Launch(ls) => {
            let lds = ls@.map_values(|l: LaunchData| l.den());
            s->Op_staged is None && forall|m: Mem| #[trigger]
                packs(lds, who.1, frame_args(rec.1), m, s->Op_sent)
        },
        Doing::Upload { dst, fill } => 0 <= fill < rec.2.len() && fill < left.len()
            && match rec.2[fill as int].work {
            Doing::Host { dst: slot, .. } => s->Op_sent == seq![
                copy_sent(B::copy_code(), seq![(slot, dst)]),
            ] && s->Op_staged == Some(staged_mem(dst, left.get(fill as int))) && left.get(
                fill as int,
            ).len() == dst.len(),
            _ => false,
        },
        Doing::Read { src, dst } => s->Op_staged is None && s->Op_sent == seq![
            copy_sent(B::copy_code(), seq![(src, dst)]),
        ],
        Doing::Keep { src, dst } => s->Op_staged is None && s->Op_sent == seq![
            copy_sent(B::copy_code(), seq![(src, dst)]),
        ],
        // The slot's bytes as they are (`kept_used`): what they are is said by the copy that filled
        // it.
        Doing::RestoreCopy { src, dst } => i < left.len() && s->Op_sent == seq![
            copy_sent(B::copy_code(), seq![(src, dst)]),
        ] && s->Op_staged == Some(staged_mem(dst, left.get(i))),
        Doing::Host { unit, from, dst, .. } => unit < k.1.len() && s->Op_sent == k.0.sent(
            k.1[unit as int],
            from.range(),
            dst,
        ) && i < left.len() && k.0.binds(k.1[unit as int], frame_args(rec.1), from.range(), dst)
            && exists|sv: SlotView|
            sv.range == dst && sv.bytes == left.get(i) && #[trigger] k.0.runs(
                k.1[unit as int],
                from@,
                from.range(),
                sv,
            ),
    }
}

/// Events `first` to `first + run.len() - 1` of record `rec` are launches on one device, `dev`, and
/// `run` has each one's launches on `dev` and the calls that they are packed to at the record's
/// frame, at every memory.
#[verifier::opaque]
pub open spec fn run_of_record(
    rec: (nat, InvocationFrame, Seq<EventWork>),
    first: int,
    run: Seq<RunEvent>,
    dev: DeviceId,
) -> bool {
    &&& run_shaped(run)
    &&& 0 <= first && first + run.len() <= rec.2.len()
    &&& forall|q: int|
        0 <= q < run.len() ==> {
            let w = rec.2[first + q];
            &&& w.owner == rec.2[first].owner && w.owner is Device
            &&& w.work matches Doing::Launch(ls) && {
                let lds = ls@.map_values(|l: LaunchData| l.den());
                (#[trigger] run[q]).ix == launches_on(lds, dev) && forall|m: Mem| #[trigger]
                    packs(lds, dev, frame_args(rec.1), m, run[q].calls)
            }
        }
}

/// **`before`, an order of the `n` events of `ws` from `first` on, has every pair that the plan
/// has** (`EventWork::after`): of an earlier and a later one of them, if the plan puts the one
/// before the other, whatever way its order goes, also over an event of another GPU.
// verus-lint: allow(no-new-open-spec): opaque: one quantifier over the slice; the engine's proof reveals it to say it of a plan
#[verifier::opaque]
pub open spec fn keeps_after(
    ws: Seq<EventWork>,
    first: int,
    n: nat,
    before: ISet<(int, int)>,
) -> bool {
    forall|a: int, b: int|
        0 <= a < b < n && ws[first + b].after@.contains(
            (ws[first + a].unit as nat, ws[first + a].local as nat),
        ) ==> #[trigger] before.contains((a, b))
}

/// The occurrences of the `n` events of record `rec` from `first` on.
pub closed spec fn run_refs(rec: (nat, InvocationFrame, Seq<EventWork>), first: int, n: nat) -> Seq<
    EventRef,
> {
    Seq::new(n, |q: int| occurrence(rec.0, rec.2[first + q]))
}

/// **What a replay entry `s` holds of event `i`**: it replays a run of the record's launch events
/// that `i` is one of.
///
/// - Its launches are the run's under the record's own occurrences, in order, node by node, and it
///   claims the order that its graph keeps, which has every pair that the record's plan has
///   (`keeps_after`). `record/replayed.rs` says what such an entry lists.
/// - Its graph is one that the device's handle captured (`caps`), recorded as the calls of THIS run
///   in that order. So the entry equals its graph as captured (`lemma_replay_matches`).
/// - Every event of the run holds the evidence of the first (`held`), since the entry has one set
///   of waits. An event that needs more ends the run before it.
#[verifier::opaque]
pub open spec fn replay_covers_event(
    rec: (nat, InvocationFrame, Seq<EventWork>),
    i: int,
    dev: DeviceId,
    s: Submission,
    caps: IMap<nat, RecordedGraph>,
    held: Seq<HeldSets>,
) -> bool {
    exists|fr: (int, Seq<RunEvent>, ISet<(int, int)>)|
        run_of_record(rec, fr.0, fr.1, dev) && fr.0 <= i < fr.0 + fr.1.len()
            && #[trigger] replay_of(rec, fr, s, caps, held)
}

/// `replay_covers_event` of one run: the events from `fr.0` on, `fr.1` their launches and calls,
/// `fr.2` the order that the graph keeps of them.
#[verifier::opaque]
pub open spec fn replay_of(
    rec: (nat, InvocationFrame, Seq<EventWork>),
    fr: (int, Seq<RunEvent>, ISet<(int, int)>),
    s: Submission,
    caps: IMap<nat, RecordedGraph>,
    held: Seq<HeldSets>,
) -> bool {
    let (first, run, before) = fr;
    let at = run_refs(rec, first, run.len());
    &&& s is Replay
    &&& s->Replay_launches == run_launches(at, run, run.len() as int)
    &&& s->Replay_node_of == run_nodes(s->Replay_launches.len())
    &&& s->Replay_edges == edges_at(at, before)
    &&& goes_forward(before, run.len()) && keeps_after(rec.2, first, run.len(), before)
    &&& caps.contains_key(s->Replay_graph) && graph_of_run(caps[s->Replay_graph], run, before)
    &&& first + run.len() <= held.len()
    &&& forall|q: int| first <= q < first + run.len() ==> #[trigger] held[q] == held[first]
}

/// Every graph of `c0` is in `c1`, read back the same (a capture only adds).
#[verifier::opaque]
pub open spec fn caps_grew(c0: IMap<nat, RecordedGraph>, c1: IMap<nat, RecordedGraph>) -> bool {
    forall|g: nat| #[trigger] c0.contains_key(g) ==> c1.contains_key(g) && c1[g] == c0[g]
}

/// The graphs that the handle of device `owner` captured, as the backend recorded them. A host has
/// none.
pub closed spec fn captures_of<B: Backend>(s: Sides<B>, owner: LogOwner) -> IMap<
    nat,
    RecordedGraph,
> {
    match owner {
        LogOwner::Device(d) => s.devices()[d as int].view().captured,
        LogOwner::Host(_) => IMap::empty(),
    }
}

/// The number of events before `i` on device `d` whose work satisfies `upload` (uploads when true,
/// readbacks when false).
pub closed spec fn transfers_on_device_before(
    ws: Seq<EventWork>,
    d: usize,
    i: int,
    upload: bool,
) -> nat
    decreases i,
{
    if i <= 0 || i > ws.len() {
        0
    } else {
        transfers_on_device_before(ws, d, i - 1, upload) + if ws[i - 1].owner == LogOwner::Device(d)
            && (if upload {
            ws[i - 1].work is Upload
        } else {
            ws[i - 1].work is Read
        }) {
            1nat
        } else {
            0nat
        }
    }
}

/// **The slots' evidence is held**: over the slots the record was given, the `k`-th upload of a
/// device uses the staging slot `k` from the top, which is its fill's slot, and it and its fill
/// hold that slot's last-upload evidence when there is one; the `k`-th readback uses the outbox `k`
/// from the top, the range it names, and holds its last host read's `Done` when there is one.
pub closed spec fn evidence_held<B: Backend>(
    slots: Seq<TransferSlots<B>>,
    ws: Seq<EventWork>,
    held: Seq<(Seq<ISet<Know>>, Seq<ISet<Know>>)>,
) -> bool {
    forall|i: int| 0 <= i < held.len() ==> #[trigger] event_holds_evidence(slots, ws, held, i)
}

/// Every placed event's entry says what event `i` holds (`entry_matches_event`, and
/// `replay_covers_event` when it is a replay), with the token sets `held.0[i]` its call held and
/// `held.1`, what each event left in its slot.
pub closed spec fn entries_match_events<B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    s1: Sides<B>,
    placed: Seq<(LogOwner, nat)>,
    held: (Seq<(Seq<ISet<Know>>, Seq<ISet<Know>>)>, SlotBytesLeft),
) -> bool {
    &&& held.0.len() == placed.len() && held.1.len() == placed.len()
    &&& forall|i: int|
        0 <= i < placed.len() ==> entry_matches_event(
            k,
            rec,
            i,
            (s1.sid(), owner_id(s1, rec.2[i].owner), s1.uses_copy_stream()),
            log_of(s1, (#[trigger] placed[i]).0)[placed[i].1 as int],
            held.0[i],
            held.1,
        ) && (log_of(s1, placed[i].0)[placed[i].1 as int] is Replay ==> replay_covers_event(
            rec,
            i,
            owner_id(s1, rec.2[i].owner),
            log_of(s1, placed[i].0)[placed[i].1 as int],
            captures_of(s1, placed[i].0),
            held.0,
        ))
}

/// The device id of a device or a host of `s`.
pub closed spec fn owner_id<B: Backend>(s: Sides<B>, owner: LogOwner) -> DeviceId {
    match owner {
        LogOwner::Device(d) => s.devices()[d as int].view().device,
        LogOwner::Host(j) => s.hosts()[j as int].host(),
    }
}

/// What `owner_id` and `occurrence` are, for readers outside this module.
pub proof fn lemma_item_parts<B: Backend>(s: Sides<B>, k: nat, w: EventWork)
    ensures
        owner_id(s, w.owner) == match w.owner {
            LogOwner::Device(d) => s.devices()[d as int].view().device,
            LogOwner::Host(j) => s.hosts()[j as int].host(),
        },
        occurrence(k, w) == (EventRef { step: k, unit: w.unit as nat, local: w.local as nat }),
{
}

/// The tickets `ts` are those of events `ats` of the record, one each: event `ats[j]` is a device
/// event, and the tokens of `ts[j]` are the `Submitted` tokens of the entry at its place.
pub closed spec fn tickets_named<B: Backend>(
    s1: Sides<B>,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    ts: Seq<B::Ticket>,
    ats: Seq<nat>,
) -> bool {
    &&& ts.len() == ats.len()
    &&& forall|j: int|
        #![trigger ts[j]]
        #![trigger ats[j]]
        0 <= j < ts.len() ==> {
            let i = ats[j] as int;
            &&& i < placed.len()
            &&& ws[i].owner matches LogOwner::Device(d) && d < s1.devices().len() && tokens(&ts[j])
                == entry_tokens(
                s1.sid(),
                s1.devices()[d as int].view().device,
                log_of(s1, ws[i].owner)[placed[i].1 as int],
            ) && B::ticket_on(&ts[j]) == (
                s1.sid(),
                s1.devices()[d as int].view().device,
                s1.devices()[d as int].view().number,
            )
        }
}

/// The tickets of a record's uploads are of upload events, those of its readbacks of readback
/// events, and each of its last tickets is of the last event of its device in the record, on that
/// device.
pub closed spec fn tickets_kinds<B: Backend>(
    ws: Seq<EventWork>,
    lasts: Seq<(usize, B::Ticket)>,
    ats: (Seq<nat>, Seq<nat>, Seq<nat>),
) -> bool {
    &&& forall|j: int| 0 <= j < ats.1.len() ==> ((#[trigger] ws[ats.1[j] as int]).work is Upload)
    &&& forall|j: int| 0 <= j < ats.2.len() ==> (#[trigger] ws[ats.2[j] as int]).work is Read
    &&& lasts.len() == ats.0.len()
    &&& forall|j: int|
        0 <= j < lasts.len() ==> (#[trigger] ws[ats.0[j] as int]).owner == LogOwner::Device(
            lasts[j].0,
        ) && forall|i2: int|
            #![trigger ws[i2]]
            ats.0[j] < i2 < ws.len() ==> ws[i2].owner != ws[ats.0[j] as int].owner
}

/// **A device event holds the filling host's latest `Done`**: for every device event `i` after a
/// host unit of the record, the token sets that its call held include the `Done` of the latest host
/// unit before it, or of a later entry of that host's log.
pub closed spec fn host_done_held<B: Backend>(
    s1: Sides<B>,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    held: Seq<(Seq<ISet<Know>>, Seq<ISet<Know>>)>,
) -> bool {
    forall|i: int, j: int|
        #![trigger held[i], ws[j]]
        0 <= j < i < held.len() && ws[i].owner is Device && ws[j].work is Host && (forall|j2: int|
            j < j2 < i ==> !(#[trigger] ws[j2].work is Host)) ==> exists|t: int, n: int|
            #![trigger held[i].1[t], log_of(s1, ws[j].owner)[n]]
            0 <= t < held[i].1.len() && placed[j].1 <= n < log_of(s1, ws[j].owner).len()
                && held[i].1[t] == entry_dones(
                s1.sid(),
                owner_id(s1, ws[j].owner),
                log_of(s1, ws[j].owner)[n],
            )
}

/// The outbox ranges the readbacks among the first `n` events of `ws` name, in order.
pub closed spec fn outboxes(ws: Seq<EventWork>, n: int) -> Seq<DevRange>
    decreases n,
{
    if n <= 0 || n > ws.len() {
        Seq::empty()
    } else {
        match ws[n - 1].work {
            Doing::Read { dst, .. } => outboxes(ws, n - 1).push(dst),
            _ => outboxes(ws, n - 1),
        }
    }
}

/// The tickets `reads` hold slots at the ranges `boxes`, one each, in order.
pub closed spec fn readback_tickets_at<B: Backend>(
    reads: Seq<B::Ticket>,
    boxes: Seq<DevRange>,
) -> bool {
    &&& reads.len() == boxes.len()
    &&& forall|j: int|
        0 <= j < reads.len() ==> (#[trigger] B::ticket_slot(&reads[j]) matches Some(v) && v.range
            == boxes[j])
}

/// What event `w` did to the readback tickets: a readback added one, holding the slot at the range
/// it names; any other event added none.
pub closed spec fn reads_step<B: Backend>(
    r0: Seq<B::Ticket>,
    r1: Seq<B::Ticket>,
    w: EventWork,
) -> bool {
    match w.work {
        Doing::Read { dst, .. } => {
            &&& r1 == r0.push(r1.last())
            &&& B::ticket_slot(&r1.last()) matches Some(v) && v.range == dst
        },
        _ => r1 == r0,
    }
}

/// Every outbox of `bs` was made by the handle `dev` (its device and number) of session `sid` and
/// lies in the memory of one of the hosts `owners`, and the evidence that it carries is of that
/// session. Its bytes are what a readback stores, whatever their length. None is a slot for one
/// copy.
pub closed spec fn outboxes_fit_handle<B: Backend>(
    bs: Seq<Outbox<B>>,
    dev: (DeviceId, nat),
    owners: ISet<DeviceId>,
    sid: SessionId,
) -> bool {
    forall|j: int|
        0 <= j < bs.len() ==> (#[trigger] B::slot(&bs[j].slot)).device == dev.0 && owners.contains(
            B::slot(&bs[j].slot).range.device(),
        ) && B::slot(&bs[j].slot).on == (sid, dev.0, dev.1) && !B::slot(&bs[j].slot).one_copy && (
        bs[j].last@ matches Some(e) ==> e.sid() == sid)
}

/// Every staging slot of `st` was made by the handle `dev` (its device and number) of session
/// `sid`, lies in host `host`'s memory and holds as many bytes as its range, and the evidence it
/// carries is of that session.
pub closed spec fn staged_for<B: Backend>(
    st: Seq<StagingSlot<B>>,
    dev: (DeviceId, nat),
    host: DeviceId,
    sid: SessionId,
) -> bool {
    forall|j: int|
        0 <= j < st.len() ==> (#[trigger] B::slot(&st[j].slot)).device == dev.0 && B::slot(
            &st[j].slot,
        ).range.device() == host && B::slot(&st[j].slot).bytes.len() == B::slot(
            &st[j].slot,
        ).range.len() && B::slot(&st[j].slot).on == (sid, dev.0, dev.1) && (
        st[j].last@ matches Some(c) ==> c.done().sid() == sid)
}

/// Every event of `ws` fits the sides `s`. All host units are on one host, the filling one. A
/// device event names a device and writes or reads that device. An upload reads the slot that its
/// fill left (`fill_ok`); a readback and a copy into a kept slot or out of one have as many bytes
/// at their source as at their destination. A host unit names one of `n` units and the home host of
/// the device whose staging slot it fills, and reads bytes named by an equal range of that host.
pub closed spec fn works_fit<B: Backend>(ws: Seq<EventWork>, n: nat, s: Sides<B>) -> bool {
    &&& forall|i1: int, i2: int|
        0 <= i1 < ws.len() && 0 <= i2 < ws.len() && (#[trigger] ws[i1]).work is Host && (
        #[trigger] ws[i2]).work is Host ==> ws[i1].owner == ws[i2].owner
    &&& forall|i: int|
        0 <= i < ws.len() ==> match (#[trigger] ws[i]).work {
            Doing::Host { dev, unit, from, .. } => ws[i].owner matches LogOwner::Host(j) && j
                < s.hosts().len() && dev < s.devices().len() && s.hosts()[j as int].host()
                == s.devices()[dev as int].view().host && unit < n && from.sid() == s.sid()
                && from.range().device() == s.devices()[dev as int].view().host,
            _ => ws[i].owner matches LogOwner::Device(d) && d < s.devices().len()
                && match ws[i].work {
                Doing::Upload { dst, fill } => dst.device() == s.devices()[d as int].view().device
                    && fill_ok(ws, i, d, fill as int),
                Doing::Read { src, dst } => src.device() == s.devices()[d as int].view().device
                    && dst.len() == src.len(),
                Doing::Keep { src, dst } => src.device() == s.devices()[d as int].view().device
                    && dst.len() == src.len(),
                Doing::RestoreCopy { src, dst } => dst.device()
                    == s.devices()[d as int].view().device && dst.len() == src.len(),
                _ => true,
            },
        }
}

/// Upload event `i` on device `d` reads the slot that event `fill` filled: an earlier host unit for
/// device `d`, of the same length, with no other fill for device `d` and no other upload on it
/// between them (so the slot on top at the upload is the one the fill left).
pub closed spec fn fill_ok(ws: Seq<EventWork>, i: int, d: usize, fill: int) -> bool {
    &&& 0 <= fill < i
    &&& ws[i].work matches Doing::Upload { dst, .. } && ws[fill].work matches Doing::Host {
        dev,
        dst: slot,
        ..
    } && dev == d && slot.len() == dst.len()
    &&& forall|j: int|
        fill < j < i ==> !(#[trigger] ws[j].work matches Doing::Host { dev, .. } && dev == d) && !(
        ws[j].owner == LogOwner::Device(d) && ws[j].work is Upload)
}

/// Every host unit of `ws` binds under the record's arguments: its source range and its slot's
/// range are the buffers its unit names (what the check of host units at open gives for the plan).
pub closed spec fn hosts_bind<B: Backend, K: HostKernel<B>>(
    k: K,
    units: Seq<K::Unit>,
    ws: Seq<EventWork>,
    args: Args,
) -> bool {
    forall|i: int|
        0 <= i < ws.len() ==> match (#[trigger] ws[i]).work {
            Doing::Host { unit, from, dst, .. } => unit < units.len() ==> k.binds(
                units[unit as int],
                args,
                from.range(),
                dst,
            ),
            _ => true,
        }
}

/// Each device's slots fit it: its staging slots are on its home host, each holding as many bytes
/// as its range; its outboxes are on a host that it serves; the evidence that they carry is of the
/// session.
#[verifier::opaque]
pub closed spec fn slots_fit<B: Backend>(slots: Seq<TransferSlots<B>>, s: Sides<B>) -> bool {
    &&& slots.len() == s.devices().len()
    &&& forall|d: int|
        0 <= d < slots.len() ==> {
            let v = s.devices()[d].view();
            &&& staged_for::<B>((#[trigger] slots[d]).stage@, (v.device, v.number), v.host, s.sid())
            &&& outboxes_fit_handle::<B>(slots[d].reads@, (v.device, v.number), v.hosts, s.sid())
        }
}

/// The evidence every staging slot and every outbox of `slots` carries names only occurrences
/// before `e`.
#[verifier::opaque]
pub closed spec fn lasts_before<B: Backend>(slots: Seq<TransferSlots<B>>, e: EventRef) -> bool {
    &&& forall|d: int, j: int|
        0 <= d < slots.len() && 0 <= j < slots[d].stage@.len() ==> tokens_before_event(
            last_sets::<B>((#[trigger] slots[d].stage@[j]).last@),
            e,
        )
    &&& forall|d: int, j: int|
        0 <= d < slots.len() && 0 <= j < slots[d].reads@.len() ==> tokens_before_event(
            box_sets((#[trigger] slots[d].reads@[j]).last@),
            e,
        )
}

/// The two states of the path have the same devices and hosts: the same handles by device, hosts
/// and session, the same hosts, and one arena as the session's memory.
pub closed spec fn same_owners<B: Backend>(s0: Sides<B>, s1: Sides<B>) -> bool {
    &&& s1.sid() == s0.sid() && s1.arena() == s0.arena()
    &&& s1.devices().len() == s0.devices().len() && s1.hosts().len() == s0.hosts().len()
    &&& forall|d: int|
        0 <= d < s0.devices().len() ==> same_handle(
            (#[trigger] s0.devices()[d]).view(),
            s1.devices()[d].view(),
        )
    &&& forall|j: int|
        0 <= j < s0.hosts().len() ==> (#[trigger] s1.hosts()[j]).host() == s0.hosts()[j].host()
}

/// What every event promises: the devices and hosts stay the same, the slots still fit, and when
/// nothing was queued every log is as it was.
pub closed spec fn event_kept<B: Backend>(
    sides: (Sides<B>, Sides<B>),
    slots: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    first: bool,
    r: Result<(), InvocationRefused>,
) -> bool {
    let (s0, s1, sl0, sl1) = (sides.0, sides.1, slots.0, slots.1);
    &&& s1.inv()
    &&& same_owners(s0, s1)
    &&& slots_fit::<B>(sl1, s1)
    &&& r matches Err(InvocationRefused::NothingQueued(_)) ==> first && (forall|d: int|
        0 <= d < s0.devices().len() ==> run_log((#[trigger] s1.devices()[d]).view()) == run_log(
            s0.devices()[d].view(),
        )) && forall|j: int|
        0 <= j < s0.hosts().len() ==> (#[trigger] s1.hosts()[j]).log() == s0.hosts()[j].log()
}

/// A fault of the call on device `d` at position `i` of a record, as the record's error.
fn record_error(f: Fault, d: usize, i: usize) -> (e: InvocationRefused)
    ensures
        e matches InvocationRefused::NothingQueued(_) ==> i == 0 && f.kind is NotEnqueued,
{
    match f.kind {
        FaultKind::NotEnqueued if i == 0 => InvocationRefused::NothingQueued(
            Some(FaultAt { device: d, fault: f }),
        ),
        _ => InvocationRefused::Faulted(FaultAt { device: d, fault: f }),
    }
}

/// No slot left for event `i`: nothing queued if it is the record's first event, else the record is
/// incomplete.
fn no_slot(i: usize) -> (e: InvocationRefused)
    ensures
        e matches InvocationRefused::NothingQueued(_) ==> i == 0,
{
    if i == 0 {
        InvocationRefused::NothingQueued(None)
    } else {
        InvocationRefused::OutOfSlots
    }
}

/// Every token set of `ss` is named in the logs of `s`: each token's entry is there, holding the
/// occurrences the set names with it (what the appending calls of `Sides` ask of the evidence they
/// hold).
pub closed spec fn sets_named<B: Backend>(s: Sides<B>, ss: Seq<ISet<Know>>) -> bool {
    forall|i: int| 0 <= i < ss.len() ==> known_named(s.logs(), s.sid(), #[trigger] ss[i])
}

/// The evidence every staging slot and every outbox of `sl` carries is named in the logs of `s`.
pub closed spec fn slot_named<B: Backend>(s: Sides<B>, sl: TransferSlots<B>) -> bool {
    &&& forall|j: int|
        0 <= j < sl.stage@.len() ==> sets_named(s, last_sets::<B>((#[trigger] sl.stage@[j]).last@))
    &&& forall|j: int|
        0 <= j < sl.reads@.len() ==> sets_named(s, box_sets((#[trigger] sl.reads@[j]).last@))
}

/// The evidence the slots of every device carry is named in the logs of `s`.
#[verifier::opaque]
pub closed spec fn slots_named<B: Backend>(s: Sides<B>, slots: Seq<TransferSlots<B>>) -> bool {
    forall|d: int| 0 <= d < slots.len() ==> slot_named(s, #[trigger] slots[d])
}

/// What host event `i` of record `rec.0` (events `rec.1`) on host `owner` did, from path `s.0`,
/// slots `sl.0` and carry `c.0` to `s.1`, `sl.1` and `c.1`. It keeps the common promise of an event
/// (`event_kept`), and on a refusal no log moved. The evidence of the slots left is named and lies
/// before the record's first occurrence. The readback tickets, the places and the devices are as
/// they were. On success the host's log gained the event's `Op`, and the new latest host unit's
/// `Done` is of the session and may be held by every later occurrence.
#[verifier::opaque]
pub closed spec fn host_post<B: Backend>(
    s: (Sides<B>, Sides<B>),
    rec: (nat, Seq<EventWork>),
    i: int,
    owner: usize,
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    r: Result<(), InvocationRefused>,
) -> bool {
    let at = occurrence(rec.0, rec.1[i]);
    &&& event_kept(s, sl, i == 0, r)
    &&& failed_event_logged(s.0, s.1, at, LogOwner::Host(owner), r)
    &&& r is Err ==> logs_kept(s.0, s.1)
    &&& lasts_before::<B>(sl.1, record_start(rec.0))
    &&& slots_named(s.1, sl.1)
    &&& c.1.out.reads == c.0.out.reads && c.1.out.placed == c.0.out.placed
    &&& s.1.devices() == s.0.devices()
    &&& r is Ok ==> s.1.live() && stepped(s.0, s.1, at, LogOwner::Host(owner)) && (
    c.1.out.seen@ matches Some(dn) ==> dn.sid() == s.0.sid()) && forall|e: EventRef|
        ref_lt(at, e) ==> #[trigger] s.1.carry_ok(&c.1, e)
}

/// What device event `i` of record `rec.0` (events `rec.1`) on device `d` asks of path `s`, slots
/// `sl` and carry `c`: the event is on the device, is no host unit, fits the device and may come
/// next on its log; the session is live; the slots fit, and their evidence is named and lies before
/// the record's first occurrence, which is not after the event's; the event may hold the end that
/// the carry has.
#[verifier::opaque]
pub closed spec fn device_pre<B: Backend>(
    s: Sides<B>,
    rec: (nat, Seq<EventWork>),
    i: int,
    d: usize,
    sl: Seq<TransferSlots<B>>,
    c: SubmissionProgress<B>,
) -> bool {
    let at = occurrence(rec.0, rec.1[i]);
    &&& s.inv() && 0 <= i < rec.1.len()
    &&& record_start(rec.0) == at || ref_lt(record_start(rec.0), at)
    &&& events::device_work_fits::<B>(rec.1[i].work, d, s, sl)
    &&& rec.1[i].owner == LogOwner::Device(d) && !(rec.1[i].work is Host)
    &&& s.next_on_device(d as int, at) && s.live()
    &&& slots_fit::<B>(sl, s) && slots_named(s, sl) && lasts_before::<B>(sl, record_start(rec.0))
    &&& s.carry_ok(&c, at)
    &&& c.out.held@.len() == i && c.out.left@.len() == i
    &&& rec.1[i].work matches Doing::Upload { fill, .. } ==> fill < c.out.left@.len()
        && sl[d as int].stage@.len() > 0 && (rec.1[fill as int].work matches Doing::Host {
        dst: slot,
        ..
    } && B::slot(&sl[d as int].stage@.last().slot).range == slot) && B::slot(
        &sl[d as int].stage@.last().slot,
    ).bytes == c.out.left@.get(fill as int)
}

/// What device event `i` of record `rec.0` (events `rec.1`) on device `d` did, from path `s.0`,
/// slots `sl.0` and carry `c.0` to `s.1`, `sl.1` and `c.1`. It keeps the common promise of an event
/// (`event_kept`), and its log is as it was or grew by its `Op`. The evidence of the slots left is
/// named and lies before the record's first occurrence. The end that the carry has is kept, and
/// every occurrence that could hold it still can. The other devices and the hosts are as they were.
/// On success the session is live, a readback added its ticket, and the log gained the entry. An
/// entry that was made holds the carry's end and the evidence of its slot.
#[verifier::opaque]
pub closed spec fn device_post<B: Backend>(
    s: (Sides<B>, Sides<B>),
    rec: (nat, Seq<EventWork>),
    i: int,
    d: usize,
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    r: Result<(), InvocationRefused>,
) -> bool {
    let at = occurrence(rec.0, rec.1[i]);
    &&& event_kept(s, sl, i == 0, r)
    &&& failed_event_logged(s.0, s.1, at, LogOwner::Device(d), r)
    &&& lasts_before::<B>(sl.1, record_start(rec.0))
    &&& slots_named(s.1, sl.1)
    &&& c.1.out.seen == c.0.out.seen && c.1.out.placed == c.0.out.placed
    &&& s.1.hosts() == s.0.hosts()
    &&& forall|d2: int|
        0 <= d2 < s.0.devices().len() && d2 != d ==> #[trigger] s.1.devices()[d2]
            == s.0.devices()[d2]
    &&& forall|e: EventRef| s.0.carry_ok(&c.0, e) ==> #[trigger] s.1.carry_ok(&c.1, e)
    &&& r is Ok ==> s.1.live() && reads_step::<B>(c.0.out.reads@, c.1.out.reads@, rec.1[i])
        && stepped(s.0, s.1, at, LogOwner::Device(d))
    &&& run_log(s.1.devices()[d as int].view()) != run_log(s.0.devices()[d as int].view())
        ==> run_log(s.1.devices()[d as int].view()).last()->Op_waits == waits_of(
        s.0.sid(),
        Seq::<ISet<Know>>::empty(),
        entry_sets::<B>(c.0.out.seen@, rec.1[i].work, sl.0[d as int]),
    )
}

/// What device event `id.0` of record `rec` on device `id.1` adds to what the record holds, from
/// carry `c.0` to `c.1` over slots `sl0`: the token sets that its call held (the end that the carry
/// has, and the evidence of the event's slot) and the bytes that it leaves on record
/// (`entry_left`). When its entry was made, that entry says what the event holds, whatever the host
/// kernel. The pair is pushed whether the event succeeded or not (a refused host event leaves the
/// carry as it was), so after a device event's refusal held and left have one more element than
/// there are events before it.
#[verifier::opaque]
pub closed spec fn device_event_carried<B: Backend, K: HostKernel<B>>(
    s: (Sides<B>, Sides<B>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    id: (int, usize),
    sl0: Seq<TransferSlots<B>>,
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
) -> bool {
    let d = id.1 as int;
    let h = (Seq::<ISet<Know>>::empty(), entry_sets::<B>(c.0.out.seen@, rec.2[id.0].work, sl0[d]));
    &&& c.1.out.held@ == c.0.out.held@.push(h) && c.1.out.left@ == c.0.out.left@.push(
        entry_left::<B>(rec.2[id.0].work, sl0[d]),
    )
    &&& run_log(s.1.devices()[d].view()) != run_log(s.0.devices()[d].view()) ==> forall|
        kk: (K, Seq<K::Unit>),
    | #[trigger]
        entry_matches_event(
            kk,
            rec,
            id.0,
            (s.0.sid(), s.0.devices()[d].view().device, s.0.uses_copy_stream()),
            run_log(s.1.devices()[d].view()).last(),
            h,
            c.1.out.left@,
        )
}

/// Event `i` of `ws` is the last one on its device or host.
pub closed spec fn last_on_owner(ws: Seq<EventWork>, i: int) -> bool {
    forall|i2: int| i < i2 < ws.len() ==> (#[trigger] ws[i2]).owner != ws[i].owner
}

/// The tickets that device event `id.0` of record `rec` on device `id.1` adds (`id.2`: it is the
/// last event on its device). A launch that is the last on its device adds one to `lasts`; an
/// upload one to `uploads`, holding the top staging slot that it took; a readback one to `reads`,
/// holding its outbox, which holds what this occurrence brings. Each goes with its event's index in
/// `ticket_events`, and its tokens are its entry's. A refused event adds none.
#[verifier::opaque]
pub closed spec fn device_tickets<B: Backend>(
    s: (Sides<B>, Sides<B>),
    rec: (nat, Seq<EventWork>),
    id: (int, usize, bool),
    sl0: Seq<TransferSlots<B>>,
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    r: Result<(), InvocationRefused>,
) -> bool {
    let w = rec.1[id.0];
    let d = id.1 as int;
    let dev = s.0.devices()[d].view().device;
    let num = s.0.devices()[d].view().number;
    let e1 = run_log(s.1.devices()[d].view()).last();
    let a0 = c.0.out.ticket_events@;
    let a1 = c.1.out.ticket_events@;
    let l0 = c.0.out.lasts@;
    let l1 = c.1.out.lasts@;
    let u0 = c.0.out.uploads@;
    let u1 = c.1.out.uploads@;
    let r0 = c.0.out.reads@;
    let r1 = c.1.out.reads@;
    &&& if r is Ok && id.2 && w.work is Launch {
        l1 == l0.push(l1.last()) && l1.last().0 == id.1 && tokens(&l1.last().1) == entry_tokens(
            s.0.sid(),
            dev,
            e1,
        ) && B::ticket_on(&l1.last().1) == (s.0.sid(), dev, num) && a1.0 == a0.0.push(id.0 as nat)
    } else {
        l1 == l0 && a1.0 == a0.0
    }
    &&& if r is Ok && (w.work is Upload) {
        u1 == u0.push(u1.last()) && tokens(&u1.last()) == entry_tokens(s.0.sid(), dev, e1)
            && B::ticket_on(&u1.last()) == (s.0.sid(), dev, num) && a1.1 == a0.1.push(id.0 as nat)
            && (w.work is Upload ==> (B::ticket_slot(&u1.last()) matches Some(v) && behind_copy(
            B::slot(&sl0[d].stage@.last().slot),
            v,
        )))
    } else {
        u1 == u0 && a1.1 == a0.1
    }
    &&& if r is Ok && w.work is Read {
        r1 == r0.push(r1.last()) && tokens(&r1.last()) == entry_tokens(s.0.sid(), dev, e1)
            && B::ticket_on(&r1.last()) == (s.0.sid(), dev, num) && a1.2 == a0.2.push(id.0 as nat)
            && (B::ticket_slot(&r1.last()) matches Some(v) && v.device == dev && v.on == (
            s.0.sid(),
            dev,
            num,
        ) && v.range == w.work->Read_dst && v.holds == Some(occurrence(rec.0, w)) && !v.one_copy)
    } else {
        r1 == r0 && a1.2 == a0.2
    }
}

/// What host event `ir.0` of record `rec` on host `ir.1` adds when it ran, from slots `sl.0` and
/// carry `c.0` to `sl.1` and `c.1`: the token sets that its call held (the end that the carry had,
/// and its slot's evidence) and the bytes that it left in its slot. Its entry says what the event
/// holds under kernel `k`. The slot that it filled is back on top of its device's staging slots, at
/// the event's range, with the same evidence. The new latest `Done` is its entry's. Its host's list
/// of what ran gained the unit (source, bytes read, slot, bytes left). The tickets are as they
/// were.
#[verifier::opaque]
pub closed spec fn host_event_carried<B: Backend, K: HostKernel<B>>(
    s: (Sides<B>, Sides<B>),
    k: (K, Seq<K::Unit>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    ir: (int, usize),
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
) -> bool {
    let w = rec.2[ir.0];
    let dev = w.work->Host_dev as int;
    let top0 = sl.0[dev].stage@.last();
    let top1 = sl.1[dev].stage@.last();
    let h = (Seq::<ISet<Know>>::empty(), fill_sets::<B>(c.0.out.seen@, top0.last@));
    let host = s.0.hosts()[ir.1 as int].host();
    let entry = s.1.hosts()[ir.1 as int].log().last();
    &&& w.work is Host && dev < sl.0.len() && dev < sl.1.len() && sl.0[dev].stage@.len() > 0
    &&& sl.1[dev].stage@.len() == sl.0[dev].stage@.len() && B::slot(&top1.slot).range
        == w.work->Host_dst && top1.last == top0.last
    &&& c.1.out.held@ == c.0.out.held@.push(h) && c.1.out.left@ == c.0.out.left@.push(
        B::slot(&top1.slot).bytes,
    )
    &&& entry_matches_event(
        k,
        rec,
        ir.0,
        (s.0.sid(), host, s.0.uses_copy_stream()),
        entry,
        h,
        c.1.out.left@,
    )
    &&& c.1.out.seen@ matches Some(dn) && dn.tokens() == entry_dones(s.0.sid(), host, entry)
    &&& s.1.hosts()[ir.1 as int].ran() == s.0.hosts()[ir.1 as int].ran().push(
        HostWorkEntry::Unit {
            src: w.work->Host_from.range()@,
            from: w.work->Host_from@,
            dst: w.work->Host_dst@,
            after: B::slot(&top1.slot).bytes,
        },
    )
    &&& c.1.out.lasts == c.0.out.lasts && c.1.out.uploads == c.0.out.uploads
        && c.1.out.ticket_events == c.0.out.ticket_events
}

/// A state has the same devices and hosts as itself.
proof fn lemma_same_owners_refl<B: Backend>(s: Sides<B>)
    ensures
        same_owners(s, s),
{
    reveal(same_handle);
}

/// Having the same devices and hosts is transitive.
proof fn lemma_same_owners_trans<B: Backend>(s0: Sides<B>, s1: Sides<B>, s2: Sides<B>)
    requires
        same_owners(s0, s1),
        same_owners(s1, s2),
    ensures
        same_owners(s0, s2),
{
    reveal(same_handle);
    assert forall|d: int| 0 <= d < s0.devices().len() implies same_handle(
        (#[trigger] s0.devices()[d]).view(),
        s2.devices()[d].view(),
    ) by {
        assert(same_handle(s0.devices()[d].view(), s1.devices()[d].view()));
        assert(same_handle(s1.devices()[d].view(), s2.devices()[d].view()));
    }
    assert forall|j: int| 0 <= j < s0.hosts().len() implies (#[trigger] s2.hosts()[j]).host()
        == s0.hosts()[j].host() by {
        assert(s1.hosts()[j].host() == s0.hosts()[j].host());
    }
}

/// The indices of the uploads among the first `n` events (their tickets' events, in order).
pub closed spec fn upload_events(ws: Seq<EventWork>, n: int) -> Seq<nat>
    decreases n,
{
    if n <= 0 || n > ws.len() {
        Seq::empty()
    } else if ws[n - 1].work is Upload {
        upload_events(ws, n - 1).push((n - 1) as nat)
    } else {
        upload_events(ws, n - 1)
    }
}

/// The indices of the readbacks among the first `n` events (their tickets' events, in order).
pub closed spec fn read_events(ws: Seq<EventWork>, n: int) -> Seq<nat>
    decreases n,
{
    if n <= 0 || n > ws.len() {
        Seq::empty()
    } else if ws[n - 1].work is Read {
        read_events(ws, n - 1).push((n - 1) as nat)
    } else {
        read_events(ws, n - 1)
    }
}

/// What event `w` did to device `d`'s slots, from `s0` to `s1`, when it succeeded: an upload on `d`
/// took the top staging slot; a readback on `d` took the top outbox, which was at the range that it
/// names; a host unit that fills `d`'s slot put it back on top at the same range with the evidence
/// that it had; any other event left them as they were.
pub closed spec fn slot_step<B: Backend>(
    s0: TransferSlots<B>,
    s1: TransferSlots<B>,
    w: EventWork,
    d: int,
) -> bool {
    let on_d = w.owner matches LogOwner::Device(dd) && dd as int == d;
    if on_d && w.work is Upload {
        s1.stage@ == s0.stage@.drop_last() && s1.reads@ == s0.reads@
    } else if on_d && w.work is Read {
        s1.reads@ == s0.reads@.drop_last() && s1.stage@ == s0.stage@ && s0.reads@.len() > 0
            && B::slot(&s0.reads@.last().slot).range == w.work->Read_dst
    } else if w.work matches Doing::Host { dev, .. } && dev as int == d {
        &&& s1.reads@ == s0.reads@
        &&& s1.stage@.len() == s0.stage@.len() && s0.stage@.len() > 0
        &&& s1.stage@.take(s1.stage@.len() - 1) == s0.stage@.take(s0.stage@.len() - 1)
        &&& s1.stage@.last().last == s0.stage@.last().last
        &&& B::slot(&s1.stage@.last().slot).range == B::slot(&s0.stage@.last().slot).range
    } else {
        s1.stage@ == s0.stage@ && s1.reads@ == s0.reads@
    }
}

/// What event `w` did to every device's slots when it succeeded (`slot_step`), the number of
/// devices kept.
pub closed spec fn slots_step<B: Backend>(
    sl0: Seq<TransferSlots<B>>,
    sl1: Seq<TransferSlots<B>>,
    w: EventWork,
) -> bool {
    &&& sl1.len() == sl0.len()
    &&& forall|d: int| 0 <= d < sl0.len() ==> slot_step::<B>(#[trigger] sl0[d], sl1[d], w, d)
}

/// The first occurrence a record `k` can have: its first unit's first event.
// verus-lint: allow(no-new-open-spec): one constructor; the session names the first occurrence of record k by it
pub open spec fn record_start(k: nat) -> EventRef {
    EventRef { step: k, unit: 0, local: 0 }
}

/// **What the tickets hold**: the ticket of an upload on device `d` holds a slot of `d` over the
/// fill's range, of that range's length. The ticket of readback event `i` on device `d` holds `d`'s
/// outbox over the event's range, and the outbox holds what the occurrence of `i` brings. Each slot
/// lies on the host that it is given back to: a staging slot on the device's home host, an outbox
/// on one of its hosts.
#[verifier::opaque]
pub open spec fn tickets_slots<B: Backend>(
    s: Sides<B>,
    k: nat,
    ws: Seq<EventWork>,
    uploads: Seq<B::Ticket>,
    reads: Seq<B::Ticket>,
    ats: (Seq<nat>, Seq<nat>, Seq<nat>),
) -> bool {
    &&& uploads.len() == ats.1.len() && reads.len() == ats.2.len()
    &&& forall|j: int|
        #![trigger uploads[j]]
        #![trigger ats.1[j]]
        0 <= j < uploads.len() ==> {
            let i = ats.1[j] as int;
            match ws[i].work {
                Doing::Upload { dst, fill } => ws[i].owner matches LogOwner::Device(d) && d
                    < s.devices().len() && (B::ticket_slot(&uploads[j]) matches Some(v) && v.device
                    == s.devices()[d as int].view().device && (
                ws[fill as int].work matches Doing::Host { dst: slot, .. } && v.range == slot)
                    && v.range.device() == s.devices()[d as int].view().host && v.bytes.len()
                    == v.range.len() && v.on == (
                    s.sid(),
                    s.devices()[d as int].view().device,
                    s.devices()[d as int].view().number,
                )),
                _ => false,
            }
        }
    &&& forall|j: int|
        #![trigger reads[j]]
        #![trigger ats.2[j]]
        0 <= j < reads.len() ==> {
            let i = ats.2[j] as int;
            ws[i].work matches Doing::Read { dst, .. } && ws[i].owner matches LogOwner::Device(d)
                && d < s.devices().len() && (B::ticket_slot(&reads[j]) matches Some(v) && v.device
                == s.devices()[d as int].view().device && v.range == dst
                && s.devices()[d as int].view().hosts.contains(v.range.device()) && v.on == (
                s.sid(),
                s.devices()[d as int].view().device,
                s.devices()[d as int].view().number,
            ) && v.holds == Some(occurrence(k, ws[i])) && !v.one_copy)
        }
}

/// **Every device's last event of the record has a ticket**: some ticket of `lasts`, `uploads`,
/// `reads` or `kept` (its events `ks`) is of it.
pub closed spec fn lasts_cover(
    ws: Seq<EventWork>,
    ats: (Seq<nat>, Seq<nat>, Seq<nat>),
    ks: Seq<nat>,
) -> bool {
    forall|i: int|
        #![trigger ws[i]]
        0 <= i < ws.len() && ws[i].owner is Device && (forall|i2: int|
            i < i2 < ws.len() ==> (#[trigger] ws[i2]).owner != ws[i].owner) ==> (exists|j: int|
            0 <= j < ats.0.len() && #[trigger] ats.0[j] == i) || (exists|j: int|
            0 <= j < ats.1.len() && #[trigger] ats.1[j] == i) || (exists|j: int|
            0 <= j < ats.2.len() && #[trigger] ats.2[j] == i) || (exists|j: int|
            0 <= j < ks.len() && #[trigger] ks[j] == i)
}

/// **What each host unit of a record ran**: every host's list of what ran (`HostSide::ran`) only
/// grew from `s0` to `s1`. For each host unit among the first `placed.len()` events, the entry at
/// its place in its host's list is the unit that it names: its source range and bytes, its slot's
/// range, and the bytes that it left (`left`).
pub closed spec fn host_units_ran_from<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    left: SlotBytesLeft,
) -> bool {
    &&& s1.hosts().len() == s0.hosts().len()
    &&& forall|j: int|
        0 <= j < s0.hosts().len() ==> (#[trigger] s0.hosts()[j]).ran().is_prefix_of(
            s1.hosts()[j].ran(),
        )
    &&& forall|i: int|
        #![trigger placed[i]]
        0 <= i < placed.len() && ws[i].work is Host ==> (placed[i].0 matches LogOwner::Host(j) && j
            < s1.hosts().len() && placed[i].1 < s1.hosts()[j as int].ran().len()
            && s1.hosts()[j as int].ran()[placed[i].1 as int] == (HostWorkEntry::Unit {
            src: ws[i].work->Host_from.range()@,
            from: ws[i].work->Host_from@,
            dst: ws[i].work->Host_dst@,
            after: left.get(i),
        }))
}

/// **Where a record's submission stands before event `i`**: everything the loop of `submit_record`
/// keeps, from the sides `s0` it was called on to the sides now (`s`), with the slots left `sl` and
/// what it carries `c`. The slices `x` still fit the record.
#[verifier::opaque]
spec fn loop_at<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    x: ReplaySlices<B>,
    s0: Sides<B>,
    s: Sides<B>,
    sl: Seq<TransferSlots<B>>,
    c: SubmissionProgress<B>,
    i: int,
) -> bool {
    let (k, ws) = (g.rec.0, g.rec.2);
    &&& s.inv() && same_owners(s0, s) && s.live()
    &&& 0 <= i <= ws.len() && events_in_order(k, ws)
    &&& runs_fit(s, g.rec, x)
    &&& works_fit(ws, g.k.1.len(), s) && slots_fit::<B>(sl, s) && slots_named(s, sl) && sl.len()
        == g.sl.len()
    &&& lasts_before::<B>(sl, record_start(k))
    &&& hosts_bind(g.k.0, g.k.1, ws, frame_args(g.rec.1))
    &&& forall|i2: int| i <= i2 < ws.len() ==> s.carry_ok(&c, occurrence(k, #[trigger] ws[i2]))
    &&& c.out.seen@ matches Some(d) ==> d.sid() == s0.sid()
    &&& ready_from(s, k, ws, i)
    &&& i == 0 ==> s == s0
    &&& placed_ok((s0, s), k, ws, c.out.placed@, i)
    &&& readback_tickets_at::<B>(c.out.reads@, outboxes(ws, i))
    &&& c.out.held@.len() == i && c.out.left@.len() == i
    &&& next_kept(s0, s, k) && opaque_ran_from(s0, s, ws, c.out.placed@, c.out.left@)
    &&& s.carry_ok(&c, record_start(k + 1))
    &&& loop_facts(g, s, sl, c.out, c.out.placed@, i)
    &&& replays_sent(s, c.out.placed@, x.at@)
    &&& kept_so_far(s, (g.sl, sl), (k, ws), c.out.placed@, c.out, i) && kept_good(
        s,
        sl,
        record_start(k),
    )
}

/// **What a record that failed left**: the whole `Err` case of `submit_record`, from the sides `s0`
/// that it was called on to the sides `s` after it. The session is over; when nothing was queued no
/// log moved; and the first `m` events are placed, the last of them possibly the entry that the
/// failing call left in flight.
#[verifier::opaque]
spec fn record_failed<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    s0: Sides<B>,
    s: Sides<B>,
    e: InvocationRefused,
) -> bool {
    &&& s.inv() && same_owners(s0, s) && !s.live()
    &&& all_before(s0, record_start(g.rec.0 + 1)) ==> all_before(s, record_start(g.rec.0 + 1))
    &&& e is NothingQueued ==> forall|d: int|
        0 <= d < s0.devices().len() ==> run_log((#[trigger] s.devices()[d]).view()) == run_log(
            s0.devices()[d].view(),
        )
    &&& e is NothingQueued ==> forall|j: int|
        0 <= j < s0.hosts().len() ==> (#[trigger] s.hosts()[j]).log() == s0.hosts()[j].log()
    &&& exists|m: int, pl: Seq<(LogOwner, nat)>, hl: (Seq<HeldSets>, SlotBytesLeft)|
        0 <= m <= g.rec.2.len() && #[trigger] placed_ok((s0, s), g.rec.0, g.rec.2, pl, m)
            && #[trigger] entries_match_events(g.k, g.rec, s, pl, hl) && evidence_held::<B>(
            g.sl,
            g.rec.2,
            hl.0,
        ) && host_done_held::<B>(s, g.rec.2, pl, hl.0) && held_tokens_have_origin::<B>(
            g.sl,
            g.seen,
            g.rec.2,
            pl,
            hl.0,
            s,
        ) && host_units_ran_from::<B>(s0, s, g.rec.2, pl, hl.1) && kept_held::<B>(
            g.sl,
            g.rec.2,
            hl.0,
            hl.1,
        )
}

/// What `submit_event` asks to submit event `i` of record `rec` with host units `k`, on the sides
/// `s` with slots `sl` and carry `c`.
#[verifier::opaque]
spec fn event_asks<B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    s: Sides<B>,
    sl: Seq<TransferSlots<B>>,
    c: SubmissionProgress<B>,
    i: int,
) -> bool {
    let ws = rec.2;
    &&& s.inv() && s.live()
    &&& 0 <= i < ws.len()
    &&& events_in_order(rec.0, ws) && ready_from(s, rec.0, ws, i)
    &&& works_fit(ws, k.1.len(), s) && hosts_bind(k.0, k.1, ws, frame_args(rec.1))
    &&& slots_fit::<B>(sl, s) && slots_named(s, sl) && lasts_before::<B>(sl, record_start(rec.0))
        && kept_good(s, sl, record_start(rec.0))
    &&& forall|i2: int| i <= i2 < ws.len() ==> s.carry_ok(&c, occurrence(rec.0, #[trigger] ws[i2]))
    &&& c.out.held@.len() == i && c.out.left@.len() == i
    &&& ws[i].work matches Doing::Upload { fill, .. } ==> ws[i].owner matches LogOwner::Device(d)
        && fill < c.out.left@.len() && sl[d as int].stage@.len() > 0 && (
    ws[fill as int].work matches Doing::Host { dst: slot, .. } && B::slot(
        &sl[d as int].stage@.last().slot,
    ).range == slot) && B::slot(&sl[d as int].stage@.last().slot).bytes == c.out.left@.get(
        fill as int,
    )
}

/// What `submit_event` promises of event `i` of record `rec` with host units `k`, from the sides
/// `s.0`, slots `sl.0` and carry `c.0` to `s.1`, `sl.1` and `c.1`.
#[verifier::opaque]
spec fn event_said<B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    s: (Sides<B>, Sides<B>),
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    i: int,
    r: Result<(), InvocationRefused>,
) -> bool {
    let w = rec.2[i];
    let at = occurrence(rec.0, w);
    let d = w.owner->Device_0;
    &&& event_kept(s, sl, i == 0, r)
    &&& failed_event_logged(s.0, s.1, at, w.owner, r)
    &&& lasts_before::<B>(sl.1, record_start(rec.0)) && slots_named(s.1, sl.1)
    &&& r is Ok ==> {
        &&& s.1.live() && stepped(s.0, s.1, at, w.owner)
        &&& reads_step::<B>(c.0.out.reads@, c.1.out.reads@, w) && slots_step::<B>(sl.0, sl.1, w)
        &&& c.1.out.placed == c.0.out.placed
        &&& c.1.out.seen@ matches Some(dn) ==> dn.sid() == s.0.sid()
        &&& forall|i2: int|
            i < i2 < rec.2.len() ==> s.1.carry_ok(&c.1, occurrence(rec.0, #[trigger] rec.2[i2]))
        &&& forall|e: EventRef| ref_lt(at, e) ==> #[trigger] s.1.carry_ok(&c.1, e)
    }
    &&& r is Ok && w.work is Host ==> {
        &&& host_event_carried(s, k, rec, (i, w.owner->Host_0), sl, c)
        &&& s.1.hosts().len() == s.0.hosts().len()
        &&& forall|j2: int|
            0 <= j2 < s.0.hosts().len() && j2 != w.owner->Host_0 ==> #[trigger] s.1.hosts()[j2]
                == s.0.hosts()[j2]
    }
    &&& r is Err && w.work is Host ==> c.1 == c.0 && logs_kept(s.0, s.1) && s.1.hosts()
        == s.0.hosts()
    &&& !(w.work is Host) ==> {
        &&& c.1.out.seen == c.0.out.seen && s.1.hosts() == s.0.hosts()
        &&& device_event_carried::<B, K>(s, rec, (i, d), sl.0, c)
        &&& device_tickets::<B>(s, (rec.0, rec.2), (i, d, last_on_owner(rec.2, i)), sl.0, c, r)
    }
    &&& w.work is Read && run_log(s.1.devices()[d as int].view()) != run_log(
        s.0.devices()[d as int].view(),
    ) ==> sl.0[d as int].reads@.len() > 0 && B::slot(&sl.0[d as int].reads@.last().slot).range
        == w.work->Read_dst
    &&& kept_said(s, (rec.0, rec.2), i, sl, c, r)
}

// ---------------------------------------------------------------- Kept slots (`kept_slots`)
/// The item is a copy into a kept slot or out of one.
pub closed spec fn is_host_cache_copy(w: Doing) -> bool {
    w is Keep || w is RestoreCopy
}

/// **The queue that an item goes to**: a copy into a kept slot or out of one goes to the queue of
/// the session's copies, which is one of their own with `uses_copy_stream`
/// (`Sides::uses_copy_stream`); everything else goes to the steps' queue. The proof covers two
/// queues; that is no rule of devices (`order::two_queues`).
// verus-lint: allow(no-new-open-spec): two cases of an enum, for the runner alone
pub open(super) spec fn queue_of(uses_copy_stream: bool, w: Doing) -> nat {
    if is_host_cache_copy(w) {
        copies_queue(uses_copy_stream)
    } else {
        STEPS as nat
    }
}

/// The range of the kept slot that the item names.
pub closed spec fn kept_range(w: Doing) -> DevRange {
    match w {
        Doing::Keep { dst, .. } => dst,
        Doing::RestoreCopy { src, .. } => src,
        _ => arbitrary(),
    }
}

/// How many of the first `n` events are copies of device `d` into a kept slot or out of one.
pub closed spec fn host_cache_copies_before(ws: Seq<EventWork>, d: usize, n: int) -> nat
    decreases n,
{
    if n <= 0 || n > ws.len() {
        0
    } else {
        host_cache_copies_before(ws, d, n - 1) + if ws[n - 1].owner == LogOwner::Device(d)
            && is_host_cache_copy(ws[n - 1].work) {
            1nat
        } else {
            0nat
        }
    }
}

/// The indices of the copies into a kept slot or out of one among the first `n` events (their
/// tickets' events, in order).
pub closed spec fn kept_events(ws: Seq<EventWork>, n: int) -> Seq<nat>
    decreases n,
{
    if n <= 0 || n > ws.len() {
        Seq::empty()
    } else if is_host_cache_copy(ws[n - 1].work) {
        kept_events(ws, n - 1).push((n - 1) as nat)
    } else {
        kept_events(ws, n - 1)
    }
}

/// The token sets of a kept slot's evidence: of the copy that filled it last, and of the last copy
/// out of it.
pub closed spec fn kept_sets<B: Backend>(x: TrackedHostCacheSlot<B>) -> Seq<ISet<Know>> {
    last_sets::<B>(x.filled@) + last_sets::<B>(x.sent@)
}

/// The given kept slot that event `i` uses: the one on top after the copies of its device before
/// it.
pub closed spec fn host_cache_slot_of_event<B: Backend>(
    sl: Seq<TransferSlots<B>>,
    ws: Seq<EventWork>,
    i: int,
) -> TrackedHostCacheSlot<B> {
    let d = ws[i].owner->Device_0;
    let ks = sl[d as int].kept@;
    ks[ks.len() - 1 - host_cache_copies_before(ws, d, i)]
}

/// **The ticket `t` is event `i`'s**: its tokens are its entry's, and it holds the slot that the
/// event used. After a copy into the slot, the slot holds what that occurrence brought; after a
/// copy out of it, it is as it was. `was` is the evidence that the slot carried.
pub closed spec fn kept_ticket<B: Backend>(
    s: Sides<B>,
    k: nat,
    sl: Seq<TransferSlots<B>>,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    tw: ((usize, B::Ticket), HostCacheSlotEvidence<B>),
    i: int,
) -> bool {
    let (t, was) = tw;
    let h = s.devices()[t.0 as int].view();
    let x0 = host_cache_slot_of_event(sl, ws, i);
    let v0 = B::slot(&x0.slot);
    &&& was@ == (x0.filled@, x0.sent@)
    &&& 0 <= i < placed.len() && ws[i].owner == LogOwner::Device(t.0) && t.0 < s.devices().len()
        && is_host_cache_copy(ws[i].work)
    &&& t.0 < sl.len() && host_cache_copies_before(ws, t.0, i) < sl[t.0 as int].kept@.len()
        && v0.range == kept_range(ws[i].work)
    &&& tokens(&t.1) == entry_tokens(s.sid(), h.device, log_of(s, ws[i].owner)[placed[i].1 as int])
        && B::ticket_on(&t.1) == (s.sid(), h.device, h.number)
    &&& B::ticket_slot(&t.1) matches Some(v) && v.range == kept_range(ws[i].work) && v.device
        == h.device && v.on == (s.sid(), h.device, h.number) && h.hosts.contains(v.range.device())
        && (ws[i].work is Keep ==> v.holds == Some(occurrence(k, ws[i]))) && (
    ws[i].work is RestoreCopy ==> v == v0) && v.device == v0.device && v.on == v0.on && !v.one_copy
}

impl<B: Backend> Sides<B> {
    /// The end that the carry holds (`seen_sets`), if any, is of this session and names only
    /// occurrences before `e`.
    pub closed spec fn carry_ok(&self, c: &SubmissionProgress<B>, e: EventRef) -> bool {
        &&& c.out.seen@ matches Some(d) ==> d.sid() == self.sid()
        &&& tokens_before_event(seen_sets(c.out.seen@), e)
        &&& sets_named(*self, seen_sets(c.out.seen@))
    }
}

/// `seen` is the latest host unit's `Done` among the first `n` events, when there is one: the
/// `Done` of its entry or of a later entry of its host's log.
pub closed spec fn seen_latest<B: Backend>(
    s: Sides<B>,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    n: int,
    seen: Option<SeenEnd>,
) -> bool {
    forall|j: int|
        #![trigger ws[j]]
        0 <= j < n && ws[j].work is Host && (forall|j2: int|
            j < j2 < n ==> !(#[trigger] ws[j2].work is Host)) ==> (seen matches Some(dn) && exists|
            q: int,
        |
            #![trigger log_of(s, ws[j].owner)[q]]
            placed[j].1 <= q < log_of(s, ws[j].owner).len() && dn.tokens() == entry_dones(
                s.sid(),
                owner_id(s, ws[j].owner),
                log_of(s, ws[j].owner)[q],
            ))
}

/// The facts every case of `lemma_host_done_push` reads: the step's logs and the earlier places.
pub closed spec fn step_frame<B: Backend>(
    s: (Sides<B>, Sides<B>),
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
) -> bool {
    &&& placed.len() < ws.len()
    &&& forall|j: int|
        0 <= j < placed.len() ==> owner_in(s.0, (#[trigger] placed[j]).0) && placed[j].0
            == ws[j].owner && placed[j].1 < log_of(s.0, placed[j].0).len()
    &&& owner_in(s.0, ws[placed.len() as int].owner)
    &&& same_owners(s.0, s.1)
    &&& log_of(s.1, ws[placed.len() as int].owner) == log_of(
        s.0,
        ws[placed.len() as int].owner,
    ).push(log_of(s.1, ws[placed.len() as int].owner).last())
    &&& forall|r: LogOwner|
        owner_in(s.0, r) && r != ws[placed.len() as int].owner ==> #[trigger] log_of(s.1, r)
            == log_of(s.0, r)
}

/// Device event `i` holds a `Done` of host unit `j`'s entry or of a later one of its host
/// (`host_done_held`'s conclusion for one pair).
pub closed spec fn done_pair<B: Backend>(
    s1: Sides<B>,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    held: Seq<(Seq<ISet<Know>>, Seq<ISet<Know>>)>,
    i: int,
    j: int,
) -> bool {
    exists|t: int, n: int|
        #![trigger held[i].1[t], log_of(s1, ws[j].owner)[n]]
        0 <= t < held[i].1.len() && placed[j].1 <= n < log_of(s1, ws[j].owner).len() && held[i].1[t]
            == entry_dones(s1.sid(), owner_id(s1, ws[j].owner), log_of(s1, ws[j].owner)[n])
}

/// No host unit between events `j` and `i`.
pub closed spec fn no_host_between(ws: Seq<EventWork>, j: int, i: int) -> bool {
    forall|j2: int| j < j2 < i ==> !(#[trigger] ws[j2].work is Host)
}

} // verus!
