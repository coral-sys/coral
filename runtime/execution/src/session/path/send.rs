//! **The only way to submit a record** (`PathParts::send_record`): the load, each run of a
//! block-table update and each token record. It has five steps: the frame with names of its own,
//! the slots, the work list at the final frame, the runner's submission, and the bookkeeping. After
//! Ok, after a submission that failed half way and after a refusal before it, all of the path's
//! groups hold again.
//!
//! The proof rests on three things.
//!
//! First, what startup computed for each plan is right (`PathParts::ready`). `send_record` requires
//! it, `open` establishes it, and every call keeps it. The frame and the work list (`prepare`) and
//! the slots (`take`) depend on it.
//!
//! Second, there is one step for each group (`send_preserves_sides`, `send_preserves_lists`,
//! `send_preserves_slots`, `send_preserves_ranges`, `send_preserves_names`,
//! `send_preserves_tables`, `send_preserves_graphs`, `send_preserves_finished_records`). Each is
//! stated here and proved in the group's own file, and `lemma_state_sent` combines them.
//!
//! Third, the final frame fits its plan (`frames_fit`), proved in `lists`. This and
//! `send_preserves_lists` need `opened_ok` to say that the plans' contracts are safe
//! (`contracts_safe`). Without that line both are false.
//!
//! Each statement is only about paths that can exist: it assumes `ask_right`, without which a
//! second load, or two token records in one submission, would break a group.
//!
//! The proof opens no group. What the runner states about the record is kept whole in one fact,
//! `runner_said`, which the steps open.
mod frames;
mod hands;

#[cfg(verus_keep_ghost)]
use crate::session::homes::opened::SessionAllocations;
use crate::session::homes::opened::AllocationSourceBytes;
use crate::session::path::calls::InvocationSteps;
use crate::session::homes::AllocationRange;
use crate::session::opened_plans::PlanOpened;
use crate::session::path::frozen::reset_frame;
use crate::session::path::prepare::slices_of_record;
use crate::session::path::host_cache_slot_table::{HostCacheSlot, HostCacheSlots};
use crate::session::path::host_cache_slot_changes::{note_fills, slots_held};
use crate::session::path::take::PlanTakes;
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use crate::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use crate::session::path::InFlightSubmission;
use crate::session::path::{PathFault, PathParts, PlanRuns};
use coral_runtime_table_checks::staged_facts::record_check::InboxPart;
use coral_runtime_runner::runner::event_work::SideIndices;
use coral_runtime_runner::runner::record::between::DeviceTickets;
use coral_runtime_runner::runner::record::kept::InvocationSubmission;
use coral_runtime_runner::runner::record::runs_at::ReplaySlices;
use coral_runtime_runner::runner::record::work_list::WorkList;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::EventWork;
use coral_runtime_runner::runner::record::{
    InvocationToSubmit, InvocationRefused, InvocationTickets, TransferSlots,
};
use coral_runtime_runner::runner::sides::Sides;
use coral_plan_ir::data::DeploymentData;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel, InvocationFrame};
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host_sources::HostAddresses;
use coral_runtime_plugin::plugin::host_sources::LiveHostSlice;
use coral_runtime_plugin::plugin::StepRule;
use coral_runtime_plugin::plugin::held::SeenEnd;
use coral_spec::execution::plan_verifier::Deployment;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    crate::session::path::calls::{fault_says, reached},
    crate::session::control::inbox_given::{gives_block, hosts_given, inbox_given, part_taken},
    crate::session::control::planned::record_planned,
    crate::session::homes::fixed::bases_in_order,
    crate::session::path::frozen::{
        captured_places_on_gpus, lemma_always_whole, lemma_spare_back, slotted,
    },
    crate::session::path::take::{take_right, takes_right, took_listed, SlotTake},
    crate::session::homes::opened::{framed, given_named, named_once, names_grew},
    crate::session::homes::slots::{alone_first, args_with_slots, slot_holds, with_slots},
    crate::session::host_writes::placed::marks::slots_off_sources,
    crate::session::host_writes::SessionPlaces,
    crate::session::args_given::slots_from_list,
    crate::session::path::busy_ranges,
    coral_runtime_runner::runner::record::{kept_good, kept_held, kept_so_far},
    coral_runtime_runner::runner::record::last_use::backs_filled,
    crate::session::path::host_cache_slot_steps::lemma_took_good,
    crate::session::path::host_cache_slot_steps::{
        lemma_copy_made, lemma_host_cache_table_after_copy, lemma_host_cache_table_after_step,
        lemma_none_left, lemma_plain_made, lemma_takes_mapped, lemma_took_free,
    },
    crate::session::path::host_cache_slot_table::{restored_from_named_slots, table_right},
    crate::session::path::host_cache_slot_changes::{
        all_used, host_cache_slots_prepared, host_cache_table_right, lemma_rows_kept,
        no_host_cache_slot, only_host_cache_slots,
    },
    crate::session::path::slots::in_flight_tickets::path_slots_valid,
    crate::session::path::take::host_cache_slots::took_named_slots,
    crate::session::path::prepare::ready_for,
    crate::session::path::graphs::{lemma_graphs_sent, record_replayed, records_replayed},
    crate::session::path::ends_kept::{lemma_ends_sent, lemma_lent},
    crate::session::path::groups::*,
    coral_runtime_plugin::plugin::held::same_end,
    crate::session::path::each_table::tables_each,
    crate::session::path::outs::{before_it, is_copy, steps_in_flight},
    crate::session::path::table_slots::SlotCountInputs,
    crate::session::path::homes::lemma_send_preserves_ranges,
    crate::session::path::lists::{lemma_frames_fit, lemma_lists_sent},
    crate::session::path::names::lemma_names_sent,
    crate::session::path::rows::lemma_rows_sent,
    crate::session::path::slots::lemma_slots_sent,
    crate::session::path::released_slots::seen::lemma_seen_sent,
    crate::session::path::tables::lemma_tables_sent,
    crate::session::opened_ok::lemma_opened_plan,
    crate::session::path::prepare::{
        lemma_all_go, lemma_last_slices, lemma_plan_ready, lemma_ready_sent, lemma_runs_go,
        lemma_record_replayed_as_given, list_goes, list_may_go, plan_ready,
    },
    crate::session::path::PathNotes,
    coral_runtime_runner::runner::record::between::FinishedReadback,
    coral_runtime_runner::runner::record::between::{
        flying_ok, grew, lemma_grew_facts, lemma_grew_placed, lemma_handed, lemma_may_submit,
        lemma_sent, ready_for_record, same_tickets, submission_matches_record,
        slots_ready_for_record, SubmissionStates,
    },
    coral_runtime_runner::runner::record::runs_at::runs_fit,
    coral_runtime_runner::runner::record::sent_replayed::{
        lemma_rest_within, replays_sent, slices_within,
    },
    coral_runtime_runner::runner::record::work_list::holds_unsliced_events,
    crate::session::path::prepare::slices_sent,
    coral_runtime_runner::runner::record::{
        entries_match_events, events_in_order, evidence_held, held_tokens_have_origin,
        host_done_held, hosts_bind, lemma_placed_len, placed_ok, host_units_ran_from, record_start,
        same_owners, latest_end_origin, seen_latest, slots_used, staging_slots_preserved,
        tickets_slots, works_fit, HeldSets, SlotBytesLeft, LogOwner,
    },
    coral_runtime_plugin::plugin::backend::frame_args,
    coral_spec::execution::plan_verifier::{args_ok, writes_apart},
    coral_spec::execution::memory::ParamId,
    crate::session::homes::allocation_ranges_disjoint,
    crate::session::path::view::is_load_record,
    crate::session::pinned_ingress::LoadedWeights,
    coral_runtime_runner::runner::plan_events::sources::HostSource,
    coral_spec::execution::run::written::SubmittedInvocation,
    coral_spec::execution::run::SessionId,
};

use hands::hand_over;
#[cfg(verus_keep_ghost)]
use hands::{
    lemma_ask, lemma_made_ready, lemma_ready, lemma_refused, lemma_took_len,
    lemma_submitted_record_applied,
};
#[cfg(verus_keep_ghost)]
pub(super) use hands::lemma_state_sent;

use frames::make_ready;
#[cfg(verus_keep_ghost)]
use frames::{lemma_lent_parts, lemma_ready_but_spare, lemma_ready_homes};

verus! {

// ---------------------------------------------------------------- What a record is asked to run
/// One invocation to submit.
pub struct InvocationRequest<'g> {
    /// Its plan.
    pub plan: usize,
    /// The plan's integers.
    pub ints: &'g [i64],
    /// The bytes of its host buffers, by buffer.
    pub given: &'g [(u64, AllocationSourceBytes<'g>)],
    /// Whether it is the load: every weight gets its name here, and none does after it.
    pub is_load: bool,
    /// Whether it is the first record of its submission.
    pub starts_submission: bool,
    /// The host cache slots of its copies, by name; empty for a record that does not copy.
    pub named_slots: &'g [HostCacheSlot],
    /// Its steps and names.
    pub steps: Ghost<InvocationSteps>,
    /// The parts of its block and the block, if it has one.
    pub block: Ghost<(Seq<InboxPart>, Seq<u8>)>,
}

/// An `InvocationRequest` as the proofs use it.
pub ghost struct GhostInvocationRequest {
    /// The plan.
    pub plan: int,
    /// The plan's integers.
    pub ints: Seq<i64>,
    /// The bytes of the host buffers.
    pub given: Seq<(u64, AllocationSourceBytes<'static>)>,
    /// Whether it is the load.
    pub is_load: bool,
    /// Whether it is the first record of its submission.
    pub starts_submission: bool,
    /// Its steps and names.
    pub steps: InvocationSteps,
    /// The parts of its block and the block.
    pub block: (Seq<InboxPart>, Seq<u8>),
}

impl InvocationRequest<'_> {
    /// The proofs' view of this record.
    // verus-lint: allow(no-new-open-spec): one constructor, which each caller fills and reads by field
    pub open(super) spec fn asked(&self) -> GhostInvocationRequest {
        let (plan, ints, given) = (self.plan as int, self.ints@, self.given@);
        GhostInvocationRequest {
            plan,
            ints,
            given,
            is_load: self.is_load,
            starts_submission: self.starts_submission,
            steps: self.steps@,
            block: self.block@,
        }
    }
}

// ---------------------------------------------------------------- What may be asked
/// **Every weight is given**: for each entry fact of the load plan, its buffer is given with all of
/// the fact's bytes, and no buffer is given twice.
#[verifier::opaque]
pub open(super) spec fn all_weights_given(
    load: LoadedWeights,
    given: Seq<(u64, AllocationSourceBytes<'static>)>,
) -> bool {
    &&& forall|i: int, j: int|
        0 <= i < j < given.len() ==> (#[trigger] given[i]).0 != (#[trigger] given[j]).0
    &&& forall|x: int|
        #![trigger load.facts[x]]
        0 <= x < load.facts.len() ==> exists|n: int|
            0 <= n < given.len() && (#[trigger] given[n]).0 == load.facts[x].0.0 && given[n].1@
                == load.facts[x].1
}

/// The tickets of the submission that a record joins: none if the record is the first.
// verus-lint: allow(no-new-open-spec): one choice
pub open(super) spec fn joins_flying<B: Backend>(
    out: Seq<InFlightSubmission<B>>,
    first: bool,
) -> Seq<DeviceTickets<B>> {
    if first {
        Seq::empty()
    } else {
        out.last().tickets_by_record@
    }
}

/// With one more record, of plan `plan`, the submission whose tickets are `fs` takes no more slots
/// than one whose token record is of plan `q`. `of` is as in `slots_right`.
#[verifier::opaque]
pub open(super) spec fn room_for<B: Backend>(
    of: SlotCountInputs,
    devs: Seq<B>,
    fs: Seq<DeviceTickets<B>>,
    plan: int,
    q: int,
) -> bool {
    &&& 0 <= q < of.0.plans@.len() && q != of.1
    &&& forall|d: int, n: int, back: bool|
        0 <= d < devs.len() ==> #[trigger] flying_slots(fs, d, n, back) + plan_slot_count(
            of.0,
            plan,
            devs[d].view().device.0 as u64,
            n,
            back,
        ) <= max_submission_slots(of, q, devs[d].view().device.0 as u64, n, back)
}

/// **What `send_record` requires**: the load is submitted first, alone and with every weight, and
/// no other record has its plan. A new submission starts only while fewer than `depth` are in
/// flight, except for a copy, which takes none of their slots. Only the last record of a submission
/// reads anything back, and the submission stays within the slots that the path counted for one.
/// `load_weights` and `submit` establish this. Without it a step below would be false: a second
/// load, or two token records in one submission, breaks a group.
#[verifier::opaque]
pub open(super) spec fn ask_right<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    a: GhostInvocationRequest,
) -> bool {
    let (raw, load) = (p.opened.1.raw, p.opened.1.load_plan);
    &&& p.sides.live() && 0 <= a.plan < raw.plans@.len()
    &&& a.is_load == is_load_record(d, p.next as int) && (a.plan == load <==> a.is_load)
    &&& is_copy(p, a.plan) || steps_in_flight(before_it(p.in_flight, a.starts_submission)) < p.depth
    &&& a.starts_submission || p.in_flight.len() > 0 && !a.is_load && forall|j: int|
        0 <= j < p.in_flight.last().tickets_by_record@.len() ==> (
        #[trigger] p.in_flight.last().tickets_by_record@[j]).reads@.len() == 0
    &&& if a.is_load {
        all_weights_given(p.load, a.given) && a.block.0.len() == 0
    } else if is_copy(p, a.plan) {
        a.starts_submission
    } else {
        exists|q: int| #[trigger]
            room_for(
                (raw, load, p.shapes()),
                p.sides.devices(),
                joins_flying(p.in_flight, a.starts_submission),
                a.plan,
                q,
            )
    }
}

// ---------------------------------------------------------------- What the runner says of one
// record
/// One call of `Sides::submit_record`.
pub ghost struct RunnerCall<B: Backend, K: HostKernel<B>> {
    /// The sides before and after.
    pub sides: (Sides<B>, Sides<B>),
    /// The host kernel and the session's units.
    pub host: (K, Seq<K::Unit>),
    /// What it was given and did, as the session's list keeps it.
    pub record: InvocationSubmission<'static>,
    /// The number of its events that were placed: all of them, if the call did not fail.
    pub placed_count: int,
    /// The slots that it was given, and those that it left.
    pub slots: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    /// The latest host unit's evidence before and after.
    pub seen: (Option<SeenEnd>, Option<SeenEnd>),
    /// The tickets, as the runner gave them and by device. `None`: the call failed.
    pub tickets: Option<(InvocationTickets<B>, DeviceTickets<B>)>,
}

/// **What the call states however far the record got**: the events that were placed, their entries,
/// and what each call held.
#[verifier::opaque]
pub open(super) spec fn placed_said<B: Backend, K: HostKernel<B>>(h: RunnerCall<B, K>) -> bool {
    let x = h.record;
    &&& h.sides.0.inv() && h.sides.1.inv() && same_owners(h.sides.0, h.sides.1) && h.slots.1.len()
        == h.slots.0.len()
    &&& ready_for_record(h.sides.0, h.seen.0, x.k) && slots_ready_for_record(
        h.sides.0,
        h.slots.0,
        x.k,
    )
    &&& x.ws.len() > 0 && events_in_order(x.k, x.ws) && works_fit(x.ws, h.host.1.len(), h.sides.0)
        && hosts_bind(h.host.0, h.host.1, x.ws, frame_args(x.frame))
    &&& 0 <= h.placed_count <= x.ws.len() && placed_ok(h.sides, x.k, x.ws, x.placed, h.placed_count)
    &&& entries_match_events(h.host, (x.k, x.frame, x.ws), h.sides.1, x.placed, (x.held, x.left))
    &&& evidence_held::<B>(h.slots.0, x.ws, x.held) && host_done_held::<B>(
        h.sides.1,
        x.ws,
        x.placed,
        x.held,
    )
    &&& held_tokens_have_origin::<B>(h.slots.0, h.seen.0, x.ws, x.placed, x.held, h.sides.1)
    &&& host_units_ran_from::<B>(h.sides.0, h.sides.1, x.ws, x.placed, x.left) && kept_held::<B>(
        h.slots.0,
        x.ws,
        x.held,
        x.left,
    )
}

/// **What it states of a record that was submitted completely**: its tickets, the slots left, and
/// that the next record may follow.
#[verifier::opaque]
pub open(super) spec fn whole_said<B: Backend, K: HostKernel<B>>(
    h: RunnerCall<B, K>,
    t: InvocationTickets<B>,
    f: DeviceTickets<B>,
) -> bool {
    let (x, k) = (h.record, h.record.k);
    &&& h.placed_count == x.ws.len() && ready_for_record(h.sides.1, h.seen.1, k + 1)
        && slots_ready_for_record(h.sides.1, h.slots.1, k + 1)
    &&& submission_matches_record(
        SubmissionStates { s: h.sides, k, sl: h.slots, n: h.host.1.len() },
        x.ws,
        t,
    ) && t.placed@ == x.placed
    &&& flying_ok(h.sides.1, k, x.ws, f) && same_tickets(x.ws, t, f) && tickets_slots::<B>(
        h.sides.1,
        k,
        x.ws,
        t.uploads@,
        t.reads@,
        t.ticket_events@,
    )
    &&& forall|d: int|
        0 <= d < h.slots.0.len() ==> staging_slots_preserved::<B>(
            h.slots.0[d],
            #[trigger] h.slots.1[d],
        ) && h.slots.1[d].reads@.is_prefix_of(h.slots.0[d].reads@)
    &&& forall|d: usize|
        d < h.slots.0.len() ==> #[trigger] slots_used::<B>(
            h.slots.0[d as int],
            h.slots.1[d as int],
            x.ws,
            d,
        )
    // The host cache slots: those left, and each copy's ticket with the slot that it took.
    &&& kept_so_far(h.sides.1, h.slots, (k, x.ws), x.placed, t, x.ws.len() as int) && kept_good(
        h.sides.1,
        h.slots.1,
        record_start(k),
    ) && f.kept@ == t.kept@ && f.host_cache_evidence@ == t.host_cache_evidence@
    &&& latest_end_origin::<B>(h.seen.0, x.ws, x.placed, h.sides.1, x.ws.len() as int, h.seen.1)
        && seen_latest::<B>(h.sides.1, x.ws, x.placed, x.ws.len() as int, h.seen.1)
}

/// **What the runner states of one record**, on Ok and on Err. A failed call ends the session and
/// leaves no evidence of a host unit.
#[verifier::opaque]
pub open(super) spec fn runner_said<B: Backend, K: HostKernel<B>>(h: RunnerCall<B, K>) -> bool {
    &&& placed_said(h) && grew(h.sides.0, h.sides.1) && h.sides.1.live() == (h.tickets is Some)
    &&& match h.tickets {
        Some(t) => whole_said(h, t.0, t.1),
        None => h.seen.1 is None,
    }
}

/// The tickets by device, and all that the runner stated.
type Handed<B, K> = (Result<DeviceTickets<B>, InvocationRefused>, Ghost<RunnerCall<B, K>>);

// ---------------------------------------------------------------- The frame, the slots and the
// work list
/// **What a record's frame gives** (from `SessionAllocations::record_frame` and `load_frame`): the
/// homes and the names advance from `h0` to `h1`, `frame` has every buffer of the plan in its home
/// and the integers, and `named` holds the given bytes, each under a name of this record. After the
/// load no weight gets a name.
#[verifier::opaque]
pub open(super) spec fn frame_gives(
    d: DeploymentData,
    a: GhostInvocationRequest,
    h0: (SessionAllocations, HostAddresses),
    h1: (SessionAllocations, HostAddresses),
    frame: InvocationFrame,
    named: Seq<(u64, LiveHostSlice)>,
) -> bool {
    &&& framed(d, a.plan, a.ints, h0.0, h1.0, frame)
    &&& given_named(
        d.plans@[a.plan].frame,
        h1.0.homes(),
        h1.0.of_plan(a.plan),
        (h0.1.sid(), h1.1.names()),
        a.given,
        named,
    ) && named_once(named)
}

/// **What naming does**, even if the frame was refused: names were only added, the homes still fit
/// the plans, and the load closed the weights. A record that is not the load leaves them open or
/// closed as they were.
#[verifier::opaque]
pub open(super) spec fn names_give(
    d: DeploymentData,
    load: bool,
    h0: (SessionAllocations, HostAddresses),
    h1: (SessionAllocations, HostAddresses),
) -> bool {
    names_grew(h0, h1) && h1.0.fits(d) && h1.1.wf() && h1.1.loaded() == (load || h0.1.loaded())
}

/// The slots of `s0` are those of `s1` and `t` together.
// verus-lint: allow(no-new-open-spec): two equations
pub open(super) spec fn slots_split<B: Backend>(
    s0: TransferSlots<B>,
    s1: TransferSlots<B>,
    t: TransferSlots<B>,
) -> bool {
    &&& s0.stage@.to_multiset() == s1.stage@.to_multiset().add(t.stage@.to_multiset())
    &&& s0.reads@.to_multiset() == s1.reads@.to_multiset().add(t.reads@.to_multiset())
    &&& s0.kept@.to_multiset() == s1.kept@.to_multiset().add(t.kept@.to_multiset())
}

/// **What taking the slots gives**: `took` was taken from `free.0`, which left `free.1`, and has at
/// most as many slots of a length on a GPU (`devs`) as the plan has buffers of it there. `at` gives
/// the buffer that each slot stands for. Each slot is a whole home made at startup that can hold
/// its buffer, separate from every other slot and from the home of every buffer without one, and
/// never replaces an inbox or a weight. `frames.1` is `frames.0` with the slots' addresses. `of`:
/// the plans, and the record's plan.
#[verifier::opaque]
pub open(super) spec fn slots_give<B: Backend>(
    of: (DeploymentData, int),
    devs: Seq<B>,
    homes: SessionAllocations,
    free: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    took: Seq<TransferSlots<B>>,
    frames: (InvocationFrame, InvocationFrame),
    at: Seq<(int, AllocationRange)>,
) -> bool {
    let (d, plan) = of;
    let f = d.plans@[plan].frame;
    &&& free.1.len() == free.0.len() && took.len() == free.0.len()
    &&& forall|i: int|
        0 <= i < free.0.len() ==> slots_split(#[trigger] free.0[i], free.1[i], took[i])
    &&& forall|x: int, n: int, back: bool|
        0 <= x < devs.len() ==> #[trigger] free_slot_count(took[x], n, back) <= plan_slot_count(
            d,
            plan,
            devs[x].view().device.0 as u64,
            n,
            back,
        )
    &&& frame_args(frames.1) == args_with_slots(frame_args(frames.0), at) && slots_from_list(
        d,
        at,
        homes.at_open(),
    ) && bases_in_order(f, frames.1)
    &&& forall|j: int| 0 <= j < at.len() ==> alone_first(f, #[trigger] at[j].0)
    &&& forall|i: int, j: int| 0 <= i < j < at.len() ==> #[trigger] at[i].0 != #[trigger] at[j].0
    &&& forall|j: int|
        0 <= j < at.len() ==> #[trigger] slot_holds(
            f,
            homes.homes(),
            homes.of_plan(plan),
            frame_args(frames.0),
            at[j].0,
            at[j].1,
        )
    &&& forall|i: int, j: int|
        0 <= i < j < at.len() ==> allocation_ranges_disjoint(#[trigger] at[i].1, #[trigger] at[j].1)
    &&& forall|j: int, b: int|
        0 <= j < at.len() && 0 <= b < f.buffers@.len() && (forall|i: int|
            0 <= i < at.len() ==> (#[trigger] at[i]).0 != b) ==> allocation_ranges_disjoint(
            homes.homes()[#[trigger] homes.of_plan(plan)[f.buffers@[b].alloc as int] as int],
            (#[trigger] at[j]).1,
        )
    &&& slots_off_sources(f, homes.at_open(), homes.of_plan(plan), at)
}

/// The plan may run at the final frame: each integer is in its range and belongs to a parameter of
/// the plan, and no two buffers overlap in a byte that one of them writes.
#[verifier::opaque]
pub open(super) spec fn frame_fits(d: Deployment, plan: int, frame: InvocationFrame) -> bool {
    &&& args_ok(d, plan as nat, frame_args(frame)) && writes_apart(
        d,
        plan as nat,
        frame_args(frame),
    )
    &&& forall|p: ParamId| #[trigger]
        frame_args(frame).ints.contains_key(p) ==> d.plans[plan].frame.params.contains_key(p)
}

/// **The final frame of every record fits its plan** (`lemma_frame_fits_at`), from the homes, the
/// slots and what verified startup checked.
#[verifier::opaque]
pub open(super) spec fn frames_fit<B: Backend, K: HostKernel<B>>() -> bool {
    forall|
        p: PathView<B, K>,
        d: Deployment,
        a: GhostInvocationRequest,
        h: (SessionAllocations, HostAddresses),
        frames: (InvocationFrame, InvocationFrame),
        named: Seq<(u64, LiveHostSlice)>,
        slots: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
        at: Seq<(int, AllocationRange)>,
    | #[trigger]
        path_state(p, d) && 0 <= a.plan < p.opened.1.raw.plans@.len() && h.0.fits(p.opened.1.raw)
            && #[trigger] frame_gives(p.opened.1.raw, a, (p.homes, p.names), h, frames.0, named)
            && #[trigger] slots_give(
            (p.opened.1.raw, a.plan),
            p.sides.devices(),
            h.0,
            (p.free, slots.0),
            slots.1,
            frames,
            at,
        ) ==> frame_fits(d, a.plan, frames.1)
}

/// The record as the session's list of submissions keeps it.
// verus-lint: allow(no-new-open-spec): one constructor
pub open(super) spec fn sub_of(
    a: GhostInvocationRequest,
    frame: InvocationFrame,
) -> SubmittedInvocation {
    SubmittedInvocation {
        steps: a.steps.steps,
        plan: a.plan as nat,
        args: frame_args(frame),
        names: a.steps.names,
    }
}

/// Some host unit of the list reads `g`, a buffer with its bytes, from the first byte to the last.
#[verifier::opaque]
pub open(super) spec fn whole_taken(
    frame: InvocationFrame,
    ws: Seq<EventWork>,
    g: (u64, LiveHostSlice),
) -> bool {
    exists|p: InboxPart|
        p.buffer.0 == g.0 && p.start == 0 && p.end == g.1@.len() && #[trigger] part_taken(
            frame,
            ws,
            p,
            g.1@,
        )
}

/// **Every weight is read whole by a host unit of the load**: the bytes given for a buffer that an
/// entry fact names. Nothing is said of the zeros that the block tables' copies start with.
#[verifier::opaque]
pub open(super) spec fn weights_taken(
    load: LoadedWeights,
    named: Seq<(u64, LiveHostSlice)>,
    frame: InvocationFrame,
    ws: Seq<EventWork>,
) -> bool {
    forall|n: int|
        0 <= n < named.len() && (exists|x: int|
            0 <= x < load.facts.len() && (#[trigger] load.facts[x]).0.0 == named[n].0)
            ==> whole_taken(frame, ws, #[trigger] named[n])
}

/// **What the work list gives** (from `record_works`): it is the plan's list at the final frame.
/// Each host unit reads bytes given for one buffer and feeds a later upload. A plan whose outputs
/// the host reads has a readback. Together the units read the block, if the given bytes contain its
/// parts, and for the load every weight.
#[verifier::opaque]
pub open(super) spec fn works_give<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    a: GhostInvocationRequest,
    named: Seq<(u64, LiveHostSlice)>,
    frame: InvocationFrame,
    ws: Seq<EventWork>,
) -> bool {
    &&& record_planned(d, p.sides, p.host, p.opened.0, p.next, sub_of(a, frame), ws)
    &&& exists|of: Seq<HostSource>| #[trigger] hosts_given(of, named, frame, ws)
    &&& host_units_have_uploads(ws) && read_lands(p.opened.0, a.plan, ws)
    &&& gives_block(named, a.block.0, a.block.1) ==> inbox_given(frame, ws, a.block.0, a.block.1)
    &&& a.is_load ==> weights_taken(
        p.load,
        named,
        frame,
        ws,
    )
    // Only the record of a copy uses a host cache slot.
    &&& p.opened.0.spec_plans()[a.plan].spec_plan_invocation_kind() is Copies || no_host_cache_slot(
        ws,
    )
}

/// The given names are of the session `sid`, one for each buffer.
#[verifier::opaque]
pub open(super) spec fn named_of(named: Seq<(u64, LiveHostSlice)>, sid: SessionId) -> bool {
    named_once(named) && forall|n: int|
        0 <= n < named.len() ==> (#[trigger] named[n]).1.sid() == sid
}

/// What `record_works` reads of the path: the plans, the host kernel with the session's units, and
/// the rows.
pub(super) type WorkListSources<'x, 'k, B, K> = (
    &'x DeploymentData,
    (&'k K, &'k [<K as HostKernel<B>>::Unit]),
    &'k SideIndices,
);

/// One plan, as `make_ready` borrows it: how it opened, how it replays, and the slots that startup
/// found for its records.
pub(super) type PlanParts<'k, U> = (&'k PlanOpened<U>, &'k PlanRuns, &'k PlanTakes);

// ---------------------------------------------------------------- What one record adds to the path
/// An invocation that reached the runner.
pub ghost struct SubmittedInvocationStep<B: Backend, K: HostKernel<B>> {
    /// What was asked.
    pub request: GhostInvocationRequest,
    /// Its frame before the slots, and the names of the bytes given.
    pub framed: (InvocationFrame, Seq<(u64, LiveHostSlice<'static>)>),
    /// The buffers that its slots stand for.
    pub slot_homes: Seq<(int, AllocationRange)>,
    /// The slots that were free once it had taken its own.
    pub free: Seq<TransferSlots<B>>,
    /// What the runner states.
    pub runner_call: RunnerCall<B, K>,
}

/// The homes that the record ran with: the session's, with its slots in place of its slot buffers'
/// homes.
// verus-lint: allow(no-new-open-spec): one call
pub open(super) spec fn record_ranges_ran(
    d: DeploymentData,
    homes: SessionAllocations,
    plan: int,
    at: Seq<(int, AllocationRange)>,
) -> Seq<AllocationRange> {
    with_slots(d.plans@[plan].frame, homes.homes(), homes.of_plan(plan), at)
}

/// Record `k` ran with the homes `hs`, and the earlier ones with the homes they had.
// verus-lint: allow(no-new-open-spec): one constructor
pub open(super) spec fn placed_too(
    p: SessionPlaces,
    k: int,
    hs: Seq<AllocationRange>,
) -> SessionPlaces {
    SessionPlaces {
        invocation_homes: |j: int|
            if j == k {
                hs
            } else {
                (p.invocation_homes)(j)
            },
        ..p
    }
}

/// The submissions in flight after record `k`, whose tickets are `f`: either a new one with its
/// first record, or the last one with one more record.
#[verifier::opaque]
pub open(super) spec fn in_flight_extended<B: Backend>(
    o0: Seq<InFlightSubmission<B>>,
    o1: Seq<InFlightSubmission<B>>,
    first: bool,
    k: nat,
    f: DeviceTickets<B>,
) -> bool {
    &&& o1.len() > 0 && o1.last().last == k
    &&& if first {
        o1.drop_last() == o0 && o1.last().tickets_by_record@ == seq![f]
    } else {
        o0.len() > 0 && o1.drop_last() == o0.drop_last() && o1.last().tickets_by_record@
            == o0.last().tickets_by_record@.push(f)
    }
}

/// What the steps before the runner chose for an invocation.
pub ghost struct PreparedInvocation {
    /// Its frame before the slots.
    pub framed: InvocationFrame,
    /// The names of the given bytes.
    pub named: Seq<(u64, LiveHostSlice<'static>)>,
    /// The buffers that its slots stand for.
    pub slot_homes: Seq<(int, AllocationRange)>,
}

/// The slots `rest`, which a record took and did not use, are free again.
#[verifier::opaque]
pub open(super) spec fn rest_back<B: Backend>(
    free: Seq<TransferSlots<B>>,
    rest: Seq<TransferSlots<B>>,
    now: Seq<TransferSlots<B>>,
) -> bool {
    &&& now.len() == free.len()
    &&& forall|d: int|
        0 <= d < free.len() ==> (#[trigger] now[d]).stage@ == free[d].stage@ + rest[d].stage@
            && now[d].reads@ == free[d].reads@ + rest[d].reads@ && now[d].kept@ == free[d].kept@
            + rest[d].kept@
}

/// What no record changes.
// verus-lint: allow(no-new-open-spec): equations of fields
pub open(super) spec fn sent_same<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
) -> bool {
    &&& p1.comms == p0.comms && p1.graphs == p0.graphs && p1.host == p0.host && p1.replays
        == p0.replays && p1.side_indices == p0.side_indices && p1.opened == p0.opened && p1.load
        == p0.load
    &&& p1.tables == p0.tables && p1.pools == p0.pools && p1.stores == p0.stores
    &&& p1.update == p0.update && p1.writers == p0.writers && p1.fixed == p0.fixed && p1.depth
        == p0.depth && p1.landed == p0.landed && p1.finished_records == p0.finished_records
}

/// The names advanced from `h0` to `h`, or nothing was named.
#[verifier::opaque]
pub open(super) spec fn names_moved(
    d: DeploymentData,
    h0: (SessionAllocations, HostAddresses),
    h: (SessionAllocations, HostAddresses),
) -> bool {
    h == h0 || exists|load: bool| #[trigger] names_give(d, load, h0, h)
}

/// **A record is ready for the runner**: what the three steps give, and what `submit_record`
/// requires. `h`: the homes and names after naming; `slots`: those left free and those of the
/// record; `rec`: its final frame and its work list.
#[verifier::opaque]
pub open(super) spec fn record_ready<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    d: Deployment,
    a: GhostInvocationRequest,
    h: (SessionAllocations, HostAddresses),
    slots: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    rec: (InvocationFrame, Seq<EventWork>),
    y: PreparedInvocation,
) -> bool {
    let (raw, h0, (free, took), (frame, ws)) = (p0.opened.1.raw, (p0.homes, p0.names), slots, rec);
    &&& ask_right(p0, d, a) && names_give(raw, a.is_load, h0, h) && frame_gives(
        raw,
        a,
        h0,
        h,
        y.framed,
        y.named,
    )
    &&& slots_give(
        (raw, a.plan),
        p0.sides.devices(),
        h.0,
        (p0.free, free),
        took,
        (y.framed, frame),
        y.slot_homes,
    ) && works_give(p0, d, a, y.named, frame, ws)
    &&& ready_for_record(p0.sides, None, p0.next) && slots_ready_for_record(p0.sides, took, p0.next)
    &&& ws.len() > 0 && events_in_order(p0.next, ws) && works_fit(ws, p0.host.1.len(), p0.sides)
        && hosts_bind(
        p0.host.0,
        p0.host.1,
        ws,
        frame_args(frame),
    )
    // The host cache slots: every one taken fits its device and is used, and one that is copied
    // back was filled.
    &&& kept_good(p0.sides, took, record_start(p0.next))
    &&& all_used(took, ws) && backs_filled(took, ws, ws.len() as int) && (
    p0.opened.0.spec_plans()[a.plan].spec_plan_invocation_kind() is Copies
        ==> only_host_cache_slots(took))
}

/// **The path from `p0` to just before the runner**: names may have been added and slots taken, and
/// nothing else changed. `r`: the record is ready, with the deployment, what was asked, the slots
/// taken, the final frame and the work list; `None`: a step was refused.
#[verifier::opaque]
pub open(super) spec fn made_ready<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p: PathView<B, K>,
    r: Option<
        (
            Deployment,
            GhostInvocationRequest,
            Seq<TransferSlots<B>>,
            InvocationFrame,
            Seq<EventWork>,
            PreparedInvocation,
        ),
    >,
) -> bool {
    &&& sent_same(p0, p) && p.sides == p0.sides && p.lists == p0.lists && p.placed == p0.placed
        && p.next == p0.next && p.ends == p0.ends && p.finished_at_submission
        == p0.finished_at_submission
    &&& p.in_flight == p0.in_flight && p.busy == p0.busy && p.free.len() == p0.free.len()
        && p0.sides.inv()
    &&& names_moved(p0.opened.1.raw, (p0.homes, p0.names), (p.homes, p.names))
    &&& r matches Some((d, a, took, frame, ws, y)) ==> record_ready(
        p0,
        d,
        a,
        (p.homes, p.names),
        (p.free, took),
        (frame, ws),
        y,
    )
}

/// **What a refusal before the runner leaves**: the session is over, and no list and no submission
/// changed. Names may have been added.
#[verifier::opaque]
pub open(super) spec fn refused<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
) -> bool {
    &&& sent_same(p0, p1) && p1.lists == p0.lists && p1.placed == p0.placed && p1.next == p0.next
        && p1.ends == p0.ends && p1.finished_at_submission == p0.finished_at_submission
    &&& p1.in_flight == p0.in_flight && p1.busy == p0.busy && p1.free.len() == p0.free.len()
    &&& p0.sides.inv() && p1.sides.inv() && !p1.sides.live() && p1.sides.devices()
        == p0.sides.devices() && p1.sides.hosts() == p0.sides.hosts()
    &&& p1.sides.arena() == p0.sides.arena() && p1.sides.sid() == p0.sides.sid()
    &&& names_moved(p0.opened.1.raw, (p0.homes, p0.names), (p1.homes, p1.names))
}

/// **What a record that reached the runner adds**, on Ok and on Err: it is added to the lists
/// however far it got, but only a completely submitted one is counted (`next`) and has tickets in
/// flight.
#[verifier::opaque]
pub open(super) spec fn submitted_record_applied<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
) -> bool {
    let (raw, x, a) = (p0.opened.1.raw, w.runner_call.record, w.request);
    let (h0, h1) = ((p0.homes, p0.names), (p1.homes, p1.names));
    &&& runner_said(w.runner_call) && w.runner_call.sides == (p0.sides, p1.sides)
        && w.runner_call.host == p0.host && x.k
        == p0.next
    // The record held the newest end seen of the other queue. The path keeps both ends unchanged,
    // and notes how many records it had seen finished.
    &&& same_end(p0.ends.other_queue_end(is_copy(p0, a.plan)), w.runner_call.seen.0) && p1.ends
        == p0.ends && p1.finished_at_submission == p0.finished_at_submission.push(
        p0.finished_records,
    )
    &&& ask_right(p0, d, a) && sent_same(p0, p1) && p0.next < u64::MAX
    &&& names_give(raw, a.is_load, h0, h1) && frame_gives(raw, a, h0, h1, w.framed.0, w.framed.1)
    &&& slots_give(
        (raw, a.plan),
        p0.sides.devices(),
        p1.homes,
        (p0.free, w.free),
        w.runner_call.slots.0,
        (w.framed.0, x.frame),
        w.slot_homes,
    )
    &&& p0.opened.0.spec_plans()[a.plan].spec_plan_invocation_kind() is Copies
        ==> only_host_cache_slots(w.runner_call.slots.0)
    &&& works_give(p0, d, a, w.framed.1, x.frame, x.ws) && all_used(w.runner_call.slots.0, x.ws)
        && backs_filled(w.runner_call.slots.0, x.ws, x.ws.len() as int)
    &&& p1.lists == (p0.lists.0.push(x), p0.lists.1, p0.lists.2.push(sub_of(a, x.frame)))
    &&& p1.placed == placed_too(
        p0.placed,
        p0.next as int,
        record_ranges_ran(raw, p1.homes, a.plan, w.slot_homes),
    )
    &&& p1.busy == busy_ranges(
        p1.in_flight,
        p1.landed.map_values(|y: ((nat, int), FinishedReadback<B>)| y.1),
    )
    &&& p0.busy == busy_ranges(
        p0.in_flight,
        p0.landed.map_values(|y: ((nat, int), FinishedReadback<B>)| y.1),
    )
    &&& match w.runner_call.tickets {
        Some(t) => p1.next == p0.next + 1 && in_flight_extended(
            p0.in_flight,
            p1.in_flight,
            a.starts_submission,
            p0.next,
            t.1,
        ) && p1.in_flight.last().light == is_copy(p0, a.plan) && rest_back(
            w.free,
            w.runner_call.slots.1,
            p1.free,
        ) && record_replayed(p1.sides, x, p0.replays[a.plan]),
        None => p1.next == p0.next && p1.in_flight == p0.in_flight && p1.free == w.free,
    }
}

/// **What `send_record` did to the path**: `w` is the record that reached the runner; `None`: it
/// was refused before.
#[verifier::opaque]
pub open(super) spec fn sent_one<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: Option<SubmittedInvocationStep<B, K>>,
) -> bool {
    match w {
        Some(w) => submitted_record_applied(p0, p1, d, w),
        None => refused(p0, p1),
    }
}

// ---------------------------------------------------------------- One step a group
/// `sides_match_deployment` is preserved.
#[verifier::opaque]
pub open(super) spec fn send_preserves_sides<B: Backend, K: HostKernel<B>>() -> bool {
    forall|
        p0: PathView<B, K>,
        p1: PathView<B, K>,
        d: Deployment,
        w: Option<SubmittedInvocationStep<B, K>>,
    |
        path_state(p0, d) && #[trigger] sent_one(p0, p1, d, w) ==> sides_match_deployment(
            d,
            p1.opened.1.raw,
            p1.sides,
            p1.comms,
            p1.side_indices,
            p1.homes.at_open(),
        )
}

/// `lists_right` is preserved.
#[verifier::opaque]
pub open(super) spec fn send_preserves_lists<B: Backend, K: HostKernel<B>>() -> bool {
    forall|
        p0: PathView<B, K>,
        p1: PathView<B, K>,
        d: Deployment,
        w: Option<SubmittedInvocationStep<B, K>>,
    |
        path_state(p0, d) && #[trigger] sent_one(p0, p1, d, w) ==> lists_right(
            d,
            p1.host,
            p1.opened,
            p1.sides,
            p1.lists,
            p1.next,
        )
}

/// `slots_right` is preserved.
#[verifier::opaque]
pub open(super) spec fn send_preserves_slots<B: Backend, K: HostKernel<B>>() -> bool {
    forall|
        p0: PathView<B, K>,
        p1: PathView<B, K>,
        d: Deployment,
        w: Option<SubmittedInvocationStep<B, K>>,
    |
        path_state(p0, d) && #[trigger] sent_one(p0, p1, d, w) ==> slots_right(
            (p1.opened.1.raw, p1.opened.1.load_plan, p1.shapes()),
            p1.sides,
            p1.lists,
            p1.free,
            (p1.in_flight, p1.busy, p1.landed),
            (p1.depth, p1.next),
            p1.homes.at_open(),
        )
}

/// `record_ranges_right` is preserved.
#[verifier::opaque]
pub open(super) spec fn send_preserves_ranges<B: Backend, K: HostKernel<B>>() -> bool {
    forall|
        p0: PathView<B, K>,
        p1: PathView<B, K>,
        d: Deployment,
        w: Option<SubmittedInvocationStep<B, K>>,
    |
        path_state(p0, d) && #[trigger] sent_one(p0, p1, d, w) ==> record_ranges_right(
            d,
            p1.opened.1.raw,
            p1.opened.1.load_plan,
            p1.homes,
            p1.placed,
            p1.lists.2,
            (p1.pools, p1.stores),
        )
}

/// `names_right` is preserved.
#[verifier::opaque]
pub open(super) spec fn send_preserves_names<B: Backend, K: HostKernel<B>>() -> bool {
    forall|
        p0: PathView<B, K>,
        p1: PathView<B, K>,
        d: Deployment,
        w: Option<SubmittedInvocationStep<B, K>>,
    |
        path_state(p0, d) && #[trigger] sent_one(p0, p1, d, w) ==> names_right(
            d,
            p1.names,
            p1.sides,
            p1.lists,
            p1.next,
            p1.load,
            p1.homes,
        )
}

/// `tables_each` is preserved: an update is noted once its whole submission has been made, not
/// here.
#[verifier::opaque]
pub open(super) spec fn send_preserves_tables<B: Backend, K: HostKernel<B>>() -> bool {
    forall|
        p0: PathView<B, K>,
        p1: PathView<B, K>,
        d: Deployment,
        w: Option<SubmittedInvocationStep<B, K>>,
    |
        path_state(p0, d) && #[trigger] sent_one(p0, p1, d, w) ==> tables_each(
            (p1.opened.1.raw, p1.opened.1.load_plan),
            p1.opened.0.spec_plans(),
            (p1.update, p1.writers),
            (p1.homes.allocation_ranges_of_plans(), p1.homes.at_open()),
            p1.tables,
            (p1.lists.0, p1.lists.2),
            p1.next,
        )
}

/// `graphs_right` and `records_replayed` are preserved.
#[verifier::opaque]
pub open(super) spec fn send_preserves_graphs<B: Backend, K: HostKernel<B>>() -> bool {
    forall|
        p0: PathView<B, K>,
        p1: PathView<B, K>,
        d: Deployment,
        w: Option<SubmittedInvocationStep<B, K>>,
    |
        path_state(p0, d) && #[trigger] sent_one(p0, p1, d, w) ==> graphs_right::<B, K>(
            p1.opened.1.raw,
            p1.sides.devices(),
            p1.graphs,
            p1.replays,
            p1.opened.0,
        ) && records_replayed(p1.sides, p1.lists, p1.replays, p1.next)
}

/// `seen_right` is preserved.
#[verifier::opaque]
pub open(super) spec fn send_preserves_finished_records<B: Backend, K: HostKernel<B>>() -> bool {
    let said = |w: Option<SubmittedInvocationStep<B, K>>| true;
    forall|
        p0: PathView<B, K>,
        p1: PathView<B, K>,
        d: Deployment,
        w: Option<SubmittedInvocationStep<B, K>>,
    |
        path_state(p0, d) && #[trigger] sent_one(p0, p1, d, w) && said(w) ==> seen_right(
            d,
            p1.sides,
            p1.lists,
            (p1.finished_records, p1.next),
            (p1.landed.len(), first_waiting(p1.in_flight, p1.next)),
        )
}

/// A record made ready: its final frame, its work list, whether that is the captured list, which is
/// submitted with the plan's slices (`list_goes`), and what the steps chose.
type Made<'x> = (InvocationFrame, WorkList<'x>, bool, Ghost<PreparedInvocation>);

/// The path before a record and just before the runner, and the deployment.
type BeforeRunner<B, K> = (PathView<B, K>, PathView<B, K>, Deployment);

/// The state before a record was submitted: the path, the deployment, the table of the host cache
/// slots, the record and what its steps chose.
type BeforeCopy<B, K> = (
    PathView<B, K>,
    Deployment,
    Seq<HostCacheSlots>,
    SubmittedInvocationStep<B, K>,
    PreparedInvocation,
);

/// **The frame of a ready record is the plan's own, lent** (`SessionAllocations::lent`): once the
/// buffers of its slots, `y.at`, which are those of the plan's `takes`, have their bases back, the
/// next record may use it.
#[verifier::opaque]
spec fn frame_lent(
    d: DeploymentData,
    p: int,
    homes: SessionAllocations,
    takes: Seq<SlotTake>,
    frame: InvocationFrame,
    y: PreparedInvocation,
) -> bool {
    &&& 0 <= p < d.plans@.len() && homes.lent(d, p, frame, slotted(y.slot_homes)) && took_listed(
        takes,
        y.slot_homes,
    )
    &&& forall|i: int|
        0 <= i < takes.len() ==> (#[trigger] takes[i]).buffer < d.plans@[p].frame.buffers@.len()
}

/// `to` has the slots of `f` followed by those of `r`.
#[verifier::opaque]
spec fn joined<B: Backend>(f: TransferSlots<B>, r: TransferSlots<B>, to: TransferSlots<B>) -> bool {
    to.stage@ == f.stage@ + r.stage@ && to.reads@ == f.reads@ + r.reads@ && to.kept@ == f.kept@
        + r.kept@
}

/// The first `d` devices have their unused slots back, and the others are unchanged.
#[verifier::opaque]
spec fn unused_slots_returned_below<B: Backend>(
    old: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    now: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    d: int,
) -> bool {
    &&& now.0.len() == old.0.len() && now.1.len() == old.0.len() && old.1.len() == old.0.len()
    &&& forall|i: int| 0 <= i < d ==> joined(old.0[i], old.1[i], #[trigger] now.0[i])
    &&& forall|i: int| d <= i < old.0.len() ==> #[trigger] now.0[i] == old.0[i]
    &&& forall|i: int| d <= i < old.0.len() ==> #[trigger] now.1[i] == old.1[i]
}

/// `unused_slots_returned_below` for one more device.
proof fn lemma_back_step<B: Backend>(
    old: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    now: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    d: int,
    to: TransferSlots<B>,
    x: TransferSlots<B>,
)
    requires
        unused_slots_returned_below(old, now, d),
        0 <= d < old.0.len(),
        joined(now.0[d], now.1[d], to),
    ensures
        unused_slots_returned_below(old, (now.0.update(d, to), now.1.update(d, x)), d + 1),
{
    reveal(unused_slots_returned_below);
}

/// `unused_slots_returned_below` for all devices gives `rest_back`.
proof fn lemma_back_done<B: Backend>(
    old: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    now: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
)
    requires
        unused_slots_returned_below(old, now, old.0.len() as int),
    ensures
        rest_back(old.0, old.1, now.0),
{
    reveal(unused_slots_returned_below);
    reveal(rest_back);
    reveal(joined);
    assert forall|d: int| 0 <= d < old.0.len() implies (#[trigger] now.0[d]).stage@
        == old.0[d].stage@ + old.1[d].stage@ && now.0[d].reads@ == old.0[d].reads@ + old.1[d].reads@
        && now.0[d].kept@ == old.0[d].kept@ + old.1[d].kept@ by {
        assert(joined(old.0[d], old.1[d], now.0[d]));
    }
}

/// Frees the unused slots of device `d`.
fn give_one<B: Backend>(
    free: &mut Vec<TransferSlots<B>>,
    rest: &mut Vec<TransferSlots<B>>,
    d: usize,
) -> (o: Ghost<(TransferSlots<B>, TransferSlots<B>)>)
    requires
        d < old(free)@.len() && old(rest)@.len() == old(free)@.len(),
    ensures
        final(free)@ == old(free)@.update(d as int, o@.0) && final(rest)@ == old(rest)@.update(
            d as int,
            o@.1,
        ),
        joined(old(free)@[d as int], old(rest)@[d as int], o@.0),
{
    let mut x = rest.remove(d);
    let mut to = free.remove(d);
    to.stage.append(&mut x.stage);
    to.reads.append(&mut x.reads);
    to.kept.append(&mut x.kept);
    let ghost o = (to, x);
    free.insert(d, to);
    rest.insert(d, x);
    proof {
        reveal(joined);
        assert(free@ =~= old(free)@.update(d as int, o.0));
        assert(rest@ =~= old(rest)@.update(d as int, o.1));
    }
    Ghost(o)
}

/// Frees the slots that a record did not use.
fn give_rest<B: Backend>(free: &mut Vec<TransferSlots<B>>, rest: &mut Vec<TransferSlots<B>>)
    requires
        old(rest)@.len() == old(free)@.len(),
    ensures
        rest_back(old(free)@, old(rest)@, final(free)@),
{
    let ghost s0 = (free@, rest@);
    let n = free.len();
    let mut d: usize = 0;
    proof {
        reveal(unused_slots_returned_below);
    }
    while d < n
        invariant
            d <= n == s0.0.len() && free@.len() == n && rest@.len() == n,
            unused_slots_returned_below(s0, (free@, rest@), d as int),
        decreases n - d,
    {
        let ghost now = (free@, rest@);
        let o = give_one(free, rest, d);
        proof {
            lemma_back_step(s0, now, d as int, o@.0, o@.1);
        }
        d += 1;
    }
    proof {
        lemma_back_done(s0, (free@, rest@));
    }
}

/// **The state between two records holds again**, whether the record was submitted (`w`) or refused
/// before the runner. If the path has ended, nothing is required of the table of the host cache
/// slots, `host_cache_slots`.
proof fn lemma_sent_or_not<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: Option<SubmittedInvocationStep<B, K>>,
    takes: Seq<PlanTakes>,
    host_cache_slots: Seq<HostCacheSlots>,
)
    requires
        path_state(p0, d) && ready_for(p0, takes),
        w matches Some(y) ==> submitted_record_applied(p0, p1, d, y),
        w is None ==> refused(p0, p1),
    ensures
        sent_one(p0, p1, d, w) && path_state(p1, d) && ready_for(p1, takes) && p1.opened
            == p0.opened && p1.writers == p0.writers,
        !p1.sides.live() ==> host_cache_table_right(host_cache_slots, p1),
{
    assert(sent_one(p0, p1, d, w)) by {
        reveal(sent_one);
    }
    lemma_state_sent(p0, p1, d, w);
    lemma_ready_sent(p0, p1, d, w, takes);
    reveal(host_cache_table_right);
}

impl<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> PathParts<'a, L, R, F, B, K> {
    /// The view's fields that a record writes or reads, one by one.
    pub(super) proof fn lemma_view(&self)
        ensures
            self@.sides == self.sides && self@.ends == self.ends@ && self@.finished_at_submission
                == self.notes@.handed && self@.finished_records == self.notes@.seen && self@.next
                == self.next && self@.in_flight == self.out@ && self@.free == self.free@,
            self@.homes == self.homes && self@.names == self.names && self@.side_indices
                == self.side_indices && self@.lists == self.notes@.lists && self@.placed
                == self.notes@.placed,
            self@.host == (self.startup.host_kernel(), self.units@) && self@.opened.1.raw
                == self.startup.served().raw(),
            self@.opened.0 == self.startup.spec_opened_plans() && self@.replays == self.runs@
                && self@.graphs == self.graphs,
    {
        reveal(PathParts::view);
    }

    /// **What a record leaves unchanged, from `self` to `now`**: every field of the view that
    /// `sent_same` names, and the slots in use as long as the submissions in flight are the same.
    pub(super) proof fn lemma_moved(&self, now: &Self)
        requires
            now.startup == self.startup && now.comms == self.comms && now.graphs == self.graphs
                && now.runs == self.runs && now.units == self.units,
            now.side_indices == self.side_indices && now.depth == self.depth && now.landed
                == self.landed && now.update == self.update && now.writers == self.writers
                && now.covered == self.covered,
            now.notes@ == (PathNotes {
                lists: now.notes@.lists,
                placed: now.notes@.placed,
                handed: now.notes@.handed,
                ..self.notes@
            }),
        ensures
            sent_same(self@, now@),
            now.out@ == self.out@ ==> now@.busy == self@.busy,
            now@.busy == busy_ranges(
                now.out@,
                now@.landed.map_values(|y: ((nat, int), FinishedReadback<B>)| y.1),
            ),
            self@.busy == busy_ranges(
                self.out@,
                self@.landed.map_values(|y: ((nat, int), FinishedReadback<B>)| y.1),
            ),
    {
        reveal(PathParts::view);
        assert(now@.landed.map_values(|y: ((nat, int), FinishedReadback<B>)| y.1) =~= now.landed@);
        assert(self@.landed.map_values(|y: ((nat, int), FinishedReadback<B>)| y.1)
            =~= self.landed@);
    }

    /// The view does not contain the table of the host cache slots.
    pub(super) proof fn lemma_view_without_host_cache_slots(&self, now: &Self)
        requires
            *now == (PathParts { host_cache_slots: now.host_cache_slots, ..*self }),
        ensures
            now@ == self@,
    {
        reveal(PathParts::view);
    }

    /// **Updates the table of the host cache slots after a completely submitted record**: a copy
    /// holds the slots that it was given, and from then on the slots that it filled count as filled
    /// by it.
    fn record_host_cache_slots(&mut self, a: &InvocationRequest<'_>, s: Ghost<BeforeCopy<B, K>>)
        requires
            submitted_record_applied(s@.0, old(self)@, s@.1, s@.3)
                && s@.3.runner_call.tickets is Some && s@.3.request == a.asked() && s@.3.slot_homes
                == s@.4.slot_homes && s@.3.framed.0 == s@.4.framed,
            path_state(s@.0, s@.1) && ready_for(s@.0, old(self).takes@) && host_cache_table_right(
                s@.2,
                s@.0,
            ),
            a.plan < s@.0.opened.1.raw.plans@.len(),
            old(self).host_cache_slots.by_gpu@.len() > 0 ==> table_right::<B>(
                old(self).host_cache_slots.by_gpu@,
                old(self)@.free,
            ),
            host_cache_slots_prepared::<B>(
                s@.0.opened.0.spec_plans()[a.plan as int].spec_plan_invocation_kind() is Copies,
                (old(self).takes@[a.plan as int].takes@, s@.0.side_indices, a.named_slots@),
                (s@.2, old(self).host_cache_slots.by_gpu@),
                s@.3.runner_call.slots.0,
                s@.3.runner_call.record.ws,
                s@.4.slot_homes,
            ),
            took_listed(old(self).takes@[a.plan as int].takes@, s@.4.slot_homes),
        ensures
            *final(self) == (PathParts {
                host_cache_slots: final(self).host_cache_slots,
                ..*old(self)
            }),
            host_cache_table_right(final(self).host_cache_slots.by_gpu@, final(self)@),
            s@.0.opened.0.spec_plans()[a.plan as int].spec_plan_invocation_kind() is Copies
                ==> restored_from_named_slots(
                final(self)@,
                s@.0.lists.0.len() as int,
                a.plan as int,
                a.named_slots@,
            ),
    {
        let ghost (q, p0, t0) = (*self, s@.0, s@.2);
        proof {
            q.lemma_view();
            lemma_state(p0, s@.1);
            lemma_opened_plan::<B, K>(p0.opened.0, p0.opened.1, p0.host.0, a.plan as int);
            p0.homes.lemma_fits(p0.opened.1.raw, a.plan as int);
            lemma_plan_ready(p0, self.takes@, a.plan as int);
            reveal(plan_ready);
            assert(self@.opened == p0.opened && self@.side_indices == p0.side_indices && self@.next
                == p0.next + 1 && p0.next < u64::MAX) by {
                reveal(submitted_record_applied);
            }
            assert(path_slots_valid(p0)) by {
                reveal(path_state);
            }
        }
        if matches!(self.startup.plans().plan(a.plan).plan_invocation_kind(), InvocationKind::Copies) {
            let ghost t1 = self.host_cache_slots.by_gpu@;
            let from = (self.takes[a.plan].takes.as_slice(), &self.side_indices, a.named_slots);
            proof {
                reveal(host_cache_slots_prepared);
                reveal(took_named_slots);
                lemma_takes_mapped(
                    (p0.opened.1.raw, a.plan as int),
                    (p0.homes.at_open(), p0.homes.of_plan(a.plan as int)),
                    (from.0@, *from.1, a.named_slots@),
                    (t0, t1),
                    s@.4.slot_homes,
                );
            }
            note_fills(&mut self.host_cache_slots.by_gpu, from, self.next - 1);
            let held = slots_held(from);
            self.host_cache_slots.out.push_back((self.next - 1, held));
            proof {
                q.lemma_view_without_host_cache_slots(self);
                lemma_host_cache_table_after_copy(
                    p0,
                    self@,
                    s@.1,
                    s@.3,
                    (from.0@, *from.1, a.named_slots@),
                    (t0, t1, self.host_cache_slots.by_gpu@),
                    (p0.homes.at_open(), p0.homes.of_plan(a.plan as int)),
                );
            }
        } else {
            proof {
                reveal(host_cache_slots_prepared);
                lemma_host_cache_table_after_step(p0, self@, s@.1, s@.3, t0);
            }
        }
    }

    /// Ends the path before its record reached the runner.
    fn refuse(&mut self, p0: Ghost<PathView<B, K>>)
        requires
            made_ready(p0@, old(self)@, None),
        ensures
            final(self).startup == old(self).startup && final(self).table == old(self).table
                && final(self).takes == old(self).takes && final(self).covered == old(self).covered
                && final(self).next == old(self).next,
            refused(p0@, final(self)@) && final(self).host_cache_slots == old(
                self,
            ).host_cache_slots,
            !final(self)@.sides.live() && final(self)@.next == p0@.next,
    {
        let ghost q = *self;
        proof {
            q.lemma_view();
            assert(self.sides.inv()) by {
                reveal(made_ready);
            }
        }
        self.sides.end();
        proof {
            self.lemma_view();
            q.lemma_moved(self);
            lemma_refused(p0@, q@, self@);
        }
    }

    /// **Makes the record ready** (`make_ready`), over the path's own fields. `Err`: a step was
    /// refused, and the path has ended.
    fn prepare_record<'x>(&mut self, a: &InvocationRequest<'x>) -> (r: Result<
        Made<'x>,
        PathFault,
    >) where 'a: 'x
        requires
            path_state(old(self)@, old(self).startup.served().d()) && old(self).ready(),
            ask_right(old(self)@, old(self).startup.served().d(), a.asked()),
        ensures
            final(self).startup == old(self).startup && final(self).table == old(self).table
                && final(self).takes == old(self).takes && final(self).covered == old(self).covered
                && final(self).next == old(self).next,
            final(self).host_cache_slots.out == old(self).host_cache_slots.out,
            r is Ok && final(self).host_cache_slots.by_gpu@.len() > 0 ==> table_right::<B>(
                final(self).host_cache_slots.by_gpu@,
                final(self)@.free,
            ),
            r matches Ok(y) ==> host_cache_slots_prepared::<B>(
                old(
                    self,
                )@.opened.0.spec_plans()[a.plan as int].spec_plan_invocation_kind() is Copies,
                (old(self).takes@[a.plan as int].takes@, old(self)@.side_indices, a.named_slots@),
                (old(self).host_cache_slots.by_gpu@, final(self).host_cache_slots.by_gpu@),
                final(self).scratch_slots@,
                y.1@,
                y.3@.slot_homes,
            ),
            r matches Ok(y) ==> old(self).next < u64::MAX && made_ready(
                old(self)@,
                final(self)@,
                Some(
                    (
                        old(self).startup.served().d(),
                        a.asked(),
                        final(self).scratch_slots@,
                        y.0,
                        y.1@,
                        y.3@,
                    ),
                ),
            ) && list_goes(old(self)@, a.plan as int, (y.0, y.1@), y.2) && holds_unsliced_events(
                y.1,
                slices_sent(old(self)@.replays[a.plan as int], y.2),
            ),
            r matches Ok(y) ==> a.plan < final(self).takes@.len() && frame_lent(
                old(self)@.opened.1.raw,
                a.plan as int,
                final(self)@.homes,
                final(self).takes@[a.plan as int].takes@,
                y.0,
                y.3@,
            ),
            r is Err ==> refused(old(self)@, final(self)@) && !final(self)@.sides.live()
                && final(self)@.next == old(self)@.next,
            r matches Err(e) ==> !(e is Submit),
    {
        let ghost (q, p0, d0) = (*self, self@, self.startup.served().d());
        proof {
            q.lemma_view();
            lemma_ask(p0, d0, a.asked());
            lemma_state(p0, d0);
            lemma_state_lists(p0, d0, a.plan as int);
            lemma_opened_plan::<B, K>(p0.opened.0, p0.opened.1, p0.host.0, a.plan as int);
            lemma_plan_ready(p0, self.takes@, a.plan as int);
        }
        let r = if self.next == u64::MAX {
            proof {
                reveal(names_moved);
            }
            Err(PathFault::Numbers)
        } else {
            let host = (self.startup.kernel(), self.units.as_slice());
            let from = (self.startup.deployment().data(), host, &self.side_indices);
            let plan = (self.startup.plans().plan(a.plan), &self.runs[a.plan], &self.takes[a.plan]);
            make_ready(
                from,
                plan,
                a,
                &mut self.homes,
                &mut self.names,
                (&mut self.free, &mut self.scratch_slots, &mut self.host_cache_slots.by_gpu),
                Ghost((p0, d0)),
            )
        };
        let ghost made = r;
        proof {
            self.lemma_view();
            q.lemma_moved(self);
            lemma_made_ready(
                p0,
                self@,
                match made {
                    Ok(y) => Some((d0, a.asked(), self.scratch_slots@, y.0, y.1@, y.3@)),
                    Err(_) => None,
                },
            );
        }
        if r.is_err() {
            self.refuse(Ghost(p0));
        }
        r
    }

    /// **Notes a record that the runner was given** (`by`): the lists, its homes, and on Ok its
    /// tickets, the slots that it did not use and the next number. `p`: the path before the record
    /// and just before the runner, and the deployment.
    fn note_sent(
        &mut self,
        a: &InvocationRequest<'_>,
        light: bool,
        r: Result<DeviceTickets<B>, InvocationRefused>,
        y: Ghost<PreparedInvocation>,
        by: Ghost<RunnerCall<B, K>>,
        p: Ghost<BeforeRunner<B, K>>,
    ) -> (o: (Result<(), PathFault>, Ghost<SubmittedInvocationStep<B, K>>))
        requires
            made_ready(
                p@.0,
                p@.1,
                Some((p@.2, a.asked(), by@.slots.0, by@.record.frame, by@.record.ws, y@)),
            ),
            sent_same(p@.1, old(self)@) && old(self)@.lists == p@.1.lists && old(self)@.placed
                == p@.1.placed && old(self)@.next == p@.1.next,
            old(self)@.in_flight == p@.1.in_flight && old(self)@.free == p@.1.free && old(
                self,
            )@.homes == p@.1.homes && old(self)@.names == p@.1.names,
            p@.1.busy == busy_ranges(
                p@.1.in_flight,
                p@.1.landed.map_values(|y: ((nat, int), FinishedReadback<B>)| y.1),
            ),
            runner_said(by@) && by@.sides == (p@.0.sides, old(self).sides) && by@.host == p@.0.host,
            same_end(p@.0.ends.other_queue_end(is_copy(p@.0, a.plan as int)), by@.seen.0) && old(
                self,
            )@.ends == p@.0.ends && old(self)@.finished_at_submission
                == p@.0.finished_at_submission,
            by@.record.k == old(self).next && by@.slots.1 == old(self).scratch_slots@,
            r is Ok ==> record_replayed(old(self).sides, by@.record, p@.0.replays[a.plan as int]),
            r is Ok <==> by@.tickets is Some,
            r matches Ok(f) ==> by@.tickets->Some_0.1 == f,
            old(self).next < u64::MAX && (!a.starts_submission ==> old(self).out@.len() > 0),
            light == is_copy(p@.0, a.plan as int),
        ensures
            final(self).startup == old(self).startup && final(self).table == old(self).table
                && final(self).takes == old(self).takes && final(self).covered == old(self).covered
                && final(self).sides == old(self).sides,
            final(self).host_cache_slots == old(self).host_cache_slots && final(self)@.free.len()
                == old(self)@.free.len(),
            r is Ok ==> forall|e: int|
                0 <= e < old(self)@.free.len() ==> (#[trigger] final(self)@.free[e]).kept@ == old(
                    self,
                )@.free[e].kept@,
            submitted_record_applied(p@.0, final(self)@, p@.2, o.1@) && o.1@.request == a.asked()
                && o.1@.runner_call == by@ && o.1@.slot_homes == y@.slot_homes && o.1@.framed == (
                y@.framed,
                y@.named,
            ),
            o.0 is Ok <==> r is Ok,
            o.0 matches Err(e) ==> reached(e, old(self).next as int),
            final(self).next == old(self).next + if r is Ok {
                1int
            } else {
                0int
            },
    {
        let ghost (q, p0) = (*self, p@.0);
        let ghost w = SubmittedInvocationStep {
            request: a.asked(),
            framed: (y@.framed, y@.named),
            slot_homes: y@.slot_homes,
            free: q.free@,
            runner_call: by@,
        };
        proof {
            q.lemma_view();
            lemma_ready(
                p0,
                p@.1,
                (p@.2, a.asked(), by@.slots.0, by@.record.frame, by@.record.ws, y@),
            );
            lemma_took_len(p0, a.asked(), (q.homes, q.free@), by@, y@);
        }
        self.notes = Ghost(
            PathNotes {
                lists: (
                    p0.lists.0.push(w.runner_call.record),
                    p0.lists.1,
                    p0.lists.2.push(sub_of(w.request, w.runner_call.record.frame)),
                ),
                placed: placed_too(
                    p0.placed,
                    p0.next as int,
                    record_ranges_ran(p0.opened.1.raw, q.homes, w.request.plan, w.slot_homes),
                ),
                handed: p0.finished_at_submission.push(p0.finished_records),
                ..self.notes@
            },
        );
        let k = self.next;
        let o = match r {
            Ok(f) => {
                give_rest(&mut self.free, &mut self.scratch_slots);
                self.out.put(a.starts_submission, light, k, f);
                self.next = k + 1;
                Ok(())
            },
            Err(refused) => Err(PathFault::Submit { record: k, refused }),
        };
        proof {
            self.lemma_view();
            q.lemma_moved(self);
            if r is Ok {
                assert(in_flight_extended(
                    p0.in_flight,
                    self@.in_flight,
                    a.starts_submission,
                    p0.next,
                    by@.tickets->Some_0.1,
                )) by {
                    reveal(in_flight_extended);
                }
                assert(is_copy(p0, a.plan as int) ==> a.starts_submission) by {
                    reveal(made_ready);
                    reveal(record_ready);
                    reveal(ask_right);
                }
            }
            lemma_submitted_record_applied(p0, p@.1, self@, p@.2, w, y@);
            if r is Ok {
                assert(q.free@.len() == q.free.len());
                lemma_none_left(p0, self@, p@.2, w);
            }
        }
        (o, Ghost(w))
    }

    /// **Submits the record that `prepare_record` made ready** and then notes it. A captured list
    /// is submitted with the plan's slices, one replay each, and the plan's own list launch by
    /// launch. `p`: the path before the record, and the deployment.
    fn submit_prepared_record(
        &mut self,
        a: &InvocationRequest<'_>,
        rec: (InvocationFrame, WorkList<'_>, bool),
        y: Ghost<PreparedInvocation>,
        p: Ghost<(PathView<B, K>, Deployment)>,
    ) -> (r: (Result<(), PathFault>, Ghost<SubmittedInvocationStep<B, K>>))
        requires
            made_ready(
                p@.0,
                old(self)@,
                Some((p@.1, a.asked(), old(self).scratch_slots@, rec.0, rec.1@, y@)),
            ),
            list_goes(p@.0, a.plan as int, (rec.0, rec.1@), rec.2),
            holds_unsliced_events(rec.1, slices_sent(p@.0.replays[a.plan as int], rec.2)),
            old(self).next < u64::MAX,
            !a.starts_submission ==> old(self).out@.len() > 0,
            path_state(p@.0, p@.1) && p@.0.sides.live(),
            a.plan < p@.0.opened.0.spec_plans().len() && a.plan < old(self).takes@.len()
                && frame_lent(
                p@.0.opened.1.raw,
                a.plan as int,
                old(self)@.homes,
                old(self).takes@[a.plan as int].takes@,
                rec.0,
                y@,
            ),
        ensures
            final(self).startup == old(self).startup && final(self).table == old(self).table
                && final(self).takes == old(self).takes && final(self).covered == old(self).covered,
            final(self).host_cache_slots == old(self).host_cache_slots && final(self)@.free.len()
                == old(self)@.free.len(),
            r.0 is Ok ==> forall|e: int|
                0 <= e < old(self)@.free.len() ==> (#[trigger] final(self)@.free[e]).kept@ == old(
                    self,
                )@.free[e].kept@,
            r.0 is Ok <==> r.1@.runner_call.tickets is Some,
            r.0 is Ok ==> r.1@.runner_call.slots.0 == old(self).scratch_slots@,
            r.0 is Ok ==> r.1@.runner_call.record.ws == rec.1@ && r.1@.runner_call.record.frame
                == rec.0 && r.1@.slot_homes == y@.slot_homes && r.1@.framed == (
                y@.framed,
                y@.named,
            ),
            submitted_record_applied(p@.0, final(self)@, p@.1, r.1@) && r.1@.request == a.asked(),
            final(self)@.sides.live() == (r.0 is Ok),
            final(self)@.next == p@.0.next + if r.0 is Ok {
                1nat
            } else {
                0nat
            },
            r.0 matches Err(e) ==> reached(e, p@.0.next as int),
    {
        let ghost (q, p0) = (*self, p@.0);
        proof {
            q.lemma_view();
            lemma_ready(p0, q@, (p@.1, a.asked(), self.scratch_slots@, rec.0, rec.1@, y@));
            assert(a.plan < self.runs@.len()) by {
                reveal(list_goes);
            }
        }
        let light = self.plan_is_copy(a.plan);
        let host = (self.startup.kernel(), self.units.as_slice());
        let (frame, works, whole) = rec;
        let rec = InvocationToSubmit { k: self.next, events: &works, frame };
        let slices = slices_of_record(&self.runs[a.plan], whole);
        let runs = ReplaySlices { at: slices, graphs: &self.graphs };
        proof {
            let all = p0.replays[a.plan as int].slices@;
            if whole {
                assert(slices@ =~= all.subrange(all.len() - slices@.len(), all.len() as int));
                lemma_last_slices(slices@, all);
            }
            lemma_runs_go(p0, a.plan as int, (rec.frame, rec.events@), whole, runs);
            lemma_all_go(p0, a.plan as int, (rec.frame, rec.events@), whole);
            // The planted case `mut-path-slice-left-out` fails only at `hand_over`, by
            // `list_may_go`: its slices are the plan's without the first, whose launches the
            // builder and the runner both take one by one.
            if !whole {
                assert(slices@ =~= Seq::empty());
            }
        }
        let tracked seen = self.ends.borrow().lend(is_copy(p0, a.plan as int));
        proof {
            lemma_lent(p0, p@.1, is_copy(p0, a.plan as int), seen);
        }
        let (r, by) = hand_over(
            &mut self.sides,
            &rec,
            host,
            &runs,
            &mut self.scratch_slots,
            Tracked(seen),
            Ghost((p0, a.plan as int)),
        );
        proof {
            lemma_lent_parts(
                p0.opened.1.raw,
                a.plan as int,
                q@.homes,
                self.takes@[a.plan as int].takes@,
                rec.frame,
                y@,
            );
            lemma_ready_homes(p0, q@, (p@.1, a.asked(), by@.slots.0, rec.frame, rec.events@, y@));
        }
        reset_frame(
            &mut self.homes,
            Ghost(p0.opened.1.raw),
            a.plan,
            rec.frame,
            self.takes[a.plan].takes.as_slice(),
            Ghost(y@.slot_homes),
        );
        let ghost now = PathView { homes: self.homes, ..q@ };
        proof {
            if r is Ok {
                lemma_record_replayed_as_given(p0, a.plan as int, by@.record, whole, self.sides);
            }
            self.lemma_view();
            q.lemma_moved(self);
            lemma_ready_but_spare(
                p0,
                (q@, now),
                (p@.1, a.asked(), by@.slots.0, by@.record.frame, by@.record.ws, y@),
            );
        }
        let (o, w) = self.note_sent(a, light, r, y, by, Ghost((p0, now, p@.1)));
        proof {
            self.lemma_view();
        }
        (o, w)
    }

    /// **Submits one record.** On Ok it is in flight and counted, and its tickets are in `out`. On
    /// Err the path has ended for good: the record is on the lists as far as it got, or it was
    /// refused before the runner. In both cases every group holds.
    pub(super) fn send_record(&mut self, a: &InvocationRequest<'_>) -> (r: Result<(), PathFault>)
        requires
            path_state(old(self)@, old(self).startup.served().d()) && old(self).ready(),
            ask_right(old(self)@, old(self).startup.served().d(), a.asked()),
        ensures
            path_state(final(self)@, final(self).startup.served().d()) && final(self).ready(),
            final(self).startup == old(self).startup && final(self).table == old(self).table
                && final(self).takes == old(self).takes && final(self).covered == old(self).covered,
            final(self)@.sides.live() == (r is Ok),
            final(self)@.next == old(self)@.next + if r is Ok {
                1nat
            } else {
                0nat
            },
            exists|w: Option<SubmittedInvocationStep<B, K>>| #[trigger]
                sent_one(old(self)@, final(self)@, final(self).startup.served().d(), w) && (
                w matches Some(y) ==> y.request == a.asked()) && (r is Ok ==> w is Some) && (
                r matches Err(e) ==> fault_says(e, w is Some, old(self)@.next as int)),
            // A copy restored what the record that its caller named left in the slots.
            r is Ok && old(
                self,
            )@.opened.0.spec_plans()[a.plan as int].spec_plan_invocation_kind() is Copies
                ==> restored_from_named_slots(
                final(self)@,
                old(self)@.lists.0.len() as int,
                a.plan as int,
                a.named_slots@,
            ),
    {
        let ghost (p0, d0) = (self@, self.startup.served().d());
        let (frame, works, whole, y) = match self.prepare_record(a) {
            Ok(x) => x,
            Err(e) => {
                proof {
                    lemma_sent_or_not(
                        p0,
                        self@,
                        d0,
                        None,
                        self.takes@,
                        self.host_cache_slots.by_gpu@,
                    );
                }
                return Err(e);
            },
        };
        proof {
            lemma_ask(p0, d0, a.asked());
            lemma_state(p0, d0);
            lemma_opened_plan::<B, K>(p0.opened.0, p0.opened.1, p0.host.0, a.plan as int);
            self.lemma_view();
            lemma_ready(p0, self@, (d0, a.asked(), self.scratch_slots@, frame, works@, y@));
            lemma_lent_parts(
                p0.opened.1.raw,
                a.plan as int,
                self@.homes,
                self.takes@[a.plan as int].takes@,
                frame,
                y@,
            );
        }
        let ghost made = self@.free;
        let (r, w) = self.submit_prepared_record(a, (frame, works, whole), y, Ghost((p0, d0)));
        let ghost gone = *self;
        if r.is_ok() {
            proof {
                if gone.host_cache_slots.by_gpu@.len() > 0 {
                    lemma_rows_kept::<B>(gone.host_cache_slots.by_gpu@, made, gone@.free);
                }
            }
            self.record_host_cache_slots(
                a,
                Ghost((p0, d0, old(self).host_cache_slots.by_gpu@, w@, y@)),
            );
        }
        proof {
            gone.lemma_view_without_host_cache_slots(self);
            lemma_sent_or_not(p0, self@, d0, Some(w@), self.takes@, self.host_cache_slots.by_gpu@);
        }
        r
    }
}

} // verus!
