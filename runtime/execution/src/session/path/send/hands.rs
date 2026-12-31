//! One record handed to the runner, and what is known of its frame, its parts and its evidence when
//! it went or came back.
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{
    EventWork, HeldSets, SlotBytesLeft, LogOwner, InvocationTickets, entries_match_events,
    events_in_order, evidence_held, held_tokens_have_origin, host_done_held, hosts_bind, kept_good,
    kept_held, kept_so_far, lemma_placed_len, placed_ok, host_units_ran_from, record_start,
    same_owners, latest_end_origin, seen_latest, slots_used, staging_slots_preserved,
    tickets_slots, works_fit,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::between::{
    DeviceTickets, SubmissionStates, FinishedReadback, flying_ok, grew, lemma_grew_facts,
    lemma_grew_placed, lemma_handed, lemma_may_submit, lemma_sent, ready_for_record, same_tickets,
    submission_matches_record, slots_ready_for_record,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::kept::InvocationSubmission;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::runs_at::runs_fit;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::sent_replayed::{
    lemma_rest_within, replays_sent, slices_within,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::work_list::holds_unsliced_events;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{InvocationFrame, frame_args};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::held::same_end;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host_sources::{HostAddresses, LiveHostSlice};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use crate::session::homes::AllocationRange;
#[cfg(verus_keep_ghost)]
use crate::session::homes::fixed::bases_in_order;
#[cfg(verus_keep_ghost)]
use crate::session::homes::opened::{SessionAllocations, framed, given_named};
#[cfg(verus_keep_ghost)]
use crate::session::homes::slots::args_with_slots;
#[cfg(verus_keep_ghost)]
use crate::session::path::busy_ranges;
#[cfg(verus_keep_ghost)]
use crate::session::path::ends_kept::lemma_ends_sent;
#[cfg(verus_keep_ghost)]
use crate::session::path::graphs::{lemma_graphs_sent, record_replayed};
#[cfg(verus_keep_ghost)]
use crate::session::path::groups::*;
#[cfg(verus_keep_ghost)]
use crate::session::path::homes::lemma_send_preserves_ranges;
#[cfg(verus_keep_ghost)]
use crate::session::path::lists::{lemma_frames_fit, lemma_lists_sent};
#[cfg(verus_keep_ghost)]
use crate::session::path::names::lemma_names_sent;
#[cfg(verus_keep_ghost)]
use crate::session::path::outs::is_copy;
#[cfg(verus_keep_ghost)]
use crate::session::path::prepare::list_may_go;
#[cfg(verus_keep_ghost)]
use crate::session::path::released_slots::seen::lemma_seen_sent;
#[cfg(verus_keep_ghost)]
use crate::session::path::rows::lemma_rows_sent;
#[cfg(verus_keep_ghost)]
use crate::session::path::slots::lemma_slots_sent;
#[cfg(verus_keep_ghost)]
use crate::session::path::tables::lemma_tables_sent;
#[cfg(verus_keep_ghost)]
use super::{
    GhostInvocationRequest, PreparedInvocation, RunnerCall, SubmittedInvocationStep, ask_right,
    frame_fits, frame_gives, frames_fit, record_ranges_ran, send_preserves_ranges,
    in_flight_extended, made_ready, named_of, names_moved, placed_said, placed_too, record_ready,
    refused, rest_back, runner_said, send_preserves_finished_records, send_preserves_graphs,
    send_preserves_lists, send_preserves_names, send_preserves_sides, send_preserves_slots,
    send_preserves_tables, sent_one, sent_same, slots_give, sub_of, submitted_record_applied,
    whole_said,
};
use coral_runtime_runner::runner::record::{InvocationToSubmit, TransferSlots};
use coral_runtime_runner::runner::record::between::sort_tickets;
use coral_runtime_runner::runner::record::runs_at::ReplaySlices;
use coral_runtime_runner::runner::sides::Sides;
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
use coral_runtime_plugin::plugin::held::SeenEnd;
use crate::session::path::view::PathView;
use super::Handed;
use vstd::prelude::*;

verus! {

/// `whole_said`, from what the runner gives on Ok (`lemma_handed`, `sort_tickets`).
pub(super) proof fn lemma_whole_said<B: Backend, K: HostKernel<B>>(
    h: RunnerCall<B, K>,
    t: InvocationTickets<B>,
    f: DeviceTickets<B>,
)
    requires
        h.placed_count == h.record.ws.len(),
        ready_for_record(h.sides.1, h.seen.1, h.record.k + 1) && slots_ready_for_record(
            h.sides.1,
            h.slots.1,
            h.record.k + 1,
        ),
        submission_matches_record(
            SubmissionStates { s: h.sides, k: h.record.k, sl: h.slots, n: h.host.1.len() },
            h.record.ws,
            t,
        ) && t.placed@ == h.record.placed,
        flying_ok(h.sides.1, h.record.k, h.record.ws, f) && same_tickets(h.record.ws, t, f),
        tickets_slots::<B>(
            h.sides.1,
            h.record.k,
            h.record.ws,
            t.uploads@,
            t.reads@,
            t.ticket_events@,
        ),
        forall|d: int|
            0 <= d < h.slots.0.len() ==> staging_slots_preserved::<B>(
                h.slots.0[d],
                #[trigger] h.slots.1[d],
            ) && h.slots.1[d].reads@.is_prefix_of(h.slots.0[d].reads@),
        forall|d: usize|
            d < h.slots.0.len() ==> #[trigger] slots_used::<B>(
                h.slots.0[d as int],
                h.slots.1[d as int],
                h.record.ws,
                d,
            ),
        kept_so_far(
            h.sides.1,
            h.slots,
            (h.record.k, h.record.ws),
            h.record.placed,
            t,
            h.record.ws.len() as int,
        ) && kept_good(h.sides.1, h.slots.1, record_start(h.record.k)),
        f.kept@ == t.kept@ && f.host_cache_evidence@ == t.host_cache_evidence@,
        latest_end_origin::<B>(
            h.seen.0,
            h.record.ws,
            h.record.placed,
            h.sides.1,
            h.record.ws.len() as int,
            h.seen.1,
        ),
        seen_latest::<B>(
            h.sides.1,
            h.record.ws,
            h.record.placed,
            h.record.ws.len() as int,
            h.seen.1,
        ),
    ensures
        whole_said(h, t, f),
{
    reveal(whole_said);
}

/// `placed_said`, from its parts.
pub(super) proof fn lemma_placed_said<B: Backend, K: HostKernel<B>>(h: RunnerCall<B, K>)
    requires
        h.sides.0.inv() && h.sides.1.inv() && same_owners(h.sides.0, h.sides.1) && h.slots.1.len()
            == h.slots.0.len(),
        ready_for_record(h.sides.0, h.seen.0, h.record.k) && slots_ready_for_record(
            h.sides.0,
            h.slots.0,
            h.record.k,
        ),
        h.record.ws.len() > 0 && events_in_order(h.record.k, h.record.ws) && works_fit(
            h.record.ws,
            h.host.1.len(),
            h.sides.0,
        ),
        hosts_bind(h.host.0, h.host.1, h.record.ws, frame_args(h.record.frame)),
        0 <= h.placed_count <= h.record.ws.len() && placed_ok(
            h.sides,
            h.record.k,
            h.record.ws,
            h.record.placed,
            h.placed_count,
        ),
        entries_match_events(
            h.host,
            (h.record.k, h.record.frame, h.record.ws),
            h.sides.1,
            h.record.placed,
            (h.record.held, h.record.left),
        ),
        evidence_held::<B>(h.slots.0, h.record.ws, h.record.held) && host_done_held::<B>(
            h.sides.1,
            h.record.ws,
            h.record.placed,
            h.record.held,
        ),
        held_tokens_have_origin::<B>(
            h.slots.0,
            h.seen.0,
            h.record.ws,
            h.record.placed,
            h.record.held,
            h.sides.1,
        ),
        host_units_ran_from::<B>(h.sides.0, h.sides.1, h.record.ws, h.record.placed, h.record.left)
            && kept_held::<B>(h.slots.0, h.record.ws, h.record.held, h.record.left),
    ensures
        placed_said(h),
        grew(h.sides.0, h.sides.1),
{
    reveal(placed_said);
    lemma_grew_placed(
        h.sides.0,
        h.sides.1,
        h.record.k,
        h.record.ws,
        h.record.placed,
        h.placed_count,
    );
}

/// How far a failed record got: how many events were placed, where, what their calls held and what
/// they left.
pub(super) proof fn lemma_half_placed<B: Backend, K: HostKernel<B>>(
    s0: Sides<B>,
    s1: Sides<B>,
    host: (K, Seq<K::Unit>),
    k: nat,
    frame: InvocationFrame,
    ws: Seq<EventWork>,
    by: (Seq<TransferSlots<B>>, Option<SeenEnd>),
) -> (x: (int, Seq<(LogOwner, nat)>, (Seq<HeldSets>, SlotBytesLeft)))
    requires
        exists|m: int, pl: Seq<(LogOwner, nat)>, hl: (Seq<HeldSets>, SlotBytesLeft)|
            0 <= m <= ws.len() && #[trigger] placed_ok((s0, s1), k, ws, pl, m)
                && #[trigger] entries_match_events(host, (k, frame, ws), s1, pl, hl)
                && evidence_held::<B>(by.0, ws, hl.0) && host_done_held::<B>(s1, ws, pl, hl.0)
                && held_tokens_have_origin::<B>(by.0, by.1, ws, pl, hl.0, s1)
                && host_units_ran_from::<B>(s0, s1, ws, pl, hl.1) && kept_held::<B>(
                by.0,
                ws,
                hl.0,
                hl.1,
            ),
    ensures
        kept_held::<B>(by.0, ws, x.2.0, x.2.1),
        0 <= x.0 <= ws.len() && placed_ok((s0, s1), k, ws, x.1, x.0) && entries_match_events(
            host,
            (k, frame, ws),
            s1,
            x.1,
            x.2,
        ),
        evidence_held::<B>(by.0, ws, x.2.0) && host_done_held::<B>(s1, ws, x.1, x.2.0)
            && held_tokens_have_origin::<B>(by.0, by.1, ws, x.1, x.2.0, s1),
        host_units_ran_from::<B>(s0, s1, ws, x.1, x.2.1),
{
    let (m, pl, hl) = choose|m: int, pl: Seq<(LogOwner, nat)>, hl: (Seq<HeldSets>, SlotBytesLeft)|
        0 <= m <= ws.len() && #[trigger] placed_ok((s0, s1), k, ws, pl, m)
            && #[trigger] entries_match_events(host, (k, frame, ws), s1, pl, hl) && evidence_held::<
            B,
        >(by.0, ws, hl.0) && host_done_held::<B>(s1, ws, pl, hl.0) && held_tokens_have_origin::<B>(
            by.0,
            by.1,
            ws,
            pl,
            hl.0,
            s1,
        ) && host_units_ran_from::<B>(s0, s1, ws, pl, hl.1) && kept_held::<B>(by.0, ws, hl.0, hl.1);
    (m, pl, hl)
}

/// **Hands one record to the runner**, and keeps what the runner states of it as one fact. The
/// tickets are returned by device. Each slice of `runs` is submitted as one replay, and every
/// launch outside them by itself; the list may be submitted this way (`list_may_go`). `of`: the
/// path before the record, and the plan.
pub(super) fn hand_over<B: Backend, K: HostKernel<B>>(
    sides: &mut Sides<B>,
    rec: &InvocationToSubmit<'_>,
    host: (&K, &[K::Unit]),
    runs: &ReplaySlices<'_, B>,
    slots: &mut Vec<TransferSlots<B>>,
    seen: Tracked<Option<SeenEnd>>,
    of: Ghost<(PathView<B, K>, int)>,
) -> (r: Handed<B, K>)
    requires
        ready_for_record(*old(sides), seen@, rec.k as nat),
        slots_ready_for_record(*old(sides), old(slots)@, rec.k as nat) && kept_good(
            *old(sides),
            old(slots)@,
            record_start(rec.k as nat),
        ),
        rec.events@.len() > 0 && events_in_order(rec.k as nat, rec.events@),
        works_fit(rec.events@, host.1@.len(), *old(sides)),
        hosts_bind(*host.0, host.1@, rec.events@, frame_args(rec.frame)),
        runs_fit(*old(sides), (rec.k as nat, rec.frame, rec.events@), *runs) && list_may_go(
            of@.0,
            of@.1,
            rec.events@,
            runs.at@,
        ),
        holds_unsliced_events(*rec.events, runs.at@),
    ensures
        runner_said(r.1@),
        r.1@.sides == (*old(sides), *final(sides)) && r.1@.host == (*host.0, host.1@) && r.1@.slots
            == (old(slots)@, final(slots)@),
        r.1@.seen.0 == seen@,
        r.1@.record.k == rec.k && r.1@.record.frame == rec.frame && r.1@.record.ws == rec.events@,
        r.0 is Ok <==> r.1@.tickets is Some,
        r.0 matches Ok(f) ==> r.1@.tickets->Some_0.1 == f,
        final(sides).live() == (r.0 is Ok),
        r.0 is Ok ==> replays_sent(*final(sides), r.1@.record.placed, runs.at@) && slices_within(
            runs.at@,
            r.1@.record.placed.len() as int,
        ),
{
    let ghost (s0, sl0, k, ws, n) = (*sides, slots@, rec.k as nat, rec.events@, host.1@.len());
    proof {
        lemma_may_submit(s0, seen@, sl0, k, ws, n);
    }
    match sides.submit_record(rec, host, runs, slots, seen) {
        Ok(t) => {
            let ghost y = SubmissionStates { s: (s0, *sides), k, sl: (sl0, slots@), n };
            proof {
                lemma_sent::<B, K>(y, ws, t, ((*host.0, host.1@), rec.frame));
                lemma_handed(y, seen@, ws, t);
            }
            let ghost t0 = t;
            let (f, done) = sort_tickets(rec.events, t, Ghost(y), Ghost(runs.at@));
            let ghost x = InvocationSubmission {
                k,
                frame: rec.frame,
                ws,
                placed: t0.placed@,
                held: t0.held@,
                left: t0.left@,
            };
            let ghost h = RunnerCall {
                sides: y.s,
                host: (*host.0, host.1@),
                record: x,
                placed_count: ws.len() as int,
                slots: y.sl,
                seen: (seen@, done@),
                tickets: Some((t0, f)),
            };
            proof {
                lemma_placed_said(h);
                lemma_whole_said(h, t0, f);
                lemma_rest_within(*rec.events, runs.at@);
                lemma_placed_len((s0, *sides), k, ws, x.placed, ws.len() as int);
                reveal(runner_said);
            }
            (Ok(f), Ghost(h))
        },
        Err(e) => {
            let ghost s1 = *sides;
            let ghost mut half = arbitrary();
            proof {
                half =
                lemma_half_placed(s0, s1, (*host.0, host.1@), k, rec.frame, ws, (sl0, seen@));
            }
            let ghost (m, pl, hl) = half;
            let ghost x = InvocationSubmission {
                k,
                frame: rec.frame,
                ws,
                placed: pl,
                held: hl.0,
                left: hl.1,
            };
            let ghost h = RunnerCall {
                sides: (s0, s1),
                host: (*host.0, host.1@),
                record: x,
                placed_count: m,
                slots: (sl0, slots@),
                seen: (seen@, None),
                tickets: None,
            };
            proof {
                lemma_placed_said(h);
                reveal(runner_said);
            }
            (Err(e), Ghost(h))
        },
    }
}

/// **The state after one record**, on Ok and on Err: every group holds again, each by the step that
/// its own file proves. The proof opens no group.
pub(in crate::session::path) proof fn lemma_state_sent<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: Option<SubmittedInvocationStep<B, K>>,
)
    requires
        path_state(p0, d),
        sent_one(p0, p1, d, w),
    ensures
        path_state(p1, d),
{
    lemma_rows_sent::<B, K>();
    lemma_lists_sent::<B, K>();
    lemma_slots_sent::<B, K>();
    lemma_send_preserves_ranges::<B, K>();
    lemma_names_sent::<B, K>();
    lemma_tables_sent::<B, K>();
    lemma_graphs_sent::<B, K>();
    lemma_seen_sent::<B, K>();
    lemma_ends_sent(p0, p1, d, w);
    reveal(send_preserves_sides);
    reveal(send_preserves_lists);
    reveal(send_preserves_slots);
    reveal(send_preserves_ranges);
    reveal(send_preserves_names);
    reveal(send_preserves_tables);
    reveal(send_preserves_graphs);
    reveal(send_preserves_finished_records);
    // No call changes which stream the copies use.
    assert(p1.sides.uses_copy_stream() == p0.sides.uses_copy_stream()) by {
        reveal(sent_one);
        reveal(submitted_record_applied);
        reveal(refused);
        reveal(runner_said);
        if w is Some {
            lemma_grew_facts(p0.sides, p1.sides);
        }
    }
    // The clause about the page numbers depends only on what no record changes.
    assert(sent_same(p0, p1)) by {
        reveal(sent_one);
        reveal(submitted_record_applied);
        reveal(refused);
    }
    reveal(path_state);
}

// ---------------------------------------------------------------- The body
/// What the body itself reads of the state and of `ask_right`.
pub(super) proof fn lemma_ask<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    a: GhostInvocationRequest,
)
    requires
        path_state(p, d),
        ask_right(p, d, a),
    ensures
        p.sides.inv() && p.sides.live(),
        0 <= a.plan < p.opened.1.raw.plans@.len(),
        !a.starts_submission ==> p.in_flight.len() > 0,
{
    reveal(ask_right);
    lemma_state(p, d);
}

/// What the next two steps read of `frame_gives`.
pub(super) proof fn lemma_frame_given(
    d: DeploymentData,
    a: GhostInvocationRequest,
    h0: (SessionAllocations, HostAddresses),
    h1: (SessionAllocations, HostAddresses),
    frame: InvocationFrame,
    named: Seq<(u64, LiveHostSlice)>,
)
    requires
        frame_gives(d, a, h0, h1, frame, named),
    ensures
        framed(d, a.plan, a.ints, h0.0, h1.0, frame),
        named_of(named, h0.1.sid()),
{
    reveal(frame_gives);
    reveal(given_named);
    reveal(named_of);
}

/// The slots that the runner left are one list for each device, like the free ones.
pub(super) proof fn lemma_took_len<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    a: GhostInvocationRequest,
    h: (SessionAllocations, Seq<TransferSlots<B>>),
    by: RunnerCall<B, K>,
    y: PreparedInvocation,
)
    requires
        slots_give(
            (p.opened.1.raw, a.plan),
            p.sides.devices(),
            h.0,
            (p.free, h.1),
            by.slots.0,
            (y.framed, by.record.frame),
            y.slot_homes,
        ),
        runner_said(by),
    ensures
        by.slots.1.len() == h.1.len(),
{
    reveal(slots_give);
    reveal(runner_said);
    reveal(placed_said);
}

/// `refused`, from the path just before the sides ended.
pub(super) proof fn lemma_refused<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p: PathView<B, K>,
    p1: PathView<B, K>,
)
    requires
        made_ready(p0, p, None),
        sent_same(p, p1) && p1.lists == p.lists && p1.placed == p.placed && p1.next == p.next
            && p1.ends == p.ends && p1.finished_at_submission == p.finished_at_submission,
        p1.in_flight == p.in_flight && p1.busy == p.busy && p1.free == p.free && p1.homes == p.homes
            && p1.names == p.names,
        p1.sides.inv() && !p1.sides.live() && p1.sides.devices() == p.sides.devices()
            && p1.sides.hosts() == p.sides.hosts(),
        p1.sides.arena() == p.sides.arena() && p1.sides.sid() == p.sides.sid(),
    ensures
        refused(p0, p1),
        p1.next == p0.next,
{
    reveal(made_ready);
    reveal(refused);
}

/// `made_ready`, from what the three steps gave.
pub(super) proof fn lemma_made_ready<B: Backend, K: HostKernel<B>>(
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
)
    requires
        sent_same(p0, p) && p.sides == p0.sides && p.lists == p0.lists && p.placed == p0.placed
            && p.next == p0.next && p.ends == p0.ends && p.finished_at_submission
            == p0.finished_at_submission,
        p.in_flight == p0.in_flight && p.busy == p0.busy && p.free.len() == p0.free.len()
            && p0.sides.inv(),
        names_moved(p0.opened.1.raw, (p0.homes, p0.names), (p.homes, p.names)),
        r matches Some(x) ==> record_ready(
            p0,
            x.0,
            x.1,
            (p.homes, p.names),
            (p.free, x.2),
            (x.3, x.4),
            x.5,
        ),
    ensures
        made_ready(p0, p, r),
{
    reveal(made_ready);
}

/// What the second half reads of `made_ready`: the fields before the record, and what `hand_over`
/// requires.
pub(super) proof fn lemma_ready<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p: PathView<B, K>,
    x: (
        Deployment,
        GhostInvocationRequest,
        Seq<TransferSlots<B>>,
        InvocationFrame,
        Seq<EventWork>,
        PreparedInvocation,
    ),
)
    requires
        made_ready(p0, p, Some(x)),
    ensures
        sent_same(p0, p) && p.sides == p0.sides && p.lists == p0.lists && p.placed == p0.placed
            && p.next == p0.next && p.ends == p0.ends && p.finished_at_submission
            == p0.finished_at_submission,
        p.in_flight == p0.in_flight && p.busy == p0.busy,
        slots_give(
            (p0.opened.1.raw, x.1.plan),
            p0.sides.devices(),
            p.homes,
            (p0.free, p.free),
            x.2,
            (x.5.framed, x.3),
            x.5.slot_homes,
        ),
        ready_for_record(p0.sides, None, p0.next) && slots_ready_for_record(p0.sides, x.2, p0.next)
            && kept_good(p0.sides, x.2, record_start(p0.next)),
        x.4.len() > 0 && events_in_order(p0.next, x.4) && works_fit(x.4, p0.host.1.len(), p0.sides),
        hosts_bind(p0.host.0, p0.host.1, x.4, frame_args(x.3)),
{
    reveal(made_ready);
    reveal(record_ready);
}

/// `submitted_record_applied`, from the path just before the runner (`p`) and what the runner
/// stated.
pub(super) proof fn lemma_submitted_record_applied<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
    y: PreparedInvocation,
)
    requires
        made_ready(
            p0,
            p,
            Some(
                (
                    d,
                    w.request,
                    w.runner_call.slots.0,
                    w.runner_call.record.frame,
                    w.runner_call.record.ws,
                    y,
                ),
            ),
        ),
        w.framed == (y.framed, y.named) && w.slot_homes == y.slot_homes && w.free == p.free,
        runner_said(w.runner_call) && w.runner_call.sides == (p0.sides, p1.sides)
            && w.runner_call.host == p0.host && w.runner_call.record.k == p0.next,
        same_end(p0.ends.other_queue_end(is_copy(p0, w.request.plan)), w.runner_call.seen.0)
            && p1.ends == p0.ends && p1.finished_at_submission == p0.finished_at_submission.push(
            p0.finished_records,
        ),
        w.runner_call.tickets is Some ==> record_replayed(
            p1.sides,
            w.runner_call.record,
            p0.replays[w.request.plan],
        ),
        p0.next < u64::MAX && sent_same(p, p1) && p1.homes == p.homes && p1.names == p.names,
        p1.lists == (
            p0.lists.0.push(w.runner_call.record),
            p0.lists.1,
            p0.lists.2.push(sub_of(w.request, w.runner_call.record.frame)),
        ),
        p1.placed == placed_too(
            p0.placed,
            p0.next as int,
            record_ranges_ran(p0.opened.1.raw, p1.homes, w.request.plan, w.slot_homes),
        ),
        p1.busy == busy_ranges(
            p1.in_flight,
            p1.landed.map_values(|y: ((nat, int), FinishedReadback<B>)| y.1),
        ),
        p.busy == busy_ranges(
            p.in_flight,
            p.landed.map_values(|y: ((nat, int), FinishedReadback<B>)| y.1),
        ),
        match w.runner_call.tickets {
            Some(t) => p1.next == p0.next + 1 && in_flight_extended(
                p0.in_flight,
                p1.in_flight,
                w.request.starts_submission,
                p0.next,
                t.1,
            ) && p1.in_flight.last().light == is_copy(p0, w.request.plan) && rest_back(
                w.free,
                w.runner_call.slots.1,
                p1.free,
            ),
            None => p1.next == p0.next && p1.in_flight == p0.in_flight && p1.free == w.free,
        },
    ensures
        submitted_record_applied(p0, p1, d, w),
{
    reveal(made_ready);
    reveal(record_ready);
    reveal(submitted_record_applied);
}

/// `frames_fit`, for one record.
pub(super) proof fn lemma_frame_fits_at<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    a: GhostInvocationRequest,
    h: (SessionAllocations, HostAddresses),
    frames: (InvocationFrame, InvocationFrame),
    named: Seq<(u64, LiveHostSlice)>,
    s: ((Seq<TransferSlots<B>>, Seq<TransferSlots<B>>), Seq<(int, AllocationRange)>),
)
    requires
        path_state(p, d),
        0 <= a.plan < p.opened.1.raw.plans@.len() && h.0.fits(p.opened.1.raw),
        frame_gives(p.opened.1.raw, a, (p.homes, p.names), h, frames.0, named),
        slots_give(
            (p.opened.1.raw, a.plan),
            p.sides.devices(),
            h.0,
            (p.free, s.0.0),
            s.0.1,
            frames,
            s.1,
        ),
    ensures
        frame_fits(d, a.plan, frames.1),
{
    lemma_frames_fit::<B, K>();
    reveal(frames_fit);
}

/// The final frame has every buffer in its place.
pub(super) proof fn lemma_slots_frame<B: Backend>(
    of: (DeploymentData, int),
    devs: Seq<B>,
    homes: SessionAllocations,
    s: ((Seq<TransferSlots<B>>, Seq<TransferSlots<B>>), Seq<TransferSlots<B>>),
    frames: (InvocationFrame, InvocationFrame),
    at: Seq<(int, AllocationRange)>,
)
    requires
        slots_give(of, devs, homes, s.0, s.1, frames, at),
    ensures
        bases_in_order(of.0.plans@[of.1].frame, frames.1) && frame_args(frames.1)
            == args_with_slots(frame_args(frames.0), at),
{
    reveal(slots_give);
}

} // verus!
