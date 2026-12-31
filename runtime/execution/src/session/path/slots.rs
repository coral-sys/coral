//! **`groups::slots_right` still holds after a record is submitted** (`lemma_slots_sent`). The
//! proof has three parts: how many slots there are (`counts`), that each has one owner and lies in
//! its home (`ranges`), and that each ticket and each outbox that waits is the last use of its slot
//! (`in_flight_tickets`). After an error the path is over, and only what the list says about the
//! uses of the slots is left.
pub(in crate::session::path) mod counts;
mod host_cache_slots_after_record;
pub(in crate::session::path) mod in_flight_tickets;
pub(in crate::session::path) mod lists;
pub(in crate::session::path) mod ranges;
#[cfg(verus_keep_ghost)]
use {
    crate::session::path::groups::*,
    crate::session::path::outs::steps_in_flight,
    crate::session::path::table_slots::SlotCountInputs,
    crate::session::path::send::*,
    crate::session::path::view::{PathLists, PathView},
    crate::session::path::{busy_ranges, InFlightSubmission},
    coral_runtime_runner::runner::record::between::{
        lemma_grew_facts, readers_before, FinishedReadback,
    },
    coral_runtime_runner::runner::record::last_use::sent::{lemma_knew_ended, slot_among},
    coral_runtime_runner::runner::record::{record_start, TransferSlots},
    coral_runtime_runner::runner::sides::Sides,
    coral_runtime_plugin::plugin::backend::{Backend, DevRange, HostKernel},
    coral_spec::execution::plan_verifier::Deployment,
    crate::session::homes::AllocationRange,
    counts::*,
    host_cache_slots_after_record::*,
    in_flight_tickets::*,
    ranges::*,
};
use vstd::prelude::*;

verus! {

/// After a record was submitted whole: none of the slots that it took belongs to a ticket or to an
/// outbox that waits, so those are still the last uses of their slots.
proof fn lemma_way_after<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        path_state(p0, d),
        path_slots_valid(p0),
        submitted_record_applied(p0, p1, d, w),
        w.runner_call.tickets is Some,
    ensures
        out_in_order(p1.in_flight, p1.next) && submission_tickets_current(
            p1.sides,
            p1.lists.0,
            p1.in_flight,
        ),
        landed_right(p1.sides, p1.lists, p1.landed, first_waiting(p1.in_flight, p1.next)),
        readers_before(
            p1.sides,
            record_start(
                first_unread_record(
                    p1.lists.0,
                    p1.landed.len(),
                    first_waiting(p1.in_flight, p1.next),
                ),
            ),
        ),
{
    let (h, f) = (w.runner_call, w.runner_call.tickets->Some_0.1);
    let landed = p0.landed.map_values(|y: ((nat, int), FinishedReadback<B>)| y.1);
    lemma_state(p0, d);
    lemma_facts(p0, p1, d, w);
    lemma_took_apart_now(p0, p1, d, w);
    lemma_busy_has(p0.in_flight, landed);
    assert(p0.busy == busy_ranges(p0.in_flight, landed) && p0.sides.live() && h.record.k
        == p0.lists.0.len() && runner_facts_hold(p0, h) && whole_said(h, h.tickets->Some_0.0, f)
        && in_flight_extended(p0.in_flight, p1.in_flight, w.request.starts_submission, p0.next, f))
        by {
        reveal(submitted_record_applied);
        reveal(ask_right);
        reveal(runner_said);
    }
    assert(out_in_order(p0.in_flight, p0.next) && submission_tickets_current(
        p0.sides,
        p0.lists.0,
        p0.in_flight,
    ) && landed_right(p0.sides, p0.lists, p0.landed, first_waiting(p0.in_flight, p0.next))) by {
        reveal(slots_right);
    }
    assert(h.sides == (p0.sides, p1.sides) && p1.next == p0.next + 1 && p1.landed == p0.landed
        && p1.lists.0 == p0.lists.0.push(h.record) && p1.lists.1 == p0.lists.1 && h.record.k
        == p0.next) by {
        reveal(submitted_record_applied);
    }
    lemma_order_after(p0.in_flight, p1.in_flight, w.request.starts_submission, p0.next, f);
    assert(h.placed_count == h.record.ws.len()) by {
        reveal(whole_said);
    }
    lemma_out_after(p0, h, p1.in_flight, w.request.starts_submission);
    lemma_readers_after(p0, p1, d, w, first_waiting(p0.in_flight, p0.next));
    assert forall|i: int| 0 <= i < p0.landed.len() implies !slot_among(
        h.slots.0,
        B::slot(&(#[trigger] p0.landed[i]).1.slot).range.addrs(),
    ) by {
        assert(landed[i] == p0.landed[i].1);
        assert(p0.busy.contains(B::slot(&landed[i].slot).range));
    }
    lemma_landed_after(p0, h, p1.lists, first_waiting(p0.in_flight, p0.next));
}

/// What the record took is apart from what was in use.
proof fn lemma_took_apart_now<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        path_slots_valid(p0),
        submitted_record_applied(p0, p1, d, w),
    ensures
        forall|r: DevRange| #[trigger]
            p0.busy.contains(r) ==> !slot_among(w.runner_call.slots.0, r.addrs()),
{
    assert(p0.sides.live()) by {
        reveal(submitted_record_applied);
        reveal(ask_right);
    }
    reveal(slots_right);
    lemma_took_apart(p0, p1, d, w, p0.sides.arena().given(), p0.homes.at_open());
}

/// A record does not change the arena, the homes made at startup, the opened plans, the shapes of
/// the block tables or the depth.
proof fn lemma_same_memory<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        submitted_record_applied(p0, p1, d, w),
    ensures
        p1.sides.arena() == p0.sides.arena() && p1.homes.at_open() == p0.homes.at_open(),
        p1.opened == p0.opened && p1.shapes() == p0.shapes() && p1.depth == p0.depth,
{
    reveal(submitted_record_applied);
    reveal(runner_said);
    reveal(names_give);
    reveal(crate::session::homes::opened::names_grew);
    lemma_grew_facts(p0.sides, p1.sides);
}

/// **`slots_right` after a record that reached the runner.**
proof fn lemma_slots_after_submitted_record<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        path_state(p0, d),
        path_slots_valid(p0),
        submitted_record_applied(p0, p1, d, w),
    ensures
        path_slots_valid(p1),
{
    lemma_same_memory(p0, p1, d, w);
    lemma_knew_after(p0, p1, d, w);
    assert(p0.depth >= 1) by {
        reveal(slots_right);
    }
    assert(p1.sides.live() == (w.runner_call.tickets is Some) && p0.sides.live()) by {
        reveal(submitted_record_applied);
        reveal(ask_right);
        reveal(runner_said);
    }
    if w.runner_call.tickets is Some {
        lemma_state(p0, d);
        let (raw, given, made) = (p0.opened.1.raw, p0.sides.arena().given(), p0.homes.at_open());
        assert(raw.den() == d) by {
            reveal(crate::session::opened_ok::opened_ok);
        }
        assert(slots_owned(raw, p0.free, p0.busy, given, made) && steps_in_flight(p0.in_flight)
            <= p0.depth && slots_enough(
            (raw, p0.opened.1.load_plan, p0.shapes()),
            p0.sides.devices(),
            p0.free,
            (p0.in_flight, p0.landed),
            (p0.depth, p0.next),
        )) by {
            reveal(slots_right);
        }
        lemma_enough_after(p0, p1, d, w);
        lemma_owned_after(p0, p1, d, w, given, made);
        lemma_rest_after(p0, p1, d, w);
        lemma_last_after(p0, p1, d, w);
        lemma_evidence_after(p0, p1, d, w);
        lemma_rows_after(p0, p1, d, w);
        lemma_reads_after(p0, p1, d, w);
        lemma_way_after(p0, p1, d, w);
        lemma_host_cache_slots_after_record(p0, p1, d, w);
    }
    reveal(slots_right);
}

/// **`slots_right` after a record that was refused before the runner**: no log changed.
proof fn lemma_slots_refused<B: Backend, K: HostKernel<B>>(p0: PathView<B, K>, p1: PathView<B, K>)
    requires
        path_slots_valid(p0),
        refused(p0, p1),
    ensures
        path_slots_valid(p1),
{
    assert(p1.homes.at_open() == p0.homes.at_open()) by {
        reveal(refused);
        reveal(names_moved);
        reveal(names_give);
        reveal(crate::session::homes::opened::names_grew);
    }
    reveal(refused);
    reveal(slots_right);
    lemma_knew_ended((p0.sides, p1.sides), records_and_reads(p0));
}

/// **`slots_right` still holds** after a record that was submitted whole, one that failed halfway
/// and one that was refused.
pub(super) proof fn lemma_slots_sent<B: Backend, K: HostKernel<B>>()
    ensures
        send_preserves_slots::<B, K>(),
{
    reveal(send_preserves_slots);
    assert forall|
        p0: PathView<B, K>,
        p1: PathView<B, K>,
        d: Deployment,
        w: Option<SubmittedInvocationStep<B, K>>,
    |
        path_state(p0, d) && #[trigger] sent_one(p0, p1, d, w) implies path_slots_valid(p1) by {
        assert(path_slots_valid(p0)) by {
            reveal(path_state);
        }
        reveal(sent_one);
        match w {
            Some(y) => lemma_slots_after_submitted_record(p0, p1, d, y),
            None => lemma_slots_refused(p0, p1),
        }
    }
}

// ---------------------------------------------------------------- Controls: what the group refuses
/// **Refused: a slot that is neither free nor held by a ticket.** If fewer slots are free or in
/// flight than the depth needs, a slot was lost.
proof fn lemma_lost_slot_refused<B: Backend>(
    of: SlotCountInputs,
    sides: Sides<B>,
    lists: PathLists,
    free: Seq<TransferSlots<B>>,
    used: (Seq<InFlightSubmission<B>>, Seq<DevRange>, Seq<((nat, int), FinishedReadback<B>)>),
    at: (nat, nat),
    key: (int, int, int),
)
    requires
        sides.live() && at.1 > 0,
        0 <= key.0 < sides.devices().len() && 0 <= key.2 < of.0.plans@.len() && key.2 != of.1,
        free_slot_count(free[key.0], key.1, false) + out_slots(
            of.0.den(),
            used.0,
            key.0,
            key.1,
            false,
        ) < at.0 * max_submission_slots(
            of,
            key.2,
            sides.devices()[key.0].view().device.0 as u64,
            key.1,
            false,
        ),
    ensures
        forall|made: Seq<AllocationRange>| !slots_right(of, sides, lists, free, used, at, made),
{
    reveal(slots_right);
    reveal(slots_enough);
    reveal(enough_for);
    assert forall|made: Seq<AllocationRange>|
        !slots_right(of, sides, lists, free, used, at, made) by {
        if slots_right(of, sides, lists, free, used, at, made) {
            assert(enough_for(of, sides.devices(), free, (used.0, used.2), (at.0, at.1), key));
        }
    }
}

/// **Refused: a submitted record that was not counted.** The last submission would then end at the
/// next record's number and not at the one before it.
proof fn lemma_uncounted_refused<B: Backend>(
    of: SlotCountInputs,
    sides: Sides<B>,
    lists: PathLists,
    free: Seq<TransferSlots<B>>,
    used: (Seq<InFlightSubmission<B>>, Seq<DevRange>, Seq<((nat, int), FinishedReadback<B>)>),
    at: (nat, nat),
    made: Seq<AllocationRange>,
)
    requires
        sides.live() && used.0.len() > 0 && used.0.last().last == at.1,
    ensures
        !slots_right(of, sides, lists, free, used, at, made),
{
    reveal(slots_right);
    reveal(out_in_order);
}

} // verus!
