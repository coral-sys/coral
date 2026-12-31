//! **The host cache slots after a record was submitted**: the slots that it was not given and those
//! that other copies hold are unchanged, the slots that it did not use are as they were, and each
//! of its copies has its ticket, with what its slot carried
//! (`lemma_host_cache_slots_after_record`).
#[cfg(verus_keep_ghost)]
use {
    super::counts::lemma_way,
    super::in_flight_tickets::*,
    super::ranges::*,
    crate::session::path::host_cache_slots::*,
    crate::session::path::groups::*,
    crate::session::path::send::*,
    crate::session::path::view::PathView,
    crate::session::path::{busy_ranges, ticket_slot_ranges, InFlightSubmission},
    coral_runtime_runner::runner::record::between::kept_rest::{
        lemma_kept_good_grew, lemma_kept_in, lemma_kept_join, lemma_kept_left_all,
        lemma_kept_listed_sent, lemma_kept_one_grew, lemma_kept_part, lemma_kept_slot,
    },
    coral_runtime_runner::runner::record::between::{
        all_host_cache_evidence_listed, lemma_grew_facts, lemma_grew_same, lemma_grew_stay,
        lemma_kept_right, lemma_slots_len, one_listed, DeviceTickets, SubmissionStates,
        FinishedReadback,
    },
    coral_runtime_runner::runner::record::last_use::kept_last::{
        lemma_kept_left, lemma_new_host_cache_ticket, lemma_list_push, lemma_list_sent,
    },
    coral_runtime_runner::runner::record::last_use::sent::{lemma_unused, slot_among},
    coral_runtime_runner::runner::record::last_use::{host_cache_evidences_are_last, list_grew},
    coral_runtime_runner::runner::record::{
        kept_good, host_cache_slot_of_event, placed_ok, record_start, same_owners,
        TrackedHostCacheSlot, TransferSlots,
    },
    coral_runtime_runner::runner::sides::Sides,
    coral_runtime_plugin::plugin::backend::{Backend, DevRange, HostKernel},
    coral_spec::execution::plan_verifier::Deployment,
    coral_spec::execution::memory::Addr,
};
use vstd::prelude::*;

verus! {

/// The record does not use a slot that it was not given.
proof fn lemma_host_cache_slot_untouched<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    h: RunnerCall<B, K>,
    at: ISet<Addr>,
)
    requires
        runner_facts_hold(p0, h),
        !slot_among(h.slots.0, at),
    ensures
        untouched(records_and_reads(p0), (p0.lists.0.push(h.record), p0.lists.1), at),
{
    lemma_unused(p0.host, h.sides, records_and_reads(p0), h.record, h.slots.0, at);
    lemma_list_sent(records_and_reads(p0), h.record, at);
    reveal(untouched);
}

/// **Each copy of the record has its ticket**, with what the slot that it was given carried.
proof fn lemma_new_rides<B: Backend, K: HostKernel<B>>(p0: PathView<B, K>, h: RunnerCall<B, K>)
    requires
        runner_facts_hold(p0, h),
        h.tickets is Some && whole_said(h, h.tickets->Some_0.0, h.tickets->Some_0.1),
        h.record.placed.len() == h.placed_count && h.record.k == p0.lists.0.len() && h.sides.0
            == p0.sides,
        kept_good(h.sides.0, h.slots.0, record_start(h.record.k)) && all_host_cache_evidence_listed(
            h.sides.0,
            h.slots.0,
            p0.lists.0,
            p0.lists.1,
        ),
        forall|y: TrackedHostCacheSlot<B>|
            one_listed(h.sides.0, y, p0.lists.0, p0.lists.1) ==> #[trigger] one_listed(
                h.sides.1,
                y,
                p0.lists.0.push(h.record),
                p0.lists.1,
            ),
        h.slots.0.len() <= h.sides.0.devices().len(),
    ensures
        own_copy_tickets(
            h.sides.1,
            (p0.lists.0.push(h.record), p0.lists.1),
            h.record.k as int,
            h.tickets->Some_0.1,
            h.record.k + 1,
        ),
{
    let (l, t, f, k) = (
        records_and_reads(p0),
        h.tickets->Some_0.0,
        h.tickets->Some_0.1,
        h.record.k as int,
    );
    let l2 = (l.0.push(h.record), l.1);
    let hand = SubmissionStates { s: h.sides, k: h.record.k, sl: h.slots, n: h.host.1.len() };
    let ws = h.record.ws;
    reveal(whole_said);
    reveal(own_copy_tickets);
    assert(l2.0[k] == h.record);
    lemma_grew_stay(h.sides.0, h.sides.1);
    lemma_grew_facts(h.sides.0, h.sides.1);
    lemma_kept_left_all(h.sides.1, h.slots, (h.record.k, ws), h.record.placed, t);
    assert forall|m: int| 0 <= m < f.kept@.len() implies copy_rides(
        h.sides.1,
        l2,
        k,
        (#[trigger] f.kept@[m], f.host_cache_evidence@[m]),
        h.record.k + 1,
    ) by {
        let tw = (t.kept@[m], t.host_cache_evidence@[m]);
        lemma_kept_right(hand, ws, t, m);
        let i = t.kept_events@[m] as int;
        let y = host_cache_slot_of_event(h.slots.0, ws, i);
        lemma_new_host_cache_ticket(p0.host, h.sides, l, h.record, h.slots.0, tw, i);
        lemma_kept_slot(hand, ws, t, m);
        lemma_kept_in(h.sides.0, l, h.slots.0, tw.0.0 as int, y, record_start(h.record.k));
        lemma_kept_one_grew(h.sides, tw.0.0 as int, y, (h.record.k, h.record.k + 1));
        assert(one_listed(h.sides.1, y, l2.0, l2.1));
        reveal(copy_rides);
        reveal(rides_as);
        assert(rides_as(h.sides.1, l2, tw, (k, i), y, h.record.k + 1));
    }
}

/// **The host cache slots that the record was not given are unchanged**, those that are free and
/// those that copies in flight hold.
proof fn lemma_kept_others<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    h: RunnerCall<B, K>,
    free: Seq<TransferSlots<B>>,
    landed: Seq<FinishedReadback<B>>,
)
    requires
        runner_facts_hold(p0, h) && h.sides.0 == p0.sides && free.len() == p0.sides.devices().len(),
        host_cache_slots_valid(p0.sides, records_and_reads(p0), free, p0.in_flight, h.record.k),
        p0.busy == busy_ranges(p0.in_flight, landed),
        forall|r: DevRange| #[trigger] p0.busy.contains(r) ==> !slot_among(h.slots.0, r.addrs()),
        forall|r: DevRange| #[trigger]
            free_ranges(free).contains(r) ==> !slot_among(h.slots.0, r.addrs()),
        forall|y: TrackedHostCacheSlot<B>|
            one_listed(h.sides.0, y, p0.lists.0, p0.lists.1) ==> #[trigger] one_listed(
                h.sides.1,
                y,
                p0.lists.0.push(h.record),
                p0.lists.1,
            ),
        forall|sl: Seq<TransferSlots<B>>|
            all_host_cache_evidence_listed(h.sides.0, sl, p0.lists.0, p0.lists.1)
                ==> #[trigger] all_host_cache_evidence_listed(
                h.sides.1,
                sl,
                p0.lists.0.push(h.record),
                p0.lists.1,
            ),
        list_grew(records_and_reads(p0), (p0.lists.0.push(h.record), p0.lists.1)),
    ensures
        host_cache_slots_valid(
            h.sides.1,
            (p0.lists.0.push(h.record), p0.lists.1),
            free,
            p0.in_flight,
            h.record.k + 1,
        ),
{
    let (l, l2) = (records_and_reads(p0), (p0.lists.0.push(h.record), p0.lists.1));
    lemma_listed_ranges(free);
    lemma_busy_has(p0.in_flight, landed);
    assert(l.0.is_prefix_of(l2.0)) by {
        assert(l2.0.subrange(0, l.0.len() as int) =~= l.0);
    }
    assert(all_host_cache_evidence_listed(h.sides.0, free, l.0, l.1)) by {
        reveal(host_cache_slots_valid);
    }
    assert forall|e: int, j: int|
        0 <= e < free.len() && 0 <= j < free[e].kept@.len() implies untouched(
        l,
        l2,
        B::slot(&(#[trigger] free[e].kept@[j]).slot).range.addrs(),
    ) by {
        let r = B::slot(&free[e].kept@[j].slot).range;
        assert(free_ranges(free).contains(r));
        lemma_host_cache_slot_untouched(p0, h, r.addrs());
    }
    assert forall|i: int, j: int, m: int|
        0 <= i < p0.in_flight.len() && 0 <= j < p0.in_flight[i].tickets_by_record@.len() && 0 <= m
            < p0.in_flight[i].tickets_by_record@[j].kept@.len() implies untouched(
        l,
        l2,
        B::ticket_slot(
            &(#[trigger] p0.in_flight[i].tickets_by_record@[j].kept@[m]).1,
        )->Some_0.range.addrs(),
    ) by {
        let r = B::ticket_slot(&p0.in_flight[i].tickets_by_record@[j].kept@[m].1)->Some_0.range;
        lemma_flying_has(p0.in_flight[i].tickets_by_record@[j]);
        assert(ticket_slot_ranges(p0.in_flight[i].tickets_by_record@[j]).contains(r));
        lemma_host_cache_slot_untouched(p0, h, r.addrs());
    }
    lemma_kept_stands_on(h.sides, l, l2, free, p0.in_flight, (h.record.k, h.record.k + 1));
}

/// `all_own_copy_tickets` with the new record's tickets among those in flight.
proof fn lemma_ride_joined<B: Backend>(
    s: Sides<B>,
    l: Uses,
    o: (Seq<InFlightSubmission<B>>, Seq<InFlightSubmission<B>>),
    first: bool,
    k: nat,
    f: DeviceTickets<B>,
)
    requires
        all_own_copy_tickets(s, l, o.0, k + 1) && own_copy_tickets(s, l, k as int, f, k + 1),
        in_flight_extended(o.0, o.1, first, k, f) && out_in_order(o.0, k),
    ensures
        all_own_copy_tickets(s, l, o.1, k + 1),
{
    let (o0, o1) = o;
    lemma_way(o, first, k, f);
    lemma_order_after(o0, o1, first, k, f);
    reveal(all_own_copy_tickets);
    assert forall|i: int, j: int|
        0 <= i < o1.len() && 0 <= j < o1[i].tickets_by_record@.len() implies own_copy_tickets(
        s,
        l,
        first_of(o1[i]) + j,
        #[trigger] o1[i].tickets_by_record@[j],
        k + 1,
    ) by {
        let n = o1.len() - 1;
        if i < n {
            assert(o1[i] == o0[i]);
            assert(own_copy_tickets(s, l, first_of(o0[i]) + j, o0[i].tickets_by_record@[j], k + 1));
        } else if !first && j < o0.last().tickets_by_record@.len() {
            assert(o0[n] == o0.last());
            assert(o1[n].tickets_by_record@[j] == o0[n].tickets_by_record@[j]);
            assert(own_copy_tickets(s, l, first_of(o0[n]) + j, o0[n].tickets_by_record@[j], k + 1));
        } else {
            assert(o1[n].tickets_by_record@[j] == f);
            assert(first_of(o1[n]) + j == k);
        }
    }
}

/// **`host_cache_slots_valid` holds after a record that was submitted whole.**
pub(in crate::session::path) proof fn lemma_host_cache_slots_after_record<
    B: Backend,
    K: HostKernel<B>,
>(p0: PathView<B, K>, p1: PathView<B, K>, d: Deployment, w: SubmittedInvocationStep<B, K>)
    requires
        path_state(p0, d),
        path_slots_valid(p0),
        submitted_record_applied(p0, p1, d, w),
        w.runner_call.tickets is Some,
    ensures
        host_cache_slots_valid(p1.sides, records_and_reads(p1), p1.free, p1.in_flight, p1.next),
{
    let (h, l, l2, f) = (
        w.runner_call,
        records_and_reads(p0),
        records_and_reads(p1),
        w.runner_call.tickets->Some_0.1,
    );
    let (k, landed) = (p0.next, p0.landed.map_values(|y: ((nat, int), FinishedReadback<B>)| y.1));
    let (took, left) = h.slots;
    lemma_state(p0, d);
    lemma_facts(p0, p1, d, w);
    lemma_from_free(p0, p1, d, w);
    lemma_back_or_free(p0, p1, d, w);
    assert(p0.sides.live() && p0.sides.inv() && h.sides == (p0.sides, p1.sides) && h.record.k == k
        && k == p0.lists.0.len() && p1.next == k + 1 && l2 == (l.0.push(h.record), l.1)
        && whole_said(h, h.tickets->Some_0.0, f) && runner_facts_hold(p0, h) && in_flight_extended(
        p0.in_flight,
        p1.in_flight,
        w.request.starts_submission,
        k,
        f,
    ) && p0.busy == busy_ranges(p0.in_flight, landed) && placed_said(h)) by {
        reveal(submitted_record_applied);
        reveal(ask_right);
        reveal(runner_said);
        reveal(slots_right);
    }
    assert(host_cache_slots_valid(p0.sides, l, p0.free, p0.in_flight, k) && out_in_order(
        p0.in_flight,
        k,
    ) && slots_owned(
        p0.opened.1.raw,
        p0.free,
        p0.busy,
        p0.sides.arena().given(),
        p0.homes.at_open(),
    ) && p0.free.len() == p0.sides.devices().len()) by {
        reveal(slots_right);
        lemma_slots_len(p0.sides, p0.free, k);
    }
    lemma_took_apart(p0, p1, d, w, p0.sides.arena().given(), p0.homes.at_open());
    // The list grew by this record.
    assert(l.0.is_prefix_of(l2.0)) by {
        assert(l2.0.subrange(0, l.0.len() as int) =~= l.0);
    }
    assert(same_owners(h.sides.0, h.sides.1) && placed_ok(
        h.sides,
        h.record.k,
        h.record.ws,
        h.record.placed,
        h.record.placed.len() as int,
    ) && h.sides.1.inv()) by {
        reveal(placed_said);
    }
    lemma_kept_listed_sent(p0.host, h.sides, p0.lists, d, h.record);
    lemma_kept_some(p0.sides, l, (p0.free, w.free), p0.in_flight, k);
    lemma_kept_some(p0.sides, l, (p0.free, took), p0.in_flight, k);
    lemma_list_push(l, h.record);
    lemma_kept_others(p0, h, w.free, landed);
    assert(host_cache_slots_valid(p1.sides, l2, w.free, p0.in_flight, k + 1));
    // The slots that the record did not use.
    assert(host_cache_evidences_are_last(p1.sides, l2, left) && kept_good(
        p1.sides,
        left,
        record_start(k + 1),
    ) && all_host_cache_evidence_listed(p1.sides, left, l2.0, l2.1)) by {
        reveal(whole_said);
        lemma_kept_left_all(
            h.sides.1,
            h.slots,
            (k, h.record.ws),
            h.record.placed,
            h.tickets->Some_0.0,
        );
        lemma_kept_left(p0.host, h.sides, l, h.record, h.slots);
        p1.sides.lemma_counts();
        lemma_grew_facts(h.sides.0, h.sides.1);
        lemma_grew_same(p1.sides);
        assert(left.len() == took.len() && took.len() == p0.free.len() && p1.sides.devices().len()
            == p0.sides.devices().len());
        lemma_kept_good_grew((p1.sides, p1.sides), left, (k, k + 1));
        assert forall|e: int, j: int|
            0 <= e < left.len() && 0 <= j < left[e].kept@.len() implies took[e].kept@.contains(
            #[trigger] left[e].kept@[j],
        ) by {
            let u = e as usize;
            assert(left[u as int].kept@.is_prefix_of(took[u as int].kept@));
            assert(took[e].kept@[j] == left[e].kept@[j]);
        }
        reveal(host_cache_slots_valid);
        lemma_kept_part(p0.sides, l, (took, left), record_start(k));
    }
    // Both together, with the new tickets.
    assert(all_host_cache_evidence_listed(p0.sides, took, l.0, l.1) && kept_good(
        p0.sides,
        took,
        record_start(k),
    )) by {
        reveal(host_cache_slots_valid);
    }
    lemma_new_rides(p0, h);
    reveal(host_cache_slots_valid);
    lemma_kept_join(p1.sides, l2, (w.free, left, p1.free), record_start(k + 1));
    lemma_ride_joined(
        p1.sides,
        l2,
        (p0.in_flight, p1.in_flight),
        w.request.starts_submission,
        k,
        f,
    );
}

} // verus!
