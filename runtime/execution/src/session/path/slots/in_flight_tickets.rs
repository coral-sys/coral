//! **What is in flight stays valid when a record is submitted.** The slots that it took were free,
//! so no slot of an earlier ticket and no outbox that waits is used again, and each new ticket is
//! the last use of its slot. The evidence that the free slots carry is still that of their last
//! use.
#[cfg(verus_keep_ghost)]
use {
    super::counts::*,
    super::lists::*,
    super::ranges::*,
    crate::session::homes::allocation_bytes,
    crate::session::path::groups::*,
    crate::session::path::ends_kept::lemma_lent,
    crate::session::path::outs::is_copy,
    crate::session::path::send::*,
    coral_runtime_runner::runner::record::between::lemma_rests_none,
    coral_runtime_plugin::plugin::held::same_end,
    crate::session::path::view::{is_load_record, PathLists, PathView},
    crate::session::path::{ticket_slot_ranges, InFlightSubmission},
    coral_runtime_runner::runner::record::between::{
        tickets_on, readback_ticket_ranges, box_at, box_listed, box_ranges, evidence_listed,
        flying_ok, grew, lemma_evidence_sent, lemma_record_tickets_devices,
        lemma_finished_readback_view, lemma_readers_placed, readers_before,
        lemma_record_tickets_grew, lemma_grew_facts, lemma_grew_stay, lemma_finished_readback_grew,
        lemma_may_submit, lemma_rest_of, lemma_slots_grew, listed_events, ready_for_record,
        slots_ready_for_record, stage_at, stage_listed, stage_ranges, up_ranges, DeviceTickets,
        SubmissionStates, FinishedReadback,
    },
    coral_runtime_runner::runner::record::kept::{LoggedHostRead, InvocationSubmission},
    coral_runtime_runner::runner::record::last_use::sent::{
        lemma_new_readback_last_use, lemma_last_of, lemma_unused, lemma_new_upload_last_use,
        lemma_up_stays, lemma_use_given, slot_among, is_last_upload_ticket,
    },
    coral_runtime_runner::runner::record::last_use::steps::{
        lemma_unused_slot_in_flight, lemma_last_left, lemma_last_record, lemma_last_unused,
        lemma_left_whole, lemma_record_facts, slot_unused_by_record, record_facts,
    },
    coral_runtime_runner::runner::record::last_use::kept_last::lemma_backs_first,
    coral_runtime_runner::runner::record::last_use::{
        host_cache_evidences_are_last, backs_filled, slot_uses_knew_earlier, slots_last, uses,
    },
    crate::session::path::host_cache_slots::{host_cache_slots_valid, lemma_kept_some},
    coral_runtime_runner::runner::record::{
        lemma_placed_len, occurrence, record_start, staging_slots_preserved, TransferSlots,
    },
    coral_runtime_runner::runner::sides::Sides,
    coral_plan_ir::data::DeploymentData,
    coral_runtime_plugin::plugin::backend::{same_handle, Backend, DevRange, HostKernel},
    coral_spec::execution::plan_verifier::Deployment,
    coral_spec::execution::memory::Addr,
    vstd::multiset::group_multiset_axioms,
};
use vstd::prelude::*;

verus! {

/// `slots_right` for path `p`.
pub(in crate::session::path) open spec fn path_slots_valid<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
) -> bool {
    slots_right(
        (p.opened.1.raw, p.opened.1.load_plan, p.shapes()),
        p.sides,
        p.lists,
        p.free,
        (p.in_flight, p.busy, p.landed),
        (p.depth, p.next),
        p.homes.at_open(),
    )
}

/// The lists of records and of host reads, in the form that the runner takes.
pub(in crate::session::path) open spec fn records_and_reads<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
) -> (Seq<InvocationSubmission<'static>>, Seq<LoggedHostRead>) {
    (p.lists.0, p.lists.1)
}

// ---------------------------------------------------------------- What the record was given
/// The slots that the record took and those that stayed free were all free before.
pub(super) proof fn lemma_from_free<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        submitted_record_applied(p0, p1, d, w),
    ensures
        w.free.len() == p0.free.len() && w.runner_call.slots.0.len() == p0.free.len(),
        forall|x: int, j: int|
            0 <= x < p0.free.len() && 0 <= j < w.free[x].stage@.len()
                ==> p0.free[x].stage@.contains(#[trigger] w.free[x].stage@[j]),
        forall|x: int, j: int|
            0 <= x < p0.free.len() && 0 <= j < w.free[x].reads@.len()
                ==> p0.free[x].reads@.contains(#[trigger] w.free[x].reads@[j]),
        forall|x: int, j: int|
            0 <= x < p0.free.len() && 0 <= j < w.runner_call.slots.0[x].stage@.len()
                ==> p0.free[x].stage@.contains(#[trigger] w.runner_call.slots.0[x].stage@[j]),
        forall|x: int, j: int|
            0 <= x < p0.free.len() && 0 <= j < w.runner_call.slots.0[x].reads@.len()
                ==> p0.free[x].reads@.contains(#[trigger] w.runner_call.slots.0[x].reads@[j]),
        forall|x: int, j: int|
            0 <= x < p0.free.len() && 0 <= j < w.free[x].kept@.len() ==> p0.free[x].kept@.contains(
                #[trigger] w.free[x].kept@[j],
            ),
        forall|x: int, j: int|
            0 <= x < p0.free.len() && 0 <= j < w.runner_call.slots.0[x].kept@.len()
                ==> p0.free[x].kept@.contains(#[trigger] w.runner_call.slots.0[x].kept@[j]),
{
    broadcast use group_multiset_axioms;

    let took = w.runner_call.slots.0;
    reveal(submitted_record_applied);
    reveal(slots_give);
    assert forall|x: int, j: int|
        0 <= x < p0.free.len() && 0 <= j
            < w.free[x].stage@.len() implies p0.free[x].stage@.contains(
        #[trigger] w.free[x].stage@[j],
    ) by {
        assert(slots_split(p0.free[x], w.free[x], took[x]));
        lemma_part_has(p0.free[x].stage@, w.free[x].stage@, w.free[x].stage@[j]);
    }
    assert forall|x: int, j: int|
        0 <= x < p0.free.len() && 0 <= j
            < w.free[x].reads@.len() implies p0.free[x].reads@.contains(
        #[trigger] w.free[x].reads@[j],
    ) by {
        assert(slots_split(p0.free[x], w.free[x], took[x]));
        lemma_part_has(p0.free[x].reads@, w.free[x].reads@, w.free[x].reads@[j]);
    }
    assert forall|x: int, j: int|
        0 <= x < p0.free.len() && 0 <= j < took[x].stage@.len() implies p0.free[x].stage@.contains(
        #[trigger] took[x].stage@[j],
    ) by {
        assert(slots_split(p0.free[x], w.free[x], took[x]));
        lemma_part_has(p0.free[x].stage@, took[x].stage@, took[x].stage@[j]);
    }
    assert forall|x: int, j: int|
        0 <= x < p0.free.len() && 0 <= j < took[x].reads@.len() implies p0.free[x].reads@.contains(
        #[trigger] took[x].reads@[j],
    ) by {
        assert(slots_split(p0.free[x], w.free[x], took[x]));
        lemma_part_has(p0.free[x].reads@, took[x].reads@, took[x].reads@[j]);
    }
    assert forall|x: int, j: int|
        0 <= x < p0.free.len() && 0 <= j < w.free[x].kept@.len() implies p0.free[x].kept@.contains(
        #[trigger] w.free[x].kept@[j],
    ) by {
        assert(slots_split(p0.free[x], w.free[x], took[x]));
        lemma_part_has(p0.free[x].kept@, w.free[x].kept@, w.free[x].kept@[j]);
    }
    assert forall|x: int, j: int|
        0 <= x < p0.free.len() && 0 <= j < took[x].kept@.len() implies p0.free[x].kept@.contains(
        #[trigger] took[x].kept@[j],
    ) by {
        assert(slots_split(p0.free[x], w.free[x], took[x]));
        lemma_part_has(p0.free[x].kept@, took[x].kept@, took[x].kept@[j]);
    }
}

/// A restore reads only host cache slots that an offload has filled. The call that submits it
/// checked this before it took the slots (`backs_filled` in `submitted_record_applied`).
proof fn lemma_backs_filled<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        submitted_record_applied(p0, p1, d, w),
    ensures
        backs_filled(
            w.runner_call.slots.0,
            w.runner_call.record.ws,
            w.runner_call.record.placed.len() as int,
        ),
{
    reveal(submitted_record_applied);
    reveal(runner_said);
    reveal(placed_said);
    lemma_placed_len(
        w.runner_call.sides,
        w.runner_call.record.k,
        w.runner_call.record.ws,
        w.runner_call.record.placed,
        w.runner_call.placed_count,
    );
    lemma_backs_first(
        w.runner_call.slots.0,
        w.runner_call.record.ws,
        w.runner_call.record.placed.len() as int,
        w.runner_call.record.ws.len() as int,
    );
}

/// **What the runner's lemmas need of the record** (`record_facts`): its slots carried the evidence
/// of their last use, and the runner's call says what the record held.
pub(in crate::session::path) proof fn lemma_facts<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        path_slots_valid(p0),
        submitted_record_applied(p0, p1, d, w),
    ensures
        record_facts(
            p0.host,
            w.runner_call.sides,
            records_and_reads(p0),
            w.runner_call.record,
            w.runner_call.slots.0,
        ),
        w.runner_call.record.placed.len() == w.runner_call.placed_count,
{
    let (h, l) = (w.runner_call, records_and_reads(p0));
    assert(p0.sides.live() && h.sides.0 == p0.sides && h.host == p0.host && placed_said(h)
        && h.record.k == p0.next) by {
        reveal(submitted_record_applied);
        reveal(ask_right);
        reveal(runner_said);
    }
    lemma_from_free(p0, p1, d, w);
    reveal(slots_right);
    lemma_last_of(p0.sides, l, p0.free, p0.free, h.slots.0);
    lemma_took_apart(p0, p1, d, w, p0.sides.arena().given(), p0.homes.at_open());
    p0.sides.lemma_counts();
    lemma_took_len(h);
    reveal(placed_said);
    lemma_may_submit(h.sides.0, h.seen.0, h.slots.0, h.record.k, h.record.ws, h.host.1.len());
    lemma_placed_len(h.sides, h.record.k, h.record.ws, h.record.placed, h.placed_count);
    lemma_kept_some(p0.sides, l, (p0.free, h.slots.0), p0.in_flight, p0.next);
    assert(host_cache_evidences_are_last(h.sides.0, l, h.slots.0)) by {
        reveal(host_cache_slots_valid);
    }
    lemma_backs_filled(p0, p1, d, w);
    lemma_record_facts(h.host, h.sides, l, h.record, h.slots.0);
}

/// **After `Ok` and after `Err`**: every use in the list knew the uses before it, and is of a home
/// made at startup.
pub(in crate::session::path) proof fn lemma_knew_after<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        path_slots_valid(p0),
        submitted_record_applied(p0, p1, d, w),
    ensures
        slot_uses_knew_earlier(p1.sides, records_and_reads(p1)),
        slots_at_ranges(p0.opened.1.raw, p1.lists.0, p0.homes.at_open()),
{
    let (h, l, raw, made) = (
        w.runner_call,
        records_and_reads(p0),
        p0.opened.1.raw,
        p0.homes.at_open(),
    );
    lemma_facts(p0, p1, d, w);
    lemma_last_record(p0.host, h.sides, l, h.record, h.slots.0);
    assert(h.sides == (p0.sides, p1.sides) && p1.lists.0 == l.0.push(h.record) && p1.lists.1 == l.1)
        by {
        reveal(submitted_record_applied);
    }
    assert(p0.sides.live()) by {
        reveal(submitted_record_applied);
        reveal(ask_right);
    }
    reveal(slots_right);
    lemma_took_apart(p0, p1, d, w, p0.sides.arena().given(), made);
    reveal(slots_at_ranges);
    assert forall|at: vstd::iset::ISet<Addr>, u: (int, int)|
        0 <= u.0 < p1.lists.0.len() && #[trigger] uses(p1.lists.0, at, u) implies exists|l: int|
     #[trigger]
        host_entry(raw, made, l) && at == allocation_bytes(made[l]) by {
        lemma_use_given(p0.host, h.sides, l, h.record, h.slots.0, at, u);
    }
}

// ---------------------------------------------------------------- The free slots after it
/// Each free slot either stayed free or was returned by the runner, which did not use it.
pub(super) proof fn lemma_back_or_free<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        submitted_record_applied(p0, p1, d, w),
        w.runner_call.tickets is Some,
    ensures
        p1.free.len() == w.free.len() && w.runner_call.slots.1.len() == w.free.len()
            && w.runner_call.slots.0.len() == w.free.len(),
        forall|x: int, j: int|
            0 <= x < p1.free.len() && 0 <= j < p1.free[x].stage@.len()
                ==> w.free[x].stage@.contains(#[trigger] p1.free[x].stage@[j])
                || w.runner_call.slots.1[x].stage@.contains(p1.free[x].stage@[j]),
        forall|x: int, j: int|
            0 <= x < p1.free.len() && 0 <= j < p1.free[x].reads@.len()
                ==> w.free[x].reads@.contains(#[trigger] p1.free[x].reads@[j])
                || w.runner_call.slots.1[x].reads@.contains(p1.free[x].reads@[j]),
        forall|x: int, j: int|
            0 <= x < p1.free.len() && 0 <= j < p1.free[x].kept@.len() ==> w.free[x].kept@.contains(
                #[trigger] p1.free[x].kept@[j],
            ) || w.runner_call.slots.1[x].kept@.contains(p1.free[x].kept@[j]),
{
    let left = w.runner_call.slots.1;
    lemma_from_free(p0, p1, d, w);
    reveal(submitted_record_applied);
    reveal(runner_said);
    lemma_took_len(w.runner_call);
    reveal(rest_back);
    assert forall|x: int, j: int|
        0 <= x < p1.free.len() && 0 <= j
            < p1.free[x].stage@.len() implies w.free[x].stage@.contains(
        #[trigger] p1.free[x].stage@[j],
    ) || left[x].stage@.contains(p1.free[x].stage@[j]) by {
        let (a, b) = (w.free[x].stage@, left[x].stage@);
        assert(p1.free[x].stage@ == a + b);
        if j < a.len() {
            assert(a[j] == (a + b)[j]);
        } else {
            assert(b[j - a.len()] == (a + b)[j]);
        }
    }
    assert forall|x: int, j: int|
        0 <= x < p1.free.len() && 0 <= j < p1.free[x].kept@.len() implies w.free[x].kept@.contains(
        #[trigger] p1.free[x].kept@[j],
    ) || left[x].kept@.contains(p1.free[x].kept@[j]) by {
        let (a, b) = (w.free[x].kept@, left[x].kept@);
        assert(p1.free[x].kept@ == a + b);
        if j < a.len() {
            assert(a[j] == (a + b)[j]);
        } else {
            assert(b[j - a.len()] == (a + b)[j]);
        }
    }
    assert forall|x: int, j: int|
        0 <= x < p1.free.len() && 0 <= j
            < p1.free[x].reads@.len() implies w.free[x].reads@.contains(
        #[trigger] p1.free[x].reads@[j],
    ) || left[x].reads@.contains(p1.free[x].reads@[j]) by {
        let (a, b) = (w.free[x].reads@, left[x].reads@);
        assert(p1.free[x].reads@ == a + b);
        if j < a.len() {
            assert(a[j] == (a + b)[j]);
        } else {
            assert(b[j - a.len()] == (a + b)[j]);
        }
    }
}

/// **The next record can be submitted, with the slots that are free.**
pub(in crate::session::path) proof fn lemma_rest_after<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        path_slots_valid(p0),
        submitted_record_applied(p0, p1, d, w),
        w.runner_call.tickets is Some,
    ensures
        ready_for_record(p1.sides, None, p1.next) && slots_ready_for_record(
            p1.sides,
            p1.free,
            p1.next,
        ),
{
    let h = w.runner_call;
    lemma_from_free(p0, p1, d, w);
    lemma_back_or_free(p0, p1, d, w);
    assert(slots_ready_for_record(p0.sides, p0.free, p0.next)) by {
        reveal(submitted_record_applied);
        reveal(ask_right);
        reveal(slots_right);
    }
    lemma_rest_of(p0.sides, p0.free, p0.free, w.free, p0.next);
    reveal(submitted_record_applied);
    reveal(runner_said);
    reveal(whole_said);
    lemma_rests_none(p1.sides, h.seen.1, p1.next);
    lemma_slots_grew(p0.sides, p1.sides, w.free, p0.next, p1.next);
    lemma_rest_of(p1.sides, w.free, h.slots.1, p1.free, p1.next);
}

/// **The free slots still carry the evidence of their last use.**
pub(in crate::session::path) proof fn lemma_last_after<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        path_slots_valid(p0),
        submitted_record_applied(p0, p1, d, w),
        w.runner_call.tickets is Some,
    ensures
        slots_last(p1.sides, records_and_reads(p1), p1.free),
{
    let (h, l) = (w.runner_call, records_and_reads(p0));
    lemma_facts(p0, p1, d, w);
    lemma_from_free(p0, p1, d, w);
    lemma_back_or_free(p0, p1, d, w);
    assert(p0.sides.live()) by {
        reveal(submitted_record_applied);
        reveal(ask_right);
    }
    assert(slot_uses_knew_earlier(p0.sides, l) && slots_last(p0.sides, l, p0.free) && slots_owned(
        p0.opened.1.raw,
        p0.free,
        p0.busy,
        p0.sides.arena().given(),
        p0.homes.at_open(),
    )) by {
        reveal(slots_right);
    }
    lemma_last_of(p0.sides, l, p0.free, p0.free, w.free);
    lemma_took_apart(p0, p1, d, w, p0.sides.arena().given(), p0.homes.at_open());
    lemma_listed_ranges(w.free);
    assert forall|x: int, j: int|
        0 <= x < w.free.len() && 0 <= j < w.free[x].stage@.len() implies slot_unused_by_record(
        h.record,
        B::slot(&(#[trigger] w.free[x].stage@[j]).slot).range.addrs(),
    ) by {
        lemma_unused(
            p0.host,
            h.sides,
            l,
            h.record,
            h.slots.0,
            B::slot(&w.free[x].stage@[j].slot).range.addrs(),
        );
    }
    assert forall|x: int, j: int|
        0 <= x < w.free.len() && 0 <= j < w.free[x].reads@.len() implies slot_unused_by_record(
        h.record,
        B::slot(&(#[trigger] w.free[x].reads@[j]).slot).range.addrs(),
    ) by {
        lemma_unused(
            p0.host,
            h.sides,
            l,
            h.record,
            h.slots.0,
            B::slot(&w.free[x].reads@[j].slot).range.addrs(),
        );
    }
    reveal(submitted_record_applied);
    reveal(runner_said);
    lemma_grew_stay(p0.sides, p1.sides);
    lemma_last_unused(h.sides, l, h.record, w.free);
    reveal(whole_said);
    lemma_took_len(h);
    lemma_left_whole(h.slots, h.record.ws);
    lemma_last_left(p0.host, h.sides, l, h.record, h.slots);
    lemma_last_of(p1.sides, records_and_reads(p1), w.free, h.slots.1, p1.free);
}

/// If each slot of `c` is one of `a` or of `b`, whose evidence is listed, so is the evidence of
/// `c`. This covers lists of slots that are joined or split.
proof fn lemma_listed_of<B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'static>>, Seq<LoggedHostRead>),
    a: Seq<TransferSlots<B>>,
    b: Seq<TransferSlots<B>>,
    c: Seq<TransferSlots<B>>,
)
    requires
        evidence_listed(s, a, l.0, l.1) && evidence_listed(s, b, l.0, l.1),
        c.len() == a.len() && c.len() == b.len(),
        forall|d: int, j: int|
            0 <= d < c.len() && 0 <= j < c[d].stage@.len() ==> a[d].stage@.contains(
                #[trigger] c[d].stage@[j],
            ) || b[d].stage@.contains(c[d].stage@[j]),
        forall|d: int, j: int|
            0 <= d < c.len() && 0 <= j < c[d].reads@.len() ==> a[d].reads@.contains(
                #[trigger] c[d].reads@[j],
            ) || b[d].reads@.contains(c[d].reads@[j]),
    ensures
        evidence_listed(s, c, l.0, l.1),
{
    reveal(evidence_listed);
    assert forall|d: int, j: int|
        0 <= d < c.len() && 0 <= j < c[d].stage@.len() implies #[trigger] stage_listed(
        s,
        c[d].stage@[j],
        l.0,
        l.1,
    ) by {
        let x = c[d].stage@[j];
        if a[d].stage@.contains(x) {
            let i = choose|i: int| 0 <= i < a[d].stage@.len() && a[d].stage@[i] == x;
            assert(stage_listed(s, a[d].stage@[i], l.0, l.1));
        } else {
            let i = choose|i: int| 0 <= i < b[d].stage@.len() && b[d].stage@[i] == x;
            assert(stage_listed(s, b[d].stage@[i], l.0, l.1));
        }
    }
    assert forall|d: int, j: int|
        0 <= d < c.len() && 0 <= j < c[d].reads@.len() implies #[trigger] box_listed(
        s,
        c[d].reads@[j],
        l.0,
        l.1,
    ) by {
        let x = c[d].reads@[j];
        if a[d].reads@.contains(x) {
            let i = choose|i: int| 0 <= i < a[d].reads@.len() && a[d].reads@[i] == x;
            assert(box_listed(s, a[d].reads@[i], l.0, l.1));
        } else {
            let i = choose|i: int| 0 <= i < b[d].reads@.len() && b[d].reads@[i] == x;
            assert(box_listed(s, b[d].reads@[i], l.0, l.1));
        }
    }
}

/// **The evidence that the free slots carry belongs to the list with the new record.**
pub(in crate::session::path) proof fn lemma_evidence_after<B: Backend, K: HostKernel<B>>(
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
        evidence_listed(p1.sides, p1.free, p1.lists.0, p1.lists.1),
{
    let (h, l) = (w.runner_call, records_and_reads(p0));
    lemma_state(p0, d);
    lemma_facts(p0, p1, d, w);
    lemma_from_free(p0, p1, d, w);
    lemma_back_or_free(p0, p1, d, w);
    assert(p0.sides.live() && same_end(
        p0.ends.other_queue_end(is_copy(p0, w.request.plan)),
        h.seen.0,
    )) by {
        reveal(submitted_record_applied);
        reveal(ask_right);
    }
    lemma_lent(p0, d, is_copy(p0, w.request.plan), h.seen.0);
    assert(evidence_listed(p0.sides, p0.free, l.0, l.1)) by {
        reveal(submitted_record_applied);
        reveal(ask_right);
        reveal(slots_right);
    }
    lemma_listed_of(p0.sides, l, p0.free, p0.free, w.free);
    lemma_listed_of(p0.sides, l, p0.free, p0.free, h.slots.0);
    reveal(submitted_record_applied);
    reveal(runner_said);
    reveal(whole_said);
    reveal(placed_said);
    assert forall|x: int| 0 <= x < h.slots.0.len() implies staging_slots_preserved::<B>(
        #[trigger] h.slots.0[x],
        h.slots.1[x],
    ) && h.slots.1[x].reads@.is_prefix_of(h.slots.0[x].reads@) by {
        assert(staging_slots_preserved::<B>(h.slots.0[x], h.slots.1[x]));
    }
    lemma_evidence_sent(
        p0.host,
        h.sides,
        p0.lists,
        d,
        h.record,
        (h.slots.0, h.slots.1, w.free),
        h.seen,
    );
    lemma_listed_of(p1.sides, records_and_reads(p1), w.free, h.slots.1, p1.free);
}

/// By range, the free slots of device `x` are among those that were free there before.
proof fn lemma_same_places<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
    x: int,
)
    requires
        submitted_record_applied(p0, p1, d, w),
        w.runner_call.tickets is Some,
        0 <= x < p1.free.len(),
    ensures
        x < p0.free.len(),
        stage_ranges(p1.free[x]).to_multiset().subset_of(stage_ranges(p0.free[x]).to_multiset()),
        box_ranges(p1.free[x]).to_multiset().subset_of(box_ranges(p0.free[x]).to_multiset()),
{
    broadcast use group_multiset_axioms;

    lemma_from_free(p0, p1, d, w);
    lemma_back_or_free(p0, p1, d, w);
    lemma_ranges_took(p0, p1, d, w, x);
    let (s0, s1, mid, took, left) = (
        p0.free[x],
        p1.free[x],
        w.free[x],
        w.runner_call.slots.0[x],
        w.runner_call.slots.1[x],
    );
    assert(slots_split(s0, mid, took) && s1.stage@ == mid.stage@ + left.stage@ && s1.reads@
        == mid.reads@ + left.reads@) by {
        reveal(submitted_record_applied);
        reveal(slots_give);
        reveal(rest_back);
    }
    lemma_split_map(s0.stage@, mid.stage@, took.stage@, stage_at::<B>());
    lemma_split_map(s0.reads@, mid.reads@, took.reads@, box_at::<B>());
    lemma_joined(mid.stage@, left.stage@);
    lemma_joined(mid.reads@, left.reads@);
    lemma_split_map(s1.stage@, mid.stage@, left.stage@, stage_at::<B>());
    lemma_split_map(s1.reads@, mid.reads@, left.reads@, box_at::<B>());
}

/// A range of a free slot of GPU `x` lies on the host of the buffers that take it.
proof fn lemma_row_of<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    x: int,
    r: DevRange,
    back: bool,
)
    requires
        path_slots_valid(p0) && p0.sides.live(),
        0 <= x < p0.free.len(),
        if back {
            box_ranges(p0.free[x]).contains(r)
        } else {
            stage_ranges(p0.free[x]).contains(r)
        },
    ensures
        on_its_row(p0.opened.1.raw, p0.sides.devices()[x].view().device.0 as u64, r, back),
{
    reveal(slots_right);
    reveal(slots_on_rows);
    if back {
        let i = choose|i: int|
            0 <= i < box_ranges(p0.free[x]).len() && box_ranges(p0.free[x])[i] == r;
        assert(r == B::slot(&p0.free[x].reads@[i].slot).range);
    } else {
        let i = choose|i: int|
            0 <= i < stage_ranges(p0.free[x]).len() && stage_ranges(p0.free[x])[i] == r;
        assert(r == B::slot(&p0.free[x].stage@[i].slot).range);
    }
}

/// The handles are for the same GPUs as before, and there are as many of them as lists of slots.
proof fn lemma_same_devs<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        path_slots_valid(p0),
        submitted_record_applied(p0, p1, d, w),
    ensures
        p0.sides.live() && p0.free.len() == p0.sides.devices().len() && p1.sides.devices().len()
            == p0.sides.devices().len(),
        forall|x: int|
            0 <= x < p0.free.len() ==> (#[trigger] p1.sides.devices()[x]).view().device
                == p0.sides.devices()[x].view().device,
{
    let (d0, d1) = (p0.sides.devices(), p1.sides.devices());
    lemma_from_free(p0, p1, d, w);
    reveal(submitted_record_applied);
    reveal(ask_right);
    reveal(runner_said);
    lemma_took_len(w.runner_call);
    lemma_grew_facts(p0.sides, p1.sides);
    assert forall|x: int| 0 <= x < p0.free.len() implies (#[trigger] d1[x]).view().device
        == d0[x].view().device by {
        reveal(same_handle);
        assert(same_handle(d0[x].view(), d1[x].view()));
    }
}

/// The slot of ticket `t` lies on the host of the buffers that take it on device `t.0`. It
/// is an outbox (`back`) or a staging slot.
spec fn ticket_on_row<B: Backend>(
    p: (DeploymentData, Seq<B>),
    t: (usize, B::Ticket),
    back: bool,
) -> bool {
    on_its_row(
        p.0,
        p.1[t.0 as int].view().device.0 as u64,
        B::ticket_slot(&t.1)->Some_0.range,
        back,
    )
}

/// By range, the slots that the record's tickets hold are among those that were free.
proof fn lemma_took_part<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
    x: int,
)
    requires
        submitted_record_applied(p0, p1, d, w),
        w.runner_call.tickets is Some,
        0 <= x < p0.free.len(),
    ensures
        up_ranges(w.runner_call.tickets->Some_0.1, x).to_multiset().subset_of(
            stage_ranges(p0.free[x]).to_multiset(),
        ),
        readback_ticket_ranges(w.runner_call.tickets->Some_0.1, x).to_multiset().subset_of(
            box_ranges(p0.free[x]).to_multiset(),
        ),
{
    broadcast use group_multiset_axioms;

    lemma_from_free(p0, p1, d, w);
    lemma_ranges_took(p0, p1, d, w, x);
    let (s0, mid, took) = (p0.free[x], w.free[x], w.runner_call.slots.0[x]);
    assert(slots_split(s0, mid, took)) by {
        reveal(submitted_record_applied);
        reveal(slots_give);
    }
    lemma_split_map(s0.stage@, mid.stage@, took.stage@, stage_at::<B>());
    lemma_split_map(s0.reads@, mid.reads@, took.reads@, box_at::<B>());
}

/// The slots of the new record lie on the hosts of the buffers that take them.
proof fn lemma_new_rows<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        path_slots_valid(p0),
        submitted_record_applied(p0, p1, d, w),
        w.runner_call.tickets is Some,
    ensures
        all_on_rows((p0.opened.1.raw, p0.sides.devices()), w.runner_call.tickets->Some_0.1),
{
    let (f, on) = (w.runner_call.tickets->Some_0.1, (p0.opened.1.raw, p0.sides.devices()));
    lemma_same_devs(p0, p1, d, w);
    lemma_tickets_devs(p0, p1, d, w);
    lemma_from_free(p0, p1, d, w);
    assert forall|m: int|
        #![trigger f.uploads@[m]]
        0 <= m < f.uploads@.len() implies f.uploads@[m].0 < on.1.len() && ticket_on_row(
        on,
        f.uploads@[m],
        false,
    ) by {
        let (t, x) = (f.uploads@[m], f.uploads@[m].0 as int);
        let (r, ts) = (B::ticket_slot(&t.1)->Some_0.range, f.uploads@.filter(tickets_on::<B>(x)));
        lemma_took_part(p0, p1, d, w, x);
        f.uploads@.lemma_filter_contains(tickets_on::<B>(x), m);
        let i = choose|i: int| 0 <= i < ts.len() && ts[i] == t;
        assert(up_ranges(f, x)[i] == r);
        lemma_part_has(stage_ranges(p0.free[x]), up_ranges(f, x), r);
        lemma_row_of(p0, x, r, false);
    }
    assert forall|m: int| 0 <= m < f.reads@.len() implies (#[trigger] f.reads@[m]).0 < on.1.len()
        && ticket_on_row(on, f.reads@[m], true) by {
        let (t, x) = (f.reads@[m], f.reads@[m].0 as int);
        let (r, ts) = (B::ticket_slot(&t.1)->Some_0.range, f.reads@.filter(tickets_on::<B>(x)));
        lemma_took_part(p0, p1, d, w, x);
        f.reads@.lemma_filter_contains(tickets_on::<B>(x), m);
        let i = choose|i: int| 0 <= i < ts.len() && ts[i] == t;
        assert(readback_ticket_ranges(f, x)[i] == r);
        lemma_part_has(box_ranges(p0.free[x]), readback_ticket_ranges(f, x), r);
        lemma_row_of(p0, x, r, true);
    }
}

/// The tickets of an earlier record are on devices of the path.
proof fn lemma_old_tickets<B: Backend, K: HostKernel<B>>(p0: PathView<B, K>, i: int, j: int)
    requires
        path_slots_valid(p0) && p0.sides.live(),
        0 <= i < p0.in_flight.len() && 0 <= j < p0.in_flight[i].tickets_by_record@.len(),
    ensures
        forall|m: int|
            0 <= m < p0.in_flight[i].tickets_by_record@[j].uploads@.len() ==> (
            #[trigger] p0.in_flight[i].tickets_by_record@[j].uploads@[m]).0
                < p0.sides.devices().len(),
        forall|m: int|
            0 <= m < p0.in_flight[i].tickets_by_record@[j].reads@.len() ==> (
            #[trigger] p0.in_flight[i].tickets_by_record@[j].reads@[m]).0
                < p0.sides.devices().len(),
{
    let (recs, k, f) = (
        p0.lists.0,
        first_of(p0.in_flight[i]) + j,
        p0.in_flight[i].tickets_by_record@[j],
    );
    assert(record_tickets_current(p0.sides, recs, k, f)) by {
        reveal(slots_right);
        reveal(submission_tickets_current);
    }
    reveal(record_tickets_current);
    lemma_record_tickets_devices(p0.sides, k as nat, recs[k].ws, f);
}

/// So are the outboxes that wait.
proof fn lemma_old_landed<B: Backend, K: HostKernel<B>>(p0: PathView<B, K>)
    requires
        path_slots_valid(p0) && p0.sides.live(),
    ensures
        forall|m: int|
            0 <= m < p0.landed.len() ==> (#[trigger] p0.landed[m]).1.dev < p0.sides.devices().len(),
{
    assert forall|m: int| 0 <= m < p0.landed.len() implies (#[trigger] p0.landed[m]).1.dev
        < p0.sides.devices().len() by {
        let ((k, i), l) = p0.landed[m];
        assert(outbox_of(p0.sides, p0.lists.0, p0.landed[m])) by {
            reveal(slots_right);
            reveal(landed_right);
        }
        reveal(outbox_of);
        lemma_finished_readback_view(
            p0.sides,
            l,
            occurrence(k, p0.lists.0[k as int].ws[i]),
            B::slot(&l.slot),
        );
    }
}

/// **Each slot still lies on the host of the buffers that take it**, whether it is free or
/// in use.
pub(in crate::session::path) proof fn lemma_rows_after<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        path_slots_valid(p0),
        submitted_record_applied(p0, p1, d, w),
        w.runner_call.tickets is Some,
    ensures
        slots_on_rows(p0.opened.1.raw, p1.sides.devices(), p1.free, p1.in_flight, p1.landed),
{
    let (raw, d1) = (p0.opened.1.raw, p1.sides.devices());
    lemma_same_devs(p0, p1, d, w);
    lemma_from_free(p0, p1, d, w);
    lemma_back_or_free(p0, p1, d, w);
    lemma_old_landed(p0);
    assert(p1.landed == p0.landed) by {
        reveal(submitted_record_applied);
    }
    assert(slots_on_rows(raw, p0.sides.devices(), p0.free, p0.in_flight, p0.landed)) by {
        reveal(slots_right);
    }
    assert forall|x: int, j: int|
        0 <= x < p1.free.len() && 0 <= j < p1.free[x].stage@.len() implies on_its_row(
        raw,
        d1[x].view().device.0 as u64,
        B::slot(&(#[trigger] p1.free[x].stage@[j]).slot).range,
        false,
    ) by {
        lemma_same_places(p0, p1, d, w, x);
        let b = stage_ranges(p1.free[x]);
        assert(b[j] == B::slot(&p1.free[x].stage@[j].slot).range);
        lemma_part_has(stage_ranges(p0.free[x]), b, b[j]);
        lemma_row_of(p0, x, b[j], false);
    }
    assert forall|x: int, j: int|
        0 <= x < p1.free.len() && 0 <= j < p1.free[x].reads@.len() implies on_its_row(
        raw,
        d1[x].view().device.0 as u64,
        B::slot(&(#[trigger] p1.free[x].reads@[j]).slot).range,
        true,
    ) by {
        lemma_same_places(p0, p1, d, w, x);
        let b = box_ranges(p1.free[x]);
        assert(b[j] == B::slot(&p1.free[x].reads@[j].slot).range);
        lemma_part_has(box_ranges(p0.free[x]), b, b[j]);
        lemma_row_of(p0, x, b[j], true);
    }
    lemma_way_batched_requests(p0, p1, d, w);
    reveal(slots_on_rows);
}

/// This holds for each slot that a ticket holds.
proof fn lemma_way_batched_requests<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        path_slots_valid(p0),
        submitted_record_applied(p0, p1, d, w),
        w.runner_call.tickets is Some,
    ensures
        ({
            let on = (p0.opened.1.raw, p1.sides.devices());
            &&& forall|i: int, j: int, m: int|
                #![trigger p1.in_flight[i].tickets_by_record@[j].uploads@[m]]
                0 <= i < p1.in_flight.len() && 0 <= j < p1.in_flight[i].tickets_by_record@.len()
                    && 0 <= m < p1.in_flight[i].tickets_by_record@[j].uploads@.len()
                    ==> ticket_on_row(on, p1.in_flight[i].tickets_by_record@[j].uploads@[m], false)
            &&& forall|i: int, j: int, m: int|
                0 <= i < p1.in_flight.len() && 0 <= j < p1.in_flight[i].tickets_by_record@.len()
                    && 0 <= m < p1.in_flight[i].tickets_by_record@[j].reads@.len()
                    ==> ticket_on_row(
                    on,
                    #[trigger] p1.in_flight[i].tickets_by_record@[j].reads@[m],
                    true,
                )
        }),
{
    let on = (p0.opened.1.raw, p1.sides.devices());
    let o1 = p1.in_flight;
    assert forall|i: int, j: int, m: int|
        #![trigger o1[i].tickets_by_record@[j].uploads@[m]]
        0 <= i < o1.len() && 0 <= j < o1[i].tickets_by_record@.len() && 0 <= m
            < o1[i].tickets_by_record@[j].uploads@.len() implies ticket_on_row(
        on,
        o1[i].tickets_by_record@[j].uploads@[m],
        false,
    ) by {
        lemma_rows_at(p0, p1, d, w, (i, j));
    }
    assert forall|i: int, j: int, m: int|
        0 <= i < o1.len() && 0 <= j < o1[i].tickets_by_record@.len() && 0 <= m
            < o1[i].tickets_by_record@[j].reads@.len() implies ticket_on_row(
        on,
        #[trigger] o1[i].tickets_by_record@[j].reads@[m],
        true,
    ) by {
        lemma_rows_at(p0, p1, d, w, (i, j));
    }
}

/// Each slot that `g` holds lies on the host of the buffers that take it, and its ticket is
/// on one of the devices of `p.1`.
spec fn all_on_rows<B: Backend>(p: (DeploymentData, Seq<B>), g: DeviceTickets<B>) -> bool {
    &&& forall|m: int|
        #![trigger g.uploads@[m]]
        0 <= m < g.uploads@.len() ==> g.uploads@[m].0 < p.1.len() && ticket_on_row(
            p,
            g.uploads@[m],
            false,
        )
    &&& forall|m: int|
        0 <= m < g.reads@.len() ==> (#[trigger] g.reads@[m]).0 < p.1.len() && ticket_on_row(
            p,
            g.reads@[m],
            true,
        )
}

/// `all_on_rows` depends on the handles only through which GPUs they are.
proof fn lemma_rows_devs<B: Backend>(
    raw: DeploymentData,
    d0: Seq<B>,
    d1: Seq<B>,
    g: DeviceTickets<B>,
)
    requires
        all_on_rows((raw, d0), g),
        d1.len() == d0.len(),
        forall|x: int|
            0 <= x < d0.len() ==> (#[trigger] d1[x]).view().device == d0[x].view().device,
    ensures
        all_on_rows((raw, d1), g),
{
    assert forall|m: int|
        #![trigger g.uploads@[m]]
        0 <= m < g.uploads@.len() implies g.uploads@[m].0 < d1.len() && ticket_on_row(
        (raw, d1),
        g.uploads@[m],
        false,
    ) by {
        assert(d1[g.uploads@[m].0 as int].view().device
            == d0[g.uploads@[m].0 as int].view().device);
    }
    assert forall|m: int| 0 <= m < g.reads@.len() implies (#[trigger] g.reads@[m]).0 < d1.len()
        && ticket_on_row((raw, d1), g.reads@[m], true) by {
        assert(d1[g.reads@[m].0 as int].view().device == d0[g.reads@[m].0 as int].view().device);
    }
}

/// `all_on_rows` for the tickets of record `ij.1` of submission `ij.0`.
proof fn lemma_rows_at<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
    ij: (int, int),
)
    requires
        path_slots_valid(p0),
        submitted_record_applied(p0, p1, d, w),
        w.runner_call.tickets is Some,
        0 <= ij.0 < p1.in_flight.len() && 0 <= ij.1 < p1.in_flight[ij.0].tickets_by_record@.len(),
    ensures
        all_on_rows(
            (p0.opened.1.raw, p1.sides.devices()),
            p1.in_flight[ij.0].tickets_by_record@[ij.1],
        ),
{
    let (raw, d0, f, g) = (
        p0.opened.1.raw,
        p0.sides.devices(),
        w.runner_call.tickets->Some_0.1,
        p1.in_flight[ij.0].tickets_by_record@[ij.1],
    );
    lemma_same_devs(p0, p1, d, w);
    assert(in_flight_extended(p0.in_flight, p1.in_flight, w.request.starts_submission, p0.next, f))
        by {
        reveal(submitted_record_applied);
    }
    lemma_old_or_new(p0.in_flight, p1.in_flight, w.request.starts_submission, p0.next, f, ij);
    if ij.0 == p1.in_flight.len() - 1 && ij.1 == p1.in_flight[ij.0].tickets_by_record@.len() - 1 {
        lemma_new_rows(p0, p1, d, w);
        assert(g == f);
    } else {
        lemma_old_tickets(p0, ij.0, ij.1);
        lemma_old_rows(p0, ij.0, ij.1);
        assert(g == p0.in_flight[ij.0].tickets_by_record@[ij.1]);
    }
    lemma_rows_devs(raw, d0, p1.sides.devices(), g);
}

/// The slots of an earlier record's tickets lay on the hosts of the buffers that take them.
proof fn lemma_old_rows<B: Backend, K: HostKernel<B>>(p0: PathView<B, K>, i: int, j: int)
    requires
        path_slots_valid(p0) && p0.sides.live(),
        0 <= i < p0.in_flight.len() && 0 <= j < p0.in_flight[i].tickets_by_record@.len(),
    ensures
        all_on_rows((p0.opened.1.raw, p0.sides.devices()), p0.in_flight[i].tickets_by_record@[j]),
{
    let (on, g) = ((p0.opened.1.raw, p0.sides.devices()), p0.in_flight[i].tickets_by_record@[j]);
    lemma_old_tickets(p0, i, j);
    assert(slots_on_rows(on.0, on.1, p0.free, p0.in_flight, p0.landed)) by {
        reveal(slots_right);
    }
    reveal(slots_on_rows);
    assert forall|m: int|
        #![trigger g.uploads@[m]]
        0 <= m < g.uploads@.len() implies g.uploads@[m].0 < on.1.len() && ticket_on_row(
        on,
        g.uploads@[m],
        false,
    ) by {
        assert(p0.in_flight[i].tickets_by_record@[j].uploads@[m] == g.uploads@[m]);
    }
    assert forall|m: int| 0 <= m < g.reads@.len() implies (#[trigger] g.reads@[m]).0 < on.1.len()
        && ticket_on_row(on, g.reads@[m], true) by {
        assert(p0.in_flight[i].tickets_by_record@[j].reads@[m] == g.reads@[m]);
    }
}

/// The tickets of a record in flight are either those that were at the same index before, or the
/// new ones, which are the very last.
proof fn lemma_old_or_new<B: Backend>(
    o0: Seq<InFlightSubmission<B>>,
    o1: Seq<InFlightSubmission<B>>,
    first: bool,
    k: nat,
    f: DeviceTickets<B>,
    ij: (int, int),
)
    requires
        in_flight_extended(o0, o1, first, k, f),
        0 <= ij.0 < o1.len() && 0 <= ij.1 < o1[ij.0].tickets_by_record@.len(),
    ensures
        if ij.0 == o1.len() - 1 && ij.1 == o1[ij.0].tickets_by_record@.len() - 1 {
            o1[ij.0].tickets_by_record@[ij.1] == f
        } else {
            &&& ij.0 < o0.len() && ij.1 < o0[ij.0].tickets_by_record@.len()
                && o1[ij.0].tickets_by_record@[ij.1] == o0[ij.0].tickets_by_record@[ij.1]
            &&& ij.0 < o1.len() - 1 ==> o1[ij.0] == o0[ij.0]
            &&& ij.0 == o1.len() - 1 ==> !first && o0[ij.0] == o0.last()
        },
{
    lemma_way((o0, o1), first, k, f);
    if ij.0 < o1.len() - 1 {
        assert(o1[ij.0] == o0[ij.0]);
    }
}

/// The load plan takes no outbox, so the load's tickets have no readback.
proof fn lemma_load_reads_none<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        path_slots_valid(p0),
        submitted_record_applied(p0, p1, d, w),
        w.runner_call.tickets is Some,
        w.request.plan == p0.opened.1.load_plan,
    ensures
        w.runner_call.tickets->Some_0.1.reads@.len() == 0,
{
    let f = w.runner_call.tickets->Some_0.1;
    if f.reads@.len() > 0 {
        let t = f.reads@[0];
        let (x, n) = (t.0 as int, ticket_len::<B>(t.1));
        lemma_same_devs(p0, p1, d, w);
        lemma_tickets_devs(p0, p1, d, w);
        lemma_from_free(p0, p1, d, w);
        lemma_moved(p0, p1, d, w);
        reveal(within_plan);
        assert(flying_slots(seq![f], x, n, true) <= plan_slot_count(
            p0.opened.1.raw,
            w.request.plan,
            p0.sides.devices()[x].view().device.0 as u64,
            n,
            true,
        ));
        let of = (p0.opened.1.raw, p0.opened.1.load_plan, p0.shapes());
        assert(slots_enough(
            of,
            p0.sides.devices(),
            p0.free,
            (p0.in_flight, p0.landed),
            (p0.depth, p0.next),
        )) by {
            reveal(slots_right);
        }
        lemma_load_no_box(
            of,
            p0.sides.devices(),
            p0.free,
            (p0.in_flight, p0.landed),
            (p0.depth, p0.next),
        );
        assert(plan_slot_count(of.0, of.1, p0.sides.devices()[x].view().device.0 as u64, n, true)
            == 0);
        lemma_one_back(f, x, n);
        f.reads@.lemma_filter_contains(ticket_has_length::<B>(x, n), 0);
    }
}

/// **Only the last record of a submission reads back, and the load does not.**
pub(in crate::session::path) proof fn lemma_reads_after<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        path_slots_valid(p0),
        submitted_record_applied(p0, p1, d, w),
        w.runner_call.tickets is Some,
        p0.opened.1.raw.den() == d,
    ensures
        reads_last(d, p1.in_flight),
{
    let (o0, o1, f) = (p0.in_flight, p1.in_flight, w.runner_call.tickets->Some_0.1);
    assert(in_flight_extended(o0, o1, w.request.starts_submission, p0.next, f) && ask_right(
        p0,
        d,
        w.request,
    )) by {
        reveal(submitted_record_applied);
    }
    assert(reads_last(d, o0)) by {
        reveal(ask_right);
        reveal(slots_right);
    }
    if w.request.is_load {
        assert(w.request.plan == p0.opened.1.load_plan) by {
            reveal(ask_right);
        }
        lemma_load_reads_none(p0, p1, d, w);
    }
    reveal(ask_right);
    reveal(reads_last);
    lemma_way((o0, o1), w.request.starts_submission, p0.next, f);
    assert forall|i: int, j: int|
        0 <= i < o1.len() && 0 <= j < o1[i].tickets_by_record@.len() && (j + 1
            < o1[i].tickets_by_record@.len() || is_load_record(d, o1[i].last as int)) implies (
    #[trigger] o1[i].tickets_by_record@[j]).reads@.len() == 0 by {
        lemma_old_or_new(o0, o1, w.request.starts_submission, p0.next, f, (i, j));
        if i < o1.len() - 1 {
            assert(o0[i].tickets_by_record@[j].reads@.len() == 0);
        } else if j < o1[i].tickets_by_record@.len() - 1 {
            assert(o0.last().tickets_by_record@[j].reads@.len() == 0);
        }
    }
}

/// **The host may still read the outboxes that wait**: a record puts only host units on the logs of
/// hosts, and none on that of a host that only reads.
pub(in crate::session::path) proof fn lemma_readers_after<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
    first: nat,
)
    requires
        path_slots_valid(p0),
        submitted_record_applied(p0, p1, d, w),
        first == first_waiting(p0.in_flight, p0.next),
        first <= p0.lists.0.len(),
    ensures
        readers_before(
            p1.sides,
            record_start(first_unread_record(p1.lists.0, p1.landed.len(), first)),
        ),
{
    let h = w.runner_call;
    let e = record_start(first_unread_record(p0.lists.0, p0.landed.len(), first));
    reveal(submitted_record_applied);
    reveal(ask_right);
    reveal(runner_said);
    reveal(placed_said);
    assert(readers_before(p0.sides, e)) by {
        reveal(slots_right);
    }
    lemma_readers_placed(
        h.sides,
        h.record.k,
        h.record.ws,
        h.record.placed,
        h.placed_count,
        h.host.1.len(),
        e,
    );
    if first > 0 {
        assert(p1.lists.0[first - 1] == p0.lists.0[first - 1]);
    }
}

// ---------------------------------------------------------------- The order of what is in flight
/// Every submission in flight ends before the next record.
proof fn lemma_before_next<B: Backend>(out: Seq<InFlightSubmission<B>>, next: nat, i: int)
    requires
        out_in_order(out, next),
        0 <= i < out.len(),
    ensures
        0 <= first_of(out[i]) <= out[i].last < next,
    decreases out.len() - i,
{
    reveal(out_in_order);
    if i + 1 < out.len() {
        lemma_before_next(out, next, i + 1);
    }
}

/// **The submissions in flight are still the last records of the list**, and the first record that
/// nobody waited for is still the same one.
pub(in crate::session::path) proof fn lemma_order_after<B: Backend>(
    o0: Seq<InFlightSubmission<B>>,
    o1: Seq<InFlightSubmission<B>>,
    first: bool,
    k: nat,
    f: DeviceTickets<B>,
)
    requires
        in_flight_extended(o0, o1, first, k, f),
        out_in_order(o0, k),
    ensures
        out_in_order(o1, k + 1),
        first_waiting(o1, k + 1) == first_waiting(o0, k) && first_waiting(o0, k) <= k,
        first_of(o1.last()) == if first {
            k as int
        } else {
            first_of(o0.last())
        },
{
    lemma_way((o0, o1), first, k, f);
    if o0.len() > 0 {
        lemma_before_next(o0, k, 0);
    }
    reveal(out_in_order);
    let n = o1.len() - 1;
    if !first {
        assert(o0.last().last + 1 == k);
    }
    assert forall|i: int| 0 <= i < o1.len() implies 0 <= first_of(#[trigger] o1[i])
        <= o1[i].last by {
        if i < n {
            assert(o1[i] == o0[i]);
        }
    }
    assert forall|i: int| 0 <= i && i + 1 < o1.len() implies first_of(#[trigger] o1[i + 1])
        == o1[i].last + 1 by {
        assert(o1[i] == o0[i]);
        if i + 1 < n {
            assert(o1[i + 1] == o0[i + 1]);
        } else if first {
            assert(o0[i] == o0.last());
        } else {
            assert(first_of(o0[i + 1]) == o0[i].last + 1);
        }
    }
    if n > 0 {
        assert(o1[0] == o0[0]);
    }
}

// ---------------------------------------------------------------- The tickets
/// What the lemmas about one record use: the runner's facts, and that the logs only grew.
pub(in crate::session::path) open spec fn runner_facts_hold<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    h: RunnerCall<B, K>,
) -> bool {
    &&& record_facts(p0.host, h.sides, records_and_reads(p0), h.record, h.slots.0)
        && slot_uses_knew_earlier(h.sides.0, records_and_reads(p0))
    &&& grew(h.sides.0, h.sides.1)
}

/// The tickets of an earlier record are still its own, and its event is still the last use of each
/// slot that they hold.
proof fn lemma_record_stays<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    h: RunnerCall<B, K>,
    q: int,
    g: DeviceTickets<B>,
)
    requires
        runner_facts_hold(p0, h),
        record_tickets_current(h.sides.0, p0.lists.0, q, g),
        forall|r: DevRange| #[trigger]
            ticket_slot_ranges(g).contains(r) ==> !slot_among(h.slots.0, r.addrs()),
    ensures
        record_tickets_current(h.sides.1, p0.lists.0.push(h.record), q, g),
{
    let (l, recs, recs1) = (records_and_reads(p0), p0.lists.0, p0.lists.0.push(h.record));
    reveal(record_tickets_current);
    assert(recs1[q] == recs[q]);
    lemma_record_tickets_grew(h.sides.0, h.sides.1, q as nat, recs[q].ws, g);
    lemma_grew_stay(h.sides.0, h.sides.1);
    lemma_flying_has(g);
    assert forall|j: int| 0 <= j < g.uploads@.len() implies has_last_use_in(
        h.sides.1,
        recs1,
        #[trigger] g.uploads@[j],
        q,
    ) by {
        reveal(has_last_use_in);
        let t = g.uploads@[j];
        let r = B::ticket_slot(&t.1)->Some_0.range;
        let i = choose|i: int| #[trigger] staging_ticket_is_current(h.sides.0, recs, t, (q, i));
        assert(ticket_slot_ranges(g).contains(r));
        lemma_unused(p0.host, h.sides, l, h.record, h.slots.0, r.addrs());
        assert(is_last_upload_ticket(h.sides.0, recs, t, (q, i)));
        lemma_up_stays(h.sides, l, h.record, t, (q, i));
        assert(staging_ticket_is_current(h.sides.1, recs1, t, (q, i)));
    }
    let rs = listed_events(recs[q].ws, true, recs[q].ws.len() as int);
    assert forall|j: int| 0 <= j < g.reads@.len() implies ticket_readback_is_last_use(
        recs1,
        g,
        (q, rs[j] as int),
        j,
    ) by {
        let r = B::ticket_slot(&g.reads@[j].1)->Some_0.range;
        assert(ticket_slot_ranges(g).contains(r));
        lemma_unused(p0.host, h.sides, l, h.record, h.slots.0, r.addrs());
        lemma_unused_slot_in_flight(recs, h.record, r.addrs(), (q, rs[j] as int));
    }
}

/// Readback `j` of `g` is the last use of its outbox.
spec fn ticket_readback_is_last_use<B: Backend>(
    recs: Seq<InvocationSubmission>,
    g: DeviceTickets<B>,
    v: (int, int),
    j: int,
) -> bool {
    coral_runtime_runner::runner::record::last_use::readback_is_last_use(
        recs,
        B::ticket_slot(&(#[trigger] g.reads@[j]).1)->Some_0.range.addrs(),
        v,
    )
}

/// The new record's tickets are its own, and each is the last use of its slot.
proof fn lemma_record_new<B: Backend, K: HostKernel<B>>(p0: PathView<B, K>, h: RunnerCall<B, K>)
    requires
        runner_facts_hold(p0, h),
        h.tickets is Some && whole_said(h, h.tickets->Some_0.0, h.tickets->Some_0.1),
        h.record.placed.len() == h.placed_count,
        h.record.k == p0.lists.0.len(),
    ensures
        record_tickets_current(
            h.sides.1,
            p0.lists.0.push(h.record),
            h.record.k as int,
            h.tickets->Some_0.1,
        ),
{
    let (l, t, f, k) = (
        records_and_reads(p0),
        h.tickets->Some_0.0,
        h.tickets->Some_0.1,
        h.record.k as int,
    );
    let recs1 = p0.lists.0.push(h.record);
    let hand = SubmissionStates { s: h.sides, k: h.record.k, sl: h.slots, n: h.host.1.len() };
    reveal(whole_said);
    reveal(record_tickets_current);
    assert(recs1[k] == h.record);
    assert forall|j: int| 0 <= j < f.uploads@.len() implies has_last_use_in(
        h.sides.1,
        recs1,
        #[trigger] f.uploads@[j],
        k,
    ) by {
        reveal(has_last_use_in);
        lemma_new_upload_last_use(p0.host, l, h.record, hand, t, f, j);
        let i = listed_events(h.record.ws, false, h.record.ws.len() as int)[j] as int;
        assert(staging_ticket_is_current(h.sides.1, recs1, f.uploads@[j], (k, i)));
    }
    let rs = listed_events(h.record.ws, true, h.record.ws.len() as int);
    assert forall|j: int| 0 <= j < f.reads@.len() implies ticket_readback_is_last_use(
        recs1,
        f,
        (k, rs[j] as int),
        j,
    ) by {
        lemma_new_readback_last_use(p0.host, l, h.record, hand, t, f, j);
    }
}

/// **Every submission in flight still has the tickets of its records**, and the last one has those
/// of the new record too.
pub(in crate::session::path) proof fn lemma_out_after<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    h: RunnerCall<B, K>,
    o1: Seq<InFlightSubmission<B>>,
    first: bool,
)
    requires
        runner_facts_hold(p0, h),
        h.tickets is Some && whole_said(h, h.tickets->Some_0.0, h.tickets->Some_0.1),
        h.record.placed.len() == h.placed_count,
        h.record.k == p0.lists.0.len(),
        submission_tickets_current(h.sides.0, p0.lists.0, p0.in_flight),
        out_in_order(p0.in_flight, h.record.k),
        in_flight_extended(p0.in_flight, o1, first, h.record.k, h.tickets->Some_0.1),
        forall|i: int, j: int, r: DevRange|
            0 <= i < p0.in_flight.len() && 0 <= j < p0.in_flight[i].tickets_by_record@.len()
                && #[trigger] ticket_slot_ranges(p0.in_flight[i].tickets_by_record@[j]).contains(r)
                ==> !slot_among(h.slots.0, r.addrs()),
    ensures
        submission_tickets_current(h.sides.1, p0.lists.0.push(h.record), o1),
{
    let (o0, recs1, f, k) = (
        p0.in_flight,
        p0.lists.0.push(h.record),
        h.tickets->Some_0.1,
        h.record.k,
    );
    lemma_order_after(o0, o1, first, k, f);
    lemma_record_new(p0, h);
    reveal(submission_tickets_current);
    lemma_way((o0, o1), first, k, f);
    assert forall|i: int, j: int|
        0 <= i < o1.len() && 0 <= j < o1[i].tickets_by_record@.len() implies record_tickets_current(
        h.sides.1,
        recs1,
        first_of(o1[i]) + j,
        #[trigger] o1[i].tickets_by_record@[j],
    ) by {
        let n = o1.len() - 1;
        if i < n {
            assert(o1[i] == o0[i]);
            assert(record_tickets_current(
                h.sides.0,
                p0.lists.0,
                first_of(o0[i]) + j,
                o0[i].tickets_by_record@[j],
            ));
            lemma_record_stays(p0, h, first_of(o0[i]) + j, o0[i].tickets_by_record@[j]);
        } else if !first && j < o0.last().tickets_by_record@.len() {
            assert(o0[n] == o0.last());
            assert(o1[n].tickets_by_record@[j] == o0[n].tickets_by_record@[j]);
            assert(record_tickets_current(
                h.sides.0,
                p0.lists.0,
                first_of(o0[n]) + j,
                o0[n].tickets_by_record@[j],
            ));
            lemma_record_stays(p0, h, first_of(o0[n]) + j, o0[n].tickets_by_record@[j]);
        } else {
            assert(o1[n].tickets_by_record@[j] == f);
            assert(first_of(o1[n]) + j == k);
        }
    }
}

// ---------------------------------------------------------------- The outboxes that wait
/// An outbox that waits is still as the device left it.
proof fn lemma_outbox_stays<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    h: RunnerCall<B, K>,
    x: ((nat, int), FinishedReadback<B>),
)
    requires
        runner_facts_hold(p0, h),
        outbox_of(h.sides.0, p0.lists.0, x),
        !slot_among(h.slots.0, B::slot(&x.1.slot).range.addrs()),
    ensures
        outbox_of(h.sides.1, p0.lists.0.push(h.record), x),
{
    let ((k, i), l) = x;
    let recs = p0.lists.0;
    reveal(outbox_of);
    assert(recs.push(h.record)[k as int] == recs[k as int]);
    let v = B::slot(&l.slot);
    lemma_unused(p0.host, h.sides, records_and_reads(p0), h.record, h.slots.0, v.range.addrs());
    lemma_finished_readback_grew(h.sides.0, h.sides.1, l, occurrence(k, recs[k as int].ws[i]), v);
    lemma_unused_slot_in_flight(recs, h.record, v.range.addrs(), (k as int, i));
}

/// **The outboxes that wait are still the same ones.**
pub(in crate::session::path) proof fn lemma_landed_after<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    h: RunnerCall<B, K>,
    lists: PathLists,
    first: nat,
)
    requires
        runner_facts_hold(p0, h),
        landed_right(h.sides.0, p0.lists, p0.landed, first),
        first <= p0.lists.0.len(),
        lists.0 == p0.lists.0.push(h.record) && lists.1 == p0.lists.1,
        forall|i: int|
            0 <= i < p0.landed.len() ==> !slot_among(
                h.slots.0,
                B::slot(&(#[trigger] p0.landed[i]).1.slot).range.addrs(),
            ),
    ensures
        landed_right(h.sides.1, lists, p0.landed, first),
{
    let (l0, landed) = (p0.lists, p0.landed);
    reveal(landed_right);
    if first > 0 {
        assert(lists.0[first - 1] == l0.0[first - 1]);
    }
    assert forall|i: int| 0 <= i < landed.len() implies outbox_of(
        h.sides.1,
        lists.0,
        #[trigger] landed[i],
    ) by {
        assert(outbox_of(h.sides.0, l0.0, landed[i]));
        lemma_outbox_stays(p0, h, landed[i]);
    }
    assert forall|k: int, i: int|
        #![trigger lists.0[k].ws[i]]
        0 <= k < first && 0 <= i < lists.0[k].ws.len() && lists.0[k].ws[i].work is Read implies (
    exists|q: int| #[trigger] read_of(lists, k, i, q)) || exists|m: int|
        0 <= m < landed.len() && (#[trigger] landed[m]).0 == (k as nat, i) by {
        assert(lists.0[k] == l0.0[k]);
        assert(l0.0[k].ws[i].work is Read);
        if exists|q: int| #[trigger] read_of(l0, k, i, q) {
            let q = choose|q: int| #[trigger] read_of(l0, k, i, q);
            assert(read_of(lists, k, i, q));
        }
    }
}

} // verus!
