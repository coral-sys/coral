//! **Submitting a record keeps the number of slots**: each slot that it took is held by one of its
//! tickets or is free again (`lemma_moved`). So what the depth needs is still there, free or in
//! use, and no submission holds more than the path counted for one (`lemma_enough_sent`).
#[cfg(verus_keep_ghost)]
use {
    super::lists::*,
    crate::session::path::host_cache_slot_changes::only_host_cache_slots,
    crate::session::path::groups::*,
    crate::session::path::groups::enough::lemma_light_at,
    crate::session::path::outs::{
        before_it, holds_none, is_copy, lemma_steps_more, steps_in_flight,
    },
    crate::session::path::table_slots::SlotCountInputs,
    crate::session::path::send::*,
    crate::session::path::view::{is_load_record, PathView},
    crate::session::path::InFlightSubmission,
    coral_runtime_runner::runner::record::between::{
        back_at, tickets_on, readback_ticket_ranges, box_at, box_ranges, lemma_grew_facts,
        lemma_slots_len, lemma_tickets_took, stage_at, stage_ranges, up_ranges, DeviceTickets,
        SubmissionStates, FinishedReadback,
    },
    coral_runtime_runner::runner::record::{
        lemma_held_len, lemma_placed_len, slots_used, staging_slots_preserved, Outbox,
        TransferSlots, StagingSlot,
    },
    coral_plan_ir::data::DeploymentData,
    coral_runtime_plugin::plugin::backend::{same_handle, Backend, DevRange, HostKernel},
    coral_spec::execution::plan_verifier::Deployment,
};
use vstd::prelude::*;

verus! {

/// **No slot is lost**: on each device, the slots that the tickets `f` hold and those that are free
/// after the record are as many as those that were free before it.
#[verifier::opaque]
pub(in crate::session::path) open spec fn slots_conserved<B: Backend>(
    devs: Seq<B>,
    free: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    f: DeviceTickets<B>,
) -> bool {
    forall|d: int, n: int, back: bool|
        0 <= d < devs.len() ==> free_slot_count(free.1[d], n, back) + #[trigger] flying_slots(
            seq![f],
            d,
            n,
            back,
        ) == free_slot_count(free.0[d], n, back)
}

/// The tickets `f` hold no more slots than a record of plan `plan` may take.
#[verifier::opaque]
pub(in crate::session::path) open spec fn within_plan<B: Backend>(
    raw: DeploymentData,
    plan: int,
    devs: Seq<B>,
    f: DeviceTickets<B>,
) -> bool {
    forall|d: int, n: int, back: bool|
        0 <= d < devs.len() ==> #[trigger] flying_slots(seq![f], d, n, back) <= plan_slot_count(
            raw,
            plan,
            devs[d].view().device.0 as u64,
            n,
            back,
        )
}

// ---------------------------------------------------------------- One device
/// The range has `n` bytes.
pub(in crate::session::path) open spec fn long(n: int) -> spec_fn(DevRange) -> bool {
    |r: DevRange| r.len() == n
}

/// The staging slot has `n` bytes.
pub(in crate::session::path) open spec fn staging_has_length<B: Backend>(n: int) -> spec_fn(
    StagingSlot<B>,
) -> bool {
    |x: StagingSlot<B>| B::slot(&x.slot).range.len() == n
}

/// The outbox has `n` bytes.
pub(in crate::session::path) open spec fn outbox_has_length<B: Backend>(n: int) -> spec_fn(
    Outbox<B>,
) -> bool {
    |x: Outbox<B>| B::slot(&x.slot).range.len() == n
}

/// The ticket is on device `d`, and its slot has `n` bytes.
pub(in crate::session::path) open spec fn ticket_has_length<B: Backend>(d: int, n: int) -> spec_fn(
    (usize, B::Ticket),
) -> bool {
    |t: (usize, B::Ticket)| t.0 == d && ticket_len::<B>(t.1) == n
}

/// `free_slot_count` in terms of these tests.
pub(in crate::session::path) proof fn lemma_free<B: Backend>(s: TransferSlots<B>, n: int)
    ensures
        free_slot_count(s, n, false) == s.stage@.filter(staging_has_length::<B>(n)).len(),
        free_slot_count(s, n, true) == s.reads@.filter(outbox_has_length::<B>(n)).len(),
{
    lemma_any_filter(s.stage@, staging_has_length::<B>(n));
    lemma_any_filter(s.reads@, outbox_has_length::<B>(n));
}

/// If the slots `s0` are split into `s1` and `t`, their numbers add up.
proof fn lemma_split_slots<B: Backend>(
    s0: TransferSlots<B>,
    s1: TransferSlots<B>,
    t: TransferSlots<B>,
    n: int,
    back: bool,
)
    requires
        slots_split(s0, s1, t),
    ensures
        free_slot_count(s0, n, back) == free_slot_count(s1, n, back) + free_slot_count(t, n, back),
{
    lemma_free(s0, n);
    lemma_free(s1, n);
    lemma_free(t, n);
    lemma_split_count(s0.reads@, s1.reads@, t.reads@, outbox_has_length::<B>(n));
    lemma_split_count(s0.stage@, s1.stage@, t.stage@, staging_has_length::<B>(n));
}

/// If the lists of `s` are those of `a` and `b` joined, the numbers of `a` and `b` add up.
proof fn lemma_joined_slots<B: Backend>(
    s: TransferSlots<B>,
    a: TransferSlots<B>,
    b: TransferSlots<B>,
    n: int,
    back: bool,
)
    requires
        s.stage@ == a.stage@ + b.stage@,
        s.reads@ == a.reads@ + b.reads@,
    ensures
        free_slot_count(s, n, back) == free_slot_count(a, n, back) + free_slot_count(b, n, back),
{
    lemma_free(s, n);
    lemma_free(a, n);
    lemma_free(b, n);
    Seq::filter_distributes_over_add(a.stage@, b.stage@, staging_has_length::<B>(n));
    Seq::filter_distributes_over_add(a.reads@, b.reads@, outbox_has_length::<B>(n));
}

/// `flying_slots` of one record's tickets, in terms of the ranges that they hold.
proof fn lemma_one_record<B: Backend>(f: DeviceTickets<B>, d: int, n: int)
    ensures
        flying_slots(seq![f], d, n, false) == up_ranges(f, d).filter(long(n)).len(),
        flying_slots(seq![f], d, n, true) == readback_ticket_ranges(f, d).filter(long(n)).len(),
{
    reveal_with_fuel(flying_slots, 2);
    assert(seq![f].drop_last() =~= Seq::empty() && seq![f].last() == f);
    lemma_any_filter(f.uploads@, ticket_has_length::<B>(d, n));
    lemma_any_filter(f.reads@, ticket_has_length::<B>(d, n));
    lemma_count_through(
        f.uploads@,
        tickets_on::<B>(d),
        back_at::<B>(),
        long(n),
        ticket_has_length::<B>(d, n),
    );
    lemma_count_through(
        f.reads@,
        tickets_on::<B>(d),
        back_at::<B>(),
        long(n),
        ticket_has_length::<B>(d, n),
    );
}

/// The number of outboxes that one record's tickets hold is the number of its readback tickets that
/// pass `ticket_has_length`.
pub(in crate::session::path) proof fn lemma_one_back<B: Backend>(
    f: DeviceTickets<B>,
    d: int,
    n: int,
)
    ensures
        flying_slots(seq![f], d, n, true) == f.reads@.filter(ticket_has_length::<B>(d, n)).len(),
{
    reveal_with_fuel(flying_slots, 2);
    assert(seq![f].drop_last() =~= Seq::empty() && seq![f].last() == f);
    lemma_any_filter(f.reads@, ticket_has_length::<B>(d, n));
}

/// `flying_slots` with one more record's tickets.
pub(in crate::session::path) proof fn lemma_flying_push<B: Backend>(
    fs: Seq<DeviceTickets<B>>,
    f: DeviceTickets<B>,
    d: int,
    n: int,
    back: bool,
)
    ensures
        flying_slots(fs.push(f), d, n, back) == flying_slots(fs, d, n, back) + flying_slots(
            seq![f],
            d,
            n,
            back,
        ),
{
    reveal_with_fuel(flying_slots, 2);
    assert(fs.push(f).drop_last() =~= fs);
    assert(seq![f].drop_last() =~= Seq::empty());
}

/// If the slots that a device gave are, by range, those left and those in the tickets, the numbers
/// add up.
proof fn lemma_took_count<B: Backend>(
    took: TransferSlots<B>,
    left: TransferSlots<B>,
    f: DeviceTickets<B>,
    d: int,
    n: int,
    back: bool,
)
    requires
        stage_ranges(took).to_multiset() == stage_ranges(left).to_multiset().add(
            up_ranges(f, d).to_multiset(),
        ),
        box_ranges(took).to_multiset() == box_ranges(left).to_multiset().add(
            readback_ticket_ranges(f, d).to_multiset(),
        ),
    ensures
        free_slot_count(took, n, back) == free_slot_count(left, n, back) + flying_slots(
            seq![f],
            d,
            n,
            back,
        ),
{
    lemma_one_record(f, d, n);
    lemma_free(took, n);
    lemma_free(left, n);
    lemma_split_count(box_ranges(took), box_ranges(left), readback_ticket_ranges(f, d), long(n));
    lemma_count_map(took.reads@, box_at::<B>(), long(n), outbox_has_length::<B>(n));
    lemma_count_map(left.reads@, box_at::<B>(), long(n), outbox_has_length::<B>(n));
    lemma_split_count(stage_ranges(took), stage_ranges(left), up_ranges(f, d), long(n));
    lemma_count_map(took.stage@, stage_at::<B>(), long(n), staging_has_length::<B>(n));
    lemma_count_map(left.stage@, stage_at::<B>(), long(n), staging_has_length::<B>(n));
}

// ---------------------------------------------------------------- One record
/// What the runner guarantees about the slots of device `x` when a record was submitted whole, by
/// range.
pub(in crate::session::path) proof fn lemma_ranges_took<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
    x: int,
)
    requires
        submitted_record_applied(p0, p1, d, w),
        w.runner_call.tickets is Some,
        0 <= x < w.runner_call.slots.0.len(),
    ensures
        stage_ranges(w.runner_call.slots.0[x]).to_multiset() == stage_ranges(
            w.runner_call.slots.1[x],
        ).to_multiset().add(up_ranges(w.runner_call.tickets->Some_0.1, x).to_multiset()),
        box_ranges(w.runner_call.slots.0[x]).to_multiset() == box_ranges(
            w.runner_call.slots.1[x],
        ).to_multiset().add(
            readback_ticket_ranges(w.runner_call.tickets->Some_0.1, x).to_multiset(),
        ),
{
    reveal(submitted_record_applied);
    reveal(runner_said);
    reveal(whole_said);
    reveal(placed_said);
    reveal(slots_give);
    let (h, t) = (w.runner_call, w.runner_call.tickets->Some_0);
    lemma_placed_len(h.sides, h.record.k, h.record.ws, h.record.placed, h.placed_count);
    lemma_held_len(
        h.host,
        (h.record.k, h.record.frame, h.record.ws),
        h.sides.1,
        h.record.placed,
        (h.record.held, h.record.left),
    );
    h.sides.0.lemma_counts();
    assert(h.slots.0.len() <= usize::MAX) by {
        lemma_took_len(h);
    }
    assert(staging_slots_preserved::<B>(h.slots.0[x], h.slots.1[x]));
    assert(slots_used::<B>(
        h.slots.0[(x as usize) as int],
        h.slots.1[(x as usize) as int],
        h.record.ws,
        x as usize,
    ));
    lemma_tickets_took(
        SubmissionStates { s: h.sides, k: h.record.k, sl: h.slots, n: h.host.1.len() },
        h.record.ws,
        t.0,
        t.1,
        h.record.held,
        x as usize,
    );
}

/// The record had one list of slots for each device, before the runner's call and after it.
pub(in crate::session::path) proof fn lemma_took_len<B: Backend, K: HostKernel<B>>(
    h: RunnerCall<B, K>,
)
    requires
        placed_said(h),
    ensures
        h.slots.0.len() == h.sides.0.devices().len() && h.slots.1.len() == h.slots.0.len(),
{
    reveal(placed_said);
    lemma_slots_len(h.sides.0, h.slots.0, h.record.k);
}

/// **The tickets of a copy's record hold no staging slot and no outbox**, since it took host cache
/// slots only.
proof fn lemma_copy_none<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        submitted_record_applied(p0, p1, d, w),
        w.runner_call.tickets is Some && is_copy(p0, w.request.plan),
    ensures
        holds_none(p0.sides.devices().len() as int, seq![w.runner_call.tickets->Some_0.1]),
{
    let (h, f, devs) = (w.runner_call, w.runner_call.tickets->Some_0.1, p0.sides.devices());
    assert(h.slots.0.len() == devs.len() && h.slots.1.len() == devs.len() && only_host_cache_slots(
        h.slots.0,
    )) by {
        reveal(submitted_record_applied);
        reveal(runner_said);
        lemma_took_len(h);
    }
    reveal(holds_none);
    reveal(only_host_cache_slots);
    assert forall|x: int, n: int, back: bool| 0 <= x < devs.len() implies #[trigger] flying_slots(
        seq![f],
        x,
        n,
        back,
    ) == 0 by {
        lemma_ranges_took(p0, p1, d, w, x);
        lemma_took_count(h.slots.0[x], h.slots.1[x], f, x, n, back);
        lemma_free(h.slots.0[x], n);
        assert(h.slots.0[x].stage@.len() == 0 && h.slots.0[x].reads@.len() == 0);
        reveal_with_fuel(Seq::filter, 1);
    }
}

/// **No slot is lost, and the record took no more than its plan may take.**
pub(in crate::session::path) proof fn lemma_moved<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        submitted_record_applied(p0, p1, d, w),
        w.runner_call.tickets is Some,
    ensures
        slots_conserved(p0.sides.devices(), (p0.free, p1.free), w.runner_call.tickets->Some_0.1),
        within_plan(
            p0.opened.1.raw,
            w.request.plan,
            p0.sides.devices(),
            w.runner_call.tickets->Some_0.1,
        ),
{
    let (h, f, devs) = (w.runner_call, w.runner_call.tickets->Some_0.1, p0.sides.devices());
    assert(h.slots.0.len() == devs.len() && h.slots.1.len() == devs.len()) by {
        reveal(submitted_record_applied);
        reveal(runner_said);
        lemma_took_len(h);
    }
    assert forall|x: int, n: int, back: bool| 0 <= x < devs.len() implies free_slot_count(
        p1.free[x],
        n,
        back,
    ) + #[trigger] flying_slots(seq![f], x, n, back) == free_slot_count(p0.free[x], n, back)
        && flying_slots(seq![f], x, n, back) <= plan_slot_count(
        p0.opened.1.raw,
        w.request.plan,
        devs[x].view().device.0 as u64,
        n,
        back,
    ) by {
        lemma_ranges_took(p0, p1, d, w, x);
        lemma_took_count(h.slots.0[x], h.slots.1[x], f, x, n, back);
        assert(slots_split(p0.free[x], w.free[x], h.slots.0[x]) && free_slot_count(
            h.slots.0[x],
            n,
            back,
        ) <= plan_slot_count(
            p0.opened.1.raw,
            w.request.plan,
            devs[x].view().device.0 as u64,
            n,
            back,
        ) && p1.free[x].stage@ == w.free[x].stage@ + h.slots.1[x].stage@ && p1.free[x].reads@
            == w.free[x].reads@ + h.slots.1[x].reads@) by {
            reveal(submitted_record_applied);
            reveal(slots_give);
            reveal(rest_back);
        }
        lemma_split_slots(p0.free[x], w.free[x], h.slots.0[x], n, back);
        lemma_joined_slots(p1.free[x], w.free[x], h.slots.1[x], n, back);
    }
    reveal(slots_conserved);
    reveal(within_plan);
}

// ---------------------------------------------------------------- What the depth needs
/// `in_flight_extended` by index: every submission but the last is unchanged, and the last one has
/// the new record.
pub(in crate::session::path) proof fn lemma_way<B: Backend>(
    o: (Seq<InFlightSubmission<B>>, Seq<InFlightSubmission<B>>),
    first: bool,
    k: nat,
    f: DeviceTickets<B>,
)
    requires
        in_flight_extended(o.0, o.1, first, k, f),
    ensures
        o.1.len() == o.0.len() + if first {
            1int
        } else {
            0
        },
        o.1.len() > 0 && o.1.last() == o.1[o.1.len() - 1] && o.1.last().last == k,
        forall|i: int| 0 <= i < o.1.len() - 1 ==> #[trigger] o.1[i] == o.0[i],
        first ==> o.1.last().tickets_by_record@ == seq![f],
        !first ==> o.0.last() == o.0[o.1.len() - 1] && o.1.last().tickets_by_record@
            == o.0.last().tickets_by_record@.push(f),
{
    reveal(in_flight_extended);
    let (a, b) = (o.0.drop_last(), o.1.drop_last());
    assert(b.len() == o.1.len() - 1);
    if !first {
        assert(a.len() == o.0.len() - 1);
    }
    assert forall|i: int| 0 <= i < o.1.len() - 1 implies #[trigger] o.1[i] == o.0[i] by {
        assert(b[i] == o.1[i]);
        if !first {
            assert(a[i] == o.0[i]);
        }
    }
}

/// One record adds at least the slots of its tickets to those in flight. For the load record
/// nothing is counted.
proof fn lemma_out_sent<B: Backend>(
    d: Deployment,
    o: (Seq<InFlightSubmission<B>>, Seq<InFlightSubmission<B>>),
    first: bool,
    k: nat,
    f: DeviceTickets<B>,
    key: (int, int, bool),
)
    requires
        in_flight_extended(o.0, o.1, first, k, f),
        is_load_record(d, k as int) ==> first,
    ensures
        out_slots(d, o.1, key.0, key.1, key.2) >= out_slots(d, o.0, key.0, key.1, key.2)
            + if is_load_record(d, k as int) {
            0
        } else {
            flying_slots(seq![f], key.0, key.1, key.2)
        },
{
    reveal(in_flight_extended);
    reveal_with_fuel(out_slots, 2);
    if !first {
        lemma_flying_push(o.0.last().tickets_by_record@, f, key.0, key.1, key.2);
    }
}

/// With the new record in it, the last submission takes no more than the path counted for one.
proof fn lemma_last_within<B: Backend>(
    of: SlotCountInputs,
    devs: Seq<B>,
    o: (Seq<InFlightSubmission<B>>, Seq<InFlightSubmission<B>>),
    a: (int, bool),
    k: nat,
    f: DeviceTickets<B>,
    q: int,
)
    requires
        in_flight_extended(o.0, o.1, a.1, k, f),
        within_plan(of.0, a.0, devs, f),
        room_for(of, devs, joins_flying(o.0, a.1), a.0, q),
    ensures
        flying_within(of, devs, o.1.last().tickets_by_record@, q),
{
    reveal(in_flight_extended);
    reveal(within_plan);
    reveal(flying_within);
    reveal(room_for);
    let fs = joins_flying(o.0, a.1);
    assert(o.1.last().tickets_by_record@ =~= fs.push(f));
    assert forall|d: int, n: int, back: bool| 0 <= d < devs.len() implies #[trigger] flying_slots(
        o.1.last().tickets_by_record@,
        d,
        n,
        back,
    ) <= max_submission_slots(of, q, devs[d].view().device.0 as u64, n, back) by {
        lemma_flying_push(fs, f, d, n, back);
        assert(flying_slots(fs, d, n, back) + plan_slot_count(
            of.0,
            a.0,
            devs[d].view().device.0 as u64,
            n,
            back,
        ) <= max_submission_slots(of, q, devs[d].view().device.0 as u64, n, back));
        assert(flying_slots(seq![f], d, n, back) <= plan_slot_count(
            of.0,
            a.0,
            devs[d].view().device.0 as u64,
            n,
            back,
        ));
    }
}

/// `slots_enough` depends on the handles only through which GPUs they are.
pub(in crate::session::path) proof fn lemma_enough_devs<B: Backend>(
    of: SlotCountInputs,
    d0: Seq<B>,
    d1: Seq<B>,
    free: Seq<TransferSlots<B>>,
    used: (Seq<InFlightSubmission<B>>, Seq<((nat, int), FinishedReadback<B>)>),
    at: (nat, nat),
)
    requires
        slots_enough(of, d0, free, used, at),
        d1.len() == d0.len(),
        forall|x: int|
            0 <= x < d0.len() ==> (#[trigger] d1[x]).view().device == d0[x].view().device,
    ensures
        slots_enough(of, d1, free, used, at),
{
    reveal(slots_enough);
    reveal(enough_for);
    reveal(flying_within);
    reveal(landed_within);
    assert forall|d: int, n: int, q: int|
        0 <= d < d1.len() && 0 <= q < of.0.plans@.len() && q != of.1 implies #[trigger] enough_for(
        of,
        d1,
        free,
        used,
        at,
        (d, n, q),
    ) by {
        assert(enough_for(of, d0, free, used, at, (d, n, q)));
        assert(d1[d].view().device == d0[d].view().device);
    }
    assert forall|i: int|
        0 <= i < used.0.len() && !is_load_record(of.0.den(), (#[trigger] used.0[i]).last as int)
            && !used.0[i].light implies exists|q: int| #[trigger]
        flying_within(of, d1, used.0[i].tickets_by_record@, q) by {
        let q = choose|q: int| #[trigger] flying_within(of, d0, used.0[i].tickets_by_record@, q);
        assert(flying_within(of, d1, used.0[i].tickets_by_record@, q)) by {
            assert forall|d: int, n: int, back: bool|
                0 <= d < d1.len() implies #[trigger] flying_slots(
                used.0[i].tickets_by_record@,
                d,
                n,
                back,
            ) <= max_submission_slots(of, q, d1[d].view().device.0 as u64, n, back) by {
                assert(d1[d].view().device == d0[d].view().device);
            }
        }
    }
    if used.1.len() > 0 {
        let q = choose|q: int| #[trigger] landed_within(of, d0, used.1, q);
        assert(landed_within(of, d1, used.1, q)) by {
            assert forall|d: int, n: int| 0 <= d < d1.len() implies #[trigger] landed_slots(
                used.1,
                d,
                n,
            ) <= max_submission_slots(of, q, d1[d].view().device.0 as u64, n, true) by {
                assert(d1[d].view().device == d0[d].view().device);
            }
        }
    }
}

/// A submission in flight takes no more than the path counted for one, unless it is the load or a
/// copy.
proof fn lemma_one_within<B: Backend>(
    of: SlotCountInputs,
    devs: Seq<B>,
    free: Seq<TransferSlots<B>>,
    used: (Seq<InFlightSubmission<B>>, Seq<((nat, int), FinishedReadback<B>)>),
    at: (nat, nat),
    i: int,
)
    requires
        slots_enough(of, devs, free, used, at),
        0 <= i < used.0.len() && !is_load_record(of.0.den(), used.0[i].last as int)
            && !used.0[i].light,
    ensures
        exists|q: int| #[trigger] flying_within(of, devs, used.0[i].tickets_by_record@, q),
{
    reveal(slots_enough);
    let x = used.0[i];
    assert(!is_load_record(of.0.den(), x.last as int) && !x.light);
}

/// The load plan takes no outbox.
pub(in crate::session::path) proof fn lemma_load_no_box<B: Backend>(
    of: SlotCountInputs,
    devs: Seq<B>,
    free: Seq<TransferSlots<B>>,
    used: (Seq<InFlightSubmission<B>>, Seq<((nat, int), FinishedReadback<B>)>),
    at: (nat, nat),
)
    requires
        slots_enough(of, devs, free, used, at),
    ensures
        forall|x: u64, n: int| #[trigger] plan_slot_count(of.0, of.1, x, n, true) == 0,
{
    reveal(slots_enough);
}

/// **There are still enough slots for the depth**, free or in use, once record `at.1` was
/// submitted. `at`: the depth, the record, its plan, and whether it is the first of its submission.
proof fn lemma_enough_sent<B: Backend>(
    of: SlotCountInputs,
    devs: Seq<B>,
    free: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    out: (Seq<InFlightSubmission<B>>, Seq<InFlightSubmission<B>>),
    landed: Seq<((nat, int), FinishedReadback<B>)>,
    at: (nat, nat, int, bool),
    f: DeviceTickets<B>,
)
    requires
        slots_enough(of, devs, free.0, (out.0, landed), (at.0, at.1)),
        slots_conserved(devs, free, f) && within_plan(of.0, at.2, devs, f),
        in_flight_extended(out.0, out.1, at.3, at.1, f),
        is_load_record(of.0.den(), at.1 as int) ==> at.3 && at.2 == of.1,
        !is_load_record(of.0.den(), at.1 as int) && !out.1.last().light ==> exists|q: int|
         #[trigger]
            room_for(of, devs, joins_flying(out.0, at.3), at.2, q),
        out.1.last().light ==> at.3 && holds_none(devs.len() as int, seq![f]),
    ensures
        slots_enough(of, devs, free.1, (out.1, landed), (at.0, at.1 + 1)),
{
    let (d0, load) = (of.0.den(), is_load_record(of.0.den(), at.1 as int));
    reveal(slots_enough);
    assert forall|d: int, n: int, q: int|
        0 <= d < devs.len() && 0 <= q < of.0.plans@.len() && q
            != of.1 implies #[trigger] enough_for(
        of,
        devs,
        free.1,
        (out.1, landed),
        (at.0, at.1 + 1),
        (d, n, q),
    ) by {
        assert(enough_for(of, devs, free.0, (out.0, landed), (at.0, at.1), (d, n, q)));
        lemma_out_sent(d0, out, at.3, at.1, f, (d, n, false));
        lemma_out_sent(d0, out, at.3, at.1, f, (d, n, true));
        let x = devs[d].view().device.0 as u64;
        assert(plan_slot_count(of.0, of.1, x, n, true) == 0);
        reveal(enough_for);
        reveal(slots_conserved);
        reveal(within_plan);
        let (ups, backs) = (flying_slots(seq![f], d, n, false), flying_slots(seq![f], d, n, true));
        assert(free_slot_count(free.1[d], n, false) + ups == free_slot_count(free.0[d], n, false));
        assert(free_slot_count(free.1[d], n, true) + backs == free_slot_count(free.0[d], n, true));
        assert(ups <= plan_slot_count(of.0, at.2, x, n, false) && backs <= plan_slot_count(
            of.0,
            at.2,
            x,
            n,
            true,
        ));
    }
    assert forall|i: int| 0 <= i < out.1.len() && (#[trigger] out.1[i]).light implies holds_none(
        devs.len() as int,
        out.1[i].tickets_by_record@,
    ) by {
        lemma_way(out, at.3, at.1, f);
        if i < out.1.len() - 1 {
            assert(out.1[i] == out.0[i] && i < out.0.len());
            lemma_light_at(of, devs, free.0, (out.0, landed), (at.0, at.1), i);
        } else {
            assert(out.1[i] == out.1.last() && out.1[i].tickets_by_record@ == seq![f]);
        }
    }
    assert forall|i: int|
        0 <= i < out.1.len() && !is_load_record(d0, (#[trigger] out.1[i]).last as int)
            && !out.1[i].light implies exists|q: int| #[trigger]
        flying_within(of, devs, out.1[i].tickets_by_record@, q) by {
        lemma_way(out, at.3, at.1, f);
        if i == out.1.len() - 1 {
            let q = choose|q: int| #[trigger]
                room_for(of, devs, joins_flying(out.0, at.3), at.2, q);
            assert(out.1[i] == out.1.last() && out.1[i].last == at.1);
            lemma_last_within(of, devs, out, (at.2, at.3), at.1, f, q);
            assert(flying_within(of, devs, out.1[i].tickets_by_record@, q));
        } else {
            assert(out.1[i] == out.0[i] && i < out.0.len());
            lemma_one_within(of, devs, free.0, (out.0, landed), (at.0, at.1), i);
        }
    }
}

/// **The first part of `send_preserves_slots`**: the numbers of slots.
pub(in crate::session::path) proof fn lemma_enough_after<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        submitted_record_applied(p0, p1, d, w),
        w.runner_call.tickets is Some,
        p0.opened.1.raw.den() == d,
        steps_in_flight(p0.in_flight) <= p0.depth,
        slots_enough(
            (p0.opened.1.raw, p0.opened.1.load_plan, p0.shapes()),
            p0.sides.devices(),
            p0.free,
            (p0.in_flight, p0.landed),
            (p0.depth, p0.next),
        ),
    ensures
        slots_enough(
            (p1.opened.1.raw, p1.opened.1.load_plan, p1.shapes()),
            p1.sides.devices(),
            p1.free,
            (p1.in_flight, p1.landed),
            (p1.depth, p1.next),
        ),
        steps_in_flight(p1.in_flight) <= p1.depth,
{
    let of = (p0.opened.1.raw, p0.opened.1.load_plan, p0.shapes());
    let f = w.runner_call.tickets->Some_0.1;
    lemma_moved(p0, p1, d, w);
    reveal(submitted_record_applied);
    reveal(ask_right);
    if is_copy(p0, w.request.plan) {
        lemma_copy_none(p0, p1, d, w);
    }
    lemma_enough_sent(
        of,
        p0.sides.devices(),
        (p0.free, p1.free),
        (p0.in_flight, p1.in_flight),
        p0.landed,
        (p0.depth, p0.next, w.request.plan, w.request.starts_submission),
        f,
    );
    assert(steps_in_flight(p1.in_flight) <= p1.depth) by {
        reveal(in_flight_extended);
        lemma_steps_more(p1.in_flight);
        assert(p1.in_flight.drop_last() == before_it(p0.in_flight, w.request.starts_submission));
    }
    let (d0, d1) = (p0.sides.devices(), p1.sides.devices());
    assert(d1.len() == d0.len() && forall|x: int|
        0 <= x < d0.len() ==> (#[trigger] d1[x]).view().device == d0[x].view().device) by {
        reveal(runner_said);
        lemma_grew_facts(p0.sides, p1.sides);
        reveal(same_handle);
        assert forall|x: int| 0 <= x < d0.len() implies (#[trigger] d1[x]).view().device
            == d0[x].view().device by {
            assert(same_handle(d0[x].view(), d1[x].view()));
        }
    }
    lemma_enough_devs(of, d0, d1, p1.free, (p1.in_flight, p1.landed), (p1.depth, p1.next));
}

} // verus!
