//! **There is a free slot for every fill and readback of the next record** (`lemma_room_free`).
//! Fewer than `depth` submissions that are not light are in flight, none of them took more slots of
//! a length than one submission may, and verified startup made that many for each (`slots_right`).
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use crate::session::path::outs::{before_it, holds_none, is_copy, lemma_steps_more, steps_in_flight};
use vstd::prelude::*;

verus! {

/// The slots in use are at most `most` for each submission that is not light, and none for the
/// light ones.
proof fn lemma_out_most<B: Backend>(
    d: Deployment,
    out: Seq<InFlightSubmission<B>>,
    x: int,
    n: int,
    back: bool,
    most: nat,
)
    requires
        forall|i: int|
            0 <= i < out.len() && !is_load_record(d, (#[trigger] out[i]).last as int)
                && !out[i].light ==> flying_slots(out[i].tickets_by_record@, x, n, back) <= most,
        forall|i: int|
            0 <= i < out.len() && (#[trigger] out[i]).light ==> flying_slots(
                out[i].tickets_by_record@,
                x,
                n,
                back,
            ) == 0,
    ensures
        out_slots(d, out, x, n, back) <= steps_in_flight(out) * most,
    decreases out.len(),
{
    reveal(out_slots);
    if out.len() > 0 {
        let less = out.drop_last();
        assert forall|i: int|
            0 <= i < less.len() && !is_load_record(d, (#[trigger] less[i]).last as int)
                && !less[i].light implies flying_slots(less[i].tickets_by_record@, x, n, back)
            <= most by {
            assert(less[i] == out[i]);
        }
        assert forall|i: int|
            0 <= i < less.len() && (#[trigger] less[i]).light implies flying_slots(
            less[i].tickets_by_record@,
            x,
            n,
            back,
        ) == 0 by {
            assert(less[i] == out[i]);
        }
        lemma_out_most(d, less, x, n, back, most);
        assert(out.last() == out[out.len() - 1]);
        lemma_steps_more(out);
        lemma_mul_is_distributive_add_other_way(most as int, steps_in_flight(less) as int, 1);
        lemma_mul_nonnegative(steps_in_flight(less) as int, most as int);
    } else {
        lemma_mul_nonnegative(steps_in_flight(out) as int, most as int);
    }
}

/// A light submission holds no slot of any kind.
proof fn lemma_light_none<B: Backend>(
    of: SlotCountInputs,
    devs: Seq<B>,
    free: Seq<TransferSlots<B>>,
    used: (Seq<InFlightSubmission<B>>, Seq<((nat, int), FinishedReadback<B>)>),
    at: (nat, nat),
    key: (int, int, bool),
)
    requires
        slots_enough(of, devs, free, used, at) && 0 <= key.0 < devs.len(),
    ensures
        forall|i: int|
            0 <= i < used.0.len() && (#[trigger] used.0[i]).light ==> flying_slots(
                used.0[i].tickets_by_record@,
                key.0,
                key.1,
                key.2,
            ) == 0,
{
    reveal(slots_enough);
    reveal(holds_none);
}

/// Submission `i`, which is light, holds none of the steps' slots.
pub(in crate::session::path) proof fn lemma_light_at<B: Backend>(
    of: SlotCountInputs,
    devs: Seq<B>,
    free: Seq<TransferSlots<B>>,
    used: (Seq<InFlightSubmission<B>>, Seq<((nat, int), FinishedReadback<B>)>),
    at: (nat, nat),
    i: int,
)
    requires
        slots_enough(of, devs, free, used, at) && 0 <= i < used.0.len() && used.0[i].light,
    ensures
        holds_none(devs.len() as int, used.0[i].tickets_by_record@),
{
    reveal(slots_enough);
    assert(used.0[i].light);
}

/// The plan below `m`, other than the load plan, whose submissions take the most slots of one kind.
proof fn lemma_most_plan(of: SlotCountInputs, x: u64, n: int, back: bool, q0: int, m: int) -> (q:
    int)
    requires
        0 <= q0 < m <= of.0.plans@.len(),
        q0 != of.1,
    ensures
        0 <= q < m && q != of.1,
        forall|q2: int|
            0 <= q2 < m && q2 != of.1 ==> #[trigger] max_submission_slots(of, q2, x, n, back)
                <= max_submission_slots(of, q, x, n, back),
    decreases m,
{
    if m == q0 + 1 && forall|q2: int|
        0 <= q2 < q0 && q2 != of.1 ==> max_submission_slots(of, q2, x, n, back)
            <= max_submission_slots(of, q0, x, n, back) {
        return q0;
    }
    if m == q0 + 1 {
        let q1 = choose|q2: int|
            0 <= q2 < q0 && q2 != of.1 && max_submission_slots(of, q2, x, n, back)
                > max_submission_slots(of, q0, x, n, back);
        return lemma_most_plan(of, x, n, back, q1, q0);
    }
    let q = lemma_most_plan(of, x, n, back, q0, m - 1);
    if m - 1 != of.1 && max_submission_slots(of, m - 1, x, n, back) > max_submission_slots(
        of,
        q,
        x,
        n,
        back,
    ) {
        m - 1
    } else {
        q
    }
}

/// The outboxes that wait to be read are at most those of one submission.
proof fn lemma_landed_most<B: Backend>(
    of: SlotCountInputs,
    devs: Seq<B>,
    landed: Seq<((nat, int), FinishedReadback<B>)>,
    d: int,
    n: int,
    most: nat,
)
    requires
        landed.len() > 0 ==> exists|q: int| #[trigger] landed_within(of, devs, landed, q),
        forall|q: int|
            0 <= q < of.0.plans@.len() && q != of.1 ==> #[trigger] max_submission_slots(
                of,
                q,
                devs[d].view().device.0 as u64,
                n,
                true,
            ) <= most,
        0 <= d < devs.len(),
    ensures
        landed_slots(landed, d, n) <= most,
{
    reveal(landed_within);
    if landed.len() > 0 {
        let q = choose|q: int| #[trigger] landed_within(of, devs, landed, q);
        assert(max_submission_slots(of, q, devs[d].view().device.0 as u64, n, true) <= most);
    } else {
        assert(landed.filter(
            |y: ((nat, int), FinishedReadback<B>)|
                y.1.dev == d && B::slot(&y.1.slot).range.len() == n,
        ) =~= Seq::empty());
    }
}

/// **There are enough free slots of every length for the next submission**, while fewer than
/// `depth` submissions that are not light are in flight.
pub proof fn lemma_enough_free<B: Backend>(
    of: SlotCountInputs,
    devs: Seq<B>,
    free: Seq<TransferSlots<B>>,
    used: (Seq<InFlightSubmission<B>>, Seq<((nat, int), FinishedReadback<B>)>),
    at: (nat, nat),
    key: (int, int, int),
    back: bool,
)
    requires
        slots_enough(of, devs, free, used, at),
        steps_in_flight(used.0) < at.0,
        0 <= key.0 < devs.len(),
        0 <= key.2 < of.0.plans@.len() && key.2 != of.1,
    ensures
        free_slot_count(free[key.0], key.1, back) >= max_submission_slots(
            of,
            key.2,
            devs[key.0].view().device.0 as u64,
            key.1,
            back,
        ),
{
    reveal(slots_enough);
    reveal(enough_for);
    reveal(flying_within);
    let (d, n, _) = key;
    let x = devs[d].view().device.0 as u64;
    let q = lemma_most_plan(of, x, n, back, key.2, of.0.plans@.len() as int);
    let most = max_submission_slots(of, q, x, n, back);
    assert(enough_for(of, devs, free, used, at, (d, n, q)));
    lemma_light_none(of, devs, free, used, at, (d, n, back));
    assert forall|i: int|
        0 <= i < used.0.len() && !is_load_record(of.0.den(), (#[trigger] used.0[i]).last as int)
            && !used.0[i].light implies flying_slots(used.0[i].tickets_by_record@, d, n, back)
        <= most by {
        let q2 = choose|q2: int| #[trigger]
            flying_within(of, devs, used.0[i].tickets_by_record@, q2);
        assert(max_submission_slots(of, q2, x, n, back) <= most);
    }
    lemma_out_most(of.0.den(), used.0, d, n, back, most);
    // If fewer than `depth` submissions hold their slots, the slots for one more are free.
    let out = steps_in_flight(used.0);
    lemma_mul_inequality((out + 1) as int, at.0 as int, most as int);
    lemma_mul_is_distributive_add_other_way(most as int, out as int, 1);
    if back {
        lemma_landed_most(of, devs, used.1, d, n, most);
        lemma_mul_is_distributive_add_other_way(most as int, at.0 as int, 1);
    }
}

/// **What taking a record's slots needs from the state** of a live path: the rows, which slot is
/// where, and what the next record may use.
pub(in crate::session::path) proof fn lemma_slots_ready<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
)
    requires
        path_state(p, d),
        p.sides.live(),
    ensures
        side_indices::indices_right(p.side_indices, p.sides),
        slots_owned(p.opened.1.raw, p.free, p.busy, p.sides.arena().given(), p.homes.at_open()),
        slots_enough(
            (p.opened.1.raw, p.opened.1.load_plan, p.shapes()),
            p.sides.devices(),
            p.free,
            (p.in_flight, p.landed),
            (p.depth, p.next),
        ),
        slots_on_rows(p.opened.1.raw, p.sides.devices(), p.free, p.in_flight, p.landed),
        steps_in_flight(p.in_flight) <= p.depth && (p.next == 0 ==> p.in_flight.len() == 0),
        ready_for_record(p.sides, None, p.next) && slots_ready_for_record(p.sides, p.free, p.next)
            && p.free.len() == p.sides.devices().len(),
{
    reveal(path_state);
    reveal(sides_match_deployment);
    reveal(slots_right);
    reveal(out_in_order);
    lemma_slots_len(p.sides, p.free, p.next);
}

/// **A record that joins a submission finds its slots too**: the submissions in flight hold at most
/// one submission's slots each, and the last of them has room for this record (`fits`).
proof fn lemma_enough_joins<B: Backend>(
    of: SlotCountInputs,
    devs: Seq<B>,
    free: Seq<TransferSlots<B>>,
    used: (Seq<InFlightSubmission<B>>, Seq<((nat, int), FinishedReadback<B>)>),
    at: (nat, nat),
    key: (int, int, int),
    back: bool,
)
    requires
        slots_enough(of, devs, free, used, at),
        0 < used.0.len() && steps_in_flight(used.0.drop_last()) < at.0,
        0 <= key.0 < devs.len(),
        0 <= key.2 < of.0.plans@.len() && key.2 != of.1,
    ensures
        free_slot_count(free[key.0], key.1, back) + flying_slots(
            used.0.last().tickets_by_record@,
            key.0,
            key.1,
            back,
        ) >= max_submission_slots(of, key.2, devs[key.0].view().device.0 as u64, key.1, back),
{
    reveal(slots_enough);
    reveal(enough_for);
    reveal(flying_within);
    let (d, n, _) = key;
    let x = devs[d].view().device.0 as u64;
    let q = lemma_most_plan(of, x, n, back, key.2, of.0.plans@.len() as int);
    let most = max_submission_slots(of, q, x, n, back);
    assert(enough_for(of, devs, free, used, at, (d, n, q)));
    let less = used.0.drop_last();
    lemma_light_none(of, devs, free, used, at, (d, n, back));
    assert forall|i: int| 0 <= i < less.len() && (#[trigger] less[i]).light implies flying_slots(
        less[i].tickets_by_record@,
        d,
        n,
        back,
    ) == 0 by {
        assert(less[i] == used.0[i]);
    }
    assert forall|i: int|
        0 <= i < less.len() && !is_load_record(of.0.den(), (#[trigger] less[i]).last as int)
            && !less[i].light implies flying_slots(less[i].tickets_by_record@, d, n, back)
        <= most by {
        assert(less[i] == used.0[i]);
        let q2 = choose|q2: int| #[trigger]
            flying_within(of, devs, used.0[i].tickets_by_record@, q2);
        assert(max_submission_slots(of, q2, x, n, back) <= most);
    }
    lemma_out_most(of.0.den(), less, d, n, back, most);
    assert(out_slots(of.0.den(), used.0, d, n, back) <= steps_in_flight(less) * most + flying_slots(
        used.0.last().tickets_by_record@,
        d,
        n,
        back,
    )) by {
        reveal(out_slots);
    }
    lemma_mul_inequality((steps_in_flight(less) + 1) as int, at.0 as int, most as int);
    lemma_mul_is_distributive_add_other_way(most as int, steps_in_flight(less) as int, 1);
    if back {
        lemma_landed_most(of, devs, used.1, d, n, most);
        lemma_mul_is_distributive_add_other_way(most as int, at.0 as int, 1);
    }
}

/// **There are enough free slots of every kind for a record** (`plan_slot_count`) that may be
/// submitted: one that begins a submission while fewer than `depth` are in flight, one that joins
/// the last submission, and the load, which comes first. A copy needs none of them: its slots are
/// given by name.
pub(in crate::session::path) proof fn lemma_room_free<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    dep: Deployment,
    a: GhostInvocationRequest,
    d: int,
    n: int,
    back: bool,
)
    requires
        path_state(p, dep),
        ask_right(p, dep, a) && !is_copy(p, a.plan),
        0 <= d < p.sides.devices().len(),
    ensures
        free_slot_count(p.free[d], n, back) >= plan_slot_count(
            p.opened.1.raw,
            a.plan,
            p.sides.devices()[d].view().device.0 as u64,
            n,
            back,
        ),
{
    let of = (p.opened.1.raw, p.opened.1.load_plan, p.shapes());
    let (devs, used, at) = (p.sides.devices(), (p.in_flight, p.landed), (p.depth, p.next));
    let x = devs[d].view().device.0 as u64;
    reveal(ask_right);
    lemma_slots_ready(p, dep);
    if a.is_load {
        let q = if of.1 == 0 {
            1int
        } else {
            0
        };
        reveal(slots_enough);
        assert(plan_slot_count(of.0, of.1, x, n, true) == 0);
        assert(enough_for(of, devs, p.free, used, at, (d, n, q)));
        reveal(enough_for);
        assert(out_slots(of.0.den(), p.in_flight, d, n, false) == 0) by {
            reveal(out_slots);
        }
        lemma_mul_nonnegative(p.depth as int, max_submission_slots(of, q, x, n, false) as int);
    } else {
        let fs = joins_flying(p.in_flight, a.starts_submission);
        let q = choose|q: int| #[trigger] room_for(of, devs, fs, a.plan, q);
        reveal(room_for);
        assert(flying_slots(fs, d, n, back) + plan_slot_count(of.0, a.plan, x, n, back)
            <= max_submission_slots(of, q, x, n, back));
        if a.starts_submission {
            lemma_enough_free(of, devs, p.free, used, at, (d, n, q), back);
        } else {
            lemma_enough_joins(of, devs, p.free, used, at, (d, n, q), back);
        }
    }
}

} // verus!
