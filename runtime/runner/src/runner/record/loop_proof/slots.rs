//! The slots that a record's copies hold, after each event of the loop.
#[cfg(verus_keep_ghost)]
use super::{fills_pending, no_fill_since, pending_at, slot_so_far, slots_so_far};
#[cfg(verus_keep_ghost)]
use super::super::*;
use vstd::prelude::*;

verus! {

/// The given slots, before any event: as given, no fill pending, no evidence to hold.
pub(in crate::runner::record) proof fn lemma_slots_start<B: Backend>(
    sl: Seq<TransferSlots<B>>,
    ws: Seq<EventWork>,
    left: SlotBytesLeft,
    held: Seq<HeldSets>,
)
    requires
        held.len() == 0,
    ensures
        slots_so_far(sl, sl, ws, 0),
        fills_pending(sl, ws, left, held, 0),
        evidence_held(sl, ws, held),
{
    reveal(slots_so_far);
    reveal(slot_so_far);
    reveal(fills_pending);
    assert forall|d: usize| d < sl.len() implies #[trigger] slot_so_far(
        sl[d as int],
        sl[d as int],
        ws,
        d,
        0,
    ) by {
        assert(sl[d as int].reads@.take(sl[d as int].reads@.len() as int) =~= sl[d as int].reads@);
    }
}

/// **The upload's slot is its fill's** (the second fact `submit_event` asks): with the fills
/// pending and `fill_ok`, the top staging slot of the upload's device is at the fill's range and
/// holds what the fill left.
pub(in crate::runner::record) proof fn lemma_fill_on_top<B: Backend>(
    sl: Seq<TransferSlots<B>>,
    ws: Seq<EventWork>,
    i: int,
    left: SlotBytesLeft,
    held: Seq<HeldSets>,
    d: usize,
    fill: int,
)
    requires
        i < ws.len(),
        fills_pending(sl, ws, left, held, i),
        fill_ok(ws, i, d, fill),
    ensures
        d < sl.len() && sl[d as int].stage@.len() > 0,
        ws[fill].work matches Doing::Host { dst: slot, .. } && B::slot(
            &sl[d as int].stage@.last().slot,
        ).range == slot,
        B::slot(&sl[d as int].stage@.last().slot).bytes == left.get(fill),
        holds_last::<B>(held[fill].1, sl[d as int].stage@.last().last@),
{
    reveal(fills_pending);
    assert(no_fill_since(ws, fill, i, ws[fill].work->Host_dev));
    assert(pending_at(sl, ws, left, held, fill));
}

/// One device's slots after one event (`slot_so_far` from `slot_step`).
pub(in crate::runner::record) proof fn lemma_slot_so_far_one<B: Backend>(
    a: TransferSlots<B>,
    x: TransferSlots<B>,
    y: TransferSlots<B>,
    ws: Seq<EventWork>,
    d: usize,
    i: int,
)
    requires
        0 <= i < ws.len(),
        slot_so_far(a, x, ws, d, i),
        slot_step(x, y, ws[i], d as int),
        ws[i].owner == LogOwner::Device(d) && ws[i].work is Upload ==> x.stage@.len() > 0,
    ensures
        slot_so_far(a, y, ws, d, i + 1),
{
    reveal(slot_so_far);
    let w = ws[i];
    assert(transfers_on_device_before(ws, d, i + 1, true) == transfers_on_device_before(
        ws,
        d,
        i,
        true,
    ) + if w.owner == LogOwner::Device(d) && w.work is Upload {
        1nat
    } else {
        0nat
    });
    assert(transfers_on_device_before(ws, d, i + 1, false) == transfers_on_device_before(
        ws,
        d,
        i,
        false,
    ) + if w.owner == LogOwner::Device(d) && w.work is Read {
        1nat
    } else {
        0nat
    });
    let (st, st2) = (x.stage@, y.stage@);
    let on_d = w.owner == LogOwner::Device(d);
    if on_d && w.work is Upload {
        assert(st2 =~= st.subrange(0, st.len() - 1));
        assert forall|j: int| 0 <= j < st2.len() implies (#[trigger] st2[j]).last
            == a.stage@[j].last && B::slot(&st2[j].slot).range == B::slot(
            &a.stage@[j].slot,
        ).range by {
            assert(st2[j] == st[j]);
        }
    } else if on_d && w.work is Read {
        assert(st2 == st);
    } else if w.work is Host && w.work->Host_dev == d {
        let n = st.len() - 1;
        assert forall|j: int| 0 <= j < st2.len() implies (#[trigger] st2[j]).last
            == a.stage@[j].last && B::slot(&st2[j].slot).range == B::slot(
            &a.stage@[j].slot,
        ).range by {
            if j < n {
                assert(st2[j] == st2.take(n)[j]);
                assert(st[j] == st.take(n)[j]);
            } else {
                assert(st2[j] == st2.last() && st[j] == st.last());
            }
            assert(st[j].last == a.stage@[j].last);
        }
    } else {
        assert(st2 == st);
    }
    assert(y.reads@ =~= a.reads@.take(y.reads@.len() as int));
}

/// An event that is no host unit for device `d` and no upload on `d` leaves `d`'s staging slots.
pub(in crate::runner::record) proof fn lemma_stage_kept<B: Backend>(
    x: TransferSlots<B>,
    y: TransferSlots<B>,
    w: EventWork,
    d: usize,
)
    requires
        slot_step(x, y, w, d as int),
        !(w.work matches Doing::Host { dev, .. } && dev == d),
        !(w.owner == LogOwner::Device(d) && w.work is Upload),
    ensures
        y.stage@ == x.stage@,
{
}

/// A pending fill stays pending over an event that leaves its device's staging slots.
pub(in crate::runner::record) proof fn lemma_pending_keep<B: Backend>(
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    ws: Seq<EventWork>,
    left: (SlotBytesLeft, SlotBytesLeft),
    b: Seq<u8>,
    held: (Seq<HeldSets>, Seq<HeldSets>),
    h: HeldSets,
    f: int,
)
    requires
        0 <= f < held.0.len() && f < left.0.len(),
        pending_at(sl.0, ws, left.0, held.0, f),
        left.1 == left.0.push(b) && held.1 == held.0.push(h),
        sl.1.len() == sl.0.len(),
        sl.1[ws[f].work->Host_dev as int].stage@ == sl.0[ws[f].work->Host_dev as int].stage@,
    ensures
        pending_at(sl.1, ws, left.1, held.1, f),
{
    left.0.lemma_push(b);
    assert(left.1.get(f) == left.0.get(f));
    assert(held.1[f] == held.0[f]);
}

/// **The slots after one event**: the frame moves by `slots_step`, and a host unit's refilled slot
/// is the new pending fill of its device.
pub(in crate::runner::record) proof fn lemma_slots_so_far_step<B: Backend>(
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    ws: Seq<EventWork>,
    i: int,
    left: (SlotBytesLeft, SlotBytesLeft),
    b: Seq<u8>,
    held: (Seq<HeldSets>, Seq<HeldSets>),
    h: HeldSets,
)
    requires
        0 <= i < ws.len(),
        slots_so_far(sl.0, sl.1, ws, i),
        fills_pending(sl.1, ws, left.0, held.0, i),
        slots_step(sl.1, sl.2, ws[i]),
        left.0.len() == i && held.0.len() == i,
        left.1 == left.0.push(b) && held.1 == held.0.push(h),
        ws[i].work is Upload ==> ws[i].owner is Device && ws[i].owner->Device_0 < sl.1.len()
            && sl.1[ws[i].owner->Device_0 as int].stage@.len() > 0,
        ws[i].work matches Doing::Host { dev, dst, .. } ==> dev < sl.2.len()
            && sl.2[dev as int].stage@.len() > 0 && B::slot(
            &sl.2[dev as int].stage@.last().slot,
        ).range == dst && b == B::slot(&sl.2[dev as int].stage@.last().slot).bytes && holds_last::<
            B,
        >(h.1, sl.2[dev as int].stage@.last().last@),
    ensures
        slots_so_far(sl.0, sl.2, ws, i + 1),
        fills_pending(sl.2, ws, left.1, held.1, i + 1),
{
    reveal(slots_so_far);
    reveal(fills_pending);
    let w = ws[i];
    assert forall|d: usize| d < sl.2.len() implies #[trigger] slot_so_far(
        sl.0[d as int],
        sl.2[d as int],
        ws,
        d,
        i + 1,
    ) by {
        assert(slot_so_far(sl.0[d as int], sl.1[d as int], ws, d, i));
        assert(slot_step(sl.1[d as int], sl.2[d as int], w, d as int));
        lemma_slot_so_far_one(sl.0[d as int], sl.1[d as int], sl.2[d as int], ws, d, i);
    }
    assert forall|f: int|
        0 <= f < i + 1 && ws[f].work is Host && no_fill_since(
            ws,
            f,
            i + 1,
            ws[f].work->Host_dev,
        ) implies #[trigger] pending_at(sl.2, ws, left.1, held.1, f) by {
        if f < i {
            let dd = ws[f].work->Host_dev;
            assert(no_fill_since(ws, f, i, dd));
            assert(pending_at(sl.1, ws, left.0, held.0, f));
            assert(!(ws[i].work matches Doing::Host { dev, .. } && dev == dd) && !(ws[i].owner
                == LogOwner::Device(dd) && ws[i].work is Upload));
            assert(slot_step(sl.1[dd as int], sl.2[dd as int], w, dd as int));
            lemma_stage_kept(sl.1[dd as int], sl.2[dd as int], w, dd);
            lemma_pending_keep((sl.1, sl.2), ws, left, b, held, h, f);
        } else {
            left.0.lemma_push(b);
            assert(left.1.get(i) == b);
            assert(held.1[i] == h);
        }
    }
}

} // verus!
