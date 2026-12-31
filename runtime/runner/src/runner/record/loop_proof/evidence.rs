//! The slots' evidence along `submit_record`'s loop: each event's case of `evidence_held`
//! (`event_holds_evidence`) for a new upload, readback or host unit, kept for the earlier ones, and
//! `lemma_evidence_step`, one event of it.
use super::*;

verus! {

/// A stand-in for the given slots where only device `d`'s are looked at: `d + 1` copies of `a`.
pub closed spec fn slots_of<B: Backend>(a: TransferSlots<B>, d: usize) -> Seq<TransferSlots<B>> {
    Seq::new((d + 1) as nat, |k: int| a)
}

/// One event's case holds over the real slots when it holds over the stand-in with its device's
/// slots.
pub(super) proof fn lemma_event_evidence_real<B: Backend>(
    slots: Seq<TransferSlots<B>>,
    ws: Seq<EventWork>,
    held: Seq<HeldSets>,
    j: int,
    d: usize,
)
    requires
        0 <= j < ws.len(),
        d < slots.len(),
        (ws[j].work is Host && ws[j].work->Host_dev == d) || (!(ws[j].work is Host) && ws[j].owner
            == LogOwner::Device(d)),
        event_holds_evidence(slots_of(slots[d as int], d), ws, held, j),
    ensures
        event_holds_evidence(slots, ws, held, j),
{
    assert(slots_of(slots[d as int], d)[d as int] == slots[d as int]);
}

/// An earlier event's case is kept when one more event's held sets are pushed (its fill is before
/// it).
pub(super) proof fn lemma_earlier_event_evidence<B: Backend>(
    slots: Seq<TransferSlots<B>>,
    ws: Seq<EventWork>,
    held: (Seq<HeldSets>, Seq<HeldSets>),
    h: HeldSets,
    j: int,
)
    requires
        evidence_held(slots, ws, held.0),
        0 <= j < held.0.len(),
        held.1 == held.0.push(h),
        ws[j].work is Upload ==> 0 <= ws[j].work->Upload_fill < j,
    ensures
        event_holds_evidence(slots, ws, held.1, j),
{
    assert(event_holds_evidence(slots, ws, held.0, j));
    assert(held.1[j] == held.0[j]);
    if ws[j].work is Upload {
        assert(held.1[ws[j].work->Upload_fill as int] == held.0[ws[j].work->Upload_fill as int]);
    }
}

/// The new upload's evidence (`evidence_held`'s upload case for event `i` on device `d`): its slot
/// is `kk` from the top of the given slots `a`, at its fill's range, and it and its fill hold that
/// slot's evidence.
pub(super) proof fn lemma_new_upload_evidence<B: Backend>(
    a: TransferSlots<B>,
    x: TransferSlots<B>,
    ws: Seq<EventWork>,
    i: int,
    d: usize,
    e: EventHeld,
)
    requires
        0 <= i < ws.len(),
        ws[i].work is Upload && ws[i].owner == LogOwner::Device(d),
        fill_ok(ws, i, d, ws[i].work->Upload_fill as int),
        slot_so_far(a, x, ws, d, i),
        x.stage@.len() > 0,
        B::slot(&x.stage@.last().slot).range == ws[ws[i].work->Upload_fill as int].work->Host_dst,
        holds_last::<B>(e.held.0[ws[i].work->Upload_fill as int].1, x.stage@.last().last@),
        e.held.0.len() == i && e.held.1 == e.held.0.push(e.h),
        e.h.1 == entry_sets::<B>(e.seen.0, ws[i].work, x),
    ensures
        event_holds_evidence(slots_of(a, d), ws, e.held.1, i),
{
    reveal(slot_so_far);
    let fill = ws[i].work->Upload_fill as int;
    let (st, xs) = (a.stage@, x.stage@);
    let n = xs.len() - 1;
    assert(xs[n] == xs.last());
    assert(xs[n].last == st[n].last && B::slot(&xs[n].slot).range == B::slot(&st[n].slot).range);
    assert(e.held.1[i] == e.h);
    assert(e.held.1[fill] == e.held.0[fill]);
    assert(entry_sets::<B>(e.seen.0, ws[i].work, x) == seen_sets(e.seen.0) + last_sets::<B>(
        xs.last().last@,
    ));
    assert(slots_of(a, d)[d as int] == a);
}

/// The new host unit's evidence (`evidence_held`'s host-unit case for event `i` filling device
/// `d`): the slot it filled is `kk` from the top of the given slots `a`, at the event's range, and
/// its call held that slot's evidence.
pub(super) proof fn lemma_new_host_unit_evidence<B: Backend>(
    a: TransferSlots<B>,
    x: TransferSlots<B>,
    ws: Seq<EventWork>,
    i: int,
    d: usize,
    held: (Seq<HeldSets>, Seq<HeldSets>),
    h: HeldSets,
)
    requires
        0 <= i < ws.len(),
        ws[i].work is Host && ws[i].work->Host_dev == d,
        slot_so_far(a, x, ws, d, i),
        x.stage@.len() > 0,
        B::slot(&x.stage@.last().slot).range == ws[i].work->Host_dst,
        holds_last::<B>(h.1, x.stage@.last().last@),
        held.0.len() == i && held.1 == held.0.push(h),
    ensures
        event_holds_evidence(slots_of(a, d), ws, held.1, i),
{
    reveal(slot_so_far);
    let xs = x.stage@;
    let n = xs.len() - 1;
    assert(xs[n] == xs.last());
    assert(xs[n].last == a.stage@[n].last && B::slot(&xs[n].slot).range == B::slot(
        &a.stage@[n].slot,
    ).range);
    assert(held.1[i] == h);
    assert(slots_of(a, d)[d as int] == a);
}

/// The new readback's evidence (`evidence_held`'s readback case for event `i` on device `d`): its
/// outbox is `kk` from the top of the given slots `a`, at the range it names, and it holds that
/// outbox's last read.
pub(super) proof fn lemma_new_readback_evidence<B: Backend>(
    a: TransferSlots<B>,
    x: TransferSlots<B>,
    ws: Seq<EventWork>,
    i: int,
    d: usize,
    e: EventHeld,
)
    requires
        0 <= i < ws.len(),
        ws[i].work is Read && ws[i].owner == LogOwner::Device(d),
        slot_so_far(a, x, ws, d, i),
        x.reads@.len() > 0 && B::slot(&x.reads@.last().slot).range == ws[i].work->Read_dst,
        e.held.0.len() == i && e.held.1 == e.held.0.push(e.h),
        e.h.1 == entry_sets::<B>(e.seen.0, ws[i].work, x),
    ensures
        event_holds_evidence(slots_of(a, d), ws, e.held.1, i),
{
    reveal(slot_so_far);
    let (rs, xr) = (a.reads@, x.reads@);
    let n = xr.len() - 1;
    assert(xr[n] == xr.last());
    assert(xr[n] == rs.take(xr.len() as int)[n]);
    assert(e.held.1[i] == e.h);
    assert(entry_sets::<B>(e.seen.0, ws[i].work, x) == seen_sets(e.seen.0) + box_sets(
        xr.last().last@,
    ));
    assert(slots_of(a, d)[d as int] == a);
}

/// **The evidence after one event**: the new event's held sets are the slot evidence
/// `evidence_held` names over the given slots (its slot is `kk` from the top, `kk` its uploads or
/// readbacks on the device before it).
pub(super) proof fn lemma_evidence_step<B: Backend>(
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    ws: Seq<EventWork>,
    i: int,
    left: SlotBytesLeft,
    e: EventHeld,
    fit: (nat, Sides<B>),
)
    requires
        0 <= i < ws.len(),
        works_fit(ws, fit.0, fit.1),
        sl.1.len() == fit.1.devices().len(),
        evidence_held(sl.0, ws, e.held.0),
        slots_so_far(sl.0, sl.1, ws, i),
        fills_pending(sl.1, ws, left, e.held.0, i),
        ws[i].work is Read ==> ({
            let d = ws[i].owner->Device_0 as int;
            sl.1[d].reads@.len() > 0 && B::slot(&sl.1[d].reads@.last().slot).range
                == ws[i].work->Read_dst
        }),
        e.held.0.len() == i && e.held.1 == e.held.0.push(e.h),
        !(ws[i].work is Host) ==> e.h.1 == entry_sets::<B>(
            e.seen.0,
            ws[i].work,
            sl.1[ws[i].owner->Device_0 as int],
        ),
        ws[i].work is Host ==> ({
            let dev = ws[i].work->Host_dev as int;
            &&& dev < sl.1.len() && sl.1[dev].stage@.len() > 0
            &&& B::slot(&sl.1[dev].stage@.last().slot).range == ws[i].work->Host_dst
            &&& holds_last::<B>(e.h.1, sl.1[dev].stage@.last().last@)
        }),
    ensures
        evidence_held(sl.0, ws, e.held.1),
{
    reveal(slots_so_far);
    let w = ws[i];
    assert(w == ws[i]);
    if w.work is Upload {
        let d = w.owner->Device_0;
        let fill = w.work->Upload_fill as int;
        assert(fill_ok(ws, i, d, fill));
        lemma_fill_on_top(sl.1, ws, i, left, e.held.0, d, fill);
        assert(slot_so_far(sl.0[d as int], sl.1[d as int], ws, d, i));
        lemma_new_upload_evidence(sl.0[d as int], sl.1[d as int], ws, i, d, e);
    } else if w.work is Read {
        let d = w.owner->Device_0;
        assert(slot_so_far(sl.0[d as int], sl.1[d as int], ws, d, i));
        lemma_new_readback_evidence(sl.0[d as int], sl.1[d as int], ws, i, d, e);
    } else if w.work is Host {
        let d = w.work->Host_dev;
        assert(slot_so_far(sl.0[d as int], sl.1[d as int], ws, d, i));
        lemma_new_host_unit_evidence(sl.0[d as int], sl.1[d as int], ws, i, d, e.held, e.h);
    }
    assert forall|j: int| 0 <= j < e.held.1.len() implies #[trigger] event_holds_evidence(
        sl.0,
        ws,
        e.held.1,
        j,
    ) by {
        assert(ws[j] == ws[j]);
        if j < i {
            if ws[j].work is Upload {
                assert(fill_ok(ws, j, ws[j].owner->Device_0, ws[j].work->Upload_fill as int));
            }
            lemma_earlier_event_evidence(sl.0, ws, e.held, e.h, j);
        } else {
            assert(j == i);
            if w.work is Upload || w.work is Read {
                lemma_event_evidence_real(sl.0, ws, e.held.1, i, w.owner->Device_0);
            } else if w.work is Host {
                lemma_event_evidence_real(sl.0, ws, e.held.1, i, w.work->Host_dev);
            }
        }
    }

}

} // verus!
