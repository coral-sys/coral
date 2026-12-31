//! The slots between two records: which are free, and that each call of the next record may take
//! its own.
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::SlotView;
#[cfg(verus_keep_ghost)]
use crate::runner::sides::{lemma_known_before_empty, lemma_known_before_later};
#[cfg(verus_keep_ghost)]
use super::{
    box_ok, grew, ready_for_record, sets_ok, slot_fits_device, slots_ready_for_record, stage_ok,
};
#[cfg(verus_keep_ghost)]
use super::grew::{lemma_grew_logs, lemma_sets_grew};
#[cfg(verus_keep_ghost)]
use super::super::*;
use vstd::prelude::*;

verus! {

/// A slot stays its device's as the logs grow.
pub proof fn lemma_slot_grew<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    d: int,
    v: SlotView,
    home: bool,
)
    requires
        slot_fits_device(s0, d, v, home),
        grew(s0, s1),
        0 <= d < s0.devices().len(),
    ensures
        slot_fits_device(s1, d, v, home),
{
    reveal(slot_fits_device);
    reveal(grew);
    reveal(same_handle);
    assert(same_handle(s0.devices()[d].view(), s1.devices()[d].view()));
}

/// The slots stay right as the logs grow and later records come next.
pub proof fn lemma_slots_grew<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    sl: Seq<TransferSlots<B>>,
    k: nat,
    k2: nat,
)
    requires
        slots_ready_for_record(s0, sl, k),
        grew(s0, s1),
        k <= k2,
    ensures
        slots_ready_for_record(s1, sl, k2),
{
    reveal(slots_ready_for_record);
    lemma_grew_logs(s0, s1);
    assert(s1.devices().len() == s0.devices().len()) by {
        reveal(grew);
    }
    assert forall|d: int, j: int| 0 <= d < sl.len() && 0 <= j < sl[d].stage@.len() implies stage_ok(
        s1,
        d,
        #[trigger] sl[d].stage@[j],
        k2,
    ) by {
        let x = sl[d].stage@[j];
        assert(stage_ok(s0, d, x, k));
        reveal(stage_ok);
        lemma_slot_grew(s0, s1, d, B::slot(&x.slot), true);
        lemma_sets_grew(s0, s1, last_sets::<B>(x.last@), k, k2);
    }
    assert forall|d: int, j: int| 0 <= d < sl.len() && 0 <= j < sl[d].reads@.len() implies box_ok(
        s1,
        d,
        #[trigger] sl[d].reads@[j],
        k2,
    ) by {
        let x = sl[d].reads@[j];
        assert(box_ok(s0, d, x, k));
        reveal(box_ok);
        lemma_slot_grew(s0, s1, d, B::slot(&x.slot), false);
        lemma_sets_grew(s0, s1, box_sets(x.last@), k, k2);
    }
}

/// Without any staging slot or outbox `slots_ready_for_record` holds, given one list for each
/// device.
pub proof fn lemma_slots_none<B: Backend>(s: Sides<B>, sl: Seq<TransferSlots<B>>, k: nat)
    requires
        sl.len() == s.devices().len(),
        forall|d: int|
            0 <= d < sl.len() ==> (#[trigger] sl[d]).stage@.len() == 0 && sl[d].reads@.len() == 0,
    ensures
        slots_ready_for_record(s, sl, k),
{
    reveal(slots_ready_for_record);
}

/// Device `d`'s lists changed to `x`: every slot there was there before, or is right by itself.
pub proof fn lemma_slots_set<B: Backend>(
    s: Sides<B>,
    sl: Seq<TransferSlots<B>>,
    d: int,
    x: TransferSlots<B>,
    k: nat,
)
    requires
        slots_ready_for_record(s, sl, k),
        0 <= d < sl.len(),
        forall|j: int|
            0 <= j < x.stage@.len() ==> sl[d].stage@.contains(#[trigger] x.stage@[j]) || stage_ok(
                s,
                d,
                x.stage@[j],
                k,
            ),
        forall|j: int|
            0 <= j < x.reads@.len() ==> sl[d].reads@.contains(#[trigger] x.reads@[j]) || box_ok(
                s,
                d,
                x.reads@[j],
                k,
            ),
    ensures
        slots_ready_for_record(s, sl.update(d, x), k),
{
    reveal(slots_ready_for_record);
    let s2 = sl.update(d, x);
    assert forall|d2: int, j: int|
        0 <= d2 < s2.len() && 0 <= j < s2[d2].stage@.len() implies stage_ok(
        s,
        d2,
        #[trigger] s2[d2].stage@[j],
        k,
    ) by {
        if d2 != d {
            assert(stage_ok(s, d2, sl[d2].stage@[j], k));
        } else if sl[d].stage@.contains(x.stage@[j]) {
            let i = choose|i: int| 0 <= i < sl[d].stage@.len() && sl[d].stage@[i] == x.stage@[j];
            assert(stage_ok(s, d, sl[d].stage@[i], k));
        }
    }
    assert forall|d2: int, j: int|
        0 <= d2 < s2.len() && 0 <= j < s2[d2].reads@.len() implies box_ok(
        s,
        d2,
        #[trigger] s2[d2].reads@[j],
        k,
    ) by {
        if d2 != d {
            assert(box_ok(s, d2, sl[d2].reads@[j], k));
        } else if sl[d].reads@.contains(x.reads@[j]) {
            let i = choose|i: int| 0 <= i < sl[d].reads@.len() && sl[d].reads@[i] == x.reads@[j];
            assert(box_ok(s, d, sl[d].reads@[i], k));
        }
    }
}

/// `slots_ready_for_record` says that there is one list for each device.
pub proof fn lemma_slots_len<B: Backend>(s: Sides<B>, sl: Seq<TransferSlots<B>>, k: nat)
    requires
        slots_ready_for_record(s, sl, k),
    ensures
        sl.len() == s.devices().len(),
{
    reveal(slots_ready_for_record);
}

/// What `slots_ready_for_record` says of each slot of device `d`.
pub proof fn lemma_slots_one<B: Backend>(s: Sides<B>, sl: Seq<TransferSlots<B>>, k: nat, d: int)
    requires
        slots_ready_for_record(s, sl, k),
        0 <= d < sl.len(),
    ensures
        forall|j: int|
            0 <= j < sl[d].stage@.len() ==> stage_ok(s, d, #[trigger] sl[d].stage@[j], k),
        forall|j: int| 0 <= j < sl[d].reads@.len() ==> box_ok(s, d, #[trigger] sl[d].reads@[j], k),
{
    reveal(slots_ready_for_record);
}

/// A staging slot in device `d`'s list was made by the handle of `d`.
pub proof fn lemma_stage_own<B: Backend>(
    s: Sides<B>,
    sl: Seq<TransferSlots<B>>,
    k: nat,
    d: int,
    j: int,
)
    requires
        slots_ready_for_record(s, sl, k),
        0 <= d < sl.len() && 0 <= j < sl[d].stage@.len(),
    ensures
        B::slot(&sl[d].stage@[j].slot).on == (
            s.sid(),
            s.devices()[d].view().device,
            s.devices()[d].view().number,
        ),
{
    reveal(slots_ready_for_record);
    reveal(stage_ok);
    reveal(slot_fits_device);
    let _ = sl[d].stage@[j];
}

/// A new slot, which nothing has used, fits its device without evidence.
pub proof fn lemma_slot_new<B: Backend>(s: Sides<B>, d: int, x: B::Slot, k: nat)
    requires
        0 <= d < s.devices().len(),
        B::slot(&x).on == (s.sid(), s.devices()[d].view().device, s.devices()[d].view().number),
        B::slot(&x).device == s.devices()[d].view().device && B::slot(&x).bytes.len() == B::slot(
            &x,
        ).range.len(),
    ensures
        B::slot(&x).range.device() == s.devices()[d].view().host ==> stage_ok(
            s,
            d,
            StagingSlot { slot: x, last: Tracked(None) },
            k,
        ),
        s.devices()[d].view().hosts.contains(B::slot(&x).range.device()) && !B::slot(&x).one_copy
            ==> box_ok(s, d, Outbox { slot: x, last: Tracked(None) }, k),
{
    reveal(slot_fits_device);
    reveal(stage_ok);
    reveal(box_ok);
    reveal(sets_ok);
    lemma_known_before_empty(record_start(k));
}

/// **The slots and the evidence are what a submission asks of record `k`'s.**
pub proof fn lemma_may_submit<B: Backend>(
    s: Sides<B>,
    seen: Option<SeenEnd>,
    sl: Seq<TransferSlots<B>>,
    k: nat,
    ws: Seq<EventWork>,
    n: nat,
)
    requires
        ready_for_record(s, seen, k),
        slots_ready_for_record(s, sl, k),
        ws.len() > 0,
        events_in_order(k, ws),
        works_fit(ws, n, s),
    ensures
        s.inv(),
        s.live(),
        ready_from(s, k, ws, 0),
        seen matches Some(d) ==> d.sid() == s.sid(),
        tokens_before_event(seen_sets(seen), record_start(k)),
        lasts_before::<B>(sl, record_start(k)),
        sets_named(s, seen_sets(seen)),
        slots_named(s, sl),
        slots_fit::<B>(sl, s),
{
    let e = record_start(k);
    reveal(ready_for_record);
    reveal(sets_ok);
    lemma_works_fit_owners(ws, n, s);
    assert(all_before(s, e)) by {
        assert forall|d: int| 0 <= d < s.devices().len() implies s.next_on_device(d, e) by {}
        assert forall|j: int| 0 <= j < s.hosts().len() implies s.next_on_host(j, e) by {}
    }
    lemma_ready_first(s, k, ws);
    lemma_slots_say(s, sl, k, e);
}

/// `slots_ready_for_record` gives what a submission asks of the slots.
pub(super) proof fn lemma_slots_say<B: Backend>(
    s: Sides<B>,
    sl: Seq<TransferSlots<B>>,
    k: nat,
    e: EventRef,
)
    requires
        slots_ready_for_record(s, sl, k),
        record_start(k) == e || ref_lt(record_start(k), e),
    ensures
        lasts_before::<B>(sl, e),
        slots_named(s, sl),
        slots_fit::<B>(sl, s),
{
    reveal(slots_ready_for_record);
    reveal(stage_ok);
    reveal(box_ok);
    reveal(slot_fits_device);
    reveal(sets_ok);
    reveal(slots_fit);
    reveal(slots_named);
    reveal(lasts_before);
    assert forall|d: int, j: int|
        0 <= d < sl.len() && 0 <= j < sl[d].stage@.len() implies tokens_before_event(
        last_sets::<B>((#[trigger] sl[d].stage@[j]).last@),
        e,
    ) by {
        assert(stage_ok(s, d, sl[d].stage@[j], k));
        lemma_known_before_later(last_sets::<B>(sl[d].stage@[j].last@), record_start(k), e);
    }
    assert forall|d: int, j: int|
        0 <= d < sl.len() && 0 <= j < sl[d].reads@.len() implies tokens_before_event(
        box_sets((#[trigger] sl[d].reads@[j]).last@),
        e,
    ) by {
        assert(box_ok(s, d, sl[d].reads@[j], k));
        lemma_known_before_later(box_sets(sl[d].reads@[j].last@), record_start(k), e);
    }
    assert forall|d: int| 0 <= d < sl.len() implies slot_named(s, #[trigger] sl[d]) by {
        assert forall|j: int| 0 <= j < sl[d].stage@.len() implies sets_named(
            s,
            last_sets::<B>((#[trigger] sl[d].stage@[j]).last@),
        ) by {
            assert(stage_ok(s, d, sl[d].stage@[j], k));
        }
        assert forall|j: int| 0 <= j < sl[d].reads@.len() implies sets_named(
            s,
            box_sets((#[trigger] sl[d].reads@[j]).last@),
        ) by {
            assert(box_ok(s, d, sl[d].reads@[j], k));
        }
    }
    assert forall|d: int| 0 <= d < sl.len() implies {
        let v = s.devices()[d].view();
        &&& staged_for::<B>((#[trigger] sl[d]).stage@, (v.device, v.number), v.host, s.sid())
        &&& outboxes_fit_handle::<B>(sl[d].reads@, (v.device, v.number), v.hosts, s.sid())
    } by {
        assert forall|j: int| 0 <= j < sl[d].stage@.len() implies stage_ok(
            s,
            d,
            #[trigger] sl[d].stage@[j],
            k,
        ) by {}
        assert forall|j: int| 0 <= j < sl[d].reads@.len() implies box_ok(
            s,
            d,
            #[trigger] sl[d].reads@[j],
            k,
        ) by {}
    }
}

/// What a submission asks of the slots gives `slots_ready_for_record`.
pub(super) proof fn lemma_slots_said<B: Backend>(s: Sides<B>, sl: Seq<TransferSlots<B>>, k: nat)
    requires
        lasts_before::<B>(sl, record_start(k)),
        slots_named(s, sl),
        slots_fit::<B>(sl, s),
    ensures
        slots_ready_for_record(s, sl, k),
{
    reveal(slots_ready_for_record);
    reveal(stage_ok);
    reveal(box_ok);
    reveal(slot_fits_device);
    reveal(sets_ok);
    reveal(slots_fit);
    reveal(slots_named);
    reveal(lasts_before);
    assert forall|d: int, j: int| 0 <= d < sl.len() && 0 <= j < sl[d].stage@.len() implies stage_ok(
        s,
        d,
        #[trigger] sl[d].stage@[j],
        k,
    ) by {
        assert(slot_named(s, sl[d]));
        assert(staged_for::<B>(
            sl[d].stage@,
            (s.devices()[d].view().device, s.devices()[d].view().number),
            s.devices()[d].view().host,
            s.sid(),
        ));
        assert(B::slot(&sl[d].stage@[j].slot).device == s.devices()[d].view().device);
    }
    assert forall|d: int, j: int| 0 <= d < sl.len() && 0 <= j < sl[d].reads@.len() implies box_ok(
        s,
        d,
        #[trigger] sl[d].reads@[j],
        k,
    ) by {
        assert(slot_named(s, sl[d]));
        assert(outboxes_fit_handle::<B>(
            sl[d].reads@,
            (s.devices()[d].view().device, s.devices()[d].view().number),
            s.devices()[d].view().hosts,
            s.sid(),
        ));
        assert(B::slot(&sl[d].reads@[j].slot).device == s.devices()[d].view().device);
    }
}

} // verus!
