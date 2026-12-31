//! **`slots_right` holds for a path that was just opened** (`lemma_slots_fresh`), on any number of
//! GPUs. It follows from what the arena made (`slots_made`) and from what the plans need
//! (`needs_enough`).
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::fresh::sides_new,
    super::memory::{slot_is_new, slots_made, stages_home},
    super::sizes::{kind_enough, need_placed, needs_enough, SlotNeed},
    crate::session::homes::AllocationRange,
    crate::session::path::host_cache_slots::{host_cache_slots_fresh, lemma_kept_opened},
    crate::session::path::groups::*,
    crate::session::path::table_slots::SlotCountInputs,
    crate::session::path::view::is_load_record,
    coral_runtime_runner::runner::record::between::{
        box_ok, lemma_slot_new, lemma_slots_none, lemma_slots_set, slots_ready_for_record, stage_ok,
    },
    coral_runtime_runner::runner::record::last_use::slots_apart,
    coral_runtime_runner::runner::record::last_use::steps::{lemma_apart_ranges, lemma_last_open},
    coral_runtime_runner::runner::record::{Outbox, TransferSlots, StagingSlot},
    coral_runtime_runner::runner::sides::Sides,
    coral_plan_ir::data::DeploymentData,
    coral_runtime_plugin::plugin::arena::{all_apart, offsets_apart},
    coral_runtime_plugin::plugin::backend::{Backend, DevRange},
    coral_runtime_plugin::plugin::open::SealedCommunicatorsView,
    coral_spec::execution::memory::DeviceId,
};

verus! {

// ---------------------------------------------------------------- Each slot's place in the list of
// all ranges
/// How many slots of one kind a device has: outboxes (`back`), or staging slots.
spec fn many<B: Backend>(x: TransferSlots<B>, back: bool) -> nat {
    if back {
        x.reads@.len()
    } else {
        x.stage@.len()
    }
}

/// The range of slot `j` of that kind.
spec fn range_at<B: Backend>(x: TransferSlots<B>, j: int, back: bool) -> DevRange {
    if back {
        B::slot(&x.reads@[j].slot).range
    } else {
        B::slot(&x.stage@[j].slot).range
    }
}

/// The index of that range in `free_ranges`.
spec fn slot_range_index<B: Backend>(sl: Seq<TransferSlots<B>>, d: int, j: int, back: bool) -> int {
    free_ranges(sl.take(d)).len() + if back {
        sl[d].stage@.len() + j
    } else {
        j
    }
}

/// The index of slot `j`'s range among the ranges of its device, where the staging slots come
/// first.
proof fn lemma_range_in_device<B: Backend>(x: TransferSlots<B>, j: int, back: bool)
    requires
        0 <= j < many(x, back),
    ensures
        ({
            let k = if back {
                x.stage@.len() + j
            } else {
                j
            };
            0 <= k < slot_ranges(x).len() && slot_ranges(x)[k] == range_at(x, j, back)
        }),
{
}

/// `slot_range_index` is the index of the slot's range, and it lies before the ranges of every
/// later device.
proof fn lemma_slot_range_index<B: Backend>(sl: Seq<TransferSlots<B>>, d: int, j: int, back: bool)
    requires
        0 <= d < sl.len() && 0 <= j < many(sl[d], back),
    ensures
        0 <= slot_range_index(sl, d, j, back) < free_ranges(sl.take(d + 1)).len() <= free_ranges(
            sl,
        ).len(),
        free_ranges(sl)[slot_range_index(sl, d, j, back)] == range_at(sl[d], j, back),
    decreases sl.len(),
{
    let less = sl.drop_last();
    let (a, b) = (free_ranges(less), slot_ranges(sl.last()));
    if d == sl.len() - 1 {
        assert(sl.take(d) =~= less && sl.take(d + 1) =~= sl);
        lemma_range_in_device(sl[d], j, back);
        let k = slot_range_index(sl, d, j, back) - a.len();
        assert((a + b)[a.len() + k] == b[k]);
    } else {
        let k = slot_range_index(less, d, j, back);
        lemma_slot_range_index(less, d, j, back);
        assert(less.take(d) =~= sl.take(d) && less.take(d + 1) =~= sl.take(d + 1));
        assert((a + b)[k] == a[k]);
    }
}

/// There are at least as many ranges before a later device as before an earlier one.
proof fn lemma_ranges_grow<B: Backend>(sl: Seq<TransferSlots<B>>, a: int, b: int)
    requires
        0 <= a <= b <= sl.len(),
    ensures
        free_ranges(sl.take(a)).len() <= free_ranges(sl.take(b)).len(),
    decreases b - a,
{
    if a < b {
        lemma_ranges_grow(sl, a, b - 1);
        assert(sl.take(b).drop_last() =~= sl.take(b - 1));
    }
}

/// Two different slots share no address if no two ranges in the list do.
proof fn lemma_two_apart<B: Backend>(
    sl: Seq<TransferSlots<B>>,
    x: (int, int, bool),
    y: (int, int, bool),
)
    requires
        all_apart(free_ranges(sl)),
        0 <= x.0 < sl.len() && 0 <= x.1 < many(sl[x.0], x.2),
        0 <= y.0 < sl.len() && 0 <= y.1 < many(sl[y.0], y.2),
        x != y,
    ensures
        offsets_apart(range_at(sl[x.0], x.1, x.2), range_at(sl[y.0], y.1, y.2)),
{
    lemma_slot_range_index(sl, x.0, x.1, x.2);
    lemma_slot_range_index(sl, y.0, y.1, y.2);
    let (i, j) = (slot_range_index(sl, x.0, x.1, x.2), slot_range_index(sl, y.0, y.1, y.2));
    if x.0 < y.0 {
        lemma_ranges_grow(sl, x.0 + 1, y.0);
    } else if y.0 < x.0 {
        lemma_ranges_grow(sl, y.0 + 1, x.0);
    }
    assert(i != j);
    reveal(all_apart);
    if i < j {
        assert(offsets_apart(free_ranges(sl)[i], free_ranges(sl)[j]));
    } else {
        assert(offsets_apart(free_ranges(sl)[j], free_ranges(sl)[i]));
    }
}

// ---------------------------------------------------------------- What the next record asks of
// them
/// `slots_ready_for_record` for new slots, proved device by device: every slot fits its device and
/// has no evidence yet. `none`: empty lists for as many devices.
proof fn lemma_new_rest<B: Backend>(
    s: Sides<B>,
    free: Seq<TransferSlots<B>>,
    none: Seq<TransferSlots<B>>,
    needs: Seq<SlotNeed>,
    n: int,
)
    requires
        s.devices().len() == free.len() && none.len() == free.len() && 0 <= n <= free.len(),
        forall|e: int|
            0 <= e < s.devices().len() ==> (#[trigger] s.devices()[e]).view().sid == s.sid(),
        forall|d: int|
            0 <= d < none.len() ==> (#[trigger] none[d]).stage@.len() == 0 && none[d].reads@.len()
                == 0,
        forall|d: int, j: int|
            0 <= d < free.len() && 0 <= j < free[d].stage@.len() ==> (
            #[trigger] free[d].stage@[j]).last@ is None && slot_is_new::<B>(
                s.devices(),
                d,
                free[d].stage@[j].slot,
                false,
                needs,
            ) && B::slot(&free[d].stage@[j].slot).range.device() == s.devices()[d].view().host,
        forall|d: int, j: int|
            0 <= d < free.len() && 0 <= j < free[d].reads@.len() ==> (
            #[trigger] free[d].reads@[j]).last@ is None && slot_is_new::<B>(
                s.devices(),
                d,
                free[d].reads@[j].slot,
                true,
                needs,
            ),
    ensures
        slots_ready_for_record(s, free.take(n) + none.skip(n), 0),
    decreases n,
{
    if n == 0 {
        assert(free.take(0) + none.skip(0) =~= none);
        lemma_slots_none(s, none, 0);
    } else {
        let (d, sl) = (n - 1, free.take(n - 1) + none.skip(n - 1));
        lemma_new_rest(s, free, none, needs, d);
        reveal(slot_is_new);
        assert forall|j: int| 0 <= j < free[d].stage@.len() implies stage_ok(
            s,
            d,
            #[trigger] free[d].stage@[j],
            0,
        ) by {
            let x = free[d].stage@[j];
            assert(x == (StagingSlot { slot: x.slot, last: Tracked(None) }));
            lemma_slot_new::<B>(s, d, x.slot, 0);
        }
        assert forall|j: int| 0 <= j < free[d].reads@.len() implies box_ok(
            s,
            d,
            #[trigger] free[d].reads@[j],
            0,
        ) by {
            let x = free[d].reads@[j];
            assert(x == (Outbox { slot: x.slot, last: Tracked(None) }));
            lemma_slot_new::<B>(s, d, x.slot, 0);
        }
        lemma_slots_set(s, sl, d, free[d], 0);
        assert(sl.update(d, free[d]) =~= free.take(n) + none.skip(n));
    }
}

/// A new slot lies on the host of every buffer that a plan may put into a slot of its length
/// on that GPU (`on_its_row`).
proof fn lemma_on_row<B: Backend>(
    raw: DeploymentData,
    devs: Seq<B>,
    d: int,
    s: B::Slot,
    read: bool,
    needs: Seq<SlotNeed>,
)
    requires
        slot_is_new::<B>(devs, d, s, read, needs),
        forall|i: int| 0 <= i < needs.len() ==> need_placed(raw, (#[trigger] needs[i]).slot),
    ensures
        on_its_row(raw, devs[d].view().device.0 as u64, B::slot(&s).range, read),
{
    reveal(slot_is_new);
    let (v, x) = (B::slot(&s), devs[d].view().device.0 as u64);
    let i = choose|i: int|
        0 <= i < needs.len() && {
            let t = (#[trigger] needs[i]).slot;
            DeviceId(t.gpu as nat) == devs[d].view().device && t.is_outbox == read && t.len
                == v.range.len() && v.range.device() == DeviceId(t.host as nat)
        };
    assert(need_placed(raw, needs[i].slot));
    reveal(need_placed);
    reveal(on_its_row);
    assert(needs[i].slot.gpu == x);
}

/// **There are enough slots of each length** for `depth` submissions and for the load, while
/// nothing is in flight.
proof fn lemma_enough_new<B: Backend>(
    of: SlotCountInputs,
    devs: Seq<B>,
    free: Seq<TransferSlots<B>>,
    at: (Seq<AllocationRange>, Seq<usize>, Seq<DevRange>),
    needs: Seq<SlotNeed>,
    depth: nat,
)
    requires
        slots_made(of.0, devs, free, at.2, (at.0, at.1), needs),
        needs_enough(of, needs, depth, gpu_ids_of(devs)),
        of.0.plans@.len() > 1 && forall|x: u64, n: int| #[trigger]
            plan_slot_count(of.0, of.1, x, n, true) == 0,
    ensures
        slots_enough(of, devs, free, (Seq::empty(), Seq::empty()), (depth, 0)),
{
    reveal(slots_made);
    reveal(needs_enough);
    reveal(slots_enough);
    assert forall|d: int, n: int, q: int|
        0 <= d < devs.len() && 0 <= q < of.0.plans@.len() && q
            != of.1 implies #[trigger] enough_for(
        of,
        devs,
        free,
        (Seq::empty(), Seq::empty()),
        (depth, 0),
        (d, n, q),
    ) by {
        let x = devs[d].view().device.0 as u64;
        assert(gpu_ids_of(devs)[d] == x);
        assert(kind_enough(of, needs, depth, (gpu_ids_of(devs)[d], n, q)));
        reveal(kind_enough);
        reveal(enough_for);
        reveal(out_slots);
        assert(free_slot_count(free[d], n, false) == super::sizes::needs_count(needs, x, n, false));
        assert(free_slot_count(free[d], n, true) == super::sizes::needs_count(needs, x, n, true));
        assert(landed_slots::<B>(Seq::empty(), d, n) == 0) by {
            reveal(Seq::filter);
        }
    }
}

/// No two new slots share a byte, since no two of their ranges do.
proof fn lemma_new_apart<B: Backend>(sl: Seq<TransferSlots<B>>)
    requires
        all_apart(free_ranges(sl)) && forall|i: int|
            0 <= i < free_ranges(sl).len() ==> (#[trigger] free_ranges(sl)[i]).len() > 0,
    ensures
        slots_apart(sl),
{
    assert forall|d: int, j: int| 0 <= d < sl.len() && 0 <= j < sl[d].stage@.len() implies B::slot(
        &(#[trigger] sl[d].stage@[j]).slot,
    ).range.len() > 0 by {
        lemma_slot_range_index(sl, d, j, false);
    }
    assert forall|d: int, j: int| 0 <= d < sl.len() && 0 <= j < sl[d].reads@.len() implies B::slot(
        &(#[trigger] sl[d].reads@[j]).slot,
    ).range.len() > 0 by {
        lemma_slot_range_index(sl, d, j, true);
    }
    assert forall|d: int, j: int, d2: int, j2: int|
        0 <= d < sl.len() && 0 <= d2 < sl.len() && 0 <= j < sl[d].stage@.len() && 0 <= j2
            < sl[d2].stage@.len() && (d != d2 || j != j2) implies offsets_apart(
        B::slot(&(#[trigger] sl[d].stage@[j]).slot).range,
        B::slot(&(#[trigger] sl[d2].stage@[j2]).slot).range,
    ) by {
        lemma_two_apart(sl, (d, j, false), (d2, j2, false));
    }
    assert forall|d: int, j: int, d2: int, j2: int|
        0 <= d < sl.len() && 0 <= d2 < sl.len() && 0 <= j < sl[d].reads@.len() && 0 <= j2
            < sl[d2].reads@.len() && (d != d2 || j != j2) implies offsets_apart(
        B::slot(&(#[trigger] sl[d].reads@[j]).slot).range,
        B::slot(&(#[trigger] sl[d2].reads@[j2]).slot).range,
    ) by {
        lemma_two_apart(sl, (d, j, true), (d2, j2, true));
    }
    assert forall|d: int, j: int, d2: int, j2: int|
        0 <= d < sl.len() && 0 <= d2 < sl.len() && 0 <= j < sl[d].stage@.len() && 0 <= j2
            < sl[d2].reads@.len() implies offsets_apart(
        B::slot(&(#[trigger] sl[d].stage@[j]).slot).range,
        B::slot(&(#[trigger] sl[d2].reads@[j2]).slot).range,
    ) by {
        lemma_two_apart(sl, (d, j, false), (d2, j2, true));
    }
    lemma_apart_ranges(sl);
}

/// Each new slot lies on the host of the buffers that it serves.
proof fn lemma_new_rows<B: Backend>(
    raw: DeploymentData,
    devs: Seq<B>,
    sl: Seq<TransferSlots<B>>,
    needs: Seq<SlotNeed>,
)
    requires
        sl.len() == devs.len() && forall|i: int|
            0 <= i < needs.len() ==> need_placed(raw, (#[trigger] needs[i]).slot),
        forall|d: int, j: int|
            0 <= d < sl.len() && 0 <= j < sl[d].stage@.len() ==> slot_is_new::<B>(
                devs,
                d,
                (#[trigger] sl[d].stage@[j]).slot,
                false,
                needs,
            ),
        forall|d: int, j: int|
            0 <= d < sl.len() && 0 <= j < sl[d].reads@.len() ==> slot_is_new::<B>(
                devs,
                d,
                (#[trigger] sl[d].reads@[j]).slot,
                true,
                needs,
            ),
    ensures
        slots_on_rows(raw, devs, sl, Seq::empty(), Seq::empty()),
{
    reveal(slots_on_rows);
    assert forall|d: int, j: int|
        0 <= d < sl.len() && 0 <= j < sl[d].stage@.len() implies on_its_row(
        raw,
        devs[d].view().device.0 as u64,
        B::slot(&(#[trigger] sl[d].stage@[j]).slot).range,
        false,
    ) by {
        lemma_on_row::<B>(raw, devs, d, sl[d].stage@[j].slot, false, needs);
    }
    assert forall|d: int, j: int|
        0 <= d < sl.len() && 0 <= j < sl[d].reads@.len() implies on_its_row(
        raw,
        devs[d].view().device.0 as u64,
        B::slot(&(#[trigger] sl[d].reads@[j]).slot).range,
        true,
    ) by {
        lemma_on_row::<B>(raw, devs, d, sl[d].reads@[j].slot, true, needs);
    }
}

/// **`slots_right` for the new slots.** `made`: all homes, which begin with `at.0`, where the
/// slots' homes are. `none`: empty lists for as many devices.
pub(super) proof fn lemma_slots_fresh<B: Backend>(
    of: SlotCountInputs,
    s: (Sides<B>, SealedCommunicatorsView<B>),
    free: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    needs: Seq<SlotNeed>,
    at: (Seq<AllocationRange>, Seq<usize>),
    made: Seq<AllocationRange>,
    depth: nat,
)
    requires
        sides_new(of.0.den(), s.0, s.1) && depth >= 1,
        forall|e: int|
            0 <= e < s.0.devices().len() ==> (#[trigger] s.0.devices()[e]).view().sid == s.0.sid(),
        slots_made(of.0, s.0.devices(), free.0, s.0.arena().given(), at, needs) && stages_home(
            s.0.devices(),
            free.0,
        ),
        free.1.len() == free.0.len() && forall|d: int|
            0 <= d < free.1.len() ==> (#[trigger] free.1[d]).stage@.len() == 0
                && free.1[d].reads@.len() == 0,
        at.0.is_prefix_of(made),
        needs_enough(of, needs, depth, gpu_ids_of(s.0.devices())),
        of.0.plans@.len() > 1 && forall|x: u64, n: int| #[trigger]
            plan_slot_count(of.0, of.1, x, n, true) == 0,
        host_cache_slots_fresh(s.0.devices(), free.0),
    ensures
        slots_right(
            of,
            s.0,
            (Seq::empty(), Seq::empty(), Seq::empty()),
            free.0,
            (Seq::empty(), Seq::empty(), Seq::empty()),
            (depth, 0),
            made,
        ),
{
    let (sides, sl) = (s.0, free.0);
    let given = sides.arena().given();
    lemma_enough_new(of, sides.devices(), sl, (at.0, at.1, given), needs, depth);
    reveal(sides_new);
    reveal(slots_made);
    reveal(stages_home);
    lemma_new_rest(sides, sl, free.1, needs, sl.len() as int);
    assert(sl.take(sl.len() as int) + free.1.skip(sl.len() as int) =~= sl);
    lemma_last_open(sides, sl);
    assert(slots_owned(of.0, sl, Seq::empty(), given, made)) by {
        reveal(slots_owned);
        let all = free_ranges(sl) + Seq::<DevRange>::empty();
        assert(all =~= free_ranges(sl));
        assert forall|i: int| 0 <= i < all.len() implies given.contains(#[trigger] all[i])
            && all[i].len() > 0 && exists|l: int| #[trigger]
            host_entry(of.0, made, l) && is_entry(made, all[i], l) by {
            assert(given.contains(free_ranges(sl)[i]));
            let l = choose|l: int| #[trigger]
                host_entry(of.0, at.0, l) && is_entry(at.0, free_ranges(sl)[i], l);
            assert(made[l] == at.0[l]);
            assert(host_entry(of.0, made, l) && is_entry(made, all[i], l));
        }
    }
    lemma_new_apart(sl);
    assert(slots_on_rows(of.0, sides.devices(), sl, Seq::empty(), Seq::empty())) by {
        reveal(needs_enough);
        lemma_new_rows(of.0, sides.devices(), sl, needs);
    }
    lemma_kept_opened(sides, sl);
    lemma_slots_open(of, sides, sl, depth, made);
}

} // verus!
