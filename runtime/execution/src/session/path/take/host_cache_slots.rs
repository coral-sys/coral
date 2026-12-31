//! **Taking the host cache slots of a copy, by the numbers that its caller gives**
//! (`take_host_cache_slots`). A step takes any free slot of the right length. A copy takes exactly
//! the slots that it names, since each holds a value of one request. So nothing is searched: the
//! table (`HostCacheSlots`) says where each slot is. A name that does not fit is refused
//! ([`HostCacheSlotRefusal`]), and this ends the path, as every refusal of a record does.
use super::*;
use crate::session::path::host_cache_slot_table::{HostCacheSlotRefusal, HostCacheSlots, HostCacheSlot};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::TrackedHostCacheSlot;
#[cfg(verus_keep_ghost)]
use {
    crate::session::path::host_cache_slot_changes::only_host_cache_slots,
    crate::session::path::host_cache_slot_table::{row_right, table_right, homes_and_fills_same},
    crate::session::path::slots::lists::{lemma_joined, lemma_part_has, lemma_split_map},
    crate::session::path::slots::ranges::{apart_whole, host_cache_slot_range, lemma_part_apart},
    coral_runtime_runner::runner::record::between::host_cache_slot_ranges,
    vstd::multiset::group_multiset_axioms,
};

verus! {

/// The index of the handle for the GPU of take `t`.
pub(in crate::session::path) open spec fn dev_of(side_indices: SideIndices, t: SlotTake) -> int {
    side_indices.devices@[t.gpu as int]->Some_0 as int
}

/// **Take `t` has the slot that `f` names**, which lies at home `h`. The slot belongs to the take's
/// GPU and buffer, and for a restore it was last filled by the copy that `f` names.
pub(in crate::session::path) open spec fn take_has_named_slot(
    side_indices: SideIndices,
    table: Seq<HostCacheSlots>,
    t: SlotTake,
    f: HostCacheSlot,
    h: AllocationRange,
) -> bool {
    let (d, n) = (dev_of(side_indices, t), f.slot as int);
    &&& 0 <= d < table.len() && n < table[d].homes@.len() && n < table[d].last_fill@.len()
        && f.buffer == t.buffer && f.gpu == t.gpu
    &&& table[d].homes@[n].device() == DeviceId(h.device as nat) && table[d].homes@[n].base()
        == h.first && table[d].homes@[n].len() == h.size && h.size == t.len && t.len > 0
    &&& t.is_outbox == (f.last_fill is None) && (f.last_fill is Some ==> table[d].last_fill@[n]
        == f.last_fill)
}

/// The host cache slot `x` of device `d` is one that the list names.
pub(in crate::session::path) open spec fn is_named<B: Backend>(
    side_indices: SideIndices,
    table: Seq<HostCacheSlots>,
    takes: Seq<SlotTake>,
    named_slots: Seq<HostCacheSlot>,
    d: int,
    x: TrackedHostCacheSlot<B>,
) -> bool {
    exists|m: int|
        0 <= m < takes.len() && m < named_slots.len() && dev_of(side_indices, #[trigger] takes[m])
            == d && B::slot(&x.slot).range == table[d].homes@[named_slots[m].slot as int]
}

/// **What a copy took**: for each buffer the slot named for it, and no other slot.
#[verifier::opaque]
pub(in crate::session::path) open spec fn took_named_slots<B: Backend>(
    side_indices: SideIndices,
    table: Seq<HostCacheSlots>,
    takes: Seq<SlotTake>,
    named_slots: Seq<HostCacheSlot>,
    at: Seq<(int, AllocationRange)>,
    took: Seq<TransferSlots<B>>,
) -> bool {
    &&& named_slots.len() == takes.len() && at.len() <= takes.len()
    &&& forall|j: int|
        0 <= j < at.len() ==> take_has_named_slot(
            side_indices,
            table,
            takes[takes.len() - 1 - j],
            named_slots[takes.len() - 1 - j],
            (#[trigger] at[j]).1,
        )
    &&& forall|d: int, j: int|
        0 <= d < took.len() && 0 <= j < took[d].kept@.len() ==> is_named::<B>(
            side_indices,
            table,
            takes,
            named_slots,
            d,
            #[trigger] took[d].kept@[j],
        )
}

/// **The lists once all but the first `i` host cache slots are taken.** The staging slots and the
/// outboxes are unchanged.
#[verifier::opaque]
spec fn named_slots_partly_taken<B: Backend>(
    x: SlotTakingContext<B>,
    l: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    table: (Seq<HostCacheSlots>, Seq<HostCacheSlots>),
) -> bool {
    &&& l.0.len() == x.free.len() && l.1.len() == x.free.len() && x.owns(l.0)
    &&& forall|d: int|
        0 <= d < x.free.len() ==> slots_split(#[trigger] x.free[d], l.0[d], l.1[d]) && l.0[d].stage@
            == x.free[d].stage@ && l.0[d].reads@ == x.free[d].reads@
    &&& forall|d: int|
        0 <= d < x.free.len() ==> (#[trigger] l.1[d]).stage@.len() == 0 && l.1[d].reads@.len() == 0
    &&& table_right::<B>(table.1, l.0) && homes_and_fills_same(table.0, table.1)
}

/// Removing the entry at index `p` by putting the last entry in its place removes only that entry.
proof fn lemma_lifted<A>(k: Seq<A>, p: int)
    requires
        0 <= p < k.len(),
    ensures
        k.to_multiset() == k.update(p, k.last()).drop_last().to_multiset().add(
            seq![k[p]].to_multiset(),
        ),
{
    broadcast use {vstd::seq_lib::group_to_multiset_ensures, group_multiset_axioms};

    let (a, l) = (k[p], k.last());
    let t = k.update(p, l);
    let y = t.drop_last();
    assert(t =~= y.push(l));
    assert(k.contains(a) && k.to_multiset().count(a) > 0);
    assert(t.to_multiset() == k.to_multiset().insert(l).remove(a));
    assert(t.to_multiset() == y.to_multiset().insert(l));
    let none = Seq::<A>::empty();
    assert(seq![a] =~= none.push(a));
    assert(none.to_multiset() =~= vstd::multiset::Multiset::empty()) by {
        none.to_multiset_ensures();
    }
    assert(seq![a].to_multiset() == none.to_multiset().insert(a));
    let (mk, my, one) = (k.to_multiset(), y.to_multiset(), seq![a].to_multiset());
    assert forall|e: A| #[trigger] mk.count(e) == my.add(one).count(e) by {
        assert(mk.insert(l).remove(a) == my.insert(l));
        assert(mk.insert(l).count(e) == mk.count(e) + if e == l {
            1nat
        } else {
            0
        });
        assert(my.insert(l).count(e) == my.count(e) + if e == l {
            1nat
        } else {
            0
        });
        assert(mk.insert(l).count(a) > 0);
        assert(mk.insert(l).remove(a).count(e) == mk.insert(l).count(e) - if e == a {
            1int
        } else {
            0
        });
        assert(one.count(e) == if e == a {
            1nat
        } else {
            0
        });
    }
    assert(mk =~= my.add(one));
}

/// If `k` has the entries of `l` and those of `one`, a list that contains `k` has the entries of
/// the same list with `l` in its place, and those of `one`.
proof fn lemma_less_inside<X>(a: Seq<X>, two: Seq<X>, k: Seq<X>, l: Seq<X>, one: Seq<X>, c: Seq<X>)
    requires
        k.to_multiset() == l.to_multiset().add(one.to_multiset()),
    ensures
        (a + (two + k) + c).to_multiset() == (a + (two + l) + c).to_multiset().add(
            one.to_multiset(),
        ),
{
    broadcast use group_multiset_axioms;

    lemma_joined(two, k);
    lemma_joined(two, l);
    lemma_joined(a, two + k);
    lemma_joined(a, two + l);
    lemma_joined(a + (two + k), c);
    lemma_joined(a + (two + l), c);
    assert((a + (two + k) + c).to_multiset() =~= (a + (two + l) + c).to_multiset().add(
        one.to_multiset(),
    ));
}

/// The ranges of one GPU's host cache slots without the slot at index `p`.
proof fn lemma_kept_lifted<B: Backend>(x: TransferSlots<B>, y: TransferSlots<B>, p: int)
    requires
        0 <= p < x.kept@.len() && y.kept@ == x.kept@.update(p, x.kept@.last()).drop_last(),
    ensures
        host_cache_slot_ranges(x).to_multiset() == host_cache_slot_ranges(y).to_multiset().add(
            seq![B::slot(&x.kept@[p].slot).range].to_multiset(),
        ),
{
    let one = seq![x.kept@[p]];
    lemma_lifted(x.kept@, p);
    lemma_split_map(x.kept@, y.kept@, one, host_cache_slot_range::<B>());
    assert(one.map_values(host_cache_slot_range::<B>()) =~= seq![B::slot(&x.kept@[p].slot).range]);
    assert(host_cache_slot_ranges(x) =~= x.kept@.map_values(host_cache_slot_range::<B>()));
    assert(host_cache_slot_ranges(y) =~= y.kept@.map_values(host_cache_slot_range::<B>()));
}

/// The ranges of the host cache slots are the last ones of a GPU's ranges, so two GPUs with the
/// same staging slots and outboxes have the same ranges before them.
proof fn lemma_kept_last<B: Backend>(x: TransferSlots<B>, y: TransferSlots<B>) -> (two: Seq<
    DevRange,
>)
    requires
        y.stage@ == x.stage@ && y.reads@ == x.reads@,
    ensures
        slot_ranges(x) == two + host_cache_slot_ranges(x),
        slot_ranges(y) == two + host_cache_slot_ranges(y),
{
    let two = slot_ranges(x).take((x.stage@.len() + x.reads@.len()) as int);
    assert(slot_ranges(x) =~= two + host_cache_slot_ranges(x));
    assert(slot_ranges(y) =~= two + host_cache_slot_ranges(y));
    two
}

/// The ranges of all free slots without the host cache slot at index `p` of device `d`.
proof fn lemma_ranges_lifted<B: Backend>(
    sl: Seq<TransferSlots<B>>,
    d: int,
    y: TransferSlots<B>,
    p: int,
)
    requires
        0 <= d < sl.len() && 0 <= p < sl[d].kept@.len(),
        y.stage@ == sl[d].stage@ && y.reads@ == sl[d].reads@ && y.kept@ == sl[d].kept@.update(
            p,
            sl[d].kept@.last(),
        ).drop_last(),
    ensures
        free_ranges(sl).to_multiset() == free_ranges(sl.update(d, y)).to_multiset().add(
            seq![B::slot(&sl[d].kept@[p].slot).range].to_multiset(),
        ),
{
    let x = sl[d];
    lemma_kept_lifted(x, y, p);
    let two = lemma_kept_last(x, y);
    lemma_ranges_at(sl, d, y);
    lemma_ranges_at(sl, d, x);
    assert(sl.update(d, x) =~= sl);
    let r = seq![B::slot(&x.kept@[p].slot).range];
    lemma_less_inside(
        free_ranges(sl.take(d)),
        two,
        host_cache_slot_ranges(x),
        host_cache_slot_ranges(y),
        r,
        free_ranges(sl.skip(d + 1)),
    );
}

/// **Taking the host cache slot at index `m.1` of device `m.0` from the free ones**: its buffer
/// gets the slot's home.
proof fn lemma_host_cache_slot_leaves_free<B: Backend>(
    x: SlotTakingContext<B>,
    i: int,
    free: Seq<TransferSlots<B>>,
    y: TransferSlots<B>,
    m: (int, int),
    frames: (InvocationFrame, InvocationFrame),
    at: Seq<(int, AllocationRange)>,
) -> (h: AllocationRange)
    requires
        x.right() && 0 < i <= x.takes.len() && taken_slot_ranges(x, i, free, frames.0, at)
            && x.owns(free),
        0 <= m.0 < free.len() && 0 <= m.1 < free[m.0].kept@.len(),
        y.stage@ == free[m.0].stage@ && y.reads@ == free[m.0].reads@ && y.kept@
            == free[m.0].kept@.update(m.1, free[m.0].kept@.last()).drop_last(),
        ({
            let r = B::slot(&free[m.0].kept@[m.1].slot).range;
            range_fits_slot(r, x.takes[i - 1]) && base_moved(
                frames.0,
                frames.1,
                x.takes[i - 1].buffer,
                r,
            )
        }),
    ensures
        x.owns(free.update(m.0, y)),
        taken_slot_ranges(
            x,
            i - 1,
            free.update(m.0, y),
            frames.1,
            at.push((x.takes[i - 1].buffer as int, h)),
        ),
        ({
            let r = B::slot(&free[m.0].kept@[m.1].slot).range;
            r.device() == DeviceId(h.device as nat) && r.base() == h.first && r.len() == h.size
                && r.len() > 0
        }),
{
    broadcast use group_multiset_axioms;

    let (d, p) = m;
    let (r, free2) = (B::slot(&free[d].kept@[p].slot).range, free.update(d, y));
    let (rs, r2, one) = (free_ranges(free), free_ranges(free2), seq![r]);
    lemma_ranges_lifted(free, d, y, p);
    lemma_owned(x.plan.0, free, (x.busy, x.given, x.made));
    lemma_owned(x.plan.0, free2, (x.busy, x.given, x.made));
    lemma_joined(rs, x.busy);
    lemma_joined(r2, x.busy);
    lemma_joined(r2, one);
    lemma_joined(r2 + one, x.busy);
    let (all, less) = (rs + x.busy, r2 + x.busy);
    assert(less.to_multiset().subset_of(all.to_multiset()));
    assert((r2 + one).to_multiset().subset_of(all.to_multiset()));
    assert forall|q: DevRange| #[trigger] all.contains(q) implies range_owned(
        x.plan.0,
        x.made,
        x.given,
        q,
    ) by {
        reveal(all_owned);
        let n = choose|n: int| 0 <= n < all.len() && all[n] == q;
        assert(range_owned(x.plan.0, x.made, x.given, all[n]));
    }
    assert(apart_whole(all)) by {
        assert forall|n: int| 0 <= n < all.len() implies (#[trigger] all[n]).len() > 0 by {
            assert(all.contains(all[n]));
        }
    }
    lemma_part_apart(all, less);
    lemma_part_apart(all, r2 + one);
    assert(all_owned(x.plan.0, x.made, x.given, less)) by {
        reveal(all_owned);
        assert forall|n: int| 0 <= n < less.len() implies range_owned(
            x.plan.0,
            x.made,
            x.given,
            #[trigger] less[n],
        ) by {
            assert(less.contains(less[n]));
            lemma_part_has(all, less, less[n]);
        }
    }
    assert(one[0] == r && one.len() == 1);
    assert((r2 + one)[r2.len() as int] == one[0]);
    assert((r2 + one).contains(r));
    lemma_part_has(all, r2 + one, r);
    lemma_part_has(rs, r2 + one, r);
    assert forall|s: (int, AllocationRange)|
        s.1.first == r.base() && s.1.size == r.len() implies #[trigger] slot_ranges_clear(
        at.push(s),
        r2,
    ) by {
        reveal(taken_slot_ranges);
        reveal(slot_ranges_clear);
        let to = at.push(s);
        let n = choose|n: int| 0 <= n < rs.len() && rs[n] == r;
        assert forall|j: int, m: int| 0 <= j < m < to.len() implies allocation_ranges_disjoint(
            #[trigger] to[j].1,
            #[trigger] to[m].1,
        ) by {
            assert(to[j] == at[j]);
            if m == at.len() {
                assert(off_range(at[j].1, rs[n]));
            } else {
                assert(to[m] == at[m]);
            }
        }
        assert forall|j: int, m: int| 0 <= j < to.len() && 0 <= m < r2.len() implies off_range(
            (#[trigger] to[j]).1,
            #[trigger] r2[m],
        ) by {
            if j < at.len() {
                assert(to[j] == at[j]);
                assert(r2.contains(r2[m]) && (r2 + one)[m] == r2[m] && (r2 + one).contains(r2[m]));
                lemma_part_has(rs, r2 + one, r2[m]);
                let q = choose|q: int| 0 <= q < rs.len() && rs[q] == r2[m];
                assert(off_range(at[j].1, rs[q]));
            } else {
                reveal(all_apart);
                assert(offsets_apart((r2 + one)[m], (r2 + one)[r2.len() as int]));
                assert((r2 + one)[m] == r2[m] && r2[m].len() > 0 && r.len() > 0);
            }
        }
    }
    lemma_homes_put(x, i, (free, free2), r, frames, at)
}

/// The lists after one host cache slot was moved.
proof fn lemma_host_cache_slot_lists_next<B: Backend>(
    x: SlotTakingContext<B>,
    l: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    table: (Seq<HostCacheSlots>, Seq<HostCacheSlots>),
    d: int,
    y: (TransferSlots<B>, TransferSlots<B>),
    host_cache_slots: HostCacheSlots,
    p: int,
)
    requires
        named_slots_partly_taken(x, l, table),
        0 <= d < x.free.len() && 0 <= p < l.0[d].kept@.len(),
        y.0.stage@ == l.0[d].stage@ && y.0.reads@ == l.0[d].reads@ && y.0.kept@
            == l.0[d].kept@.update(p, l.0[d].kept@.last()).drop_last(),
        y.1.stage@ == l.1[d].stage@ && y.1.reads@ == l.1[d].reads@ && y.1.kept@
            == l.1[d].kept@.push(l.0[d].kept@[p]),
        row_right::<B>(host_cache_slots, y.0.kept@) && host_cache_slots.homes@ == table.1[d].homes@
            && host_cache_slots.last_fill@ == table.1[d].last_fill@,
        x.owns(l.0.update(d, y.0)),
    ensures
        named_slots_partly_taken(
            x,
            (l.0.update(d, y.0), l.1.update(d, y.1)),
            (table.0, table.1.update(d, host_cache_slots)),
        ),
{
    reveal(named_slots_partly_taken);
    let (k, t) = (l.0[d].kept@, l.1[d].kept@);
    assert(x.free[d].kept@.to_multiset() == y.0.kept@.to_multiset().add(y.1.kept@.to_multiset()))
        by {
        broadcast use group_multiset_axioms;

        lemma_lifted(k, p);
        lemma_joined(t, seq![k[p]]);
        assert(t + seq![k[p]] =~= y.1.kept@);
        assert(slots_split(x.free[d], l.0[d], l.1[d]));
        assert(x.free[d].kept@.to_multiset() =~= y.0.kept@.to_multiset().add(
            y.1.kept@.to_multiset(),
        ));
    }
    assert(table_right::<B>(table.1.update(d, host_cache_slots), l.0.update(d, y.0))) by {
        reveal(table_right);
        let (r2, f2) = (table.1.update(d, host_cache_slots), l.0.update(d, y.0));
        assert forall|e: int| 0 <= e < r2.len() implies row_right::<B>(
            #[trigger] r2[e],
            f2[e].kept@,
        ) by {
            if e != d {
                assert(row_right::<B>(table.1[e], l.0[e].kept@));
            }
        }
    }
}

/// `took_named_slots` with one more slot.
proof fn lemma_took_one_more_named_slot<B: Backend>(
    t: (SideIndices, Seq<HostCacheSlots>, Seq<SlotTake>, Seq<HostCacheSlot>),
    at: Seq<(int, AllocationRange)>,
    s: (int, AllocationRange),
    took: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    d: int,
    x: TrackedHostCacheSlot<B>,
)
    requires
        took_named_slots::<B>(t.0, t.1, t.2, t.3, at, took.0) && at.len() < t.2.len(),
        take_has_named_slot(
            t.0,
            t.1,
            t.2[t.2.len() - 1 - at.len()],
            t.3[t.2.len() - 1 - at.len()],
            s.1,
        ),
        dev_of(t.0, t.2[t.2.len() - 1 - at.len()]) == d && B::slot(&x.slot).range
            == t.1[d].homes@[t.3[t.2.len() - 1 - at.len()].slot as int],
        0 <= d < took.0.len() && took.1 == took.0.update(d, took.1[d]) && took.1[d].kept@
            == took.0[d].kept@.push(x),
    ensures
        took_named_slots::<B>(t.0, t.1, t.2, t.3, at.push(s), took.1),
{
    reveal(took_named_slots);
    let (to, n) = (at.push(s), t.2.len());
    assert forall|j: int| 0 <= j < to.len() implies take_has_named_slot(
        t.0,
        t.1,
        t.2[n - 1 - j],
        t.3[n - 1 - j],
        (#[trigger] to[j]).1,
    ) by {
        if j < at.len() {
            assert(to[j] == at[j]);
        }
    }
    assert forall|c: int, j: int|
        0 <= c < took.1.len() && 0 <= j < took.1[c].kept@.len() implies is_named::<B>(
        t.0,
        t.1,
        t.2,
        t.3,
        c,
        #[trigger] took.1[c].kept@[j],
    ) by {
        if c == d && j == took.0[d].kept@.len() {
            assert(took.1[c].kept@[j] == x);
            assert(dev_of(t.0, t.2[n - 1 - at.len()]) == c);
        } else {
            assert(took.1[c].kept@[j] == took.0[c].kept@[j]);
        }
    }
}

/// What does not change, the homes of the slots taken so far, and the table before the first take.
type HostCacheSlotsSoFar<B> = (
    SlotTakingContext<B>,
    Seq<(int, AllocationRange)>,
    Seq<HostCacheSlots>,
);

/// For all GPUs: the lists of the free slots, those of the taken slots, and the tables.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only the proofs read it"))]
type SlotListsAndTable<B> = (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>, Seq<HostCacheSlots>);

/// **What moving one named slot does**: the slot at index `p` of device `d`, which `of.1` names for
/// take `of.0`, was removed from the free ones and is the last of those taken. `r` is its range.
#[verifier::opaque]
spec fn host_cache_slot_moved<B: Backend>(
    l0: SlotListsAndTable<B>,
    l1: SlotListsAndTable<B>,
    d: int,
    p: int,
    of: (SlotTake, HostCacheSlot),
    r: DevRange,
) -> bool {
    let (a, b, n) = (l0.0[d], l0.1[d], of.1.slot as int);
    &&& 0 <= p < a.kept@.len() && l1.0 == l0.0.update(d, l1.0[d]) && l1.1 == l0.1.update(d, l1.1[d])
        && l1.2 == l0.2.update(d, l1.2[d])
    &&& l1.0[d].stage@ == a.stage@ && l1.0[d].reads@ == a.reads@ && l1.0[d].kept@ == a.kept@.update(
        p,
        a.kept@.last(),
    ).drop_last()
    &&& l1.1[d].stage@ == b.stage@ && l1.1[d].reads@ == b.reads@ && l1.1[d].kept@ == b.kept@.push(
        a.kept@[p],
    )
    &&& row_right::<B>(l1.2[d], l1.0[d].kept@) && l1.2[d].homes@ == l0.2[d].homes@
        && l1.2[d].last_fill@ == l0.2[d].last_fill@
    &&& r == B::slot(&a.kept@[p].slot).range && range_fits_slot(r, of.0) && n < l0.2[d].homes@.len()
        && l0.2[d].homes@[n] == r
    &&& of.1.buffer == of.0.buffer && of.1.gpu == of.0.gpu && n < l0.2[d].last_fill@.len()
        && of.0.is_outbox == (of.1.last_fill is None) && (of.1.last_fill is Some
        ==> l0.2[d].last_fill@[n] == of.1.last_fill)
}

/// Moves the slot that `of.1` names for take `of.0` from the free ones of device `d` to those taken
/// there. Returns the slot's range and the index that it had.
fn move_host_cache_slot<B: Backend>(
    free: &mut Vec<TransferSlots<B>>,
    took: &mut Vec<TransferSlots<B>>,
    table: &mut Vec<HostCacheSlots>,
    d: usize,
    of: (&SlotTake, &HostCacheSlot),
) -> (r: Result<(DevRange, Ghost<int>), HostCacheSlotRefusal>)
    requires
        d < old(free)@.len() && d < old(took)@.len() && d < old(table)@.len() && row_right::<B>(
            old(table)@[d as int],
            old(free)@[d as int].kept@,
        ),
    ensures
        final(free)@.len() == old(free)@.len(),
        r matches Ok(x) ==> host_cache_slot_moved(
            (old(free)@, old(took)@, old(table)@),
            (final(free)@, final(took)@, final(table)@),
            d as int,
            x.1@,
            (*of.0, *of.1),
            x.0,
        ),
{
    let ghost l0 = (free@, took@, table@);
    let host_cache_slots = table.remove(d);
    let p = match host_cache_slots.find_usable_slot::<B>(of.0, of.1, Ghost(free@[d as int].kept@)) {
        Ok(p) => p,
        Err(no) => {
            table.insert(d, host_cache_slots);
            return Err(no);
        },
    };
    let mut host_cache_slots = host_cache_slots;
    let mut a = free.remove(d);
    let mut b = took.remove(d);
    let r = B::slot_range(&a.kept[p].slot);
    host_cache_slots.lift::<B>(p, &mut a.kept, &mut b.kept);
    table.insert(d, host_cache_slots);
    free.insert(d, a);
    took.insert(d, b);
    proof {
        reveal(host_cache_slot_moved);
        assert(free@ =~= l0.0.update(d as int, a) && took@ =~= l0.1.update(d as int, b) && table@
            =~= l0.2.update(d as int, host_cache_slots));
    }
    Ok((r, Ghost(p as int)))
}

/// What the lists say about device `d` before its slot is moved.
proof fn lemma_host_cache_slot_lists<B: Backend>(
    x: SlotTakingContext<B>,
    l: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    table: (Seq<HostCacheSlots>, Seq<HostCacheSlots>),
    d: int,
)
    requires
        named_slots_partly_taken(x, l, table) && 0 <= d < x.free.len(),
    ensures
        l.0.len() == x.free.len() && l.1.len() == x.free.len() && x.owns(l.0) && table.1.len()
            == l.0.len() && table.0.len() == l.0.len(),
        row_right::<B>(table.1[d], l.0[d].kept@) && table.1[d].homes@ == table.0[d].homes@
            && table.1[d].last_fill@ == table.0[d].last_fill@,
{
    reveal(named_slots_partly_taken);
    reveal(table_right);
}

/// The handle for the GPU of a take.
proof fn lemma_host_cache_slot_device<B: Backend>(x: SlotTakingContext<B>, i: int, d: int)
    requires
        x.right() && 0 <= i < x.takes.len() && 0 <= d < x.free.len(),
        forall|e: int| 0 <= e < x.free.len() ==> (x.row(e) == x.takes[i].gpu <==> e == d),
    ensures
        dev_of(x.side_indices, x.takes[i]) == d,
{
    let d1 = lemma_handle(x, i);
    assert(x.row(d1) == x.takes[i].gpu);
}

/// **After one host cache slot was moved**, the lists, the homes and the names are right with one
/// slot more. `h`: its home.
proof fn lemma_host_cache_slot_moved<B: Backend>(
    x: HostCacheSlotsSoFar<B>,
    i: int,
    l: (SlotListsAndTable<B>, SlotListsAndTable<B>),
    m: (int, int),
    named_slots: Seq<HostCacheSlot>,
    frames: (InvocationFrame, InvocationFrame),
    r: DevRange,
) -> (h: AllocationRange)
    requires
        x.0.right() && 0 < i <= x.0.takes.len() == named_slots.len() && 0 <= m.0 < x.0.free.len()
            && dev_of(x.0.side_indices, x.0.takes[i - 1]) == m.0,
        named_slots_partly_taken(x.0, (l.0.0, l.0.1), (x.2, l.0.2)),
        taken_slot_ranges(x.0, i, l.0.0, frames.0, x.1),
        took_named_slots::<B>(x.0.side_indices, x.2, x.0.takes, named_slots, x.1, l.0.1),
        host_cache_slot_moved(l.0, l.1, m.0, m.1, (x.0.takes[i - 1], named_slots[i - 1]), r)
            && base_moved(frames.0, frames.1, x.0.takes[i - 1].buffer, r),
    ensures
        named_slots_partly_taken(x.0, (l.1.0, l.1.1), (x.2, l.1.2)),
        taken_slot_ranges(
            x.0,
            i - 1,
            l.1.0,
            frames.1,
            x.1.push((x.0.takes[i - 1].buffer as int, h)),
        ),
        took_named_slots::<B>(
            x.0.side_indices,
            x.2,
            x.0.takes,
            named_slots,
            x.1.push((x.0.takes[i - 1].buffer as int, h)),
            l.1.1,
        ),
{
    reveal(host_cache_slot_moved);
    let (l0, l1) = l;
    let (d, p, t) = (m.0, m.1, x.0.takes[i - 1]);
    lemma_host_cache_slot_lists(x.0, (l0.0, l0.1), (x.2, l0.2), d);
    let h = lemma_host_cache_slot_leaves_free(x.0, i, l0.0, l1.0[d], m, frames, x.1);
    lemma_host_cache_slot_lists_next(
        x.0,
        (l0.0, l0.1),
        (x.2, l0.2),
        d,
        (l1.0[d], l1.1[d]),
        l1.2[d],
        p,
    );
    assert(x.1.len() == named_slots.len() - i) by {
        reveal(taken_slot_ranges);
    }
    assert(take_has_named_slot(x.0.side_indices, x.2, t, named_slots[i - 1], h));
    lemma_took_one_more_named_slot::<B>(
        (x.0.side_indices, x.2, x.0.takes, named_slots),
        x.1,
        (t.buffer as int, h),
        (l0.1, l1.1),
        d,
        l0.0[d].kept@[p],
    );
    h
}

/// Takes the slot of take `i - 1`, by its name.
fn take_next_host_cache_slot<B: Backend>(
    free: &mut Vec<TransferSlots<B>>,
    took: &mut Vec<TransferSlots<B>>,
    from: (&[SlotTake], &SideIndices, &[HostCacheSlot]),
    i: usize,
    frame: &mut InvocationFrame,
    table: &mut Vec<HostCacheSlots>,
    x: Ghost<HostCacheSlotsSoFar<B>>,
) -> (r: Result<Ghost<Seq<(int, AllocationRange)>>, HostCacheSlotRefusal>)
    requires
        0 < i <= from.0@.len() && x@.0.right() && x@.0.takes == from.0@ && x@.0.side_indices
            == *from.1 && from.2@.len() == from.0@.len(),
        named_slots_partly_taken(x@.0, (old(free)@, old(took)@), (x@.2, old(table)@)),
        taken_slot_ranges(x@.0, i as int, old(free)@, *old(frame), x@.1),
        took_named_slots::<B>(*from.1, x@.2, from.0@, from.2@, x@.1, old(took)@),
    ensures
        final(free)@.len() == old(free)@.len(),
        r matches Ok(at) ==> {
            &&& named_slots_partly_taken(x@.0, (final(free)@, final(took)@), (x@.2, final(table)@))
            &&& taken_slot_ranges(x@.0, i - 1, final(free)@, *final(frame), at@)
                && took_named_slots::<B>(*from.1, x@.2, from.0@, from.2@, at@, final(took)@)
        },
{
    let (t, f) = (&from.0[i - 1], &from.2[i - 1]);
    let ghost (l0, f0) = ((free@, took@, table@), *frame);
    let d = handle_of::<B>(from.1, t, Ghost(x@.0), Ghost(i - 1));
    proof {
        lemma_host_cache_slot_device(x@.0, i - 1, d as int);
        lemma_host_cache_slot_lists(x@.0, (free@, took@), (x@.2, table@), d as int);
        lemma_buffer_listed(x@.0, i as int, free@, *frame, x@.1);
    }
    let (r, p) = move_host_cache_slot::<B>(free, took, table, d, (t, f))?;
    set_base(frame, t.buffer, &r);
    let ghost h = lemma_host_cache_slot_moved(
        x@,
        i as int,
        (l0, (free@, took@, table@)),
        (d as int, p@),
        from.2@,
        (f0, *frame),
        r,
    );
    Ok(Ghost(x@.1.push((t.buffer as int, h))))
}

/// Before the first take.
proof fn lemma_no_host_cache_slot_taken<B: Backend>(
    x: SlotTakingContext<B>,
    took: Seq<TransferSlots<B>>,
    table: Seq<HostCacheSlots>,
    named_slots: Seq<HostCacheSlot>,
)
    requires
        x.right() && x.owns(x.free) && took.len() == x.free.len() && named_slots.len()
            == x.takes.len(),
        forall|d: int|
            0 <= d < took.len() ==> (#[trigger] took[d]).stage@.len() == 0 && took[d].reads@.len()
                == 0 && took[d].kept@.len() == 0,
        table_right::<B>(table, x.free) && bases_in_order(x.plan.0.plans@[x.plan.1].frame, x.frame),
    ensures
        named_slots_partly_taken(x, (x.free, took), (table, table)),
        taken_slot_ranges(x, x.takes.len() as int, x.free, x.frame, Seq::empty()),
        took_named_slots::<B>(x.side_indices, table, x.takes, named_slots, Seq::empty(), took),
{
    assert forall|d: int| 0 <= d < x.free.len() implies slots_split(
        #[trigger] x.free[d],
        x.free[d],
        took[d],
    ) by {
        broadcast use {vstd::seq_lib::group_to_multiset_ensures, group_multiset_axioms};

        assert(took[d].stage@ =~= Seq::empty() && took[d].reads@ =~= Seq::empty() && took[d].kept@
            =~= Seq::empty());
        assert(x.free[d].kept@.to_multiset() =~= x.free[d].kept@.to_multiset().add(
            took[d].kept@.to_multiset(),
        ));
        assert(x.free[d].stage@.to_multiset() =~= x.free[d].stage@.to_multiset().add(
            took[d].stage@.to_multiset(),
        ));
        assert(x.free[d].reads@.to_multiset() =~= x.free[d].reads@.to_multiset().add(
            took[d].reads@.to_multiset(),
        ));
    }
    reveal(named_slots_partly_taken);
    reveal(taken_slot_ranges);
    reveal(slot_ranges_clear);
    reveal(took_named_slots);
}

/// After all takes: the lists in the form that `lemma_all_taken` uses.
proof fn lemma_all_host_cache_slots_taken<B: Backend>(
    x: SlotTakingContext<B>,
    l: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    table: (Seq<HostCacheSlots>, Seq<HostCacheSlots>),
)
    requires
        x.right() && named_slots_partly_taken(x, l, table),
    ensures
        lists_end(x, l.0, l.1) && table_right::<B>(table.1, l.0) && homes_and_fills_same(
            table.0,
            table.1,
        ) && only_host_cache_slots(l.1),
{
    reveal(named_slots_partly_taken);
    reveal(only_host_cache_slots);
    reveal(lists_end);
    lemma_slots_none(x.sides, l.1, x.next_record);
    assert forall|d: int, n: int, back: bool| 0 <= d < l.1.len() implies #[trigger] free_slot_count(
        l.1[d],
        n,
        back,
    ) == 0 by {
        let _ = l.1[d];
        if back {
            l.1[d].reads@.lemma_filter_len(|y: Outbox<B>| B::slot(&y.slot).range.len() == n);
        } else {
            l.1[d].stage@.lemma_filter_len(|y: StagingSlot<B>| B::slot(&y.slot).range.len() == n);
        }
    }
}

/// A record's frame with the addresses of its host cache slots, and the home that each buffer got.
type HostCacheSlotsTaken = (InvocationFrame, Ghost<Seq<(int, AllocationRange)>>);

/// **Takes the host cache slots of the copy that `p.3` asks for**, as `take_slots` does for a step.
/// `named_slots` names one slot for each of the plan's `takes`, in their order. `Err`: the index of
/// the entry that does not fit, and the reason.
pub(in crate::session::path) fn take_host_cache_slots<B: Backend, K: HostKernel<B>>(
    free: &mut Vec<TransferSlots<B>>,
    took: &mut Vec<TransferSlots<B>>,
    from: (&[SlotTake], &SideIndices, &[HostCacheSlot]),
    frame: InvocationFrame,
    table: &mut Vec<HostCacheSlots>,
    p: Ghost<(PathView<B, K>, Deployment, SessionAllocations, GhostInvocationRequest)>,
) -> (r: Result<HostCacheSlotsTaken, (usize, HostCacheSlotRefusal)>)
    requires
        path_state(p@.0, p@.1) && ask_right(p@.0, p@.1, p@.3),
        p@.0.free == old(free)@ && p@.0.side_indices == *from.1,
        p@.2.fits(p@.0.opened.1.raw) && p@.2.at_open() == p@.0.homes.at_open(),
        framed(p@.0.opened.1.raw, p@.3.plan, p@.3.ints, p@.0.homes, p@.2, frame),
        takes_right(
            (p@.0.opened.1.raw, p@.3.plan),
            p@.2.at_open(),
            p@.2.of_plan(p@.3.plan),
            *from.1,
            from.0@,
        ),
        table_right::<B>(old(table)@, old(free)@),
    ensures
        final(free)@.len() == old(free)@.len(),
        r matches Ok(x) ==> {
            &&& slots_give(
                (p@.0.opened.1.raw, p@.3.plan),
                p@.0.sides.devices(),
                p@.2,
                (old(free)@, final(free)@),
                final(took)@,
                (frame, x.0),
                x.1@,
            )
            &&& took_listed(from.0@, x.1@) && ready_for_record(p@.0.sides, None, p@.0.next)
                && slots_ready_for_record(p@.0.sides, final(took)@, p@.0.next)
            &&& table_right::<B>(final(table)@, final(free)@) && homes_and_fills_same(
                old(table)@,
                final(table)@,
            )
            &&& took_named_slots::<B>(*from.1, old(table)@, from.0@, from.2@, x.1@, final(took)@)
                && only_host_cache_slots(final(took)@)
        },
{
    let ghost (q, a, homes, t0) = (p@.0, p@.3, p@.2, table@);
    let ghost x = SlotTakingContext {
        plan: (q.opened.1.raw, a.plan),
        sides: q.sides,
        next_record: q.next,
        made: homes.at_open(),
        at: homes.of_plan(a.plan),
        side_indices: *from.1,
        busy: q.busy,
        given: q.sides.arena().given(),
        takes: from.0@,
        out: q.in_flight,
        landed: q.landed,
        free: free@,
        frame,
    };
    if from.2.len() != from.0.len() {
        return Err((0, HostCacheSlotRefusal::Count));
    }
    no_slots::<B>(took, free.len());
    proof {
        assert(q.sides.live() && 0 <= a.plan < q.opened.1.raw.plans@.len()) by {
            reveal(ask_right);
        }
        lemma_slots_ready(q, p@.1);
        assert(free.len() == x.free.len());
        reveal(framed);
        lemma_no_host_cache_slot_taken(x, took@, t0, from.2@);
    }
    let ghost f0 = frame;
    let mut frame = frame;
    let mut at: Ghost<Seq<(int, AllocationRange)>> = Ghost(Seq::empty());
    let mut i = from.0.len();
    while i > 0
        invariant
            i <= from.0@.len() && from.2@.len() == from.0@.len() && free@.len() == x.free.len()
                && x.free == old(free)@,
            x.right() && x.takes == from.0@ && x.side_indices == *from.1,
            named_slots_partly_taken(x, (free@, took@), (t0, table@)),
            taken_slot_ranges(x, i as int, free@, frame, at@),
            took_named_slots::<B>(*from.1, t0, from.0@, from.2@, at@, took@),
        decreases i,
    {
        match take_next_host_cache_slot::<B>(
            free,
            took,
            from,
            i,
            &mut frame,
            table,
            Ghost((x, at@, t0)),
        ) {
            Ok(y) => at = y,
            Err(no) => return Err((i - 1, no)),
        }
        i -= 1;
    }
    proof {
        lemma_all_host_cache_slots_taken(x, (free@, took@), (t0, table@));
        lemma_all_taken(x, homes, (free@, took@), frame, at@);
        lemma_took_listed(x, free@, frame, at@);
    }
    Ok((frame, at))
}

} // verus!
