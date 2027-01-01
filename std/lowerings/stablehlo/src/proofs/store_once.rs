//! **No place comes twice in a store that says so.** A scatter may be told that all its places
//! differ, and is quicker for it. Then that has to be so of every row, those that store nothing
//! among them: two rows with -1 would break it. So a row without a slot gets a negative number of
//! its own, `-1 - t` for row `t` (`own_places`), which is the place of no entry either.
//!
//! What makes it true are the three facts of `slots_asked` ([`crate::proofs::store`]), and each is
//! needed: that no two live rows have one slot, that a live slot is a row of the pool, so that an
//! i32 has it, and that a row past the live ones has none, for with a live row's slot it would come
//! twice.
#[cfg(verus_keep_ghost)]
use crate::builder::ModuleBuilder;
#[cfg(verus_keep_ghost)]
use crate::ir::{BinaryOperation, Element, Number, Order, Ty, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::store::*;
use vstd::prelude::*;

verus! {

/// The places `at` of `rows` rows where each that is -1 is another negative number, `-1 - t` for
/// row `t`.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn own_places(at: HloMeaning, rows: u64) -> HloMeaning {
    let list = Ty { element: Element::I32, shape: seq![rows] };
    let none = means::constant(Number::Int(-1i64), list);
    means::select(
        means::compare(Order::Eq, at, none, Ty { element: Element::Bool, shape: seq![rows] }),
        means::binary(BinaryOperation::Subtract, none, means::iota(0, list), list),
        at,
        list,
    )
}

/// **The place of row `r`**: its slot, or `-1 - r` where that is negative.
pub proof fn lemma_own_place(
    slots: HloMeaning,
    list: Ty,
    places: int,
    w: RunStart,
    (c, live): (int, int),
    r: int,
)
    requires
        slots(w).ty == list && list.shape.len() == 1,
        slots_asked(slots(w), c, live, places),
        0 < places <= i32::MAX && list.shape[0] <= i32::MAX,
        0 <= r < list.shape[0],
    ensures
        index_at(slots(w), c, r) is Int,
        ({
            let (n, rows) = (slot_of(slots(w), c, r), list.shape[0]);
            index_at(own_places(places_of(slots, list.element, rows), rows)(w), c, r)
                == HloNum::Int(
                if n < 0 {
                    -1 - r
                } else {
                    n
                },
            )
        }),
{
    reveal(places_of);
    let rows = list.shape[0];
    assert(list.shape =~= seq![rows]);
    lemma_all_slots(slots(w), c, live, places);
    assert(index_at(slots(w), c, r) is Int) by {
        reveal(slots_right);
    }
    lemma_place(slots, list.element, rows, places, w, c, r);
    reveal(select);
    reveal(compared);
    reveal(number);
    reveal(converted);
    reveal(two);
    reveal(two_integers);
}

/// **No two rows have one place**, on every chip whose slots are as asked and in both readings of
/// the program.
pub proof fn lemma_places_differ(
    slots: HloMeaning,
    list: Ty,
    places: int,
    w: RunStart,
    c: int,
    live: int,
)
    requires
        slots(w).ty == list && list.shape.len() == 1,
        slots_asked(slots(w), c, live, places),
        0 < places <= i32::MAX && list.shape[0] <= i32::MAX,
    ensures
        all_differ(own_places(places_of(slots, list.element, list.shape[0]), list.shape[0])(w), c),
{
    reveal(places_of);
    reveal(all_differ);
    let rows = list.shape[0];
    let at = own_places(places_of(slots, list.element, rows), rows)(w);
    assert(at.ty.shape == seq![rows]) by {
        reveal(select);
    }
    assert forall|t: int| 0 <= t < rows implies (#[trigger] index_at(at, c, t)) is Int by {
        lemma_own_place(slots, list, places, w, (c, live), t);
    }
    assert forall|t: int, u: int| 0 <= t < u < rows implies #[trigger] index_at(at, c, t)
        != #[trigger] index_at(at, c, u) by {
        lemma_own_place(slots, list, places, w, (c, live), t);
        lemma_own_place(slots, list, places, w, (c, live), u);
        lemma_all_slots(slots(w), c, live, places);
        reveal(slots_right);
        if slot_of(slots(w), c, t) == slot_of(slots(w), c, u) {
            assert(index_at(slots(w), c, t) == index_at(slots(w), c, u));
        }
    }
}

/// **The promise is true on every chip of the run**, as the compiler takes it: `live` says how many
/// rows are the step's on each.
pub proof fn lemma_places_differ_everywhere(
    slots: HloMeaning,
    list: Ty,
    places: int,
    w: RunStart,
    live: spec_fn(int) -> int,
)
    requires
        slots(w).ty == list && list.shape.len() == 1,
        forall|c: int| 0 <= c < w.chips ==> #[trigger] slots_asked(slots(w), c, live(c), places),
        0 < places <= i32::MAX && list.shape[0] <= i32::MAX,
    ensures
        all_differ_on_every_chip(
            own_places(places_of(slots, list.element, list.shape[0]), list.shape[0])(w),
            w.chips,
        ),
{
    reveal(places_of);
    reveal(all_differ_on_every_chip);
    let at = own_places(places_of(slots, list.element, list.shape[0]), list.shape[0])(w);
    assert forall|c: int| 0 <= c < w.chips implies #[trigger] all_differ(at, c) by {
        assert(slots_asked(slots(w), c, live(c), places));
        lemma_places_differ(slots, list, places, w, c, live(c));
    }
}

// ---------------------------------------------------------------- The store that says so
/// What the calls of `keep` make where they promise the compiler that no place comes twice.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn kept_once_by_calls(t: Ty, rows: u64, e: Element, a: StoreArrays) -> HloMeaning {
    means::reshape(
        means::put_rows_all_differ(
            means::reshape(a.pool, in_one_list(t)),
            own_places(places_of(a.slots, e, rows), rows),
            paired_rows(t, rows, a),
            in_one_list(t),
        ),
        t,
    )
}

/// The promise is true of the run, as [`put_rows_all_differ`] asks it.
pub(crate) proof fn lemma_promise_is_true(slots: HloMeaning, list: Ty, places: int, w: RunStart)
    requires
        slots(w).ty == list && list.shape.len() == 1,
        slots_asked_everywhere(slots(w), w.chips, places),
        0 < places <= i32::MAX && list.shape[0] <= i32::MAX,
    ensures
        all_differ_on_every_chip(
            own_places(places_of(slots, list.element, list.shape[0]), list.shape[0])(w),
            w.chips,
        ),
{
    reveal(places_of);
    let live = |c: int| choose|n: int| #[trigger] slots_asked(slots(w), c, n, places);
    assert forall|c: int| 0 <= c < w.chips implies #[trigger] slots_asked(
        slots(w),
        c,
        live(c),
        places,
    ) by {
        reveal(slots_asked_everywhere);
        assert(some_live_asked(slots(w), c, places));
        reveal(some_live_asked);
    }
    lemma_places_differ_everywhere(slots, list, places, w, live);
    reveal(all_differ_on_every_chip);
}

/// One element of the pool, by the scatter with the promise.
proof fn lemma_stored_once_at(
    t: Ty,
    rows: u64,
    e: Element,
    a: StoreArrays,
    w: RunStart,
    (c, live): (int, int),
    x: PoolElement,
)
    requires
        is_pool(t),
        rows <= i32::MAX,
        (a.pool)(w).ty == t,
        (a.slots)(w).ty == (Ty { element: e, shape: seq![rows] }),
        (a.keys)(w).ty == rows_for(t, rows),
        (a.values)(w).ty == rows_for(t, rows),
        slots_asked((a.slots)(w), c, live, t.shape[0] * t.shape[1]),
        slots_asked_everywhere((a.slots)(w), w.chips, t.shape[0] * t.shape[1]),
        inside(t.shape, x.index()),
    ensures
        stored_at(t, rows, a, kept_once_by_calls(t, rows, e, a), w, c, x),
{
    reveal(places_of);
    reveal(is_pool);
    let (one, places) = (in_one_list(t), t.shape[0] * t.shape[1]);
    let list = Ty { element: e, shape: seq![rows] };
    let (slots, at) = ((a.slots)(w), own_places(places_of(a.slots, e, rows), rows)(w));
    let (old, new) = (ops::reshape(w, (a.pool)(w), one), paired_rows(t, rows, a)(w));
    let put = put_rows_all_differ(w, old, at, new, one);
    let i = seq![x.slot(t), x.half, x.head, x.number];
    lemma_element_in_list(t, x);
    lemma_promise_is_true(a.slots, list, places, w);
    assert(put.ty == one && (put.at)(c, i) == (put_rows(w, old, at, new, one).at)(c, i)) by {
        reveal(put_rows_all_differ);
    }
    assert((kept_once_by_calls(t, rows, e, a)(w).at)(c, x.index()) == (put.at)(c, i));
    assert(names_slots(at, slots, c)) by {
        reveal(names_slots);
        assert(at.ty.shape == seq![rows]) by {
            reveal(select);
        }
        assert forall|r: int| 0 <= r < rows implies #[trigger] names_slot(at, slots, c, r) by {
            lemma_own_place(a.slots, list, places, w, (c, live), r);
        }
    }
    lemma_all_slots(slots, c, live, places);
    lemma_stored_by(t, rows, a, (w, c), at, kept_once_by_calls(t, rows, e, a), x);
}

/// **What the calls of `keep` make with the promise is the pool with the rows stored**, as without
/// it: the promise is true wherever `stores` speaks.
pub proof fn lemma_stores_once(
    b: ModuleBuilder,
    pool: Val,
    slots: Val,
    (keys, values): (Val, Val),
    rows: u64,
)
    requires
        b.wf(),
        b.has(pool) && b.has(slots) && b.has(keys) && b.has(values),
        is_pool(b.type_of(pool)),
        b.type_of(slots).shape == seq![rows] && rows <= i32::MAX,
        b.type_of(keys) == rows_for(b.type_of(pool), rows),
        b.type_of(values) == rows_for(b.type_of(pool), rows),
    ensures
        ({
            let (t, e) = (b.type_of(pool), b.type_of(slots).element);
            let a = StoreArrays {
                pool: b.m(pool),
                slots: b.m(slots),
                keys: b.m(keys),
                values: b.m(values),
            };
            stores(t, rows, a, kept_once_by_calls(t, rows, e, a))
        }),
{
    let (t, e) = (b.type_of(pool), b.type_of(slots).element);
    let a = StoreArrays {
        pool: b.m(pool),
        slots: b.m(slots),
        keys: b.m(keys),
        values: b.m(values),
    };
    reveal(stores);
    assert forall|w: RunStart, c: int, live: int, x: PoolElement| #[trigger]
        slots_asked((a.slots)(w), c, live, t.shape[0] * t.shape[1]) && slots_asked_everywhere(
            (a.slots)(w),
            w.chips,
            t.shape[0] * t.shape[1],
        ) && inside(t.shape, x.index()) implies #[trigger] stored_at(
        t,
        rows,
        a,
        kept_once_by_calls(t, rows, e, a),
        w,
        c,
        x,
    ) by {
        b.lemma_typed(pool, w);
        b.lemma_typed(slots, w);
        b.lemma_typed(keys, w);
        b.lemma_typed(values, w);
        lemma_stored_once_at(t, rows, e, a, w, (c, live), x);
    }
}

} // verus!
