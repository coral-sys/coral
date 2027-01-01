//! **What breaks the promise that no place comes twice** ([`crate::proofs::store_once`]). Each
//! fault is one that a store could have, for two rows on each of two chips, and with each nothing
//! is known of what the store leaves, on any chip: two live rows with one slot; rows without a slot
//! that all stay at -1; a row past the live ones that has a live row's slot; and one chip's slots
//! alone. Beside them the same store with right slots, whose promise is true.
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{store::*, store_once::*};
use vstd::prelude::*;

verus! {

/// The slots of two rows, `n(c)` on chip `c`.
spec fn two_slots(n: spec_fn(int) -> (int, int)) -> HloMeaning {
    |w: RunStart|
        HloValue {
            ty: Ty { element: Element::I32, shape: seq![2u64] },
            at: |c: int, i: HloIndex|
                HloNum::Int(
                    if i[0] == 0 {
                        n(c).0
                    } else {
                        n(c).1
                    },
                ),
        }
}

/// Every chip has the two slots `a` and `b`.
spec fn both(a: int, b: int) -> spec_fn(int) -> (int, int) {
    |c: int| (a, b)
}

/// Chip 1 has one slot twice, all others have none twice.
spec fn chip_one_wrong() -> spec_fn(int) -> (int, int) {
    |c: int|
        if c == 1 {
            (3, 3)
        } else {
            (3, 4)
        }
}

/// The places that `keep` hands to the scatter with the promise.
spec fn places_with_promise(n: spec_fn(int) -> (int, int)) -> HloMeaning {
    own_places(places_of(two_slots(n), Element::I32, 2), 2)
}

/// Those places, one by one.
proof fn lemma_two_places(n: spec_fn(int) -> (int, int), w: RunStart, c: int)
    requires
        -100 <= n(c).0 <= 100 && -100 <= n(c).1 <= 100,
    ensures
        places_with_promise(n)(w).ty.shape == seq![2u64],
        index_at(places_with_promise(n)(w), c, 0) == HloNum::Int(
            if n(c).0 < 0 {
                -1
            } else {
                n(c).0
            },
        ),
        index_at(places_with_promise(n)(w), c, 1) == HloNum::Int(
            if n(c).1 < 0 {
                -2
            } else {
                n(c).1
            },
        ),
{
    reveal(places_of);
    let slots = two_slots(n)(w);
    assert(index_at(slots, c, 0) == HloNum::Int(n(c).0));
    assert(index_at(slots, c, 1) == HloNum::Int(n(c).1));
    reveal(select);
    reveal(compared);
    reveal(number);
    reveal(converted);
    reveal(two);
    reveal(two_integers);
}

/// **Two equal places on one chip `d` of the run take every element from every chip `c`**, also one
/// that no update goes to, whatever the type.
proof fn lemma_false_promise(
    w: RunStart,
    (x, at, rows): (HloValue, HloValue, HloValue),
    to: Ty,
    (d, t, u): (int, int, int),
)
    requires
        0 <= d < w.chips,
        0 <= t < u < at.ty.shape[0],
        index_at(at, d, t) == index_at(at, d, u),
    ensures
        forall|c: int, i: HloIndex| #[trigger]
            (put_rows_all_differ(w, x, at, rows, to).at)(c, i) is Unknown,
{
    assert(!all_differ_on_every_chip(at, w.chips)) by {
        reveal(all_differ_on_every_chip);
        reveal(all_differ);
        if all_differ_on_every_chip(at, w.chips) {
            assert(all_differ(at, d));
        }
    }
    reveal(put_rows_all_differ);
}

/// Two live rows have slot 3.
proof fn two_rows_with_one_slot(w: RunStart, x: HloValue, rows: HloValue, to: Ty)
    requires
        w.chips == 2,
    ensures
        forall|c: int, i: HloIndex| #[trigger]
            (put_rows_all_differ(w, x, places_with_promise(both(3, 3))(w), rows, to).at)(
                c,
                i,
            ) is Unknown,
{
    let n = both(3, 3);
    lemma_two_places(n, w, 0);
    lemma_false_promise(w, (x, places_with_promise(n)(w), rows), to, (0, 0, 1));
}

/// No row has a slot, and each stays at -1: the places of the store without the promise.
proof fn rows_without_a_slot_left_at_one_place(w: RunStart, x: HloValue, rows: HloValue, to: Ty)
    requires
        w.chips == 2,
    ensures
        forall|c: int, i: HloIndex| #[trigger]
            (put_rows_all_differ(
                w,
                x,
                places_of(two_slots(both(-1, -1)), Element::I32, 2)(w),
                rows,
                to,
            ).at)(c, i) is Unknown,
{
    reveal(places_of);
    let n = both(-1, -1);
    let at = places_of(two_slots(n), Element::I32, 2)(w);
    assert(at.ty.shape == seq![2u64] && index_at(at, 0, 0) == HloNum::Int(-1) && index_at(at, 0, 1)
        == HloNum::Int(-1)) by {
        assert(index_at(two_slots(n)(w), 0, 0) == HloNum::Int(-1));
        assert(index_at(two_slots(n)(w), 0, 1) == HloNum::Int(-1));
        reveal(number);
        reveal(two);
        reveal(two_integers);
    }
    lemma_false_promise(w, (x, at, rows), to, (0, 0, 1));
}

/// The second row is past the one live row and has its slot: the first two facts of the slots hold,
/// and the third (`none_past`) is what refuses it.
proof fn a_dead_row_with_a_live_rows_slot(w: RunStart, x: HloValue, rows: HloValue, to: Ty)
    requires
        w.chips == 2,
    ensures
        ({
            let slots = two_slots(both(2, 2))(w);
            slots_in_pool(slots, 0, 1, 100) && slots_apart(slots, 0, 1) && !none_past(slots, 0, 1)
        }),
        forall|c: int, i: HloIndex| #[trigger]
            (put_rows_all_differ(w, x, places_with_promise(both(2, 2))(w), rows, to).at)(
                c,
                i,
            ) is Unknown,
{
    let n = both(2, 2);
    let slots = two_slots(n)(w);
    reveal(slots_in_pool);
    reveal(slots_apart);
    assert(slot_of(slots, 0, 0) == 2 && slot_of(slots, 0, 1) == 2);
    assert(!none_past(slots, 0, 1)) by {
        reveal(none_past);
    }
    lemma_two_places(n, w, 0);
    lemma_false_promise(w, (x, places_with_promise(n)(w), rows), to, (0, 0, 1));
}

/// Chip 1 alone has two rows with one slot. Of chip 0, whose own places differ, nothing is known
/// either.
proof fn one_chips_slots_take_the_others_store(w: RunStart, x: HloValue, rows: HloValue, to: Ty)
    requires
        w.chips == 2,
    ensures
        ({
            let at = places_with_promise(chip_one_wrong())(w);
            &&& all_differ(at, 0)
            &&& forall|i: HloIndex| #[trigger]
                (put_rows_all_differ(w, x, at, rows, to).at)(0, i) is Unknown
        }),
{
    let n = chip_one_wrong();
    let at = places_with_promise(n)(w);
    lemma_two_places(n, w, 0);
    lemma_two_places(n, w, 1);
    assert(all_differ(at, 0)) by {
        reveal(all_differ);
        assert(index_at(at, 0, 0) != index_at(at, 0, 1));
        assert forall|t: int, u: int| 0 <= t < u < 2 implies #[trigger] index_at(at, 0, t)
            != #[trigger] index_at(at, 0, u) by {
            assert(t == 0 && u == 1);
        }
    }
    lemma_false_promise(w, (x, at, rows), to, (1, 0, 1));
}

/// **Right slots**: one row has slot 3 and the other none. The promise is true on both chips, and
/// the scatter is the one without it.
proof fn right_slots_keep_the_promise(w: RunStart, x: HloValue, rows: HloValue, to: Ty)
    requires
        w.chips == 2,
    ensures
        ({
            let at = places_with_promise(both(3, -1))(w);
            forall|c: int, i: HloIndex| #[trigger]
                (put_rows_all_differ(w, x, at, rows, to).at)(c, i) == (put_rows(
                    w,
                    x,
                    at,
                    rows,
                    to,
                ).at)(c, i)
        }),
{
    let n = both(3, -1);
    let at = places_with_promise(n)(w);
    assert forall|c: int| 0 <= c < w.chips implies #[trigger] all_differ(at, c) by {
        lemma_two_places(n, w, c);
        reveal(all_differ);
        assert forall|t: int| 0 <= t < 2 implies (#[trigger] index_at(at, c, t)) is Int by {
            assert(t == 0 || t == 1);
        }
        assert forall|t: int, u: int| 0 <= t < u < 2 implies #[trigger] index_at(at, c, t)
            != #[trigger] index_at(at, c, u) by {
            assert(t == 0 && u == 1);
        }
    }
    reveal(all_differ_on_every_chip);
    reveal(put_rows_all_differ);
    reveal(put_rows);
}

} // verus!
