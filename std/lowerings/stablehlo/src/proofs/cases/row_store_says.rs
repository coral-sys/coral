//! **What a store of rows says, on the smallest pool that shows all of it** (`row_store`): one page
//! of two positions, four numbers each, of which a row brings the first three. Blocks of two
//! positions. The step has three rows: at slot 0, which closes no block; at slot 1, which closes
//! block 0; and one without a slot.
//!
//! - The right array has row 1's numbers at position 0, and all else as it was
//!   (`the_right_array_is_right`): so the statement can hold.
//! - **Every other array is refused** (`lemma_one_number_off`), as the statement says each number.
//!   By name (`wrong_arrays_are_refused`): the row that closes no block is stored; the row without
//!   a slot is; the number that no row brings is written over with zero; the other position of the
//!   same line is; the closing row is not stored.
//! - The same three rows with blocks of one position go to their own slots (`blocks_of_one`).
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{row_store::*, rows::cell, store::*};
use vstd::prelude::*;

verus! {

/// The pool.
spec fn page() -> Ty {
    Ty { element: Element::U8, shape: seq![1u64, 2u64, 4u64] }
}

/// It stands for blocks of `block` positions.
spec fn small(block: int) -> RowPool {
    RowPool { t: page(), places: 2, wide: 4, first: 0, many: 3, block }
}

/// What was there: 100 and more, by the number's place.
spec fn was(i: HloIndex) -> int {
    100 + 4 * i[1] + i[2]
}

/// The arrays: row `r` brings `10 r + e`.
spec fn given() -> RowArrays {
    RowArrays {
        pool: |w: RunStart| HloValue { ty: page(), at: |c: int, i: HloIndex| HloNum::Int(was(i)) },
        slots: |w: RunStart|
            HloValue {
                ty: Ty { element: Element::I32, shape: seq![3u64] },
                at: |c: int, i: HloIndex|
                    HloNum::Int(
                        if i[0] == 2 {
                            -1
                        } else {
                            i[0]
                        },
                    ),
            },
        new: |w: RunStart|
            HloValue {
                ty: Ty { element: Element::U8, shape: seq![3u64, 3u64] },
                at: |c: int, i: HloIndex| HloNum::Int(10 * i[0] + i[1]),
            },
    }
}

/// The right array with number `n` in place of its own at `there`.
spec fn right_but(there: HloIndex, n: int) -> HloMeaning {
    |w: RunStart|
        HloValue {
            ty: page(),
            at: |c: int, i: HloIndex|
                HloNum::Int(
                    if i == there {
                        n
                    } else {
                        right(i)
                    },
                ),
        }
}

/// The right number: row 1's at position 0, but for the last one, and what was there elsewhere.
spec fn right(i: HloIndex) -> int {
    if i[1] == 0 && i[2] < 3 {
        10 + i[2]
    } else {
        was(i)
    }
}

/// A run on one chip.
spec fn a_run() -> RunStart {
    RunStart { chips: 1, ..arbitrary() }
}

/// Where a number of the page is.
proof fn lemma_in_page(i: HloIndex, block: int)
    requires
        inside(page().shape, i),
    ensures
        i[0] == 0 && 0 <= i[1] < 2 && 0 <= i[2] < 4 && i.len() == 3,
        small(block).place(i) == i[1] && small(block).number(i) == i[2],
{
    reveal(inside);
    let s = page().shape;
    assert(0 <= i[0] < s[0] && 0 <= i[1] < s[1] && 0 <= i[2] < s[2]);
    let none = (Seq::<u64>::empty(), Seq::<int>::empty());
    lemma_flat_more(none.0, none.1, 1, i[0]);
    lemma_flat_more(seq![1u64], seq![i[0]], 2, i[1]);
    lemma_flat_more(seq![1u64, 2u64], seq![i[0], i[1]], 4, i[2]);
    assert(none.0.push(1u64) =~= seq![1u64] && none.1.push(i[0]) =~= seq![i[0]]);
    assert(seq![1u64].push(2u64) =~= seq![1u64, 2u64] && seq![i[0]].push(i[1]) =~= seq![
        i[0],
        i[1],
    ]);
    assert(seq![1u64, 2u64].push(4u64) =~= s && seq![i[0], i[1]].push(i[2]) =~= i);
    assert(flat(none.0, none.1) == 0);
    assert(flat(s, i) == 4 * i[1] + i[2]);
}

/// The slots are as a store asks them, for blocks of one position and of two.
proof fn lemma_slots_asked(w: RunStart, c: int, block: int)
    requires
        block == 1 || block == 2,
    ensures
        small(block).asked((given().slots)(w), w.chips, (c, 2)),
{
    let (slots, places) = ((given().slots)(w), small(block).places * block);
    assert(places == 2 || places == 4);
    reveal(slots_asked);
    reveal(slots_known);
    reveal(slots_in_pool);
    reveal(slots_apart);
    reveal(none_past);
    assert forall|d: int| #[trigger] slots_asked(slots, d, 2, places) by {
        assert forall|r: int| 0 <= r < 3 implies (#[trigger] index_at(slots, d, r)) is Int by {}
    }
    reveal(some_live_asked);
    reveal(slots_asked_everywhere);
    assert forall|d: int| 0 <= d < w.chips implies #[trigger] some_live_asked(slots, d, places) by {
        assert(slots_asked(slots, d, 2, places));
    }
}

/// Which row is stored where: of blocks of two only row 1, at position 0.
proof fn lemma_who_is_stored(w: RunStart, c: int, (r, p): (int, int))
    requires
        0 <= r < 3 && 0 <= p,
    ensures
        is_stored_at(small(2), (given().slots)(w), c, (r, p)) == (r == 1 && p == 0),
        is_stored_at(small(1), (given().slots)(w), c, (r, p)) == (r < 2 && p == r),
{
    assert(index_at((given().slots)(w), c, r) == HloNum::Int(
        if r == 2 {
            -1
        } else {
            r
        },
    ));
}

/// **The right array is what the store says**, so it says something that can be.
proof fn the_right_array_is_right(there: HloIndex)
    ensures
        stores_rows(small(2), 3, given(), right_but(there, right(there))),
{
    let (k, a, out) = (small(2), given(), right_but(there, right(there)));
    assert forall|w: RunStart, c: int, live: int, i: HloIndex| #[trigger]
        k.asked((a.slots)(w), w.chips, (c, live)) && inside(
            k.t.shape,
            i,
        ) implies #[trigger] row_left_at(k, 3, a, out, (w, c), i) by {
        lemma_in_page(i, 2);
        assert forall|r: int| 0 <= r < 3 implies #[trigger] is_stored_at(
            k,
            (a.slots)(w),
            c,
            (r, i[1]),
        ) == (r == 1 && i[1] == 0) by {
            lemma_who_is_stored(w, c, (r, i[1]));
        }
        assert(is_stored_at(k, (a.slots)(w), c, (1, i[1])) == (i[1] == 0));
        reveal(row_left_at);
        assert(cell((a.new)(w), c, 1, i[2]) == HloNum::Int(10 + i[2]));
    }
    reveal(stores_rows);
}

/// **An array with one number off is refused**, whichever it is.
proof fn lemma_one_number_off(there: HloIndex, n: int)
    requires
        inside(page().shape, there) && n != right(there),
    ensures
        !stores_rows(small(2), 3, given(), right_but(there, n)),
{
    let (k, a, w) = (small(2), given(), a_run());
    let (good, bad) = (right_but(there, right(there)), right_but(there, n));
    if stores_rows(k, 3, a, bad) {
        the_right_array_is_right(there);
        lemma_slots_asked(w, 0, 2);
        lemma_one_store(k, 3, a, (good, bad), (w, 0, 2), there);
        assert((good(w).at)(0, there) == HloNum::Int(right(there)));
        assert((bad(w).at)(0, there) == HloNum::Int(n));
    }
}

/// **By name.** The number at `[page, position, number]`, and what a wrong store leaves there:
/// - row 0 closes no block and is stored at `0 / 2`: its number 0 in place of row 1's 10;
/// - row 2 has no slot and is stored at the last position;
/// - the last number of position 0, which no row brings, becomes 0;
/// - position 1, the other half of the line, becomes 0;
/// - row 1, which closes the block, is not stored: 100 is still there.
proof fn wrong_arrays_are_refused()
    ensures
        !stores_rows(small(2), 3, given(), right_but(seq![0, 0, 0], 0)),
        !stores_rows(small(2), 3, given(), right_but(seq![0, 1, 0], 20)),
        !stores_rows(small(2), 3, given(), right_but(seq![0, 0, 3], 0)),
        !stores_rows(small(2), 3, given(), right_but(seq![0, 1, 2], 0)),
        !stores_rows(small(2), 3, given(), right_but(seq![0, 0, 0], 100)),
{
    reveal(inside);
    lemma_one_number_off(seq![0, 0, 0], 0);
    lemma_one_number_off(seq![0, 1, 0], 20);
    lemma_one_number_off(seq![0, 0, 3], 0);
    lemma_one_number_off(seq![0, 1, 2], 0);
    lemma_one_number_off(seq![0, 0, 0], 100);
}

/// Number `e` of position `p` behind such a store.
proof fn lemma_left_there(out: HloMeaning, (w, c): (RunStart, int), (p, e): (int, int))
    requires
        stores_rows(small(1), 3, given(), out) && 0 <= p < 2 && 0 <= e < 4,
    ensures
        (out(w).at)(c, seq![0, p, e]) == HloNum::Int(
            if e < 3 {
                10 * p + e
            } else {
                was(seq![0, p, e])
            },
        ),
{
    let (k, a, i) = (small(1), given(), seq![0, p, e]);
    lemma_slots_asked(w, c, 1);
    assert(inside(page().shape, i)) by {
        reveal(inside);
    }
    lemma_in_page(i, 1);
    assert(row_left_at(k, 3, a, out, (w, c), i)) by {
        reveal(stores_rows);
        assert(k.asked((a.slots)(w), w.chips, (c, 2)));
    }
    reveal(row_left_at);
    lemma_who_is_stored(w, c, (p, p));
    assert(is_stored_at(k, (a.slots)(w), c, (p, p)));
    assert(cell((a.new)(w), c, p, e) == HloNum::Int(10 * p + e));
}

/// **With blocks of one position each row has its own slot**: position 1 has row 1's numbers, and
/// position 0 row 0's.
proof fn blocks_of_one(out: HloMeaning, w: RunStart, c: int)
    requires
        stores_rows(small(1), 3, given(), out),
    ensures
        (out(w).at)(c, seq![0, 0, 0]) == HloNum::Int(0),
        (out(w).at)(c, seq![0, 1, 0]) == HloNum::Int(10),
        (out(w).at)(c, seq![0, 1, 3]) == HloNum::Int(107),
{
    lemma_left_there(out, (w, c), (0, 0));
    lemma_left_there(out, (w, c), (1, 0));
    lemma_left_there(out, (w, c), (1, 3));
}

} // verus!
