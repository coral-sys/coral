//! **What the calls of a store of rows make is what the store says** ([`super::row_store`]), row by
//! row: the pool as a list of its positions, a scatter of whole positions that promises that no
//! place comes twice, and the pool's own shape again (`rows_by_calls`).
//!
//! - **The places are a list of their own**, `ends`: for each row the place of the block that it
//!   closes, or a negative number (`says_places`). Whoever makes the list, the text or the host,
//!   owes that alone. Such a list is again one of slots as a store asks them (`lemma_ends_asked`),
//!   so all that is proved of a store's scatter holds of it ([`super::store_once`]).
//! - **A row that does not fill its position** brings the rest of it back as it was read before the
//!   store (`line_by`).
#[cfg(verus_keep_ghost)]
use super::{row_store::*, rows::cell, store::*, store_once::*};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::array_places::lemma_place_of;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_basics, lemma_mul_is_commutative};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the calls make
/// The pool as a list of its positions.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn by_position(k: RowPool) -> Ty {
    Ty { element: k.t.element, shape: seq![k.places as u64, k.wide as u64] }
}

/// `many` numbers of the pool for each row.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn numbers_for(k: RowPool, rows: u64, many: int) -> Ty {
    Ty { element: k.t.element, shape: seq![rows, many as u64] }
}

/// The places as the scatter takes them, no two alike; `e` is the type of the numbers of `ends`.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn places_by(ends: HloMeaning, e: Element, rows: u64) -> HloMeaning {
    own_places(places_of(ends, e, rows), rows)
}

/// What each row's position had.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn had_by(k: RowPool, rows: u64, pool: HloMeaning, at: HloMeaning) -> HloMeaning {
    means::take_rows(means::reshape(pool, by_position(k)), at, numbers_for(k, rows, k.wide))
}

/// `many` of these numbers from number `from` on.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn cut_by(
    k: RowPool,
    rows: u64,
    had: HloMeaning,
    (from, many): (int, int),
) -> HloMeaning {
    means::slice(seq![0u64, from as u64], had, numbers_for(k, rows, many))
}

/// What the row brings, and what its position had behind that.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn new_by(k: RowPool, rows: u64, new: HloMeaning, had: HloMeaning) -> Seq<
    HloMeaning,
> {
    let last = k.first + k.many;
    if last < k.wide {
        seq![new, cut_by(k, rows, had, (last, k.wide - last))]
    } else {
        seq![new]
    }
}

/// **What a row's position gets**: what the row brings, and before and behind it what was there.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn line_by(k: RowPool, rows: u64, a: RowArrays, at: HloMeaning) -> HloMeaning {
    let had = had_by(k, rows, a.pool, at);
    let (new, front) = (new_by(k, rows, a.new, had), cut_by(k, rows, had, (0, k.first)));
    if k.many == k.wide {
        a.new
    } else if k.first == 0 {
        means::concatenate(1, new, numbers_for(k, rows, k.wide))
    } else {
        means::concatenate(1, seq![front] + new, numbers_for(k, rows, k.wide))
    }
}

/// **The pool behind the calls.**
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn rows_by_calls(
    k: RowPool,
    rows: u64,
    a: RowArrays,
    (ends, e): (HloMeaning, Element),
) -> HloMeaning {
    let at = places_by(ends, e, rows);
    means::reshape(
        means::put_rows_all_differ(
            means::reshape(a.pool, by_position(k)),
            at,
            line_by(k, rows, a, at),
            by_position(k),
        ),
        k.t,
    )
}

// ---------------------------------------------------------------- What they ask
/// Whole numbers, and few enough that an i32 numbers each row and each position.
#[verifier::opaque]
pub open spec fn numbered(k: RowPool, rows: u64) -> bool {
    &&& k.fits() && !float_format(k.t.element)
    &&& k.places <= i32::MAX && k.wide <= u64::MAX && rows <= i32::MAX
}

/// The arrays have their types in run `w`.
#[verifier::opaque]
pub open spec fn typed_in(k: RowPool, rows: u64, a: RowArrays, w: RunStart) -> bool {
    &&& (a.pool)(w).ty == k.t && (a.new)(w).ty == numbers_for(k, rows, k.many)
    &&& (a.slots)(w).ty.shape == seq![rows]
}

/// **`ends` says for each row the place that its slot has**, or a negative number for none.
#[verifier::opaque]
pub open spec fn says_places(k: RowPool, slots: HloValue, ends: HloValue, c: int) -> bool {
    &&& ends.ty.shape == slots.ty.shape
    &&& !float_format(ends.ty.element) && range(ends.ty.element).0 < 0
    &&& forall|r: int|
        #![trigger index_at(slots, c, r)]
        #![trigger index_at(ends, c, r)]
        0 <= r < slots.ty.shape[0] ==> {
            let p = closed_place(slot_of(slots, c, r), k.block);
            index_at(ends, c, r) matches HloNum::Int(n) && if p < 0 {
                n < 0
            } else {
                n == p
            }
        }
}

/// It does so on every chip of the run.
#[verifier::opaque]
pub open spec fn says_places_everywhere(
    k: RowPool,
    slots: HloValue,
    ends: HloValue,
    chips: nat,
) -> bool {
    forall|c: int| 0 <= c < chips ==> #[trigger] says_places(k, slots, ends, c)
}

// ---------------------------------------------------------------- The places are slots
/// So many of the list's `rows` rows are live: `live`, or as near to it as a list of so many has.
// verus-lint: allow(no-new-open-spec): the shared words of the lemmas below
pub open spec fn live_of(live: int, rows: int) -> int {
    if live < 0 {
        0
    } else if live > rows {
        rows
    } else {
        live
    }
}

/// **The list of places is one of slots as a store asks them**, of as many positions as the pool
/// has.
pub proof fn lemma_ends_asked(
    k: RowPool,
    (slots, ends): (HloValue, HloValue),
    (c, live): (int, int),
)
    requires
        k.fits() && says_places(k, slots, ends, c),
        slots_asked(slots, c, live, k.places * k.block),
    ensures
        slots_asked(ends, c, live_of(live, slots.ty.shape[0] as int), k.places),
{
    let rows = slots.ty.shape[0] as int;
    let n = live_of(live, rows);
    reveal(says_places);
    assert forall|r: int| 0 <= r < rows implies {
        let p = closed_place(slot_of(slots, c, r), k.block);
        &&& (#[trigger] index_at(ends, c, r)) is Int && p < k.places
        &&& slot_of(ends, c, r) == p || p < 0 && slot_of(ends, c, r) < 0
    } by {
        lemma_places_apart(k, slots, (c, live), (r, r));
        assert(index_at(slots, c, r) is Int);
    }
    assert(slots_known(ends, c)) by {
        reveal(slots_known);
    }
    assert(slots_in_pool(ends, c, n, k.places)) by {
        reveal(slots_in_pool);
        reveal(RowPool::fits);
        assert forall|r: int| 0 <= r < n && 0 <= #[trigger] slot_of(ends, c, r) implies slot_of(
            ends,
            c,
            r,
        ) < k.places by {
            assert(index_at(ends, c, r) is Int);
        }
    }
    assert(slots_apart(ends, c, n)) by {
        reveal(slots_apart);
        assert forall|r: int, q: int|
            0 <= r < q < n && 0 <= #[trigger] slot_of(ends, c, r) implies slot_of(ends, c, r)
            != #[trigger] slot_of(ends, c, q) by {
            assert(index_at(ends, c, r) is Int && index_at(ends, c, q) is Int);
            lemma_places_apart(k, slots, (c, live), (r, q));
        }
    }
    assert(none_past(ends, c, n)) by {
        reveal(none_past);
        assert forall|r: int| n <= r < rows implies #[trigger] slot_of(ends, c, r) < 0 by {
            reveal(slots_asked);
            assert(slot_of(slots, c, r) < 0);
            assert(index_at(ends, c, r) is Int);
        }
    }
    reveal(slots_asked);
}

/// The same on every chip.
pub proof fn lemma_ends_asked_everywhere(
    k: RowPool,
    (slots, ends): (HloValue, HloValue),
    chips: nat,
)
    requires
        k.fits() && says_places_everywhere(k, slots, ends, chips),
        slots_asked_everywhere(slots, chips, k.places * k.block),
    ensures
        slots_asked_everywhere(ends, chips, k.places),
{
    reveal(slots_asked_everywhere);
    assert forall|c: int| 0 <= c < chips implies #[trigger] some_live_asked(ends, c, k.places) by {
        reveal(some_live_asked);
        reveal(says_places_everywhere);
        assert(some_live_asked(slots, c, k.places * k.block));
        let live = choose|n: int| #[trigger] slots_asked(slots, c, n, k.places * k.block);
        assert(says_places(k, slots, ends, c));
        lemma_ends_asked(k, (slots, ends), (c, live));
    }
}

// ---------------------------------------------------------------- One position
/// Number `e` of position `p` in the list of positions is the pool's number there.
proof fn lemma_in_list(k: RowPool, (p, e): (int, int))
    requires
        0 <= p && 0 <= k.places <= u64::MAX && 0 <= k.wide <= u64::MAX,
    ensures
        flat(by_position(k).shape, seq![p, e]) == p * k.wide + e,
{
    let none = (Seq::<u64>::empty(), Seq::<int>::empty());
    let (rows, wide) = (k.places as u64, k.wide as u64);
    lemma_flat_more(none.0, none.1, rows, p);
    assert(none.0.push(rows) =~= seq![rows] && none.1.push(p) =~= seq![p]);
    lemma_flat_more(seq![rows], seq![p], wide, e);
    assert(seq![rows].push(wide) =~= by_position(k).shape && seq![p].push(e) =~= seq![p, e]);
    assert(flat(none.0, none.1) == 0);
    lemma_mul_basics(rows as int);
}

/// What was at number `e` of position `p`.
// verus-lint: allow(no-new-open-spec): the shared words of the lemmas below
pub open spec fn was_at(k: RowPool, pool: HloValue, c: int, (p, e): (int, int)) -> HloNum {
    (pool.at)(c, unflat(k.t.shape, p * k.wide + e))
}

/// A row with a place reads what its position had.
proof fn lemma_had(
    k: RowPool,
    rows: u64,
    (pool, at): (HloMeaning, HloMeaning),
    (w, c): (RunStart, int),
    (r, p, e): (int, int, int),
)
    requires
        numbered(k, rows) && pool(w).ty == k.t && at(w).ty.shape == seq![rows],
        index_at(at(w), c, r) == HloNum::Int(p) && 0 <= p < k.places,
    ensures
        cell(had_by(k, rows, pool, at)(w), c, r, e) == was_at(k, pool(w), c, (p, e)),
{
    reveal(numbered);
    reveal(RowPool::fits);
    let i = seq![r, e];
    assert(i.take(1) =~= seq![r] && seq![p] + i.skip(1) =~= seq![p, e]);
    lemma_in_list(k, (p, e));
}

/// Number `x` of what is cut from number `from` on.
proof fn lemma_cut_number(
    k: RowPool,
    rows: u64,
    had: HloMeaning,
    (from, many): (int, int),
    (w, c): (RunStart, int),
    (r, x): (int, int),
)
    requires
        !float_format(k.t.element) && 0 <= from <= u64::MAX,
    ensures
        (cut_by(k, rows, had, (from, many))(w).at)(c, seq![r, x]) == cell(had(w), c, r, from + x),
{
    let (i, at) = (seq![r, x], seq![0u64, from as u64]);
    assert(Seq::new(i.len(), |d: int| i[d] + at[d]) =~= seq![r, from + x]);
}

/// The first of several parts, or the others behind it.
proof fn lemma_front_and_back(
    k: RowPool,
    rows: u64,
    (front, back): (HloMeaning, Seq<HloMeaning>),
    (w, c): (RunStart, int),
    (r, e): (int, int),
)
    requires
        0 < k.first <= u64::MAX && front(w).ty == numbers_for(k, rows, k.first),
    ensures
        behind(means::all_in(seq![front] + back, w), 1, c, seq![r, e]) == if e < k.first {
            (front(w).at)(c, seq![r, e])
        } else {
            behind(means::all_in(back, w), 1, c, seq![r, e - k.first])
        },
{
    let all = means::all_in(seq![front] + back, w);
    assert(all[0] == front(w) && all.drop_first() =~= means::all_in(back, w));
    assert(front(w).ty.shape[1] == k.first);
    reveal_with_fuel(behind, 2);
    assert(seq![r, e].update(1, e - k.first) =~= seq![r, e - k.first]);
}

/// **What a row with a place puts there**: its own number, or the one that was there.
proof fn lemma_line(
    k: RowPool,
    rows: u64,
    (a, at): (RowArrays, HloMeaning),
    (w, c): (RunStart, int),
    (r, p, e): (int, int, int),
)
    requires
        numbered(k, rows) && typed_in(k, rows, a, w) && at(w).ty.shape == seq![rows],
        index_at(at(w), c, r) == HloNum::Int(p) && 0 <= p < k.places && 0 <= e < k.wide,
    ensures
        cell(line_by(k, rows, a, at)(w), c, r, e) == if k.brings(e) {
            cell((a.new)(w), c, r, e - k.first)
        } else {
            was_at(k, (a.pool)(w), c, (p, e))
        },
{
    let (had, last) = (had_by(k, rows, a.pool, at), k.first + k.many);
    assert(k.fits() && 0 <= k.first && last <= k.wide <= u64::MAX && !float_format(k.t.element) && 0
        < k.many) by {
        reveal(numbered);
        reveal(RowPool::fits);
    }
    assert((a.new)(w).ty == numbers_for(k, rows, k.many) && (a.pool)(w).ty == k.t) by {
        reveal(typed_in);
    }
    lemma_had(k, rows, (a.pool, at), (w, c), (r, p, e));
    if k.many < k.wide {
        let front = cut_by(k, rows, had, (0, k.first));
        let tail = cut_by(k, rows, had, (last, k.wide - last));
        lemma_cut_number(k, rows, had, (0, k.first), (w, c), (r, e));
        lemma_cut_number(k, rows, had, (last, k.wide - last), (w, c), (r, e - last));
        if k.first <= e {
            lemma_new_and_tail(k, rows, (a.new, tail), (w, c), (r, e - k.first));
        }
        if k.first > 0 {
            let back = new_by(k, rows, a.new, had);
            lemma_front_and_back(k, rows, (front, back), (w, c), (r, e));
        }
    }
}

/// The row's own numbers, and behind them the rest of the position.
proof fn lemma_new_and_tail(
    k: RowPool,
    rows: u64,
    (new, tail): (HloMeaning, HloMeaning),
    (w, c): (RunStart, int),
    (r, e): (int, int),
)
    requires
        k.fits() && k.wide <= u64::MAX && new(w).ty == numbers_for(k, rows, k.many),
        tail(w).ty == numbers_for(k, rows, k.wide - k.first - k.many),
        0 <= e < k.wide - k.first,
    ensures
        ({
            let back = if k.first + k.many < k.wide {
                seq![new, tail]
            } else {
                seq![new]
            };
            behind(means::all_in(back, w), 1, c, seq![r, e]) == if e < k.many {
                cell(new(w), c, r, e)
            } else {
                (tail(w).at)(c, seq![r, e - k.many])
            }
        }),
{
    reveal(RowPool::fits);
    let back = if k.first + k.many < k.wide {
        seq![new, tail]
    } else {
        seq![new]
    };
    let all = means::all_in(back, w);
    reveal_with_fuel(behind, 3);
    assert(all[0] == new(w) && new(w).ty.shape[1] == k.many);
    if e >= k.many {
        assert(all.drop_first()[0] == tail(w));
        assert(seq![r, e].update(1, e - k.many) =~= seq![r, e - k.many]);
        assert(tail(w).ty.shape[1] > e - k.many ==> behind(
            all.drop_first(),
            1,
            c,
            seq![r, e - k.many],
        ) == (tail(w).at)(c, seq![r, e - k.many]));
    }
}

// ---------------------------------------------------------------- The store
/// The scatter's list on chip `c`: a row's place where its slot has one, else a negative number;
/// and the promise is true.
proof fn lemma_places_by(
    k: RowPool,
    rows: u64,
    (slots, ends, e): (HloMeaning, HloMeaning, Element),
    (w, c, live): (RunStart, int, int),
)
    requires
        numbered(k, rows) && k.asked(slots(w), w.chips, (c, live)),
        slots(w).ty.shape == seq![rows] && ends(w).ty == (Ty { element: e, shape: seq![rows] }),
        says_places(k, slots(w), ends(w), c),
        says_places_everywhere(k, slots(w), ends(w), w.chips),
    ensures
        all_differ_on_every_chip(places_by(ends, e, rows)(w), w.chips),
        places_by(ends, e, rows)(w).ty.shape == seq![rows],
        forall|r: int|
            0 <= r < rows ==> {
                let p = closed_place(slot_of(slots(w), c, r), k.block);
                (#[trigger] index_at(places_by(ends, e, rows)(w), c, r)) matches HloNum::Int(n)
                    && if p < 0 {
                    n < 0
                } else {
                    n == p
                }
            },
{
    reveal(numbered);
    let list = Ty { element: e, shape: seq![rows] };
    assert(0 < k.places) by {
        reveal(RowPool::fits);
    }
    lemma_ends_asked(k, (slots(w), ends(w)), (c, live));
    lemma_ends_asked_everywhere(k, (slots(w), ends(w)), w.chips);
    lemma_promise_is_true(ends, list, k.places, w);
    assert(places_by(ends, e, rows)(w).ty.shape == seq![rows]) by {
        reveal(select);
    }
    assert forall|r: int| 0 <= r < rows implies {
        let p = closed_place(slot_of(slots(w), c, r), k.block);
        (#[trigger] index_at(places_by(ends, e, rows)(w), c, r)) matches HloNum::Int(n) && if p
            < 0 {
            n < 0
        } else {
            n == p
        }
    } by {
        lemma_own_place(ends, list, k.places, w, (c, live_of(live, rows as int)), r);
        reveal(says_places);
        assert(index_at(ends(w), c, r) is Int);
    }
}

/// Element `i` of the pool and its number in the list of positions, whichever way the array is
/// reshaped.
proof fn lemma_two_shapes(
    k: RowPool,
    rows: u64,
    (w, c, i): (RunStart, int, HloIndex),
    (pool, list): (HloValue, HloValue),
)
    requires
        numbered(k, rows) && inside(k.t.shape, i),
        pool.ty == k.t && list.ty == by_position(k),
    ensures
        ({
            let there = seq![k.place(i), k.number(i)];
            &&& (ops::reshape(w, pool, by_position(k)).at)(c, there) == (pool.at)(c, i)
            &&& (ops::reshape(w, list, k.t).at)(c, i) == (list.at)(c, there)
        }),
{
    let (one, there) = (by_position(k), seq![k.place(i), k.number(i)]);
    assert(k.fits() && k.places <= u64::MAX && k.wide <= u64::MAX && !float_format(one.element))
        by {
        reveal(numbered);
    }
    lemma_place_in_pool(k, i);
    lemma_in_list(k, (k.place(i), k.number(i)));
    lemma_place_of(k.t.shape, i);
    assert(inside(one.shape, there)) by {
        reveal(inside);
        assert(there[0] < one.shape[0] && there[1] < one.shape[1]);
    }
    lemma_place_of(one.shape, there);
}

/// **One number of the pool behind the calls is the one that the store says.**
proof fn lemma_left(
    k: RowPool,
    rows: u64,
    a: RowArrays,
    (ends, e): (HloMeaning, Element),
    (w, c, live): (RunStart, int, int),
    i: HloIndex,
)
    requires
        numbered(k, rows) && typed_in(k, rows, a, w) && inside(k.t.shape, i),
        k.asked((a.slots)(w), w.chips, (c, live)),
        ends(w).ty == (Ty { element: e, shape: seq![rows] }),
        says_places(k, (a.slots)(w), ends(w), c),
        says_places_everywhere(k, (a.slots)(w), ends(w), w.chips),
    ensures
        row_left_at(k, rows, a, rows_by_calls(k, rows, a, (ends, e)), (w, c), i),
{
    let slots = (a.slots)(w);
    let (at, line) = (places_by(ends, e, rows), line_by(k, rows, a, places_by(ends, e, rows)));
    let (one, old) = (by_position(k), ops::reshape(w, (a.pool)(w), by_position(k)));
    let (p, x) = (k.place(i), k.number(i));
    let there = seq![p, x];
    assert(slots.ty.shape == seq![rows] && (a.pool)(w).ty == k.t) by {
        reveal(typed_in);
    }
    assert(k.fits() && !float_format(one.element)) by {
        reveal(numbered);
    }
    lemma_places_by(k, rows, (a.slots, ends, e), (w, c, live));
    lemma_place_in_pool(k, i);
    let put = ops::put_rows(w, old, at(w), line(w), one);
    let once = ops::put_rows_all_differ(w, old, at(w), line(w), one);
    assert(once.ty == one) by {
        reveal(put_rows_all_differ);
    }
    lemma_two_shapes(k, rows, (w, c, i), ((a.pool)(w), once));
    lemma_place_of(k.t.shape, i);
    assert((old.at)(c, there) == ((a.pool)(w).at)(c, i));
    // The pool's own shape again: the number that the list of positions has there.
    assert((rows_by_calls(k, rows, a, (ends, e))(w).at)(c, i) == (put.at)(c, there)) by {
        reveal(put_rows_all_differ);
        reveal(ops::put_rows);
    }
    assert(forall|r: int| 0 <= r < rows ==> (#[trigger] index_at(at(w), c, r)) is Int);
    assert forall|r: int| 0 <= r < rows implies (#[trigger] goes_to(at(w), c, r, p))
        == is_stored_at(k, slots, c, (r, p)) by {
        assert(index_at(at(w), c, r) is Int);
        lemma_places_apart(k, slots, (c, live), (r, r));
    }
    reveal(row_left_at);
    if exists|r: int| 0 <= r < rows && #[trigger] is_stored_at(k, slots, c, (r, p)) {
        let r = choose|r: int| 0 <= r < rows && #[trigger] is_stored_at(k, slots, c, (r, p));
        assert(goes_to(at(w), c, r, p));
        assert forall|v: int| #[trigger] goes_to(at(w), c, v, p) implies v == r by {
            assert(is_stored_at(k, slots, c, (v, p)));
            lemma_places_apart(k, slots, (c, live), (v, r));
        }
        lemma_put(w, old, at(w), line(w), c, there, r);
        assert(there.update(0, r) =~= seq![r, x]);
        lemma_line(k, rows, (a, at), (w, c), (r, p, x));
        assert forall|v: int|
            0 <= v < rows && #[trigger] is_stored_at(k, slots, c, (v, p)) implies v == r by {
            assert(goes_to(at(w), c, v, p));
        }
    } else {
        assert forall|v: int| !#[trigger] goes_to(at(w), c, v, p) by {
            if goes_to(at(w), c, v, p) {
                assert(is_stored_at(k, slots, c, (v, p)));
            }
        }
        lemma_put_elsewhere(w, old, at(w), line(w), c, there);
    }
}

/// **Of blocks of one position a list of slots is its own list of places.**
proof fn lemma_own_places_said(k: RowPool, slots: HloValue, (c, live): (int, int))
    requires
        k.block == 1 && slots_asked(slots, c, live, k.places * k.block),
    ensures
        says_places(k, slots, slots, c),
{
    reveal(slots_asked);
    reveal(slots_known);
    reveal(says_places);
}

/// **A store whose list names the places themselves.**
pub proof fn lemma_stored_at_their_slots(k: RowPool, rows: u64, a: RowArrays, e: Element)
    requires
        numbered(k, rows) && k.block == 1,
        forall|w: RunStart| #[trigger] typed_in(k, rows, a, w),
        forall|w: RunStart| (#[trigger] (a.slots)(w)).ty == (Ty { element: e, shape: seq![rows] }),
    ensures
        stores_rows(k, rows, a, rows_by_calls(k, rows, a, (a.slots, e))),
{
    assert forall|w: RunStart, c: int, live: int| #[trigger]
        k.asked((a.slots)(w), w.chips, (c, live)) implies says_places(
        k,
        (a.slots)(w),
        (a.slots)(w),
        c,
    ) && says_places_everywhere(k, (a.slots)(w), (a.slots)(w), w.chips) by {
        let slots = (a.slots)(w);
        lemma_own_places_said(k, slots, (c, live));
        reveal(says_places_everywhere);
        assert forall|d: int| 0 <= d < w.chips implies #[trigger] says_places(
            k,
            slots,
            slots,
            d,
        ) by {
            reveal(slots_asked_everywhere);
            assert(some_live_asked(slots, d, k.places * k.block));
            reveal(some_live_asked);
            let n = choose|n: int| #[trigger] slots_asked(slots, d, n, k.places * k.block);
            lemma_own_places_said(k, slots, (d, n));
        }
    }
    lemma_rows_by_calls(k, rows, a, (a.slots, e));
}

/// **What the calls make is the pool with the rows stored**, if the arrays have their types and
/// `ends` says the places, wherever the slots are as asked.
pub proof fn lemma_rows_by_calls(
    k: RowPool,
    rows: u64,
    a: RowArrays,
    (ends, e): (HloMeaning, Element),
)
    requires
        numbered(k, rows),
        forall|w: RunStart| #[trigger] typed_in(k, rows, a, w),
        forall|w: RunStart| (#[trigger] ends(w)).ty == (Ty { element: e, shape: seq![rows] }),
        forall|w: RunStart, c: int, live: int| #[trigger]
            k.asked((a.slots)(w), w.chips, (c, live)) ==> says_places(k, (a.slots)(w), ends(w), c)
                && says_places_everywhere(k, (a.slots)(w), ends(w), w.chips),
    ensures
        stores_rows(k, rows, a, rows_by_calls(k, rows, a, (ends, e))),
{
    reveal(stores_rows);
    assert forall|w: RunStart, c: int, live: int, i: HloIndex| #[trigger]
        k.asked((a.slots)(w), w.chips, (c, live)) && inside(
            k.t.shape,
            i,
        ) implies #[trigger] row_left_at(
        k,
        rows,
        a,
        rows_by_calls(k, rows, a, (ends, e)),
        (w, c),
        i,
    ) by {
        assert(typed_in(k, rows, a, w));
        lemma_left(k, rows, a, (ends, e), (w, c, live), i);
    }
}

} // verus!
