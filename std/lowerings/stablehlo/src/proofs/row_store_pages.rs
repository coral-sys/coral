//! **A step's rows stored by whole pages**: the pages that the rows go to are fetched into a small
//! pool, the rows are stored there, and the pages are put back. That is the store of the rows in
//! the pool itself (`lemma_pages_store_rows`), for pages of any number of places and any shape.
//!
//! Which pages are fetched, and where in the small pool each row goes, is said by two lists. What
//! they owe is `pages_say`, and no more:
//! - a fetched page is one of the pool, and no page is put back twice;
//! - a row with a place goes to the same place of a fetched page, and that page is its own; a row
//!   without one goes nowhere.
//!
//! So nothing is asked of the order of the rows, nor how many pages there are; an entry that names
//! no page brings something back from the pool, and it is put nowhere.
#[cfg(verus_keep_ghost)]
use super::{row_store::*, store::*};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops, ops::*, RunStart};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::proofs::array_places::lemma_place_of;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_fundamental_div_mod_converse,
        lemma_mod_bound, lemma_multiply_divide_lt,
    },
    mul::{
        lemma_mul_basics, lemma_mul_is_associative, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
        lemma_mul_strictly_positive,
    },
};
use vstd::prelude::*;

verus! {

/// The fetched pages: a pool like `k`'s of `fetched` pages.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn fetched_pool(k: RowPool, fetched: int, each: int) -> RowPool {
    RowPool {
        t: Ty { shape: k.t.shape.update(0, fetched as u64), ..k.t },
        places: fetched * each,
        ..k
    }
}

/// A page of the pool has `each` places, and every row its own.
#[verifier::opaque]
pub open spec fn in_pages(k: RowPool, fetched: int, each: int) -> bool {
    &&& k.fits() && k.block == 1 && !float_format(k.t.element) && k.t.shape.len() > 1
    &&& 0 < each && 0 < fetched <= u64::MAX && k.places == k.t.shape[0] * each
    &&& volume(k.t.shape.update(0, 1)) == each * k.wide
}

/// The lists of a store by pages.
pub ghost struct PageLists {
    /// Which page is fetched, for each entry of the small pool; below 0 for none.
    pub pages: HloMeaning,
    /// The same as the store that puts them back takes it, no two alike.
    pub back: HloMeaning,
    /// Where each row goes in the small pool; below 0 for nowhere.
    pub there: HloMeaning,
}

/// Entry `u` of the fetched pages is page `l`.
// verus-lint: allow(no-new-open-spec): the statement of the store, which its users unfold
pub open spec fn page_is(pages: HloValue, c: int, (u, l): (int, int)) -> bool {
    0 <= u < pages.ty.shape[0] && index_at(pages, c, u) == HloNum::Int(l)
}

/// A row at `there` of the small pool is at `slot` of the pool: the same place of the same page.
// verus-lint: allow(no-new-open-spec): the statement of the store, which its users unfold
pub open spec fn same_place(pages: HloValue, c: int, each: int, (slot, there): (int, int)) -> bool {
    if slot < 0 {
        there < 0
    } else {
        &&& 0 <= there < pages.ty.shape[0] * each
        &&& page_is(pages, c, (there / each, slot / each)) && there % each == slot % each
    }
}

/// **What the two lists owe**, on chip `c`: fetched pages are pages of the pool and go back where
/// they came from, and each row goes to its own place of its own page.
#[verifier::opaque]
pub open spec fn pages_say(
    (k, each): (RowPool, int),
    slots: HloValue,
    (pages, back, there): (HloValue, HloValue, HloValue),
    c: int,
) -> bool {
    &&& back.ty.shape == pages.ty.shape && there.ty.shape == slots.ty.shape
    &&& !float_format(there.ty.element) && range(there.ty.element).0 < 0
    &&& forall|u: int|
        #![trigger index_at(pages, c, u)]
        #![trigger index_at(back, c, u)]
        0 <= u < pages.ty.shape[0] ==> {
            &&& index_at(pages, c, u) matches HloNum::Int(l) && l < k.t.shape[0]
            &&& index_at(back, c, u) matches HloNum::Int(m) && if slot_of(pages, c, u) < 0 {
                m < 0
            } else {
                m == slot_of(pages, c, u)
            }
        }
    &&& forall|r: int|
        #![trigger index_at(slots, c, r)]
        #![trigger index_at(there, c, r)]
        0 <= r < slots.ty.shape[0] ==> index_at(there, c, r) is Int && same_place(
            pages,
            c,
            each,
            (slot_of(slots, c, r), slot_of(there, c, r)),
        )
}

// ---------------------------------------------------------------- Places and pages
/// The place of an index by its first number: that many whole entries, and its place in one.
proof fn lemma_flat_by_first(s: Seq<u64>, i: HloIndex)
    requires
        s.len() > 0 && i.len() == s.len(),
    ensures
        flat(s, i) == i[0] * volume(s.update(0, 1)) + flat(s.update(0, 1), i.update(0, 0)),
        volume(s) == s[0] * volume(s.update(0, 1)),
    decreases s.len(),
{
    let (one, i0) = (s.update(0, 1), i.update(0, 0));
    let (l, e) = (s.last() as int, i.last());
    if s.len() == 1 {
        assert(one.drop_last() =~= Seq::<u64>::empty() && s.drop_last() =~= Seq::<u64>::empty());
        assert(volume(one.drop_last()) == 1 && flat(one.drop_last(), i0.drop_last()) == 0);
        assert(volume(s.drop_last()) == 1 && flat(s.drop_last(), i.drop_last()) == 0);
        lemma_mul_basics(l);
        lemma_mul_basics(i[0]);
    } else {
        let (s0, j) = (s.drop_last(), i.drop_last());
        assert(one.drop_last() =~= s0.update(0, 1) && i0.drop_last() =~= j.update(0, 0));
        lemma_flat_by_first(s0, j);
        let (v, f) = (volume(s0.update(0, 1)), flat(s0.update(0, 1), j.update(0, 0)));
        lemma_mul_is_distributive_add_other_way(l, j[0] * v, f);
        lemma_mul_is_associative(j[0], v, l);
        lemma_mul_is_associative(s0[0] as int, v, l);
    }
}

/// The fetched pages fill their array, as the pool's do.
pub proof fn lemma_fetched_fits(k: RowPool, fetched: int, each: int)
    requires
        in_pages(k, fetched, each),
    ensures
        fetched_pool(k, fetched, each).fits(),
{
    reveal(in_pages);
    reveal(RowPool::fits);
    let s = k.t.shape.update(0, fetched as u64);
    lemma_flat_by_first(s, s.map_values(|x: u64| 0int));
    assert(s.update(0, 1) =~= k.t.shape.update(0, 1));
    lemma_mul_is_associative(fetched, each, k.wide);
    lemma_mul_strictly_positive(fetched, each);
}

/// Number `f` of page `l`: its place, and its number there.
proof fn lemma_number_of_page((l, f): (int, int), (each, wide): (int, int))
    requires
        0 <= l && 0 <= f < each * wide && 0 < wide && 0 < each,
    ensures
        (l * (each * wide) + f) / wide == l * each + f / wide,
        (l * (each * wide) + f) % wide == f % wide,
        0 <= f / wide < each,
{
    let (q, e) = (f / wide, f % wide);
    lemma_fundamental_div_mod(f, wide);
    lemma_mod_bound(f, wide);
    lemma_div_pos_is_pos(f, wide);
    lemma_mul_is_commutative(each, wide);
    lemma_multiply_divide_lt(f, wide, each);
    lemma_mul_is_commutative(wide, q);
    lemma_mul_is_associative(l, each, wide);
    lemma_mul_is_distributive_add_other_way(wide, l * each, q);
    lemma_fundamental_div_mod_converse(l * (each * wide) + f, wide, l * each + q, e);
}

/// An element of a pool of pages, by its page: the place, the number, and the same element of
/// another page of a pool with pages of the same shape.
proof fn lemma_in_its_page(k: RowPool, (fetched, each): (int, int), i: HloIndex, u: int)
    requires
        in_pages(k, fetched, each) && inside(k.t.shape, i) && 0 <= u < fetched,
    ensures
        ({
            let (small, j) = (fetched_pool(k, fetched, each), i.update(0, u));
            let q = k.place(i) % each;
            &&& 0 <= i[0] && 0 <= k.place(i) && k.place(i) / each == i[0] && k.place(i) == i[0]
                * each + q && 0 <= q < each
            &&& inside(small.t.shape, j) && small.number(j) == k.number(i)
            &&& small.place(j) == u * each + q && small.place(j) / each == u && small.place(j)
                % each == q
        }),
{
    reveal(in_pages);
    reveal(RowPool::fits);
    let (s, small) = (k.t.shape, fetched_pool(k, fetched, each));
    let (one, i0, j) = (s.update(0, 1), i.update(0, 0), i.update(0, u));
    assert(inside(one, i0) && inside(small.t.shape, j) && 0 <= i[0] && i.len() == s.len()) by {
        reveal(inside);
        assert(0 <= i[0] < s[0]);
        assert forall|d: int| 0 <= d < i0.len() implies 0 <= #[trigger] i0[d] < one[d] by {
            assert(0 <= i[d] < s[d]);
        }
        assert forall|d: int| 0 <= d < j.len() implies 0 <= #[trigger] j[d] < small.t.shape[d] by {
            assert(0 <= i[d] < s[d]);
        }
    }
    let f = flat(one, i0);
    lemma_place_of(one, i0);
    assert(small.t.shape.update(0, 1) =~= one);
    assert(j.update(0, 0) =~= i0);
    lemma_flat_by_first(s, i);
    lemma_flat_by_first(small.t.shape, j);
    lemma_mul_nonnegative(i[0], each);
    lemma_number_of_page((i[0], f), (each, k.wide));
    lemma_number_of_page((u, f), (each, k.wide));
    lemma_fundamental_div_mod_converse(k.place(i), each, i[0], f / k.wide);
    lemma_fundamental_div_mod_converse(small.place(j), each, u, f / k.wide);
}

/// A row is stored at a place of a pool where it is the row's number.
pub(crate) proof fn lemma_stored_by_number(k: RowPool, slots: HloValue, c: int, (r, p): (int, int))
    requires
        k.block == 1 && 0 <= p && index_at(slots, c, r) is Int,
    ensures
        is_stored_at(k, slots, c, (r, p)) == (slot_of(slots, c, r) == p),
{
    let s = slot_of(slots, c, r);
    if s >= 0 {
        lemma_fundamental_div_mod(s, 1);
        lemma_mod_bound(s, 1);
    }
}

// ---------------------------------------------------------------- The small pool's store
/// **The rows' places in the small pool are slots as a store asks them.**
proof fn lemma_there_asked(
    (k, fetched, each): (RowPool, int, int),
    (slots, pages, back, there): (HloValue, HloValue, HloValue, HloValue),
    (c, live): (int, int),
)
    requires
        in_pages(k, fetched, each) && pages.ty.shape == seq![fetched as u64],
        pages_say((k, each), slots, (pages, back, there), c),
        slots_asked(slots, c, live, k.places),
    ensures
        slots_asked(there, c, slots.ty.shape[0] as int, fetched * each),
{
    reveal(in_pages);
    reveal(pages_say);
    reveal(RowPool::fits);
    let (rows, places) = (slots.ty.shape[0] as int, fetched * each);
    lemma_all_slots(slots, c, live, k.places);
    reveal(slots_right);
    assert forall|r: int| 0 <= r < rows implies (#[trigger] index_at(there, c, r)) is Int
        && slot_of(there, c, r) < places by {
        assert(same_place(pages, c, each, (slot_of(slots, c, r), slot_of(there, c, r))));
        lemma_mul_nonnegative(fetched, each);
    }
    assert(slots_known(there, c)) by {
        reveal(slots_known);
    }
    assert(slots_in_pool(there, c, rows, places)) by {
        reveal(slots_in_pool);
        assert forall|r: int| 0 <= r < rows && 0 <= #[trigger] slot_of(there, c, r) implies slot_of(
            there,
            c,
            r,
        ) < places by {
            assert(index_at(there, c, r) is Int);
        }
    }
    assert(slots_apart(there, c, rows)) by {
        reveal(slots_apart);
        assert forall|r: int, q: int|
            0 <= r < q < rows && 0 <= #[trigger] slot_of(there, c, r) implies slot_of(there, c, r)
            != #[trigger] slot_of(there, c, q) by {
            assert(index_at(there, c, r) is Int && index_at(there, c, q) is Int);
            assert(index_at(slots, c, r) is Int && index_at(slots, c, q) is Int);
            let (s, x) = (slot_of(slots, c, r), slot_of(slots, c, q));
            if slot_of(there, c, r) == slot_of(there, c, q) {
                // One place of one page, so one slot, which two rows have not.
                lemma_fundamental_div_mod(s, each);
                lemma_fundamental_div_mod(x, each);
                assert(s == x && index_at(slots, c, r) == index_at(slots, c, q));
            }
        }
    }
    assert(none_past(there, c, rows)) by {
        reveal(none_past);
    }
    reveal(slots_asked);
}

// ---------------------------------------------------------------- The store
/// The fetched pages, as the text takes them.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn fetched_by(
    k: RowPool,
    fetched: int,
    (pool, pages): (HloMeaning, HloMeaning),
) -> HloMeaning {
    means::take_rows(pool, pages, Ty { shape: k.t.shape.update(0, fetched as u64), ..k.t })
}

/// What holds of the two lists in one run, for what chip `c` is left with.
// verus-lint: allow(no-new-open-spec): the shared premise of the lemmas below
pub open spec fn lists_hold(
    (k, fetched, each): (RowPool, int, int),
    (a, l): (RowArrays, PageLists),
    rows: u64,
    (w, c): (RunStart, int),
) -> bool {
    let lists = ((l.pages)(w), (l.back)(w), (l.there)(w));
    &&& (a.pool)(w).ty == k.t && (a.slots)(w).ty.shape == seq![rows]
    &&& (l.pages)(w).ty.shape == seq![fetched as u64]
    &&& all_differ_on_every_chip((l.back)(w), w.chips) && all_differ((l.back)(w), c)
    &&& pages_say((k, each), (a.slots)(w), lists, c)
    &&& forall|d: int| 0 <= d < w.chips ==> #[trigger] pages_say((k, each), (a.slots)(w), lists, d)
}

/// One element of the pool behind the store by pages.
proof fn lemma_page_left(
    (k, fetched, each): (RowPool, int, int),
    rows: u64,
    (a, l, filled): (RowArrays, PageLists, HloMeaning),
    (w, c, live): (RunStart, int, int),
    i: HloIndex,
)
    requires
        in_pages(k, fetched, each) && lists_hold((k, fetched, each), (a, l), rows, (w, c)),
        k.asked((a.slots)(w), w.chips, (c, live)) && inside(k.t.shape, i),
        stores_rows(
            fetched_pool(k, fetched, each),
            rows,
            RowArrays {
                pool: fetched_by(k, fetched, (a.pool, l.pages)),
                slots: l.there,
                new: a.new,
            },
            filled,
        ),
    ensures
        row_left_at(k, rows, a, means::put_rows_all_differ(a.pool, l.back, filled, k.t), (w, c), i),
{
    let small = fetched_pool(k, fetched, each);
    let b = RowArrays {
        pool: fetched_by(k, fetched, (a.pool, l.pages)),
        slots: l.there,
        new: a.new,
    };
    let (slots, pages, back, there) = ((a.slots)(w), (l.pages)(w), (l.back)(w), (l.there)(w));
    let (pool, page, p, e) = ((a.pool)(w), i[0], k.place(i), k.number(i));
    let out = means::put_rows_all_differ(a.pool, l.back, filled, k.t);
    assert(k.block == 1 && !float_format(k.t.element) && 0 < each && 0 < fetched <= u64::MAX
        && k.fits() && k.t.shape.len() > 1) by {
        reveal(in_pages);
    }
    lemma_mul_basics(k.places);
    lemma_in_its_page(k, (fetched, each), i, 0);
    assert((out(w).at)(c, i) == (ops::put_rows(w, pool, back, filled(w), pool.ty).at)(c, i)) by {
        reveal(put_rows_all_differ);
    }
    assert(back.ty.shape[0] == fetched && forall|u: int|
        0 <= u < fetched ==> (#[trigger] index_at(back, c, u)) is Int && (index_at(back, c, u)
            == HloNum::Int(page) <==> page_is(pages, c, (u, page)))) by {
        reveal(pages_say);
        reveal(inside);
        assert(0 <= i[0]);
    }
    assert forall|r: int| 0 <= r < rows implies #[trigger] is_stored_at(k, slots, c, (r, p)) == (
    slot_of(slots, c, r) == p) && index_at(slots, c, r) is Int by {
        lemma_places_apart(k, slots, (c, live), (r, r));
        lemma_stored_by_number(k, slots, c, (r, p));
    }
    if exists|u: int| #[trigger] page_is(pages, c, (u, page)) {
        let u = choose|u: int| #[trigger] page_is(pages, c, (u, page));
        let j = i.update(0, u);
        lemma_in_its_page(k, (fetched, each), i, u);
        assert(goes_to(back, c, u, i[0]));
        assert forall|v: int| #[trigger] goes_to(back, c, v, i[0]) implies v == u by {
            lemma_back_once(back, c, (u, v));
        }
        lemma_put(w, pool, back, filled(w), c, i, u);
        lemma_fetched_once((k, each), slots, (pages, back, there), c);
        lemma_small_left((k, fetched, each), rows, (a, l, filled), (w, c, live), (i, u));
    } else {
        assert forall|v: int| !#[trigger] goes_to(back, c, v, i[0]) by {
            if goes_to(back, c, v, i[0]) {
                assert(page_is(pages, c, (v, page)));
            }
        }
        lemma_put_elsewhere(w, pool, back, filled(w), c, i);
        // A row stored here would have its page among the fetched ones.
        assert forall|r: int| 0 <= r < rows implies !#[trigger] is_stored_at(
            k,
            slots,
            c,
            (r, p),
        ) by {
            if is_stored_at(k, slots, c, (r, p)) {
                reveal(pages_say);
                assert(index_at(slots, c, r) is Int);
                let n = slot_of(there, c, r);
                assert(same_place(pages, c, each, (p, n)));
                assert(page_is(pages, c, (n / each, page)));
            }
        }
        reveal(row_left_at);
    }
}

/// No page goes back twice.
proof fn lemma_back_once(back: HloValue, c: int, (u, v): (int, int))
    requires
        all_differ(back, c),
        0 <= u < back.ty.shape[0] && 0 <= v < back.ty.shape[0],
        index_at(back, c, u) == index_at(back, c, v),
    ensures
        u == v,
{
    reveal(all_differ);
    if u < v {
        assert(index_at(back, c, u) != index_at(back, c, v));
    } else if v < u {
        assert(index_at(back, c, v) != index_at(back, c, u));
    }
}

/// Nor is one fetched twice, of those that are pages of the pool.
proof fn lemma_fetched_once(
    (k, each): (RowPool, int),
    slots: HloValue,
    (pages, back, there): (HloValue, HloValue, HloValue),
    c: int,
)
    requires
        pages_say((k, each), slots, (pages, back, there), c) && all_differ(back, c),
    ensures
        pages_once(pages, c),
{
    reveal(pages_say);
    reveal(pages_once);
    assert forall|u: int, v: int, l: int|
        0 <= l && #[trigger] page_is(pages, c, (u, l)) && #[trigger] page_is(
            pages,
            c,
            (v, l),
        ) implies u == v by {
        assert(index_at(back, c, u) == HloNum::Int(l) && index_at(back, c, v) == HloNum::Int(l));
        lemma_back_once(back, c, (u, v));
    }
}

/// The element as its fetched page has it: the row's number if one is stored there, else the
/// pool's own.
proof fn lemma_small_left(
    (k, fetched, each): (RowPool, int, int),
    rows: u64,
    (a, l, filled): (RowArrays, PageLists, HloMeaning),
    (w, c, live): (RunStart, int, int),
    (i, u): (HloIndex, int),
)
    requires
        in_pages(k, fetched, each) && lists_hold((k, fetched, each), (a, l), rows, (w, c)),
        k.asked((a.slots)(w), w.chips, (c, live)) && inside(k.t.shape, i),
        page_is((l.pages)(w), c, (u, i[0])) && pages_once((l.pages)(w), c),
        (means::put_rows_all_differ(a.pool, l.back, filled, k.t)(w).at)(c, i) == (filled(w).at)(
            c,
            i.update(0, u),
        ),
        stores_rows(
            fetched_pool(k, fetched, each),
            rows,
            RowArrays {
                pool: fetched_by(k, fetched, (a.pool, l.pages)),
                slots: l.there,
                new: a.new,
            },
            filled,
        ),
    ensures
        row_left_at(k, rows, a, means::put_rows_all_differ(a.pool, l.back, filled, k.t), (w, c), i),
{
    let small = fetched_pool(k, fetched, each);
    let b = RowArrays {
        pool: fetched_by(k, fetched, (a.pool, l.pages)),
        slots: l.there,
        new: a.new,
    };
    let (slots, pages, back, there) = ((a.slots)(w), (l.pages)(w), (l.back)(w), (l.there)(w));
    let (j, p, q) = (i.update(0, u), k.place(i), k.place(i) % each);
    assert(k.block == 1 && !float_format(k.t.element) && 0 < each && 0 < fetched <= u64::MAX
        && k.fits() && k.t.shape.len() > 1) by {
        reveal(in_pages);
    }
    lemma_mul_basics(k.places);
    lemma_mul_basics(small.places);
    lemma_in_its_page(k, (fetched, each), i, u);
    lemma_there_asked((k, fetched, each), (slots, pages, back, there), (c, live));
    assert(slots_asked_everywhere(there, w.chips, fetched * each)) by {
        reveal(slots_asked_everywhere);
        reveal(some_live_asked);
        assert forall|d: int| 0 <= d < w.chips implies #[trigger] some_live_asked(
            there,
            d,
            fetched * each,
        ) by {
            assert(some_live_asked(slots, d, k.places * k.block));
            let n = choose|n: int| #[trigger] slots_asked(slots, d, n, k.places * k.block);
            assert(pages_say((k, each), slots, (pages, back, there), d));
            lemma_there_asked((k, fetched, each), (slots, pages, back, there), (d, n));
        }
    }
    assert(small.asked((b.slots)(w), w.chips, (c, rows as int)));
    assert(row_left_at(small, rows, b, filled, (w, c), j)) by {
        reveal(stores_rows);
    }
    // What was fetched there is the pool's own.
    assert(((b.pool)(w).at)(c, j) == ((a.pool)(w).at)(c, i)) by {
        reveal(inside);
        assert(0 <= i[0] < k.t.shape[0]);
        assert(j.take(1) =~= seq![u]);
        assert(seq![i[0]] + j.skip(1) =~= i);
    }
    // A row is there just where it is here.
    assert forall|r: int| 0 <= r < rows implies #[trigger] is_stored_at(k, slots, c, (r, p))
        == is_stored_at(small, there, c, (r, small.place(j))) by {
        lemma_one_row((k, fetched, each), (slots, pages, back, there), (c, live), (r, p, u));
    }
    assert forall|r: int| 0 <= r < rows implies #[trigger] is_stored_at(
        small,
        there,
        c,
        (r, small.place(j)),
    ) == is_stored_at(k, slots, c, (r, p)) by {
        lemma_one_row((k, fetched, each), (slots, pages, back, there), (c, live), (r, p, u));
    }
    reveal(row_left_at);
}

/// Row `r` is stored at place `p` of the pool just where it is at the same place of the fetched
/// page that `p` is on.
proof fn lemma_one_row(
    (k, fetched, each): (RowPool, int, int),
    (slots, pages, back, there): (HloValue, HloValue, HloValue, HloValue),
    (c, live): (int, int),
    (r, p, u): (int, int, int),
)
    requires
        in_pages(k, fetched, each) && pages.ty.shape == seq![fetched as u64],
        pages_say((k, each), slots, (pages, back, there), c),
        slots_asked(slots, c, live, k.places * k.block),
        0 <= r < slots.ty.shape[0] && 0 <= p && page_is(pages, c, (u, p / each)),
        pages_once(pages, c),
    ensures
        is_stored_at(k, slots, c, (r, p)) == is_stored_at(
            fetched_pool(k, fetched, each),
            there,
            c,
            (r, u * each + p % each),
        ),
{
    reveal(in_pages);
    let small = fetched_pool(k, fetched, each);
    lemma_places_apart(k, slots, (c, live), (r, r));
    let (s, n) = (slot_of(slots, c, r), slot_of(there, c, r));
    assert(index_at(there, c, r) is Int && same_place(pages, c, each, (s, n))) by {
        reveal(pages_say);
        assert(index_at(slots, c, r) is Int);
    }
    lemma_mod_bound(p, each);
    lemma_div_pos_is_pos(p, each);
    lemma_mul_nonnegative(u, each);
    lemma_stored_by_number(k, slots, c, (r, p));
    lemma_stored_by_number(small, there, c, (r, u * each + p % each));
    if s >= 0 {
        lemma_fundamental_div_mod(s, each);
        lemma_fundamental_div_mod(n, each);
        lemma_fundamental_div_mod(p, each);
        lemma_mul_is_commutative(each, n / each);
        if s == p {
            assert(page_is(pages, c, (n / each, p / each)));
            reveal(pages_once);
            assert(n / each == u);
        }
        if n == u * each + p % each {
            lemma_fundamental_div_mod_converse(n, each, u, p % each);
            assert(page_is(pages, c, (u, s / each)));
        }
    }
}

/// No page is fetched twice, of those that are pages.
#[verifier::opaque]
pub open spec fn pages_once(pages: HloValue, c: int) -> bool {
    forall|u: int, v: int, l: int|
        0 <= l && #[trigger] page_is(pages, c, (u, l)) && #[trigger] page_is(pages, c, (v, l)) ==> u
            == v
}

/// **Pages fetched, changed by a store of the rows there, and put back, are the pool with the rows
/// stored.** `filled` is any store of the rows into the fetched pages.
pub proof fn lemma_pages_store_rows(
    (k, fetched, each): (RowPool, int, int),
    rows: u64,
    (a, l, filled): (RowArrays, PageLists, HloMeaning),
)
    requires
        in_pages(k, fetched, each),
        stores_rows(
            fetched_pool(k, fetched, each),
            rows,
            RowArrays {
                pool: fetched_by(k, fetched, (a.pool, l.pages)),
                slots: l.there,
                new: a.new,
            },
            filled,
        ),
        forall|w: RunStart, c: int, live: int| #[trigger]
            k.asked((a.slots)(w), w.chips, (c, live)) ==> lists_hold(
                (k, fetched, each),
                (a, l),
                rows,
                (w, c),
            ),
    ensures
        stores_rows(k, rows, a, means::put_rows_all_differ(a.pool, l.back, filled, k.t)),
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
        means::put_rows_all_differ(a.pool, l.back, filled, k.t),
        (w, c),
        i,
    ) by {
        lemma_page_left((k, fetched, each), rows, (a, l, filled), (w, c, live), i);
    }
}

} // verus!
