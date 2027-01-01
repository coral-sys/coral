//! **A step's rows stored into a pool whose page is one line, as it lies**
//! (`crate::emit::lying_rows`): DeepSeek-V4's small stores, a few numbers a place. The pages that
//! the rows go to are fetched, filled and put back ([`super::row_store_pages`]), and here it is
//! shown that the text's lists are as that asks (`lemma_lists_hold`).
//!
//! The list of pages has a place for every row: row `r`'s page if `r` is the first row that goes
//! there, else -1. So no page is there twice, each row's page is there, at the number of the first
//! row that goes to it, and nothing is asked of how many pages a step touches.
//!
//! Where a place is a whole page, nothing of a page stays and none is fetched
//! (`lemma_whole_pages`).
#[cfg(verus_keep_ghost)]
use super::{
    array_places::{lemma_index_of, lemma_place_of},
    greedy::{lemma_folded_first, lemma_row_folded},
    latent_store::each,
    row_store::*,
    row_store_calls::*,
    row_store_pages::*,
    rows::cell,
    store::*,
    store_once::{lemma_own_place, lemma_promise_is_true, own_places},
};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Fold, Order, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_fundamental_div_mod_converse,
        lemma_mod_bound, lemma_multiply_divide_lt,
    },
    mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
    },
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the calls make
/// The sizes of a store by lines that are pages.
pub ghost struct LyingSizes {
    /// The rows of the step.
    pub rows: u64,
    /// The places of a page.
    pub per: u64,
}

impl LyingSizes {
    /// An integer a row.
    // verus-lint: allow(no-new-open-spec): a type of the calls, which their proofs unfold
    pub open spec fn list(self) -> Ty {
        Ty { element: Element::I32, shape: seq![self.rows] }
    }

    /// A truth a row.
    // verus-lint: allow(no-new-open-spec): a type of the calls, which their proofs unfold
    pub open spec fn flags(self) -> Ty {
        Ty { element: Element::Bool, shape: seq![self.rows] }
    }

    /// One thing for each two rows.
    // verus-lint: allow(no-new-open-spec): a type of the calls, which their proofs unfold
    pub open spec fn square(self, element: Element) -> Ty {
        Ty { element, shape: seq![self.rows, self.rows] }
    }

    /// The same number for each row.
    // verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
    pub open spec fn size(self) -> HloMeaning {
        each(self.per as i64, self.list())
    }
}

/// Whether a row has a place.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn stored_by(s: LyingSizes, at: HloMeaning) -> HloMeaning {
    means::compare(Order::Ge, at, each(0i64, s.list()), s.flags())
}

/// Its page, or -1.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn page_by(s: LyingSizes, at: HloMeaning) -> HloMeaning {
    means::select(
        stored_by(s, at),
        means::binary(BinaryOperation::Divide, at, s.size(), s.list()),
        each(-1i64, s.list()),
        s.list(),
    )
}

/// For each two rows the second one's number where both have one page, else the number of rows.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn who_by(s: LyingSizes, at: HloMeaning) -> HloMeaning {
    let t = s.square(Element::I32);
    means::select(
        means::compare(
            Order::Eq,
            means::broadcast(seq![0usize], page_by(s, at), t),
            means::broadcast(seq![1usize], page_by(s, at), t),
            s.square(Element::Bool),
        ),
        means::iota(1, t),
        each(s.rows as i64, t),
        t,
    )
}

/// The first row with the row's page.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn first_by(s: LyingSizes, at: HloMeaning) -> HloMeaning {
    means::reduce(Fold::Minimum, seq![1usize], who_by(s, at), s.list())
}

/// Whether a row has a place and is the first that goes to its page.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn begins_by(s: LyingSizes, at: HloMeaning) -> HloMeaning {
    means::binary(
        BinaryOperation::And,
        stored_by(s, at),
        means::compare(Order::Eq, first_by(s, at), means::iota(0, s.list()), s.flags()),
        s.flags(),
    )
}

/// The pages that are fetched: a row's, if it is the first that goes there, else -1.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn pages_by(s: LyingSizes, at: HloMeaning) -> HloMeaning {
    means::select(begins_by(s, at), page_by(s, at), each(-1i64, s.list()), s.list())
}

/// Where a row goes in the fetched pages, or -1.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn there_by(s: LyingSizes, at: HloMeaning) -> HloMeaning {
    let list = s.list();
    means::select(
        stored_by(s, at),
        means::binary(
            BinaryOperation::Add,
            means::binary(BinaryOperation::Multiply, first_by(s, at), s.size(), list),
            means::binary(
                BinaryOperation::Subtract,
                at,
                means::binary(BinaryOperation::Multiply, page_by(s, at), s.size(), list),
                list,
            ),
            list,
        ),
        each(-1i64, list),
        list,
    )
}

/// The three lists of the store.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn lists_by(s: LyingSizes, at: HloMeaning) -> PageLists {
    PageLists {
        pages: pages_by(s, at),
        back: own_places(pages_by(s, at), s.rows),
        there: there_by(s, at),
    }
}

// ---------------------------------------------------------------- One row of the lists
/// On this chip each row has a place below `places` or -1, and an i32 has every number that the
/// calls make of them.
#[verifier::opaque]
pub open spec fn places_known(
    (s, places): (LyingSizes, int),
    at: HloMeaning,
    (w, c): (RunStart, int),
) -> bool {
    &&& 0 < s.rows <= i32::MAX && 0 < s.per && s.rows * s.per <= i32::MAX && places <= i32::MAX
    &&& s.per <= i32::MAX && at(w).ty == s.list()
    &&& forall|r: int|
        0 <= r < s.rows ==> (#[trigger] index_at(at(w), c, r)) is Int && -1 <= slot_of(at(w), c, r)
            < places
}

/// The page of place `n`, and -1 for none.
// verus-lint: allow(no-new-open-spec): the shared words of the lemmas below
pub open spec fn page_no(n: int, per: int) -> int {
    if n < 0 {
        -1
    } else {
        n / per
    }
}

/// The page of row `r`.
// verus-lint: allow(no-new-open-spec): the shared words of the lemmas below
pub open spec fn page_of(s: LyingSizes, at: HloValue, c: int, r: int) -> int {
    page_no(slot_of(at, c, r), s.per as int)
}

/// Row `t` is the first with row `r`'s page.
#[verifier::opaque]
pub open spec fn is_first_there(s: LyingSizes, at: HloValue, c: int, (r, t): (int, int)) -> bool {
    &&& 0 <= t <= r && page_of(s, at, c, t) == page_of(s, at, c, r)
    &&& forall|k: int| 0 <= k < t ==> #[trigger] page_of(s, at, c, k) != page_of(s, at, c, r)
}

/// A place's page, and its number there.
proof fn lemma_page_no(n: int, per: int)
    requires
        0 <= n && 0 < per,
    ensures
        0 <= n / per <= n && (n / per) * per + n % per == n && 0 <= n % per < per,
{
    let q = n / per;
    lemma_div_pos_is_pos(n, per);
    lemma_fundamental_div_mod(n, per);
    lemma_mod_bound(n, per);
    lemma_mul_is_commutative(per, q);
    lemma_mul_inequality(1, per, q);
    lemma_mul_is_commutative(1, q);
    lemma_mul_is_commutative(per, q);
    lemma_mul_basics(q);
}

/// Whether the row has a place, and its page.
proof fn lemma_page((s, places): (LyingSizes, int), at: HloMeaning, (w, c): (RunStart, int), r: int)
    requires
        places_known((s, places), at, (w, c)) && 0 <= r < s.rows,
    ensures
        ({
            let n = slot_of(at(w), c, r);
            &&& index_at(at(w), c, r) == HloNum::Int(n) && -1 <= n < places
            &&& index_at(stored_by(s, at)(w), c, r) == truth(n >= 0)
            &&& index_at(page_by(s, at)(w), c, r) == HloNum::Int(page_of(s, at(w), c, r))
            &&& -1 <= page_of(s, at(w), c, r) <= i32::MAX
        }),
{
    reveal(places_known);
    let (n, per) = (slot_of(at(w), c, r), s.per as int);
    assert(index_at(at(w), c, r) is Int);
    if n >= 0 {
        lemma_page_no(n, per);
    }
    reveal(number);
    reveal(compared);
    assert(index_at(stored_by(s, at)(w), c, r) == truth(n >= 0));
    assert(index_at(s.size()(w), c, r) == HloNum::Int(per));
    reveal(select);
    reveal(two);
    reveal(two_integers);
}

/// The least row of which something is so, if it is so of row `r`.
proof fn lemma_least(p: spec_fn(int) -> bool, r: int) -> (t: int)
    requires
        0 <= r && p(r),
    ensures
        0 <= t <= r && p(t),
        forall|k: int| 0 <= k < t ==> !#[trigger] p(k),
    decreases r,
{
    if exists|k: int| 0 <= k < r && #[trigger] p(k) {
        let k = choose|k: int| 0 <= k < r && #[trigger] p(k);
        lemma_least(p, k)
    } else {
        r
    }
}

/// What the square compare has for two rows.
proof fn lemma_who(
    (s, places): (LyingSizes, int),
    at: HloMeaning,
    (w, c): (RunStart, int),
    (r, k): (int, int),
)
    requires
        places_known((s, places), at, (w, c)) && 0 <= r < s.rows && 0 <= k < s.rows,
    ensures
        cell(who_by(s, at)(w), c, r, k) == HloNum::Int(
            if page_of(s, at(w), c, r) == page_of(s, at(w), c, k) {
                k
            } else {
                s.rows as int
            },
        ),
{
    lemma_page((s, places), at, (w, c), r);
    lemma_page((s, places), at, (w, c), k);
    reveal(places_known);
    let i = seq![r, k];
    assert(Seq::new(1, |j: int| i[seq![0usize][j] as int]) =~= seq![r]);
    assert(Seq::new(1, |j: int| i[seq![1usize][j] as int]) =~= seq![k]);
    assert(i[1] == k);
    reveal(select);
    reveal(compared);
    reveal(converted);
    reveal(number);
}

/// **The first row that goes to a row's page.**
proof fn lemma_first(
    (s, places): (LyingSizes, int),
    at: HloMeaning,
    (w, c): (RunStart, int),
    r: int,
) -> (t: int)
    requires
        places_known((s, places), at, (w, c)) && 0 <= r < s.rows,
    ensures
        is_first_there(s, at(w), c, (r, t)),
        index_at(first_by(s, at)(w), c, r) == HloNum::Int(t),
{
    let (x, own, rows) = (who_by(s, at), page_of(s, at(w), c, r), s.rows as int);
    let p = |k: int| page_of(s, at(w), c, k) == own;
    let g = |k: int| cell(x(w), c, r, k);
    assert(p(r));
    let t = lemma_least(p, r);
    assert(is_first_there(s, at(w), c, (r, t))) by {
        reveal(is_first_there);
        assert(p(t));
        assert forall|k: int| 0 <= k < t implies #[trigger] page_of(s, at(w), c, k) != own by {
            assert(!p(k));
        }
    }
    assert forall|k: int| 0 <= k < rows implies #[trigger] g(k) == HloNum::Int(
        if page_of(s, at(w), c, k) == own {
            k
        } else {
            rows
        },
    ) by {
        lemma_who((s, places), at, (w, c), (r, k));
    }
    assert(g(t) == HloNum::Int(t)) by {
        assert(p(t));
    }
    assert forall|k: int| 0 <= k < t implies #[trigger] g(k) == HloNum::Int(rows) by {
        assert(!p(k));
    }
    lemma_folded_first(g, t, rows, rows);
    assert(x(w).ty == s.square(Element::I32)) by {
        reveal(select);
    }
    lemma_row_folded(Fold::Minimum, x, s.list(), (s.rows, s.rows), w, (c, r));
    t
}

/// Whether the row is the first that goes to its page.
proof fn lemma_begins(
    (s, places): (LyingSizes, int),
    at: HloMeaning,
    (w, c): (RunStart, int),
    (r, t): (int, int),
)
    requires
        places_known((s, places), at, (w, c)) && 0 <= r < s.rows,
        index_at(first_by(s, at)(w), c, r) == HloNum::Int(t),
    ensures
        index_at(begins_by(s, at)(w), c, r) == truth(slot_of(at(w), c, r) >= 0 && t == r),
{
    lemma_page((s, places), at, (w, c), r);
    reveal(places_known);
    let first = means::compare(Order::Eq, first_by(s, at), means::iota(0, s.list()), s.flags());
    assert(index_at(first(w), c, r) == truth(t == r)) by {
        assert(seq![r][0] == r);
        reveal(compared);
        reveal(converted);
    }
    assert(1u64 & 1u64 == 1 && 1u64 & 0u64 == 0 && 0u64 & 1u64 == 0 && 0u64 & 0u64 == 0)
        by (bit_vector);
    reveal(two);
    reveal(two_integers);
}

/// Where a row with a place goes: in an i32, and by its page and its number there.
proof fn lemma_goes((s, places): (LyingSizes, int), n: int, t: int)
    requires
        0 <= n < places <= i32::MAX && 0 <= t < s.rows && 0 < s.per,
        s.rows * s.per <= i32::MAX,
    ensures
        ({
            let (per, m) = (s.per as int, n - (n / s.per as int) * s.per as int);
            &&& 0 <= (n / per) * per <= n && m == n % per && 0 <= t * per <= i32::MAX
            &&& 0 <= t * per + m < s.rows * per
            &&& (t * per + m) / per == t && (t * per + m) % per == n % per
        }),
{
    let per = s.per as int;
    lemma_page_no(n, per);
    lemma_mul_nonnegative(n / per, per);
    lemma_mul_nonnegative(t, per);
    lemma_mul_inequality(t + 1, s.rows as int, per);
    lemma_mul_is_distributive_add_other_way(per, t, 1);
    lemma_mul_basics(per);
    lemma_fundamental_div_mod_converse(t * per + n % per, per, t, n % per);
}

/// **What the lists say of one row.**
proof fn lemma_one_row_said(
    (s, places): (LyingSizes, int),
    at: HloMeaning,
    (w, c): (RunStart, int),
    r: int,
) -> (t: int)
    requires
        places_known((s, places), at, (w, c)) && 0 <= r < s.rows,
    ensures
        is_first_there(s, at(w), c, (r, t)),
        ({
            let (n, per) = (slot_of(at(w), c, r), s.per as int);
            &&& -1 <= n < places
            &&& index_at(pages_by(s, at)(w), c, r) == HloNum::Int(
                if n >= 0 && t == r {
                    n / per
                } else {
                    -1
                },
            )
            &&& index_at(there_by(s, at)(w), c, r) == HloNum::Int(
                if n >= 0 {
                    t * per + n % per
                } else {
                    -1
                },
            )
            &&& n >= 0 ==> 0 <= t * per + n % per < s.rows * per && (t * per + n % per) / per == t
                && (t * per + n % per) % per == n % per
        }),
{
    let t = lemma_first((s, places), at, (w, c), r);
    lemma_page((s, places), at, (w, c), r);
    lemma_begins((s, places), at, (w, c), (r, t));
    reveal(places_known);
    let (n, per) = (slot_of(at(w), c, r), s.per as int);
    assert(0 <= t < s.rows) by {
        reveal(is_first_there);
    }
    if n >= 0 {
        lemma_goes((s, places), n, t);
    }
    assert(index_at(s.size()(w), c, r) == HloNum::Int(per) && index_at(
        each(-1i64, s.list())(w),
        c,
        r,
    ) == HloNum::Int(-1)) by {
        reveal(number);
    }
    assert(index_at(pages_by(s, at)(w), c, r) == HloNum::Int(
        if n >= 0 && t == r {
            n / per
        } else {
            -1
        },
    )) by {
        reveal(select);
    }
    lemma_there((s, places), at, (w, c), (r, t));
    t
}

/// Where the row goes in the fetched pages.
proof fn lemma_there(
    (s, places): (LyingSizes, int),
    at: HloMeaning,
    (w, c): (RunStart, int),
    (r, t): (int, int),
)
    requires
        places_known((s, places), at, (w, c)) && 0 <= r < s.rows && 0 <= t < s.rows,
        index_at(first_by(s, at)(w), c, r) == HloNum::Int(t),
    ensures
        ({
            let (n, per) = (slot_of(at(w), c, r), s.per as int);
            index_at(there_by(s, at)(w), c, r) == HloNum::Int(
                if n >= 0 {
                    t * per + n % per
                } else {
                    -1
                },
            )
        }),
{
    lemma_page((s, places), at, (w, c), r);
    reveal(places_known);
    let (n, per, list) = (slot_of(at(w), c, r), s.per as int, s.list());
    let front = means::binary(BinaryOperation::Multiply, page_by(s, at), s.size(), list);
    let inner = means::binary(BinaryOperation::Subtract, at, front, list);
    let begin = means::binary(BinaryOperation::Multiply, first_by(s, at), s.size(), list);
    reveal(number);
    reveal(select);
    assert(index_at(s.size()(w), c, r) == HloNum::Int(per));
    if n >= 0 {
        lemma_goes((s, places), n, t);
        reveal(two);
        reveal(two_integers);
        assert(index_at(front(w), c, r) == HloNum::Int((n / per) * per));
        assert(index_at(inner(w), c, r) == HloNum::Int(n % per));
        assert(index_at(begin(w), c, r) == HloNum::Int(t * per));
    }
}

// ---------------------------------------------------------------- The lists as a store asks them
/// A place of a list of rows or -1, as the store that promises takes it.
proof fn lemma_back((pages, rows): (HloMeaning, u64), (w, c): (RunStart, int), (r, l): (int, int))
    requires
        0 <= r < rows <= i32::MAX && index_at(pages(w), c, r) == HloNum::Int(l) && -1 <= l,
    ensures
        index_at(own_places(pages, rows)(w), c, r) == HloNum::Int(
            if l < 0 {
                -1 - r
            } else {
                l
            },
        ),
{
    assert(seq![r][0] == r);
    reveal(select);
    reveal(compared);
    reveal(number);
    reveal(converted);
    reveal(two);
    reveal(two_integers);
}

/// Two rows that are both the first that go to one page are one row.
proof fn lemma_one_first(s: LyingSizes, at: HloValue, c: int, (r, q): (int, int))
    requires
        is_first_there(s, at, c, (r, r)) && is_first_there(s, at, c, (q, q)),
        page_of(s, at, c, r) == page_of(s, at, c, q),
    ensures
        r == q,
{
    reveal(is_first_there);
    if r < q {
        assert(page_of(s, at, c, r) != page_of(s, at, c, q));
    } else if q < r {
        assert(page_of(s, at, c, q) != page_of(s, at, c, r));
    }
}

/// **No page is put back twice**, on a chip whose places are known.
proof fn lemma_back_differs((s, places): (LyingSizes, int), at: HloMeaning, (w, c): (RunStart, int))
    requires
        places_known((s, places), at, (w, c)),
    ensures
        all_differ((lists_by(s, at).back)(w), c),
{
    let (l, rows) = (lists_by(s, at), s.rows as int);
    let back = (l.back)(w);
    assert(s.rows <= i32::MAX) by {
        reveal(places_known);
    }
    assert(back.ty.shape == seq![s.rows]) by {
        reveal(select);
    }
    assert forall|r: int| 0 <= r < rows implies (#[trigger] index_at(back, c, r)) is Int by {
        let t = lemma_one_row_said((s, places), at, (w, c), r);
        let n = slot_of(at(w), c, r);
        if n >= 0 {
            lemma_page_no(n, s.per as int);
        }
        lemma_back((l.pages, s.rows), (w, c), (r, slot_of((l.pages)(w), c, r)));
    }
    assert forall|r: int, q: int| 0 <= r < q < rows implies #[trigger] index_at(back, c, r)
        != #[trigger] index_at(back, c, q) by {
        let t = lemma_one_row_said((s, places), at, (w, c), r);
        let u = lemma_one_row_said((s, places), at, (w, c), q);
        let (n, m, per) = (slot_of(at(w), c, r), slot_of(at(w), c, q), s.per as int);
        if n >= 0 {
            lemma_page_no(n, per);
        }
        if m >= 0 {
            lemma_page_no(m, per);
        }
        lemma_back((l.pages, s.rows), (w, c), (r, slot_of((l.pages)(w), c, r)));
        lemma_back((l.pages, s.rows), (w, c), (q, slot_of((l.pages)(w), c, q)));
        if index_at(back, c, r) == index_at(back, c, q) {
            lemma_one_first(s, at(w), c, (r, q));
        }
    }
    reveal(all_differ);
}

/// The row that a row's page is fetched for is the first of its own page, and has a place if that
/// row has one.
proof fn lemma_first_of_first(s: LyingSizes, at: HloValue, c: int, (r, t, u): (int, int, int))
    requires
        is_first_there(s, at, c, (r, t)) && is_first_there(s, at, c, (t, u)),
        0 <= slot_of(at, c, r) && 0 < s.per,
    ensures
        u == t && 0 <= slot_of(at, c, t),
        slot_of(at, c, t) / s.per as int == slot_of(at, c, r) / s.per as int,
{
    reveal(is_first_there);
    lemma_page_no(slot_of(at, c, r), s.per as int);
    if u < t {
        assert(page_of(s, at, c, u) != page_of(s, at, c, r));
    }
}

/// **The lists are as the store by pages asks them**, on a chip whose places are known.
proof fn lemma_said(
    (k, s, e): (RowPool, LyingSizes, Element),
    slots: HloMeaning,
    (w, c, live): (RunStart, int, int),
)
    requires
        in_pages(k, s.rows as int, s.per as int) && lying_fits(k, s),
        slots(w).ty == (Ty { element: e, shape: seq![s.rows] }),
        slots_asked(slots(w), c, live, k.places),
    ensures
        ({
            let l = lists_by(s, places_of(slots, e, s.rows));
            &&& all_differ((l.back)(w), c)
            &&& pages_say((k, s.per as int), slots(w), ((l.pages)(w), (l.back)(w), (l.there)(w)), c)
        }),
{
    reveal(places_of);
    let (at, per, rows) = (places_of(slots, e, s.rows), s.per as int, s.rows as int);
    let l = lists_by(s, at);
    let (pages, back, there) = ((l.pages)(w), (l.back)(w), (l.there)(w));
    lemma_places_known((k, s, e), slots, (w, c, live));
    lemma_back_differs((s, k.places), at, (w, c));
    assert(0 < s.rows <= i32::MAX && 0 < per && k.places == k.t.shape[0] * per) by {
        reveal(in_pages);
        reveal(lying_fits);
    }
    assert(pages.ty == s.list() && back.ty == s.list() && there.ty == s.list()) by {
        reveal(select);
    }
    assert forall|r: int| 0 <= r < rows implies {
        &&& #[trigger] index_at(pages, c, r) matches HloNum::Int(p) && p < k.t.shape[0]
        &&& index_at(back, c, r) matches HloNum::Int(m) && if slot_of(pages, c, r) < 0 {
            m < 0
        } else {
            m == slot_of(pages, c, r)
        }
    } by {
        let t = lemma_one_row_said((s, k.places), at, (w, c), r);
        let n = slot_of(at(w), c, r);
        if n >= 0 {
            lemma_page_no(n, per);
            lemma_mul_is_commutative(k.t.shape[0] as int, per);
            lemma_multiply_divide_lt(n, per, k.t.shape[0] as int);
        }
        lemma_back((l.pages, s.rows), (w, c), (r, slot_of(pages, c, r)));
    }
    assert forall|r: int| 0 <= r < rows implies #[trigger] index_at(there, c, r) is Int
        && same_place(pages, c, per, (slot_of(slots(w), c, r), slot_of(there, c, r))) by {
        let t = lemma_one_row_said((s, k.places), at, (w, c), r);
        lemma_same_slot((k, s, e), slots, (w, c, live), r);
        let n = slot_of(at(w), c, r);
        if n >= 0 {
            assert(0 <= t < s.rows) by {
                reveal(is_first_there);
            }
            let u = lemma_one_row_said((s, k.places), at, (w, c), t);
            lemma_first_of_first(s, at(w), c, (r, t, u));
            assert(page_is(pages, c, (t, n / per)));
        }
    }
    reveal(pages_say);
}

/// Few enough rows and places that an i32 has every number that the calls make.
#[verifier::opaque]
pub open spec fn lying_fits(k: RowPool, s: LyingSizes) -> bool {
    &&& 0 < s.rows <= i32::MAX && 0 < s.per <= i32::MAX && s.rows * s.per <= i32::MAX
    &&& 0 < k.places <= i32::MAX && k.block == 1
}

/// The text's place of a row is its slot, or -1.
proof fn lemma_same_slot(
    (k, s, e): (RowPool, LyingSizes, Element),
    slots: HloMeaning,
    (w, c, live): (RunStart, int, int),
    r: int,
)
    requires
        lying_fits(k, s) && slots(w).ty == (Ty { element: e, shape: seq![s.rows] }),
        slots_asked(slots(w), c, live, k.places) && 0 <= r < s.rows,
    ensures
        ({
            let n = slot_of(slots(w), c, r);
            &&& n < k.places && index_at(places_of(slots, e, s.rows)(w), c, r) == HloNum::Int(
                if n < 0 {
                    -1
                } else {
                    n
                },
            )
        }),
{
    reveal(places_of);
    reveal(lying_fits);
    lemma_all_slots(slots(w), c, live, k.places);
    lemma_place(slots, e, s.rows, k.places, w, c, r);
    reveal(slots_right);
    assert(index_at(slots(w), c, r) is Int);
}

/// So the text's places are known where the slots are as asked.
proof fn lemma_places_known(
    (k, s, e): (RowPool, LyingSizes, Element),
    slots: HloMeaning,
    (w, c, live): (RunStart, int, int),
)
    requires
        lying_fits(k, s) && slots(w).ty == (Ty { element: e, shape: seq![s.rows] }),
        slots_asked(slots(w), c, live, k.places),
    ensures
        places_known((s, k.places), places_of(slots, e, s.rows), (w, c)),
{
    reveal(places_of);
    let at = places_of(slots, e, s.rows);
    reveal(lying_fits);
    reveal(places_known);
    assert(at(w).ty == s.list());
    assert forall|r: int| 0 <= r < s.rows implies (#[trigger] index_at(at(w), c, r)) is Int && -1
        <= slot_of(at(w), c, r) < k.places by {
        lemma_same_slot((k, s, e), slots, (w, c, live), r);
    }
}

/// **The lists hold** in each run whose slots are as asked.
proof fn lemma_lists_hold(
    (k, s, e): (RowPool, LyingSizes, Element),
    a: RowArrays,
    (w, c, live): (RunStart, int, int),
)
    requires
        in_pages(k, s.rows as int, s.per as int) && lying_fits(k, s),
        typed_in(k, s.rows, a, w),
        (a.slots)(w).ty == (Ty { element: e, shape: seq![s.rows] }),
        k.asked((a.slots)(w), w.chips, (c, live)),
    ensures
        lists_hold(
            (k, s.rows as int, s.per as int),
            (a, lists_by(s, places_of(a.slots, e, s.rows))),
            s.rows,
            (w, c),
        ),
{
    reveal(places_of);
    let l = lists_by(s, places_of(a.slots, e, s.rows));
    let (slots, per) = ((a.slots)(w), s.per as int);
    let lists = ((l.pages)(w), (l.back)(w), (l.there)(w));
    assert(k.block == 1) by {
        reveal(lying_fits);
    }
    lemma_mul_basics(k.places);
    assert((a.pool)(w).ty == k.t) by {
        reveal(typed_in);
    }
    lemma_said((k, s, e), a.slots, (w, c, live));
    assert forall|d: int|
        #![trigger all_differ((l.back)(w), d)]
        #![trigger pages_say((k, per), slots, lists, d)]
        0 <= d < w.chips implies all_differ((l.back)(w), d) && pages_say(
        (k, per),
        slots,
        lists,
        d,
    ) by {
        reveal(slots_asked_everywhere);
        reveal(some_live_asked);
        assert(some_live_asked(slots, d, k.places * k.block));
        let n = choose|n: int| #[trigger] slots_asked(slots, d, n, k.places * k.block);
        lemma_said((k, s, e), a.slots, (w, d, n));
    }
    assert(all_differ_on_every_chip((l.back)(w), w.chips)) by {
        reveal(all_differ_on_every_chip);
    }
    assert((l.pages)(w).ty.shape == seq![s.rows]) by {
        reveal(select);
    }
}

// ---------------------------------------------------------------- Another shape
/// **A store into a pool of another shape is the store into the pool**: a number is found by its
/// place in the row-major order, which no reshape changes.
proof fn lemma_in_another_shape(k: RowPool, t: Ty, rows: u64, a: RowArrays, out: HloMeaning)
    requires
        !float_format(k.t.element) && t.element == k.t.element,
        volume(t.shape) == volume(k.t.shape),
        forall|w: RunStart| (#[trigger] (a.pool)(w)).ty == k.t,
        forall|w: RunStart| (#[trigger] out(w)).ty == t,
        stores_rows(
            RowPool { t, ..k },
            rows,
            RowArrays { pool: means::reshape(a.pool, t), ..a },
            out,
        ),
    ensures
        stores_rows(k, rows, a, means::reshape(out, k.t)),
{
    let o = RowPool { t, ..k };
    let b = RowArrays { pool: means::reshape(a.pool, t), ..a };
    let left = means::reshape(out, k.t);
    reveal(stores_rows);
    assert forall|w: RunStart, c: int, live: int, i: HloIndex| #[trigger]
        k.asked((a.slots)(w), w.chips, (c, live)) && inside(
            k.t.shape,
            i,
        ) implies #[trigger] row_left_at(k, rows, a, left, (w, c), i) by {
        let n = flat(k.t.shape, i);
        let j = unflat(t.shape, n);
        lemma_place_of(k.t.shape, i);
        lemma_index_of(t.shape, n);
        assert(o.asked((b.slots)(w), w.chips, (c, live)));
        assert(row_left_at(o, rows, b, out, (w, c), j));
        assert(o.place(j) == k.place(i) && o.number(j) == k.number(i));
        assert((a.pool)(w).ty == k.t && out(w).ty == t);
        assert((left(w).at)(c, i) == (out(w).at)(c, j));
        assert(((b.pool)(w).at)(c, j) == ((a.pool)(w).at)(c, i));
        let (slots, p) = ((a.slots)(w), k.place(i));
        assert forall|r: int|
            #![trigger is_stored_at(k, slots, c, (r, p))]
            #![trigger is_stored_at(o, slots, c, (r, p))]
            is_stored_at(k, slots, c, (r, p)) == is_stored_at(o, slots, c, (r, p)) by {}
        reveal(row_left_at);
    }
}

/// The fetched pages in the shape that the store into them asks: a page of one line.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn one_line_each(k: RowPool, rows: u64) -> Ty {
    Ty { element: k.t.element, shape: seq![rows, 1, k.t.shape[1]] }
}

/// So many numbers the fetched pages have, in either shape.
pub proof fn lemma_volumes((rows, line): (u64, u64))
    ensures
        volume(seq![rows, line]) == rows * line,
        volume(seq![rows, 1, line]) == rows * line,
{
    let two = seq![rows, line];
    let three = seq![rows, 1u64, line];
    reveal_with_fuel(volume, 4);
    assert(two.drop_last() =~= seq![rows]);
    assert(seq![rows].drop_last() =~= Seq::<u64>::empty());
    assert(three.drop_last() =~= seq![rows, 1u64]);
    assert(seq![rows, 1u64].drop_last() =~= seq![rows]);
    lemma_mul_basics(rows as int);
}

/// **The pool behind the calls is the pool with the rows stored**: `filled` is any store of the
/// rows into the fetched pages, and the pages go back where they came from.
pub proof fn lemma_lying_store(
    (k, s, e): (RowPool, LyingSizes, Element),
    a: RowArrays,
    filled: HloMeaning,
)
    requires
        in_pages(k, s.rows as int, s.per as int) && lying_fits(k, s) && k.t.shape.len() == 2,
        forall|w: RunStart| #[trigger] typed_in(k, s.rows, a, w),
        forall|w: RunStart|
            (#[trigger] (a.slots)(w)).ty == (Ty { element: e, shape: seq![s.rows] }),
        forall|w: RunStart| (#[trigger] filled(w)).ty == one_line_each(k, s.rows),
        ({
            let l = lists_by(s, places_of(a.slots, e, s.rows));
            let t = one_line_each(k, s.rows);
            stores_rows(
                RowPool { t, ..fetched_pool(k, s.rows as int, s.per as int) },
                s.rows,
                RowArrays {
                    pool: means::reshape(fetched_by(k, s.rows as int, (a.pool, l.pages)), t),
                    slots: l.there,
                    new: a.new,
                },
                filled,
            )
        }),
    ensures
        ({
            let small = fetched_pool(k, s.rows as int, s.per as int);
            stores_rows(
                k,
                s.rows,
                a,
                means::put_rows_all_differ(
                    a.pool,
                    lists_by(s, places_of(a.slots, e, s.rows)).back,
                    means::reshape(filled, small.t),
                    k.t,
                ),
            )
        }),
{
    reveal(places_of);
    let (rows, per) = (s.rows as int, s.per as int);
    let (small, t) = (fetched_pool(k, rows, per), one_line_each(k, s.rows));
    let l = lists_by(s, places_of(a.slots, e, s.rows));
    let b = RowArrays { pool: fetched_by(k, rows, (a.pool, l.pages)), slots: l.there, new: a.new };
    assert(!float_format(k.t.element)) by {
        reveal(in_pages);
    }
    lemma_volumes((s.rows, k.t.shape[1]));
    assert(small.t.shape =~= seq![s.rows, k.t.shape[1]]);
    lemma_in_another_shape(small, t, s.rows, b, filled);
    assert forall|w: RunStart, c: int, live: int| #[trigger]
        k.asked((a.slots)(w), w.chips, (c, live)) implies lists_hold(
        (k, rows, per),
        (a, l),
        s.rows,
        (w, c),
    ) by {
        assert(typed_in(k, s.rows, a, w));
        lemma_lists_hold((k, s, e), a, (w, c, live));
    }
    lemma_pages_store_rows((k, rows, per), s.rows, (a, l, means::reshape(filled, small.t)));
}

// ---------------------------------------------------------------- A place a page
/// An element of a pool that is the list of its places.
proof fn lemma_in_whole_page(k: RowPool, i: HloIndex)
    requires
        k.t.shape == seq![k.places as u64, k.wide as u64] && inside(k.t.shape, i),
        0 <= k.places <= u64::MAX && 0 < k.wide <= u64::MAX,
    ensures
        i == seq![k.place(i), k.number(i)] && 0 <= k.place(i),
{
    reveal(inside);
    let (p, x, wide) = (i[0], i[1], k.wide as u64);
    let none = (Seq::<u64>::empty(), Seq::<int>::empty());
    assert(0 <= i[0] < k.t.shape[0] && 0 <= i[1] < k.t.shape[1]);
    lemma_flat_more(none.0, none.1, k.places as u64, p);
    assert(none.0.push(k.places as u64) =~= seq![k.places as u64] && none.1.push(p) =~= seq![p]);
    lemma_flat_more(seq![k.places as u64], seq![p], wide, x);
    assert(seq![k.places as u64].push(wide) =~= k.t.shape && seq![p].push(x) =~= i);
    assert(flat(none.0, none.1) == 0);
    lemma_mul_basics(k.places);
    lemma_fundamental_div_mod_converse(flat(k.t.shape, i), k.wide, p, x);
    assert(i =~= seq![p, x]);
}

/// One number of such a pool behind the store of whole pages.
proof fn lemma_whole_page_left(
    (k, rows, e): (RowPool, u64, Element),
    a: RowArrays,
    (w, c, live): (RunStart, int, int),
    i: HloIndex,
)
    requires
        numbered(k, rows) && k.block == 1 && k.first == 0 && k.many == k.wide,
        k.t.shape == seq![k.places as u64, k.wide as u64] && inside(k.t.shape, i),
        typed_in(k, rows, a, w),
        (a.slots)(w).ty == (Ty { element: e, shape: seq![rows] }),
        k.asked((a.slots)(w), w.chips, (c, live)),
    ensures
        row_left_at(
            k,
            rows,
            a,
            means::put_rows_all_differ(a.pool, places_by(a.slots, e, rows), a.new, k.t),
            (w, c),
            i,
        ),
{
    let (slots, at) = ((a.slots)(w), places_by(a.slots, e, rows)(w));
    let (pool, new, p, x) = ((a.pool)(w), (a.new)(w), k.place(i), k.number(i));
    let list = Ty { element: e, shape: seq![rows] };
    assert(k.fits() && !float_format(k.t.element) && 0 < k.places <= i32::MAX && 0 < k.wide
        <= u64::MAX && rows <= i32::MAX) by {
        reveal(numbered);
        reveal(RowPool::fits);
    }
    assert(pool.ty == k.t) by {
        reveal(typed_in);
    }
    lemma_mul_basics(k.places);
    lemma_in_whole_page(k, i);
    lemma_promise_is_true(a.slots, list, k.places, w);
    let out = ops::put_rows_all_differ(w, pool, at, new, k.t);
    assert((out.at)(c, i) == (ops::put_rows(w, pool, at, new, k.t).at)(c, i)) by {
        reveal(put_rows_all_differ);
    }
    assert(at.ty.shape == seq![rows]) by {
        reveal(select);
    }
    assert forall|r: int| 0 <= r < rows implies (#[trigger] index_at(at, c, r)) is Int && goes_to(
        at,
        c,
        r,
        p,
    ) == is_stored_at(k, slots, c, (r, p)) by {
        lemma_own_place(a.slots, list, k.places, w, (c, live), r);
        lemma_stored_by_number(k, slots, c, (r, p));
    }
    assert forall|r: int| 0 <= r < rows implies #[trigger] is_stored_at(k, slots, c, (r, p))
        == goes_to(at, c, r, p) by {
        assert(index_at(at, c, r) is Int);
    }
    reveal(row_left_at);
    if exists|r: int| 0 <= r < rows && #[trigger] is_stored_at(k, slots, c, (r, p)) {
        let r = choose|r: int| 0 <= r < rows && #[trigger] is_stored_at(k, slots, c, (r, p));
        assert forall|v: int| #[trigger] goes_to(at, c, v, p) implies v == r by {
            assert(index_at(at, c, v) is Int);
            lemma_places_apart(k, slots, (c, live), (v, r));
        }
        lemma_put(w, pool, at, new, c, i, r);
        assert(i.update(0, r) =~= seq![r, x]);
        assert forall|v: int|
            0 <= v < rows && #[trigger] is_stored_at(k, slots, c, (v, p)) implies v == r by {
            assert(goes_to(at, c, v, p));
        }
    } else {
        assert forall|v: int| !#[trigger] goes_to(at, c, v, p) by {
            if goes_to(at, c, v, p) {
                assert(is_stored_at(k, slots, c, (v, p)));
            }
        }
        lemma_put_elsewhere(w, pool, at, new, c, i);
    }
}

/// **Where a row brings a whole page, putting the rows is the store.**
pub proof fn lemma_whole_pages((k, rows, e): (RowPool, u64, Element), a: RowArrays)
    requires
        numbered(k, rows) && k.block == 1 && k.first == 0 && k.many == k.wide,
        k.t.shape == seq![k.places as u64, k.wide as u64],
        forall|w: RunStart| #[trigger] typed_in(k, rows, a, w),
        forall|w: RunStart| (#[trigger] (a.slots)(w)).ty == (Ty { element: e, shape: seq![rows] }),
    ensures
        stores_rows(
            k,
            rows,
            a,
            means::put_rows_all_differ(a.pool, places_by(a.slots, e, rows), a.new, k.t),
        ),
{
    reveal(stores_rows);
    let out = means::put_rows_all_differ(a.pool, places_by(a.slots, e, rows), a.new, k.t);
    assert forall|w: RunStart, c: int, live: int, i: HloIndex| #[trigger]
        k.asked((a.slots)(w), w.chips, (c, live)) && inside(
            k.t.shape,
            i,
        ) implies #[trigger] row_left_at(k, rows, a, out, (w, c), i) by {
        assert(typed_in(k, rows, a, w));
        lemma_whole_page_left((k, rows, e), a, (w, c, live), i);
    }
}

} // verus!
