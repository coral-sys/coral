//! **The last rows of a request, read out of a pool by plain operations** (`reads_last`): of each
//! row of a step the text gives `W` places, the row itself in the last one and the positions before
//! it in front, and for each place a truth value, whether the request has a row there.
//!
//! What stands at a place that is there is the pool's own element, to the bit, on the page that the
//! request's list names (`last_rows_of`). **Of a place that is not there nothing is said**: another
//! request's row may stand there, or no number at all. So whoever takes the rows without asking the
//! truth value can show nothing of what it makes.
//!
//! It is said of an array of any element and any shape whose lines are positions: `wide` numbers a
//! position, one position behind the other, page behind page. A mark of one byte a row and a row of
//! numbers are read by the same words.
//!
//! The tables are those that a step has, with the facts that its contract has of them
//! (`PagedCall::tables_right`). Which row of which step stands at a position is not said here: the
//! array may be the one behind the step's own store, and what that left is its statement.
//!
//! A text may read for some rows of the step alone (`LastRows::which`), as for those that close a
//! block; then its row `u` is row `which(u)` of the step.
//!
//! **`stands_last` is the word for whoever takes what is read**: a list of members at the end of
//! `W` places. It speaks of no pool.
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*};
use crate::meaning::{HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attended::*,
    attention::*,
    rows::{numbers_at, TensorNumbers},
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_mod_bound, lemma_multiply_divide_lt,
    },
    mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
    },
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Members at the end of the places
/// What a value `[rows, places]` has for row `t` at place `p`, on chip `c`.
// verus-lint: allow(no-new-open-spec): one element, which the statement names
pub open spec fn told_at(x: HloValue, c: int, (t, p): (int, int)) -> HloNum {
    (x.at)(c, seq![t, p])
}

/// Number `e` that a value `[rows, places, wide]` has there.
// verus-lint: allow(no-new-open-spec): one element, which the statement names
pub open spec fn number_at(x: HloValue, c: int, (t, p): (int, int), e: int) -> HloNum {
    (x.at)(c, seq![t, p, e])
}

/// **The members of a list stand at the end of `places` places**, in their order, for row `t` on
/// chip `c`: place `p` has member `n - places + p` of the `n` where that is not below 0, and
/// `there` says so. Of the numbers at any other place nothing is said.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn stands_last(
    (seen, there): (HloValue, HloValue),
    (c, t): (int, int),
    places: int,
    members: Seq<TensorNumbers>,
) -> bool {
    &&& members.len() <= places
    &&& forall|p: int|
        0 <= p < places ==> #[trigger] told_at(there, c, (t, p)) == truth(
            places - members.len() <= p,
        )
    &&& forall|p: int, e: int|
        places - members.len() <= p < places && 0 <= e < members[members.len() - places + p].len()
            ==> #[trigger] number_at(seen, c, (t, p), e) == members[members.len() - places + p].get(
            e,
        )
}

/// **The members of a list stand in one unbroken stretch of the places**, in their order, from
/// place `first` on; `there` is true of that stretch and of nothing else. So a text may read whole
/// pages and leave the rows where they lie.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn stands_from(
    (seen, there): (HloValue, HloValue),
    (c, t): (int, int),
    (places, first): (int, int),
    members: Seq<TensorNumbers>,
) -> bool {
    &&& 0 <= first && first + members.len() <= places
    &&& forall|p: int|
        0 <= p < places ==> #[trigger] told_at(there, c, (t, p)) == truth(
            first <= p < first + members.len(),
        )
    &&& forall|p: int, e: int|
        first <= p < first + members.len() && 0 <= e < members[p - first].len()
            ==> #[trigger] number_at(seen, c, (t, p), e) == members[p - first].get(e)
}

/// At the end of the places is one such stretch.
pub proof fn lemma_last_is_a_stretch(
    (seen, there): (HloValue, HloValue),
    (c, t): (int, int),
    places: int,
    members: Seq<TensorNumbers>,
)
    requires
        stands_last((seen, there), (c, t), places, members),
    ensures
        stands_from((seen, there), (c, t), (places, places - members.len()), members),
{
}

// ---------------------------------------------------------------- A request's last rows
/// The line of the array that position `j` of request `r` has: the place on the page that the list
/// names, its pages laid one behind the other.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn line_of(c: PagedCall, r: int, j: int) -> int {
    c.listed(r, j / c.z.page) * c.z.page + j % c.z.page
}

/// Number `e` of a line, as an index of an array of this shape, whose lines have `wide` numbers.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn in_line(shape: Seq<u64>, wide: int, line: int, e: int) -> HloIndex {
    unflat(shape, line * wide + e)
}

/// How many of its `places` places row `t` of request `r` has rows for: all, or as many as there
/// are positions up to its own.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn rows_there(c: PagedCall, (t, r): (int, int), places: int) -> int {
    if c.position(t, r) + 1 < places {
        c.position(t, r) + 1
    } else {
        places
    }
}

/// **The last rows of request `r` up to row `t`'s own**, the oldest first, as the array `x` has
/// them on the call's chip.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn last_rows_of(
    c: PagedCall,
    (x, wide): (HloValue, int),
    (t, r): (int, int),
    places: int,
) -> Seq<TensorNumbers> {
    let (n, own) = (rows_there(c, (t, r), places), c.position(t, r));
    Seq::new(
        n as nat,
        |m: int|
            numbers_at(
                wide as nat,
                |e: int|
                    (x.at)(c.chip, in_line(x.ty.shape, wide, line_of(c, r, own - (n - 1) + m), e)),
            ),
    )
}

/// What a read is of, in the program's values.
pub ghost struct LastRows {
    /// The array, whose lines are positions.
    pub array: HloMeaning,
    /// How many numbers a line has.
    pub wide: int,
    /// How many places each row sees.
    pub places: int,
    /// How many rows the text reads for.
    pub rows: int,
    /// Which row of the step each of them is, on a chip in a run. A text may read for some rows
    /// alone, as for those that close a block; one that reads for all has here the row itself.
    pub which: spec_fn(RunStart, int, int) -> int,
}

/// **The text reads the last rows**: in every run, on every chip, by tables that are as the
/// contract says, for each of its rows that is a request's in the step.
#[verifier::opaque]
pub open spec fn reads_last(
    a: LastRows,
    calls: spec_fn(RunStart, int) -> PagedCall,
    (seen, there): (HloMeaning, HloMeaning),
) -> bool {
    forall|w: RunStart, c: int, live: int, u: int, r: int|
        #![trigger calls(w, c).tables_right(live), calls(w, c).is_row_of((a.which)(w, c, u), r)]
        calls(w, c).tables_right(live) && 0 <= u < a.rows && calls(w, c).is_row_of(
            (a.which)(w, c, u),
            r,
        ) ==> stands_last(
            (seen(w), there(w)),
            (c, u),
            a.places,
            last_rows_of(calls(w, c), ((a.array)(w), a.wide), ((a.which)(w, c, u), r), a.places),
        )
}

// ---------------------------------------------------------------- The text
/// The request and the position of each row that the text reads for, `[rows]` each, are known, by
/// whatever lines the text finds them.
#[verifier::opaque]
pub open spec fn rows_known(
    (request, own): (HloMeaning, HloMeaning),
    a: LastRows,
    calls: spec_fn(RunStart, int) -> PagedCall,
) -> bool {
    forall|w: RunStart, c: int, live: int, u: int, r: int|
        #![trigger calls(w, c).tables_right(live), calls(w, c).is_row_of((a.which)(w, c, u), r)]
        calls(w, c).tables_right(live) && 0 <= u < a.rows && calls(w, c).is_row_of(
            (a.which)(w, c, u),
            r,
        ) ==> index_at(request(w), c, u) == HloNum::Int(r) && index_at(own(w), c, u) == HloNum::Int(
            calls(w, c).position((a.which)(w, c, u), r),
        )
}

/// How the lists of pages are laid out: so many requests, so many pages each has room for, and the
/// positions of a page.
pub ghost struct ListSizes {
    /// Requests.
    pub requests: int,
    /// Pages of a list.
    pub listed: int,
    /// Positions of a page.
    pub page: int,
}

/// **The text finds the lines**: for a row at position `o` of request `q`, place `p` is position
/// `j = o - (places - 1) + p`. `there` says whether that is one, and then `line` is where it lies
/// in a pool of pages one behind the other, by the request's own list. Of a row whose request or
/// position is not known, or of a page that no pool has, nothing is said.
#[verifier::opaque]
pub open spec fn finds_lines(
    (rows, places): (int, int),
    z: ListSizes,
    (request, own, lists): (HloMeaning, HloMeaning, HloMeaning),
    (there, line): (HloMeaning, HloMeaning),
) -> bool {
    forall|w: RunStart, c: int, u: int, p: int|
        #![trigger told_at(there(w), c, (u, p))]
        #![trigger told_at(line(w), c, (u, p))]
        0 <= u < rows && 0 <= p < places ==> {
            let (o, q) = (index_at(own(w), c, u), index_at(request(w), c, u));
            let j = o->Int_0 - (places - 1) + p;
            let of = (lists(w).at)(c, seq![q->Int_0, j / z.page]);
            z.listed * z.page <= i32::MAX && o is Int && q is Int && 0 <= o->Int_0 < z.listed
                * z.page && 0 <= q->Int_0 < z.requests ==> {
                &&& told_at(there(w), c, (u, p)) == truth(0 <= j)
                &&& 0 <= j && of is Int && 0 <= of->Int_0 && (of->Int_0 + 1) * z.page <= i32::MAX
                    ==> told_at(line(w), c, (u, p)) == HloNum::Int(of->Int_0 * z.page + j % z.page)
            }
        }
}

/// **The text takes the lines**: at each place whose line is one of the array's `lines`, its `wide`
/// numbers, as they are.
#[verifier::opaque]
pub open spec fn takes_lines(
    (rows, places): (int, int),
    (array, wide, lines): (HloMeaning, int, int),
    line: HloMeaning,
    seen: HloMeaning,
) -> bool {
    forall|w: RunStart, c: int, u: int, p: int, e: int| #[trigger]
        number_at(seen(w), c, (u, p), e) == (array(w).at)(
            c,
            in_line(array(w).ty.shape, wide, told_at(line(w), c, (u, p))->Int_0, e),
        ) || !(0 <= u < rows && 0 <= p < places && 0 <= e < wide && told_at(
            line(w),
            c,
            (u, p),
        ) is Int && 0 <= told_at(line(w), c, (u, p))->Int_0 < lines)
}

/// The calls are of these sizes, over this table of pages, and an i32 numbers all lines of the pool
/// and all positions that a list has room for.
#[verifier::opaque]
pub open spec fn calls_of(
    calls: spec_fn(RunStart, int) -> PagedCall,
    (z, lines, a): (ListSizes, int, LastRows),
    lists: HloMeaning,
) -> bool {
    &&& 0 < z.page && z.listed * z.page <= i32::MAX && 0 <= lines <= i32::MAX
    &&& 0 < a.places && 0 < a.wide
    &&& forall|w: RunStart, c: int|
        {
            let x = #[trigger] calls(w, c);
            &&& x.z.page == z.page && x.z.pages * z.page == lines && x.z.requests == z.requests
                && x.z.listed == z.listed && x.chip == c
            &&& x.xs[2] == lists(w) && x.xs[2].ty.shape.len() == 2 && x.xs[2].ty.shape[0]
                == z.requests && x.xs[2].ty.shape[1] == z.listed
        }
}

/// A position that a list has room for: which of its pages, and where on it.
pub(crate) proof fn lemma_on_its_page(j: int, listed: int, page: int)
    requires
        0 < page && 0 <= j < listed * page,
    ensures
        0 <= j / page < listed && 0 <= j % page < page && j - (j / page) * page == j % page,
        0 <= (j / page) * page <= j,
{
    lemma_mul_is_commutative(listed, page);
    lemma_multiply_divide_lt(j, page, listed);
    lemma_div_pos_is_pos(j, page);
    lemma_mod_bound(j, page);
    lemma_fundamental_div_mod(j, page);
    lemma_mul_is_commutative(page, j / page);
    lemma_mul_nonnegative(j / page, page);
}

/// A line of a page of the pool is one of the pool.
pub(crate) proof fn lemma_line_inside(page_of: int, place: int, pages: int, page: int)
    requires
        0 <= page_of < pages && 0 <= place < page,
    ensures
        0 <= page_of * page && 0 <= page_of * page + place < pages * page,
{
    lemma_mul_nonnegative(page_of, page);
    lemma_mul_inequality(page_of + 1, pages, page);
    lemma_mul_is_distributive_add_other_way(page, page_of, 1);
    lemma_mul_basics(page);
}

/// One place of one row.
proof fn lemma_one_place(
    (request, own, lists): (HloMeaning, HloMeaning, HloMeaning),
    (z, lines, a): (ListSizes, int, LastRows),
    calls: spec_fn(RunStart, int) -> PagedCall,
    (seen, there, line): (HloMeaning, HloMeaning, HloMeaning),
    (w, c, live): (RunStart, int, int),
    (u, r, p): (int, int, int),
)
    requires
        finds_lines((a.rows, a.places), z, (request, own, lists), (there, line)),
        takes_lines((a.rows, a.places), (a.array, a.wide, lines), line, seen),
        rows_known((request, own), a, calls) && calls_of(calls, (z, lines, a), lists),
        0 <= u < a.rows && 0 <= p < a.places,
        calls(w, c).tables_right(live) && calls(w, c).is_row_of((a.which)(w, c, u), r),
    ensures
        ({
            let (x, t) = (calls(w, c), (a.which)(w, c, u));
            let j = x.position(t, r) - (a.places - 1) + p;
            &&& told_at(there(w), c, (u, p)) == truth(0 <= j)
            &&& 0 <= j ==> forall|e: int|
                0 <= e < a.wide ==> #[trigger] number_at(seen(w), c, (u, p), e) == ((a.array)(
                    w,
                ).at)(c, in_line((a.array)(w).ty.shape, a.wide, line_of(x, r, j), e))
        }),
{
    let (x, t) = (calls(w, c), (a.which)(w, c, u));
    let own_place = x.position(t, r);
    let j = own_place - (a.places - 1) + p;
    reveal(calls_of);
    assert(index_at(request(w), c, u) == HloNum::Int(r) && index_at(own(w), c, u) == HloNum::Int(
        own_place,
    )) by {
        reveal(rows_known);
    }
    lemma_place_of_row(x, live, t, r);
    assert(0 <= own_place < z.listed * z.page) by {
        reveal(PagedCall::tables_right);
        reveal(PagedCall::lengths_right);
    }
    reveal(finds_lines);
    assert(told_at(there(w), c, (u, p)) == truth(0 <= j));
    if 0 <= j {
        let q = j / z.page;
        lemma_on_its_page(j, z.listed, z.page);
        let page_of = x.listed(r, q);
        assert((lists(w).at)(c, seq![r, q]) == HloNum::Int(page_of) && 0 <= page_of < x.z.pages)
            by {
            reveal(PagedCall::tables_right);
            reveal(PagedCall::tables_known);
            reveal(PagedCall::pages_right);
            assert(inside(x.xs[2].ty.shape, seq![r, q])) by {
                reveal(inside);
            }
            assert((x.xs[2].at)(x.chip, seq![r, q]) is Int);
        }
        lemma_line_inside(page_of, j % z.page, x.z.pages, z.page);
        lemma_mul_inequality(page_of + 1, x.z.pages, z.page);
        assert(told_at(line(w), c, (u, p)) == HloNum::Int(line_of(x, r, j)));
        reveal(takes_lines);
    }
}

/// **A text that finds the lines and takes them reads the last rows.**
pub proof fn lemma_reads_last(
    (request, own, lists): (HloMeaning, HloMeaning, HloMeaning),
    (z, lines, a): (ListSizes, int, LastRows),
    calls: spec_fn(RunStart, int) -> PagedCall,
    (seen, there, line): (HloMeaning, HloMeaning, HloMeaning),
)
    requires
        finds_lines((a.rows, a.places), z, (request, own, lists), (there, line)),
        takes_lines((a.rows, a.places), (a.array, a.wide, lines), line, seen),
        rows_known((request, own), a, calls) && calls_of(calls, (z, lines, a), lists),
    ensures
        reads_last(a, calls, (seen, there)),
{
    let (from, sizes, given) = ((request, own, lists), (z, lines, a), (seen, there, line));
    reveal(reads_last);
    assert forall|w: RunStart, c: int, live: int, u: int, r: int|
        #![trigger calls(w, c).tables_right(live), calls(w, c).is_row_of((a.which)(w, c, u), r)]
        calls(w, c).tables_right(live) && 0 <= u < a.rows && calls(w, c).is_row_of(
            (a.which)(w, c, u),
            r,
        ) implies stands_last(
        (seen(w), there(w)),
        (c, u),
        a.places,
        last_rows_of(calls(w, c), ((a.array)(w), a.wide), ((a.which)(w, c, u), r), a.places),
    ) by {
        let (x, t) = (calls(w, c), (a.which)(w, c, u));
        let (n, at) = (rows_there(x, (t, r), a.places), x.position(t, r));
        let members = last_rows_of(x, ((a.array)(w), a.wide), (t, r), a.places);
        lemma_place_of_row(x, live, t, r);
        assert(0 < a.places && 0 < a.wide && x.chip == c) by {
            reveal(calls_of);
        }
        assert(members.len() == n && 0 < n <= a.places);
        assert forall|p: int| 0 <= p < a.places implies #[trigger] told_at(there(w), c, (u, p))
            == truth(a.places - members.len() <= p) by {
            lemma_one_place(from, sizes, calls, given, (w, c, live), (u, r, p));
        }
        assert forall|p: int, e: int|
            a.places - members.len() <= p < a.places && 0 <= e < members[members.len() - a.places
                + p].len() implies #[trigger] number_at(seen(w), c, (u, p), e)
            == members[members.len() - a.places + p].get(e) by {
            let m = members.len() - a.places + p;
            lemma_one_place(from, sizes, calls, given, (w, c, live), (u, r, p));
            assert(at - (n - 1) + m == at - (a.places - 1) + p);
        }
    }
}

} // verus!
