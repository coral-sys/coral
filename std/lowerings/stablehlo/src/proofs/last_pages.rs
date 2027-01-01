//! **A row's last rows, where a group of rows reads whole pages** (`stands_in_pages`,
//! `lemma_reads_in_pages`): the pages lie one behind the other in the order of the request's list,
//! so the rows that one row of the group reads are one unbroken stretch of the places, the oldest
//! first. Its truth values are true of that stretch and false of every other place; what stands
//! there is the pool's, to the bit.
//!
//! Rows that do not count get a false at every place, whatever stands in them: a sum over the group
//! has to know each truth value of each of its rows (`finds_group`).
//!
//! What a text has to do for it is two statements by values: it finds the pages and who sees what
//! (`finds_pages`), and it takes them (`takes_pages`). The tables and the array are those of
//! [`super::last_rows`].
#[cfg(verus_keep_ghost)]
use super::{attended::*, attention::*, last_rows::*, rows::TensorNumbers};
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, RunStart};
use crate::meaning::HloMeaning;
use crate::proofs::last_rows::ListSizes;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_fundamental_div_mod_converse,
        lemma_mod_bound,
    },
    mul::{
        lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
        lemma_mul_nonnegative,
    },
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What a row of a group reads
/// **The members of a list stand in one unbroken stretch of the places that group `g` reads**, from
/// place `first` on, and row `i` of the group sees that stretch and nothing else.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn stands_in_pages(
    (seen, sees): (HloValue, HloValue),
    (c, g, i): (int, int, int),
    (places, first): (int, int),
    members: Seq<TensorNumbers>,
) -> bool {
    &&& 0 <= first && first + members.len() <= places
    &&& forall|k: int|
        0 <= k < places ==> #[trigger] number_at(sees, c, (g, i), k) == truth(
            first <= k < first + members.len(),
        )
    &&& forall|k: int, e: int|
        first <= k < first + members.len() && 0 <= e < members[k - first].len()
            ==> #[trigger] number_at(seen, c, (g, k), e) == members[k - first].get(e)
}

// ---------------------------------------------------------------- The text, by values
/// How the rows stand in groups.
pub ghost struct GroupedRows {
    /// `[groups]`: the request of each.
    pub request: HloMeaning,
    /// `[groups]`: the position of each group's first row.
    pub first: HloMeaning,
    /// `[groups, rows]`: every row's position.
    pub own: HloMeaning,
    /// The same shape: whether the row is one of the group.
    pub counts: HloMeaning,
}

/// How much is read.
pub ghost struct PageSizes {
    /// Groups.
    pub groups: int,
    /// Rows of a group.
    pub rows: int,
    /// Positions that a row sees.
    pub window: int,
    /// Pages that a group reads.
    pub pages: int,
    /// The lists.
    pub lists: ListSizes,
}

impl PageSizes {
    /// Places that a group reads.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn places(self) -> int {
        self.pages * self.lists.page
    }

    /// The pages reach, from any place of the first one, over the window of the group's first row
    /// and the rows behind it.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn reach_all(self) -> bool {
        &&& 0 < self.window && 0 < self.lists.page
        &&& self.window + self.rows + self.lists.page - 2 <= self.places()
    }
}

/// Group `g` is of request `r`, and its first row stands at `o`.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn begins_at(
    q: GroupedRows,
    (w, c): (RunStart, int),
    g: int,
    (r, o): (int, int),
) -> bool {
    index_at((q.request)(w), c, g) == HloNum::Int(r) && index_at((q.first)(w), c, g) == HloNum::Int(
        o,
    )
}

/// The oldest position that a row at `o` sees.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn oldest(o: int, window: int) -> int {
    if o - (window - 1) >= 0 {
        o - (window - 1)
    } else {
        0
    }
}

/// **The text finds the pages and who sees what**: the pages from the oldest one that the group's
/// first row sees on, and for each row the places less than a window before it and its own.
#[verifier::opaque]
pub open spec fn finds_pages(
    z: PageSizes,
    (q, lists): (GroupedRows, HloMeaning),
    (read, sees): (HloMeaning, HloMeaning),
) -> bool {
    forall|w: RunStart, c: int, g: int, r: int, o: int| #[trigger]
        begins_at(q, (w, c), g, (r, o)) && 0 <= g < z.groups && 0 <= r < z.lists.requests && 0 <= o
            < z.lists.listed * z.lists.page ==> finds_group(
            z,
            (q, lists),
            (read, sees),
            (w, c),
            (g, r, oldest(o, z.window) / z.lists.page),
        )
}

/// The same of one group, whose pages are those of the list from `from` on.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn finds_group(
    z: PageSizes,
    (q, lists): (GroupedRows, HloMeaning),
    (read, sees): (HloMeaning, HloMeaning),
    (w, c): (RunStart, int),
    (g, r, from): (int, int, int),
) -> bool {
    &&& forall|n: int|
        0 <= n < z.pages && from + n < z.lists.listed ==> #[trigger] told_at(read(w), c, (g, n))
            == (lists(w).at)(c, seq![r, from + n])
    &&& forall|i: int, k: int|
        0 <= i < z.rows && 0 <= k < z.places() ==> {
            let (yes, at) = (told_at((q.counts)(w), c, (g, i)), told_at((q.own)(w), c, (g, i)));
            let j = from * z.lists.page + k;
            let told = #[trigger] number_at(sees(w), c, (g, i), k);
            &&& yes == truth(false) ==> told == truth(false)
            &&& yes == truth(true) && at is Int && 0 <= at->Int_0 < z.lists.listed * z.lists.page
                ==> told == truth(at->Int_0 - z.window < j <= at->Int_0)
        }
}

/// **The text takes the pages**: place `k` of a group has the numbers of the array at place `k mod
/// page` of its page.
#[verifier::opaque]
pub open spec fn takes_pages(
    z: PageSizes,
    (array, wide, lines): (HloMeaning, int, int),
    read: HloMeaning,
    seen: HloMeaning,
) -> bool {
    forall|w: RunStart, c: int, g: int, k: int, e: int|
        0 <= g < z.groups && 0 <= k < z.places() && 0 <= e < wide ==> {
            let of = told_at(read(w), c, (g, k / z.lists.page));
            let line = of->Int_0 * z.lists.page + k % z.lists.page;
            let told = #[trigger] number_at(seen(w), c, (g, k), e);
            of is Int && 0 <= of->Int_0 && (of->Int_0 + 1) * z.lists.page <= lines ==> told == (
            array(w).at)(c, in_line(array(w).ty.shape, wide, line, e))
        }
}

// ---------------------------------------------------------------- What it comes to
/// Row `i` of group `g` is row `t` of the step, a row of request `r`, and it counts; the group's
/// first row stands at `o`, of the same request and less than the group's rows before it.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn row_of_group(
    (z, q): (PageSizes, GroupedRows),
    x: PagedCall,
    (w, c): (RunStart, int),
    (g, i): (int, int),
    (t, r, o): (int, int, int),
) -> bool {
    let own = x.position(t, r);
    &&& 0 <= g < z.groups && 0 <= i < z.rows && x.is_row_of(t, r)
    &&& begins_at(q, (w, c), g, (r, o)) && 0 <= o <= own < o + z.rows
    &&& told_at((q.own)(w), c, (g, i)) == HloNum::Int(own)
    &&& told_at((q.counts)(w), c, (g, i)) == truth(true)
}

/// The place of the group's pages at which position `j` of its request stands.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn place_in_pages(z: PageSizes, o: int, j: int) -> int {
    j - (oldest(o, z.window) / z.lists.page) * z.lists.page
}

/// A place of the group's pages: which page of the list it lies on, and where.
proof fn lemma_position_of(from: int, k: int, (pages, page): (int, int))
    requires
        0 <= from && 0 < page && 0 <= k < pages * page,
    ensures
        (from * page + k) / page == from + k / page,
        (from * page + k) % page == k % page,
        0 <= k / page < pages && 0 <= from * page,
{
    lemma_on_its_page(k, pages, page);
    lemma_mul_is_distributive_add_other_way(page, from, k / page);
    lemma_fundamental_div_mod(k, page);
    lemma_mul_is_commutative(page, k / page);
    lemma_fundamental_div_mod_converse(from * page + k, page, from + k / page, k % page);
    lemma_mul_nonnegative(from, page);
}

/// The first page read begins at the oldest position or less than a page before it.
pub(crate) proof fn lemma_first_page(old: int, page: int)
    requires
        0 <= old && 0 < page,
    ensures
        0 <= old / page && old - page < (old / page) * page <= old,
{
    lemma_fundamental_div_mod(old, page);
    lemma_mul_is_commutative(page, old / page);
    lemma_div_pos_is_pos(old, page);
    lemma_mod_bound(old, page);
}

/// Which page was read for place `k` of a group, and the line of its position.
pub(crate) proof fn lemma_page_read(
    (z, q, lists): (PageSizes, GroupedRows, HloMeaning),
    (lines, a): (int, LastRows),
    calls: spec_fn(RunStart, int) -> PagedCall,
    (read, sees): (HloMeaning, HloMeaning),
    (w, c, live): (RunStart, int, int),
    (g, r): (int, int),
    (o, k): (int, int),
)
    requires
        finds_pages(z, (q, lists), (read, sees)),
        calls_of(calls, (z.lists, lines, a), lists) && calls(w, c).tables_right(live),
        z.reach_all() && 0 <= g < z.groups && 0 <= k < z.places(),
        begins_at(q, (w, c), g, (r, o)) && 0 <= r < z.lists.requests,
        0 <= o < z.lists.listed * z.lists.page,
        (oldest(o, z.window) / z.lists.page) * z.lists.page + k < z.lists.listed * z.lists.page,
    ensures
        ({
            let (x, page) = (calls(w, c), z.lists.page);
            let j = (oldest(o, z.window) / page) * page + k;
            let of = x.listed(r, j / page);
            &&& told_at(read(w), c, (g, k / page)) == HloNum::Int(of) && 0 <= of
            &&& (of + 1) * page <= lines && line_of(x, r, j) == of * page + k % page && 0 <= j
        }),
{
    let (x, page) = (calls(w, c), z.lists.page);
    let from = oldest(o, z.window) / page;
    let j = from * page + k;
    lemma_first_page(oldest(o, z.window), page);
    lemma_position_of(from, k, (z.pages, page));
    lemma_on_its_page(j, z.lists.listed, page);
    reveal(calls_of);
    let (n, of) = (k / page, j / page);
    let page_of = x.listed(r, of);
    assert((lists(w).at)(c, seq![r, of]) == HloNum::Int(page_of) && 0 <= page_of < x.z.pages) by {
        reveal(PagedCall::tables_right);
        reveal(PagedCall::tables_known);
        reveal(PagedCall::pages_right);
        assert(inside(x.xs[2].ty.shape, seq![r, of])) by {
            reveal(inside);
        }
        assert((x.xs[2].at)(x.chip, seq![r, of]) is Int);
    }
    assert(finds_group(z, (q, lists), (read, sees), (w, c), (g, r, from))) by {
        reveal(finds_pages);
    }
    assert(told_at(read(w), c, (g, n)) == HloNum::Int(page_of));
    lemma_mul_inequality(page_of + 1, x.z.pages, page);
}

/// A place that a row of the group sees has the numbers of its position.
proof fn lemma_one_in_pages(
    (z, q, lists): (PageSizes, GroupedRows, HloMeaning),
    (lines, a): (int, LastRows),
    calls: spec_fn(RunStart, int) -> PagedCall,
    (seen, read, sees): (HloMeaning, HloMeaning, HloMeaning),
    (w, c, live): (RunStart, int, int),
    (g, r, o, k, e): (int, int, int, int, int),
)
    requires
        finds_pages(z, (q, lists), (read, sees)),
        takes_pages(z, (a.array, a.wide, lines), read, seen),
        calls_of(calls, (z.lists, lines, a), lists) && calls(w, c).tables_right(live),
        z.reach_all() && 0 <= g < z.groups && 0 <= k < z.places() && 0 <= e < a.wide,
        begins_at(q, (w, c), g, (r, o)) && 0 <= r < z.lists.requests,
        0 <= o < z.lists.listed * z.lists.page,
        (oldest(o, z.window) / z.lists.page) * z.lists.page + k < z.lists.listed * z.lists.page,
    ensures
        ({
            let j = (oldest(o, z.window) / z.lists.page) * z.lists.page + k;
            number_at(seen(w), c, (g, k), e) == ((a.array)(w).at)(
                c,
                in_line((a.array)(w).ty.shape, a.wide, line_of(calls(w, c), r, j), e),
            )
        }),
{
    lemma_page_read((z, q, lists), (lines, a), calls, (read, sees), (w, c, live), (g, r), (o, k));
    reveal(takes_pages);
}

/// **A text that finds the pages and takes them shows each row that counts its last rows**, as one
/// stretch of its group's places.
pub proof fn lemma_reads_in_pages(
    (z, q, lists): (PageSizes, GroupedRows, HloMeaning),
    (lines, a): (int, LastRows),
    calls: spec_fn(RunStart, int) -> PagedCall,
    (seen, read, sees): (HloMeaning, HloMeaning, HloMeaning),
    (w, c, live): (RunStart, int, int),
    (g, i): (int, int),
    (t, r, o): (int, int, int),
)
    requires
        finds_pages(z, (q, lists), (read, sees)),
        takes_pages(z, (a.array, a.wide, lines), read, seen),
        calls_of(calls, (z.lists, lines, a), lists) && calls(w, c).tables_right(live),
        z.reach_all() && a.places == z.window,
        row_of_group((z, q), calls(w, c), (w, c), (g, i), (t, r, o)),
    ensures
        ({
            let x = calls(w, c);
            let members = last_rows_of(x, ((a.array)(w), a.wide), (t, r), z.window);
            stands_in_pages(
                (seen(w), sees(w)),
                (c, g, i),
                (z.places(), place_in_pages(z, o, x.position(t, r) - (members.len() - 1))),
                members,
            )
        }),
{
    let (x, page) = (calls(w, c), z.lists.page);
    let (own, n) = (x.position(t, r), rows_there(x, (t, r), z.window));
    let members = last_rows_of(x, ((a.array)(w), a.wide), (t, r), z.window);
    let from = oldest(o, z.window) / page;
    let first = place_in_pages(z, o, own - (n - 1));
    let given = (z, q, lists);
    lemma_place_of_row(x, live, t, r);
    lemma_first_page(oldest(o, z.window), page);
    assert(x.chip == c && x.z.requests == z.lists.requests && 0 < a.wide && own < z.lists.listed
        * page) by {
        reveal(calls_of);
        reveal(PagedCall::tables_right);
        reveal(PagedCall::lengths_right);
    }
    assert(members.len() == n && 0 < n && first + n == own + 1 - from * page);
    assert(0 <= first && first + n <= z.places());
    assert(finds_group(z, (q, lists), (read, sees), (w, c), (g, r, from))) by {
        reveal(finds_pages);
    }
    assert forall|k: int| 0 <= k < z.places() implies #[trigger] number_at(sees(w), c, (g, i), k)
        == truth(first <= k < first + n) by {
        let j = from * page + k;
        assert(0 <= from * page) by {
            lemma_mul_nonnegative(from, page);
        }
        assert((own - z.window < j <= own) == (first <= k < first + n));
    }
    assert forall|k: int, e: int|
        first <= k < first + n && 0 <= e < members[k - first].len() implies #[trigger] number_at(
        seen(w),
        c,
        (g, k),
        e,
    ) == members[k - first].get(e) by {
        let m = k - first;
        lemma_one_in_pages(
            given,
            (lines, a),
            calls,
            (seen, read, sees),
            (w, c, live),
            (g, r, o, k, e),
        );
        assert(own - (n - 1) + m == from * page + k);
    }
}

} // verus!
