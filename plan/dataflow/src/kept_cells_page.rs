//! **Page facts speak of exactly their lists** (`kept_cells::speaks_of`): the entry fact and the
//! exit fact of a paged value, against the list "each position of each request that the fact
//! counts, in the cell that the block table names". They differ in one thing, how many positions
//! they count (`PositionsOf`): an entry fact those before the record's own, an exit fact all.
//!
//! Where a record can be (`page_place`): the lengths and starts of the requests in use are written,
//! no request has more positions than the fact's box, each page of a position that counts is
//! written and no number below 0, and the pool has an address.
//!
//! Where old pages have left (`entry_page`), the list begins at the first page that a request still
//! has, `first_listed_position`, and page `i / rows` stands at entry `i / rows - first`. A fact of
//! a store that keeps every page names no such number, and its list begins at 0.
//!
//! A value kept once in `n` positions has a row for each `n` that are closed. The list then runs
//! over the cached positions: row `i` is in the cell that a value with a row a position keeps
//! position `i` in, and its key is the last position that it stands for, `closing_place(n, i)`,
//! which counts as any position does. With `n = 1` it is the list of positions.
//!
//! `page_form` asks two things that `kept_named` does not. `page_exact`: the fact has no guard
//! beside the three (the count, and the position's page both ways), and its box is as long as a row
//! of the block table, if every page stays. And an exit fact has the two page guards
//! (`found_by_page`), which `kept_named` asks of entry facts only. Without them it would speak of
//! other cells too.
use crate::entry_page::ReleasedPageCounts;
#[cfg(verus_keep_ghost)]
use crate::entry_page::{first_page, lies_at};
#[cfg(verus_keep_ghost)]
use crate::kept_cells::*;
#[cfg(verus_keep_ghost)]
use crate::kept_covers::*;
use crate::kept_covers::RowGuard;
#[cfg(verus_keep_ghost)]
use crate::kept_named::*;
use crate::kept_named::PageKey;
#[cfg(verus_keep_ghost)]
use crate::kept_reads::*;
use crate::kept_reads::ReadGuard;
#[cfg(verus_keep_ghost)]
use crate::kv_terms::*;
#[cfg(verus_keep_ghost)]
use crate::kept_cache_writes::{
    lemma_paged_addr, lemma_paged_box, lemma_paged_cell, lemma_paged_places,
    lemma_point_in_cached_position, stores_cached_positions, cached_position_bytes,
};
use crate::kept_cache_writes::PagedCacheLayout;
#[cfg(verus_keep_ghost)]
use crate::values_kv::lemma_box5;
#[cfg(verus_keep_ghost)]
use coral_math::blocks::{lemma_place_order, closing_place};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// Batched request `s` and page `j` of a fact, as a point.
// verus-lint: allow(no-new-open-spec): one point
pub open spec fn request_page_point(s: int, j: int) -> Point {
    seq![0, 0, s, j, 0]
}

/// The unit in entry `j` of request `s`'s row of the block table.
// verus-lint: allow(no-new-open-spec): one word
pub open spec fn page_of(m: Mem, args: Args, k: PageKey, s: int, j: int) -> Option<int> {
    word_value(m, args, request_page_point(s, j), page_word(k))
}

/// Which positions of a request a fact speaks of, by the guard that counts them.
pub ghost enum PositionsOf {
    /// Those before the record's own: an entry fact.
    Old(ReadGuard),
    /// All of them, the record's own too: an exit fact.
    All(RowGuard),
}

/// The words and the coordinates of the count.
// verus-lint: allow(no-new-open-spec): one field of each case
pub open spec fn len_of(n: PositionsOf) -> RowGuard {
    match n {
        PositionsOf::Old(h) => h.len,
        PositionsOf::All(g) => g,
    }
}

/// The guard that counts.
// verus-lint: allow(no-new-open-spec): one guard of each case
pub open spec fn count_guard(n: PositionsOf) -> Affine {
    match n {
        PositionsOf::Old(h) => old_guard(h),
        PositionsOf::All(g) => length_guard(g),
    }
}

/// **How many positions of request `s` the fact speaks of**: its length, less the record's own rows
/// for an entry fact. `None` where a word of it is not there.
// verus-lint: allow(no-new-open-spec): one sum of three words, or one word
pub open spec fn upto(m: Mem, args: Args, n: PositionsOf, s: int) -> Option<int> {
    let p = request_page_point(s, 0);
    match n {
        PositionsOf::Old(h) => match (
            word_value(m, args, p, length_word(h.len)),
            word_value(m, args, p, start_word(h, 1)),
            word_value(m, args, p, start_word(h, 0)),
        ) {
            (Some(l), Some(hi), Some(lo)) => Some(l - (hi - lo)),
            _ => None,
        },
        PositionsOf::All(g) => word_value(m, args, p, length_word(g)),
    }
}

/// The positions that one row of the fact stands for.
// verus-lint: allow(no-new-open-spec): one field
pub open spec fn positions_covered(n: PositionsOf) -> int {
    len_of(n).places as int
}

/// The number of requests of the record.
// verus-lint: allow(no-new-open-spec): one parameter
pub open spec fn requests(args: Args, n: PositionsOf) -> int {
    args.ints[ParamId(len_of(n).reqs as nat)]
}

/// The first cached position that a request's row of the block table lists: 0 for a store that
/// keeps every page.
pub type FirstListedPosition = spec_fn(Mem, Args, int) -> int;

/// Cached position `i` of request `s`, from its first one on, is pair `p`: its cell, and the key
/// (request, the last position that the row stands for).
#[verifier::opaque]
pub open spec fn page_pair(
    m: Mem,
    args: Args,
    k: PageKey,
    n: PositionsOf,
    first: FirstListedPosition,
    at: (int, int),
    p: (int, ItemKey),
) -> bool {
    let (s, i) = at;
    &&& 0 <= s < requests(args, n) && 0 <= i && first(m, args, s) <= i && (upto(
        m,
        args,
        n,
        s,
    ) matches Some(u) && closing_place(positions_covered(n), i) < u)
    &&& page_of(m, args, k, s, (i - first(m, args, s)) / (k.rows as int)) matches Some(g) && p.0
        == k.rows * g + i % (k.rows as int)
    &&& p.1 == (ItemKey { group: s, index: closing_place(positions_covered(n), i) })
}

/// Pair `p` is a cached position that the fact counts.
#[verifier::opaque]
pub open spec fn page_listed(
    m: Mem,
    args: Args,
    k: PageKey,
    n: PositionsOf,
    first: FirstListedPosition,
    p: (int, ItemKey),
) -> bool {
    exists|at: (int, int)| #[trigger] page_pair(m, args, k, n, first, at, p)
}

/// **The list of a paged value**: every cached position of every request that the fact counts, from
/// the table row's first one on.
// verus-lint: allow(no-new-open-spec): the list by its one pair
pub open spec fn page_list(k: PageKey, n: PositionsOf, first: FirstListedPosition) -> PairList {
    |m: Mem, args: Args| ISet::new(|p: (int, ItemKey)| page_listed(m, args, k, n, first, p))
}

/// A number as a term.
// verus-lint: allow(no-new-open-spec): one constant term
pub open spec fn number(c: int) -> Linear {
    Linear { constant: c, terms: seq![], stride_terms: seq![] }
}

/// A fact about a paged value, with what the checks read off it.
pub ghost struct PageFact {
    /// The fact.
    pub a: MemAssert,
    /// The cells of its buffer.
    pub c: PagedCacheLayout,
    /// Its block table.
    pub k: PageKey,
    /// The table of how many pages of each request have left; `None`: every page stays.
    pub first: Option<ReleasedPageCounts>,
    /// The positions that it counts.
    pub n: PositionsOf,
    /// The cached positions that its box has.
    pub most: int,
}

/// The first cached position that the fact's table row of a request lists.
// verus-lint: allow(no-new-open-spec): one product
pub open spec fn first_listed_position(f: PageFact) -> FirstListedPosition {
    |m: Mem, args: Args, s: int| f.k.rows * first_page(m, args, f.first, s)->Some_0
}

/// Request `s`'s words are there, and in range: how many positions count, no more than those of the
/// rows that the fact's box has, how many pages have left, and each page of a row that counts.
/// Where pages have left, the rows that count fit the request's row of the block table: the word
/// after it is the next request's.
#[verifier::opaque]
pub open spec fn request_there(m: Mem, args: Args, f: PageFact, s: int) -> bool {
    &&& upto(m, args, f.n, s) matches Some(u) && first_page(m, args, f.first, s) matches Some(y)
        && {
        &&& u <= closing_place(positions_covered(f.n), f.most) && 0 <= y && (f.first is Some ==> u
            <= closing_place(positions_covered(f.n), f.k.rows * (y + f.k.width)))
        &&& forall|j: int|
            0 <= j && closing_place(positions_covered(f.n), f.k.rows * (j + y)) < u ==> (
            #[trigger] page_of(m, args, f.k, s, j) matches Some(g) && 0 <= g)
    }
}

/// The words of each request that the fact counts are there.
#[verifier::opaque]
pub open spec fn requests_there(m: Mem, args: Args, f: PageFact) -> bool {
    forall|s: int| 0 <= s < requests(args, f.n) ==> #[trigger] request_there(m, args, f, s)
}

/// **Where a record can be**, for a paged value.
// verus-lint: allow(no-new-open-spec): the place by its requests
pub open spec fn page_place(f: PageFact) -> RecordPlace {
    |m: Mem, args: Args|
        args.ints.contains_key(ParamId(len_of(f.n).reqs as nat)) && args.base.contains_key(
            f.c.layout.pool,
        ) && requests_there(m, args, f)
}

/// The fact counts the rows whose last position is one of `n`, on coordinate 0, of the requests of
/// the record, on coordinate 2.
#[verifier::opaque]
pub open spec fn counts_cached_positions(a: MemAssert, n: PositionsOf) -> bool {
    a matches MemAssert::Stores { view, .. } && bounds_plain(view.bounds, len_of(n))
        && view.guards.contains(count_guard(n)) && len_of(n).row == 2 && len_of(n).pos == 0 && 0
        < positions_covered(n)
}

/// The fact finds its rows by its block table, and by its table of the pages that have left.
#[verifier::opaque]
pub open spec fn fact_found(f: PageFact) -> bool {
    found_at(f.a, f.k, f.first)
}

/// **The form of a page fact, at the entry and at the exit.**
// verus-lint: allow(no-new-open-spec): five predicates that each stay closed or opaque
pub open spec fn page_form(f: PageFact) -> bool {
    stores_cached_positions(f.a, f.c) && fact_found(f) && named_by_cached_position(
        f.a,
        positions_covered(f.n),
    ) && counts_cached_positions(f.a, f.n) && page_exact(f)
}

/// The fact's guards are the three and no more, and its box holds `most` cached positions: a row of
/// the block table, if every page stays.
#[verifier::opaque]
pub open spec fn page_exact(f: PageFact) -> bool {
    f.a matches MemAssert::Stores { view, .. } && {
        &&& forall|i: int|
            0 <= i < view.guards.len() ==> #[trigger] view.guards[i] == count_guard(f.n)
                || view.guards[i] == page_guard_at(f.k, f.first, 1) || view.guards[i]
                == page_guard_at(f.k, f.first, -1)
        &&& view.bounds.len() == 5 && view.bounds[0] == number(f.most) && view.bounds[3] == number(
            f.k.width as int,
        ) && (f.first is None ==> f.most == f.k.rows * f.k.width)
        &&& 0 < f.c.layout.elements_per_row && 0 < f.k.width
    }
}

/// An entry fact that the checks accept counts the older rows.
pub proof fn lemma_entry_counts(
    a: MemAssert,
    k: PageKey,
    f: Option<ReleasedPageCounts>,
    h: ReadGuard,
)
    requires
        found_at(a, k, f) && reads_from(a, h, f) && 0 < h.len.places,
    ensures
        counts_cached_positions(a, PositionsOf::Old(h)),
{
    lemma_count_dims(a, k, f, h);
    reveal(reads_from);
    reveal(guards_from);
    reveal(counts_cached_positions);
}

/// **A page fact's cache has the rows of its pages, and its one cell loads the page word.**
pub proof fn lemma_fact_cached_positions(f: PageFact)
    requires
        page_form(f),
    ensures
        f.c.rows_per_page == f.k.rows && 0 < f.k.rows,
        f.a matches MemAssert::Stores { view, .. } && view.rank == 5 && view.cells.len() == 1
            && view.cells[0].buffer == f.c.layout.pool && view.cells[0].offset.words.len() == 1
            && view.cells[0].offset.words[0].1 == page_word(f.k),
{
    lemma_paged_cell(f.a, f.c);
    reveal(fact_found);
    reveal(cells_load);
}

/// **A row of a page fact stands for as many positions as its name says**: the number in the name
/// is the last of them.
pub proof fn lemma_fact_places(f: PageFact)
    requires
        page_form(f),
    ensures
        f.a matches MemAssert::Stores { target, .. } && positions_covered(f.n)
            == target.index.linear.constant + 1,
        1 <= positions_covered(f.n),
{
    lemma_cache_places(f.a, f.c, positions_covered(f.n));
    lemma_paged_places(f.a, f.c);
}

/// **The cache has as many places a row as the fact's name says**, so all facts in one cache name a
/// row alike.
pub proof fn lemma_cache_places(a: MemAssert, c: PagedCacheLayout, n: int)
    requires
        stores_cached_positions(a, c) && named_by_cached_position(a, n),
    ensures
        c.places == n && 1 <= c.places,
{
    lemma_paged_places(a, c);
    reveal(named_by_cached_position);
    lemma_cached_position_key_constant(n);
}

/// **Where a point of the fact lies** (`lemma_point_lies`).
pub proof fn lemma_fact_point(f: PageFact, x: CellPoint)
    requires
        page_form(f),
        f.a matches MemAssert::Stores { view, .. } && point_ok(x.m, x.args, view, x.pt),
    ensures
        x.pt.len() == 5 && 0 <= x.pt[0] && 0 <= x.pt[2] && 0 <= x.pt[3] && 0 <= x.pt[4] < f.k.rows,
        first_page(x.m, x.args, f.first, x.pt[2]) matches Some(y) && lies_at(
            f.k.rows as int,
            y,
            x.pt[0],
            x.pt[3],
            x.pt[4],
        ),
{
    reveal(fact_found);
    lemma_point_lies(f.a, f.k, f.first, x.m, x.args, x.pt);
}

/// A word has one value at two points at which its index has one.
proof fn lemma_word_alike(m: Mem, args: Args, p: Point, q: Point, w: Word)
    requires
        eval_linear(args, p, w.index) == eval_linear(args, q, w.index),
    ensures
        word_value(m, args, p, w) == word_value(m, args, q, w),
{
}

/// The page word of a point is its request's and its page's.
pub(crate) proof fn lemma_point_page(m: Mem, args: Args, k: PageKey, pt: Point)
    requires
        pt.len() == 5,
    ensures
        word_value(m, args, pt, page_word(k)) == page_of(m, args, k, pt[2], pt[3]),
{
    let p = request_page_point(pt[2], pt[3]);
    lemma_page_index(k, args, pt);
    lemma_page_index(k, args, p);
    lemma_word_alike(m, args, pt, p, page_word(k));
}

/// The guard that counts has the count's value, less one, less the position that names the row.
pub(crate) proof fn lemma_count_guard(m: Mem, args: Args, n: PositionsOf, pt: Point)
    requires
        pt.len() == 5,
        len_of(n).row == 2 && len_of(n).pos == 0,
        upto(m, args, n, pt[2]) is Some,
    ensures
        eval_affine(m, args, pt, count_guard(n)) == Some(
            upto(m, args, n, pt[2])->Some_0 - 1 - closing_place(positions_covered(n), pt[0]),
        ),
{
    let (q, g) = (request_page_point(pt[2], 0), len_of(n));
    lemma_lin1(args, pt, g.at as int, (1, 2));
    lemma_lin1(args, q, g.at as int, (1, 2));
    lemma_word_alike(m, args, pt, q, length_word(g));
    match n {
        PositionsOf::Old(h) => {
            lemma_lin1(args, pt, h.starts_at + 1, (1, 2));
            lemma_lin1(args, q, h.starts_at + 1, (1, 2));
            lemma_word_alike(m, args, pt, q, start_word(h, 1));
            lemma_lin1(args, pt, h.starts_at + 0, (1, 2));
            lemma_lin1(args, q, h.starts_at + 0, (1, 2));
            lemma_word_alike(m, args, pt, q, start_word(h, 0));
            let (l, hi, lo) = (
                word_value(m, args, q, length_word(h.len)),
                word_value(m, args, q, start_word(h, 1)),
                word_value(m, args, q, start_word(h, 0)),
            );
            lemma_old_guard(m, args, pt, h, l->Some_0, hi->Some_0, lo->Some_0);
        },
        PositionsOf::All(g) => lemma_length_guard(m, args, pt, g),
    }
}

/// The key of a point: its request and the last position of its row.
pub(crate) proof fn lemma_point_key(a: MemAssert, n: int, x: CellPoint)
    requires
        named_by_cached_position(a, n),
        x.pt.len() == 5,
    ensures
        key_at(a, x) == Some(ItemKey { group: x.pt[2], index: closing_place(n, x.pt[0]) }),
{
    reveal(named_by_cached_position);
    lemma_coordinate(x.m, x.args, x.pt, 2);
    lemma_cached_position_key(x.m, x.args, x.pt, n);
}

/// A point of the fact finds the cell of its request's row.
proof fn lemma_page_point(f: PageFact, x: CellPoint, g: int)
    requires
        page_form(f),
        f.a matches MemAssert::Stores { view, .. } && in_box(x.args, x.pt, view.rank, view.bounds)
            && guards_hold(x.m, x.args, x.pt, view.guards),
        x.args.base.contains_key(f.c.layout.pool),
        word_value(x.m, x.args, x.pt, page_word(f.k)) == Some(g) && 0 <= g,
    ensures
        x.pt.len() == 5 && finds(f.a, f.c, x, f.k.rows * g + x.pt[4]),
{
    let (a, c, k) = (f.a, f.c, f.k);
    let view = a->Stores_view;
    lemma_fact_cached_positions(f);
    assert(cell_bytes(x.m, x.args, x.pt, view.cells[0]).subset_of(
        cached_position_bytes(x.args, c, k.rows * g + x.pt[4]),
    )) by {
        lemma_point_in_cached_position(x.m, x.args, a, c, x.pt, g);
    }
    assert(cell_addr(x.m, x.args, x.pt, view.cells[0]) is Some && 0 < view.cells[0].dtype.width)
        by {
        lemma_paged_addr(x.m, x.args, a, c, x.pt, g);
    }
    assert(x.pt.len() == 5 && 0 <= k.rows * g + x.pt[4]) by {
        reveal(fact_found);
        lemma_point_lies(a, k, f.first, x.m, x.args, x.pt);
        vstd::arithmetic::mul::lemma_mul_nonnegative(k.rows as int, g);
    }
    reveal(finds);
}

/// **A page fact speaks of exactly the rows that it counts**, wherever a record can be: the entry
/// fact of the older rows, the exit fact of all.
pub proof fn lemma_page_speaks(f: PageFact)
    requires
        page_form(f),
    ensures
        speaks_of(f.a, f.c, page_place(f), page_list(f.k, f.n, first_listed_position(f))),
{
    let (a, c) = (f.a, f.c);
    lemma_fact_cached_positions(f);
    let (w, l, view) = (
        page_place(f),
        page_list(f.k, f.n, first_listed_position(f)),
        a->Stores_view,
    );
    assert forall|x: CellPoint|
        w(x.m, x.args) && #[trigger] in_box(x.args, x.pt, view.rank, view.bounds) implies {
        &&& guards_defined(x.m, x.args, x.pt, view.guards) && eval_affine(
            x.m,
            x.args,
            x.pt,
            a->Stores_target.element,
        ) is Some
        &&& guards_hold(x.m, x.args, x.pt, view.guards) ==> exists|v: int| #[trigger]
            finds(a, c, x, v) && key_at(a, x) is Some && l(x.m, x.args).contains(
                (v, key_at(a, x)->Some_0),
            )
    } by {
        lemma_box_defined(f, x);
        if guards_hold(x.m, x.args, x.pt, view.guards) {
            lemma_counted_listed(f, x);
        }
    }
    assert forall|m: Mem, args: Args, p: (int, ItemKey)|
        w(m, args) && #[trigger] l(m, args).contains(p) implies exists|x: CellPoint|
        x.m == m && x.args == args && #[trigger] finds(a, c, x, p.0) && key_at(a, x) == Some(
            p.1,
        ) by {
        reveal(page_listed);
        let at = choose|at: (int, int)| #[trigger]
            page_pair(m, args, f.k, f.n, first_listed_position(f), at, p);
        lemma_listed_found(f, (m, args), at, p);
    }
    reveal(speaks_of);
    reveal(speaks_within);
}

/// The request of a point of the box is one of the record's, and its words are there.
proof fn lemma_box_request(f: PageFact, x: CellPoint)
    requires
        page_form(f),
        page_place(f)(x.m, x.args),
        f.a matches MemAssert::Stores { view, .. } && in_box(x.args, x.pt, view.rank, view.bounds),
    ensures
        x.pt.len() == 5 && 0 <= x.pt[2] < requests(x.args, f.n),
        request_there(x.m, x.args, f, x.pt[2]),
        len_of(f.n).row == 2 && len_of(f.n).pos == 0 && 0 < positions_covered(f.n),
{
    lemma_paged_box(f.a, f.c);
    lemma_box5(x.args, x.pt, f.a->Stores_view.bounds);
    lemma_param_bound(x.args, x.pt, len_of(f.n).reqs);
    reveal(requests_there);
    reveal(counts_cached_positions);
    reveal(bounds_plain);
}

/// At every point of the box each guard has a value, and the element has one.
proof fn lemma_box_defined(f: PageFact, x: CellPoint)
    requires
        page_form(f),
        page_place(f)(x.m, x.args),
        f.a matches MemAssert::Stores { view, .. } && in_box(x.args, x.pt, view.rank, view.bounds),
    ensures
        f.a matches MemAssert::Stores { view, target } && guards_defined(
            x.m,
            x.args,
            x.pt,
            view.guards,
        ) && eval_affine(x.m, x.args, x.pt, target.element) is Some,
{
    lemma_box_request(f, x);
    let (view, target) = (f.a->Stores_view, f.a->Stores_target);
    assert(guards_defined(x.m, x.args, x.pt, view.guards)) by {
        assert(upto(x.m, x.args, f.n, x.pt[2]) is Some && first_page(
            x.m,
            x.args,
            f.first,
            x.pt[2],
        ) is Some) by {
            reveal(request_there);
        }
        lemma_count_guard(x.m, x.args, f.n, x.pt);
        lemma_page_guard_at(x.m, x.args, x.pt, f.k, f.first, 1);
        lemma_page_guard_at(x.m, x.args, x.pt, f.k, f.first, -1);
        reveal(page_exact);
    }
    assert(eval_affine(x.m, x.args, x.pt, target.element) is Some) by {
        reveal(fact_found);
        lemma_reads_box(
            target.element.linear,
            2,
            view.bounds,
            x.args,
            x.pt,
            target.element.linear.terms.len(),
        );
        assert(target.element.words =~= seq![]);
        lemma_aff_w0(x.m, x.args, x.pt, target.element.linear);
    }
}

/// A point that counts is at a row whose last position is below the count.
proof fn lemma_counted_below(f: PageFact, x: CellPoint, u: int)
    requires
        counts_cached_positions(f.a, f.n) && x.pt.len() == 5,
        upto(x.m, x.args, f.n, x.pt[2]) == Some(u),
        guards_hold(x.m, x.args, x.pt, f.a->Stores_view.guards),
    ensures
        closing_place(positions_covered(f.n), x.pt[0]) < u,
{
    reveal(counts_cached_positions);
    lemma_count_guard(x.m, x.args, f.n, x.pt);
    let gs = f.a->Stores_view.guards;
    let i = choose|i: int| 0 <= i < gs.len() && gs[i] == count_guard(f.n);
    assert(eval_affine(x.m, x.args, x.pt, gs[i])->Some_0 >= 0);
}

/// The first half: a point that counts is on the list.
proof fn lemma_counted_listed(f: PageFact, x: CellPoint)
    requires
        page_form(f),
        page_place(f)(x.m, x.args),
        f.a matches MemAssert::Stores { view, .. } && in_box(x.args, x.pt, view.rank, view.bounds)
            && guards_hold(x.m, x.args, x.pt, view.guards),
    ensures
        exists|v: int| #[trigger]
            finds(f.a, f.c, x, v) && key_at(f.a, x) is Some && page_list(
                f.k,
                f.n,
                first_listed_position(f),
            )(x.m, x.args).contains((v, key_at(f.a, x)->Some_0)),
{
    let (a, c, k, n, first) = (f.a, f.c, f.k, f.n, first_listed_position(f));
    let (m, args, pt, r) = (x.m, x.args, x.pt, f.k.rows as int);
    lemma_fact_point(f, x);
    lemma_point_page(m, args, k, pt);
    let (i, s, j) = (pt[0], pt[2], pt[3]);
    let y = first_page(m, args, f.first, s)->Some_0;
    lemma_box_request(f, x);
    assert(upto(m, args, n, s) is Some && 0 <= y) by {
        reveal(request_there);
    }
    let u = upto(m, args, n, s)->Some_0;
    lemma_counted_below(f, x, u);
    let g = page_of(m, args, k, s, j);
    assert(g is Some && 0 <= g->Some_0) by {
        assert(r * (j + y) <= i);
        lemma_place_order(positions_covered(n), r * (j + y), i);
        reveal(request_there);
    }
    lemma_page_point(f, x, g->Some_0);
    lemma_point_key(a, positions_covered(n), x);
    let p = (
        k.rows * g->Some_0 + pt[4],
        ItemKey { group: s, index: closing_place(positions_covered(n), i) },
    );
    assert(page_pair(m, args, k, n, first, (s, i), p)) by {
        coral_math::index::lemma_page_entry_from(r, y, i, j, pt[4]);
        reveal(page_pair);
    }
    assert(page_listed(m, args, k, n, first, p)) by {
        reveal(page_listed);
    }
    assert(page_list(k, n, first)(m, args).contains(p));
}

/// Cached position `i` of request `s`, of which `y` pages have left, as a point of the fact,
/// element 0.
// verus-lint: allow(no-new-open-spec): one point
pub open spec fn position_point(k: PageKey, s: int, i: int, y: int) -> Point {
    seq![i, 0, s, i / (k.rows as int) - y, i % (k.rows as int)]
}

/// It lies where it should.
proof fn lemma_position_lies(k: PageKey, s: int, i: int, y: int)
    requires
        0 < k.rows,
    ensures
        ({
            let pt = position_point(k, s, i, y);
            pt.len() == 5 && lies_at(k.rows as int, y, pt[0], pt[3], pt[4])
        }),
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(i, k.rows as int);
    vstd::arithmetic::div_mod::lemma_mod_bound(i, k.rows as int);
}

/// It is in the box.
proof fn lemma_position_in_box(f: PageFact, args: Args, s: int, i: int, y: int)
    requires
        page_form(f),
        args.ints.contains_key(ParamId(len_of(f.n).reqs as nat)),
        0 <= s < requests(args, f.n) && 0 <= i < f.most && f.k.rows * y <= i < f.k.rows * (y
            + f.k.width),
    ensures
        f.a matches MemAssert::Stores { view, .. } && in_box(
            args,
            position_point(f.k, s, i, y),
            view.rank,
            view.bounds,
        ),
{
    let (a, c, k, n, most) = (f.a, f.c, f.k, f.n, f.most);
    let (r, pt) = (k.rows as int, position_point(k, s, i, y));
    lemma_fact_cached_positions(f);
    lemma_paged_box(a, c);
    let view = a->Stores_view;
    lemma_position_lies(k, s, i, y);
    coral_math::index::lemma_page_entry_moves(r, k.width as int, (y, y), i, pt[3], pt[4]);
    assert(0 < c.layout.elements_per_row && view.bounds[0] == number(most) && view.bounds[3]
        == number(k.width as int)) by {
        reveal(page_exact);
    }
    assert(view.bounds[2] == Linear {
        constant: 0,
        terms: seq![(1int, Var::Param(ParamId(len_of(n).reqs as nat)))],
        stride_terms: seq![],
    }) by {
        reveal(counts_cached_positions);
        reveal(bounds_plain);
    }
    lemma_lin0(args, pt, most);
    lemma_lin0(args, pt, c.layout.elements_per_row);
    lemma_lin0(args, pt, k.width as int);
    lemma_lin0(args, pt, c.rows_per_page);
    lemma_param_bound(args, pt, len_of(n).reqs);
}

/// The two page guards are 0 there.
proof fn lemma_position_guards(f: PageFact, m: Mem, args: Args, s: int, i: int, y: int)
    requires
        0 < f.k.rows && first_page(m, args, f.first, s) == Some(y),
    ensures
        eval_affine(m, args, position_point(f.k, s, i, y), page_guard_at(f.k, f.first, 1)) == Some(
            0int,
        ),
        eval_affine(m, args, position_point(f.k, s, i, y), page_guard_at(f.k, f.first, -1)) == Some(
            0int,
        ),
{
    hide(eval_affine);
    hide(first_page);
    let (k, r, pt) = (f.k, f.k.rows as int, position_point(f.k, s, i, y));
    lemma_position_lies(k, s, i, y);
    lemma_page_guard_at(m, args, pt, k, f.first, 1);
    lemma_page_guard_at(m, args, pt, k, f.first, -1);
    vstd::arithmetic::mul::lemma_mul_unary_negation(r, pt[3] + y);
    assert(1 * r == r && (-1) * r == -r);
}

/// Its guards hold, if the fact counts it.
proof fn lemma_position_counts(f: PageFact, m: Mem, args: Args, s: int, i: int, y: int)
    requires
        page_form(f),
        first_page(m, args, f.first, s) == Some(y),
        upto(m, args, f.n, s) matches Some(u) && closing_place(positions_covered(f.n), i) < u,
    ensures
        f.a matches MemAssert::Stores { view, .. } && guards_hold(
            m,
            args,
            position_point(f.k, s, i, y),
            view.guards,
        ),
{
    // Hidden: 1,480,574 with it, 1,670,143 without (dearest of four seeds).
    hide(eval_affine);
    hide(first_page);
    let pt = position_point(f.k, s, i, y);
    lemma_fact_cached_positions(f);
    assert(len_of(f.n).row == 2 && len_of(f.n).pos == 0) by {
        reveal(counts_cached_positions);
    }
    lemma_position_guards(f, m, args, s, i, y);
    lemma_count_guard(m, args, f.n, pt);
    reveal(page_exact);
}

/// The words after a pair of the list. Nothing here is about the fact's points.
proof fn lemma_pair_words(f: PageFact, ma: (Mem, Args), at: (int, int), p: (int, ItemKey)) -> (gy: (
    int,
    int,
))
    requires
        page_form(f),
        page_place(f)(ma.0, ma.1),
        page_pair(ma.0, ma.1, f.k, f.n, first_listed_position(f), at, p),
    ensures
        0 <= at.0 < requests(ma.1, f.n) && 0 <= at.1 < f.most && (upto(
            ma.0,
            ma.1,
            f.n,
            at.0,
        ) matches Some(u) && closing_place(positions_covered(f.n), at.1) < u),
        first_page(ma.0, ma.1, f.first, at.0) == Some(gy.1) && f.k.rows * gy.1 <= at.1 < f.k.rows
            * (gy.1 + f.k.width),
        page_of(ma.0, ma.1, f.k, at.0, at.1 / (f.k.rows as int) - gy.1) == Some(gy.0) && 0 <= gy.0,
        p == (
            f.k.rows * gy.0 + at.1 % (f.k.rows as int),
            ItemKey { group: at.0, index: closing_place(positions_covered(f.n), at.1) },
        ),
{
    let (k, n) = (f.k, positions_covered(f.n));
    let ((m, args), (s, i), r) = (ma, at, k.rows as int);
    reveal(page_pair);
    assert(request_there(m, args, f, s)) by {
        reveal(requests_there);
    }
    let (u, y) = (upto(m, args, f.n, s)->Some_0, first_page(m, args, f.first, s)->Some_0);
    assert(first_page(m, args, f.first, s) is Some && 0 <= y && i < f.most && (f.first is Some ==> i
        < r * (y + k.width))) by {
        reveal(request_there);
        reveal(counts_cached_positions);
        lemma_place_order(n, i, f.most);
        lemma_place_order(n, i, r * (y + k.width));
    }
    assert(f.first is None ==> y == 0 && f.most == r * (y + k.width)) by {
        reveal(page_exact);
    }
    lemma_fact_cached_positions(f);
    lemma_position_lies(k, s, i, y);
    let j = i / r - y;
    coral_math::index::lemma_page_entry_moves(r, k.width as int, (y, y), i, j, i % r);
    coral_math::index::lemma_page_entry_from(r, y, i, j, i % r);
    let g = page_of(m, args, k, s, j)->Some_0;
    assert(0 <= g) by {
        assert(r * (j + y) <= i);
        reveal(counts_cached_positions);
        lemma_place_order(n, r * (j + y), i);
        reveal(request_there);
    }
    (g, y)
}

/// The point of a position that counts finds its cell, on the unit `g` that its entry names.
proof fn lemma_position_found(f: PageFact, ma: (Mem, Args), s: int, i: int, gy: (int, int))
    requires
        page_form(f),
        page_place(f)(ma.0, ma.1),
        0 <= s < requests(ma.1, f.n) && 0 <= i < f.most && (upto(ma.0, ma.1, f.n, s) matches Some(u)
            && closing_place(positions_covered(f.n), i) < u),
        first_page(ma.0, ma.1, f.first, s) == Some(gy.1) && f.k.rows * gy.1 <= i < f.k.rows * (gy.1
            + f.k.width),
        page_of(ma.0, ma.1, f.k, s, i / (f.k.rows as int) - gy.1) == Some(gy.0) && 0 <= gy.0,
    ensures
        finds(
            f.a,
            f.c,
            CellPoint { m: ma.0, args: ma.1, pt: position_point(f.k, s, i, gy.1) },
            f.k.rows * gy.0 + i % (f.k.rows as int),
        ),
{
    let ((m, args), (g, y)) = (ma, gy);
    let pt = position_point(f.k, s, i, y);
    lemma_position_in_box(f, args, s, i, y);
    lemma_position_counts(f, m, args, s, i, y);
    lemma_point_page(m, args, f.k, pt);
    lemma_page_point(f, CellPoint { m, args, pt }, g);
}

/// The second half: a pair of the list has a point.
proof fn lemma_listed_found(f: PageFact, ma: (Mem, Args), at: (int, int), p: (int, ItemKey))
    requires
        page_form(f),
        page_place(f)(ma.0, ma.1),
        page_pair(ma.0, ma.1, f.k, f.n, first_listed_position(f), at, p),
    ensures
        exists|x: CellPoint|
            x.m == ma.0 && x.args == ma.1 && #[trigger] finds(f.a, f.c, x, p.0) && key_at(f.a, x)
                == Some(p.1),
{
    // Hidden: 1,715,350 with it, 1,885,806 without (dearest of four seeds).
    hide(key_at);
    let (g, y) = lemma_pair_words(f, ma, at, p);
    let x = CellPoint { m: ma.0, args: ma.1, pt: position_point(f.k, at.0, at.1, y) };
    lemma_position_found(f, ma, at.0, at.1, (g, y));
    lemma_point_key(f.a, positions_covered(f.n), x);
    assert(finds(f.a, f.c, x, p.0) && key_at(f.a, x) == Some(p.1));
}

/// The bound that is a parameter.
pub(crate) proof fn lemma_param_bound(args: Args, pt: Point, p: u64)
    ensures
        eval_linear(
            args,
            pt,
            Linear {
                constant: 0,
                terms: seq![(1int, Var::Param(ParamId(p as nat)))],
                stride_terms: seq![],
            },
        ) == (if args.ints.contains_key(ParamId(p as nat)) {
            Some(args.ints[ParamId(p as nat)])
        } else {
            None
        }),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
}

} // verus!
