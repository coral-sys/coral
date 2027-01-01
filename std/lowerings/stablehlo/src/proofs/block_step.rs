//! **How the rows of a step stand where they are computed** (`emit/blocks/kept.rs`): in groups that
//! read together, or each by itself, and that each of them asks for its own request's rows at its
//! own position.
//!
//! - **Of one request** (`of_one_request`): the rows that count in a group are live, stand behind
//!   the group's first row, and are of the request that it is of. Three layouts have it: the groups
//!   that the host's tables lay out (`lemma_groups_of_one_request`), the single rows beside them
//!   (`lemma_singles_of_one_request`), and a step whose rows each read for themselves
//!   (`lemma_each_of_one_request`).
//! - **Where they stand** (`lemma_row_in_its_group`): a row that counts has its position among the
//!   positions of its request, and its group begins at the position of the group's first row.
#[cfg(verus_keep_ghost)]
use super::{
    attended::*, attention::*, block_groups::*, block_rounds::is_truth, block_told::*,
    last_pages::*, last_rows::*, rows_stand::*,
};
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Order, Ty};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{indices::lemma_two, picked::lemma_row_taken, rows::typed_as};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The rows of a group
/// The rows of a step as they are laid in groups.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub ghost struct RowsLaid {
    /// `[groups, many]`: which row stands there.
    pub row: HloMeaning,
    /// The same shape: whether it counts there.
    pub counts: HloMeaning,
    /// The groups.
    pub groups: int,
    /// The rows of each.
    pub many: int,
}

impl RowsLaid {
    /// The row at place `p` of group `m`.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn row_at(self, at: (RunStart, int), (m, p): (int, int)) -> int {
        told_at((self.row)(at.0), at.1, (m, p))->Int_0
    }

    /// It counts there.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn counts_at(self, at: (RunStart, int), (m, p): (int, int)) -> bool {
        told_at((self.counts)(at.0), at.1, (m, p)) == truth(true)
    }
}

/// The row at place `p` of group `m` is a live one behind the group's first, and of its request.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn stands_with_the_first(
    l: RowsLaid,
    x: PagedCall,
    at: (RunStart, int),
    live: int,
    (m, p): (int, int),
) -> bool {
    let (f, k) = (l.row_at(at, (m, 0)), l.row_at(at, (m, p)));
    &&& told_at((l.row)(at.0), at.1, (m, 0)) is Int && told_at((l.row)(at.0), at.1, (m, p)) is Int
    &&& 0 <= f <= k < f + l.many && k < live
    &&& forall|r: int|
        #![trigger x.is_row_of(k, r)]
        #![trigger x.is_row_of(f, r)]
        x.is_row_of(k, r) <==> x.is_row_of(f, r)
}

/// **The rows that count in a group are of one request.**
#[verifier::opaque]
pub open spec fn of_one_request(l: RowsLaid, x: PagedCall, at: (RunStart, int), live: int) -> bool {
    &&& forall|m: int, p: int|
        0 <= m < l.groups && 0 <= p < l.many ==> is_truth(
            #[trigger] told_at((l.counts)(at.0), at.1, (m, p)),
        )
    &&& forall|m: int, p: int|
        0 <= m < l.groups && 0 <= p < l.many && #[trigger] l.counts_at(at, (m, p))
            ==> stands_with_the_first(l, x, at, live, (m, p))
}

/// The layout by the host's tables.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn rows_laid(laid: (HloMeaning, HloMeaning), groups: u64, many: u64) -> RowsLaid {
    RowsLaid { row: laid.0, counts: laid.1, groups: groups as int, many: many as int }
}

/// A live row is of a request below `q`, if that one begins behind it.
proof fn lemma_has_a_request(x: PagedCall, live: int, k: int, q: int) -> (r: int)
    requires
        x.rows_by_request(live) && 0 <= q <= x.z.requests && 0 <= k < x.start(q),
    ensures
        x.is_row_of(k, r),
    decreases q,
{
    reveal(PagedCall::rows_by_request);
    if q == 0 {
        0
    } else if x.start(q - 1) <= k {
        assert(x.start(q - 1 + 1) == x.start(q));
        q - 1
    } else {
        lemma_has_a_request(x, live, k, q - 1)
    }
}

/// What stands at one place of the layout.
proof fn lemma_place_holds(
    (z, s): (GroupSizes, SeatTables),
    laid: (HloMeaning, HloMeaning),
    (first, lists, many): (int, u64, u64),
    (at, live): ((RunStart, int), int),
    (m, p): (int, int),
)
    requires
        seats_right(z, s, at, live) && laid_out(z, s, laid, (first, lists, many)),
        0 <= m < lists && 0 <= p < many,
    ensures
        place_holds(z, s, laid, at, (m, p), first),
{
    reveal(laid_out);
}

/// **The groups that the tables lay out are of one request each.**
pub(crate) proof fn lemma_groups_of_one_request(
    (z, s): (GroupSizes, SeatTables),
    laid: (HloMeaning, HloMeaning),
    x: PagedCall,
    (at, live): ((RunStart, int), int),
)
    requires
        x.tables_right(live) && seats_right(z, s, at, live) && groups_by_request(
            (z, s),
            x,
            at,
            live,
        ),
        0 <= x.z.requests && 0 < z.many && laid_out(z, s, laid, (0, z.groups, z.many)),
        begin_with_their_first(z, s, laid.0),
    ensures
        of_one_request(rows_laid(laid, z.groups, z.many), x, at, live),
{
    let l = rows_laid(laid, z.groups, z.many);
    assert(x.rows_by_request(live)) by {
        reveal(PagedCall::tables_right);
    }
    assert forall|m: int, p: int| 0 <= m < l.groups && 0 <= p < l.many implies is_truth(
        #[trigger] told_at((l.counts)(at.0), at.1, (m, p)),
    ) && (l.counts_at(at, (m, p)) ==> stands_with_the_first(l, x, at, live, (m, p))) by {
        lemma_place_holds((z, s), laid, (0, z.groups, z.many), (at, live), (m, p));
        assert(row_there(laid.1, at, (m, p)) == told_at((l.counts)(at.0), at.1, (m, p)));
        if l.counts_at(at, (m, p)) {
            lemma_row_behind_its_first((z, s), laid, x, (at, live), (m, p));
        }
    }
    reveal(of_one_request);
}

/// One row that counts in a group of the tables.
proof fn lemma_row_behind_its_first(
    (z, s): (GroupSizes, SeatTables),
    laid: (HloMeaning, HloMeaning),
    x: PagedCall,
    (at, live): ((RunStart, int), int),
    (m, p): (int, int),
)
    requires
        x.rows_by_request(live) && seats_right(z, s, at, live) && groups_by_request(
            (z, s),
            x,
            at,
            live,
        ),
        0 <= x.z.requests && 0 <= m < z.groups && 0 <= p < z.many && laid_out(
            z,
            s,
            laid,
            (0, z.groups, z.many),
        ),
        begin_with_their_first(z, s, laid.0) && place_holds(z, s, laid, at, (m, p), 0),
        row_there(laid.1, at, (m, p)) == truth(true),
    ensures
        stands_with_the_first(rows_laid(laid, z.groups, z.many), x, at, live, (m, p)),
{
    let k = row_there(laid.0, at, (m, p))->Int_0;
    lemma_counts_live(z, s, laid, (0, z.groups, z.many), (at, live), (m, p));
    assert(entry(s.seat, at, k) == m);
    assert(seat_fits(z, s, at, k)) by {
        reveal(seats_right);
    }
    let f = entry(s.start, at, m);
    assert(row_there(laid.0, at, (m, 0)) == HloNum::Int(f)) by {
        reveal(begin_with_their_first);
    }
    assert(x.start(x.z.requests) == live) by {
        reveal(PagedCall::rows_by_request);
    }
    let q = lemma_has_a_request(x, live, k, x.z.requests);
    assert(x.start(q) <= f) by {
        reveal(groups_by_request);
    }
    assert(x.is_row_of(f, q));
    assert forall|r: int|
        #![trigger x.is_row_of(k, r)]
        #![trigger x.is_row_of(f, r)]
        x.is_row_of(k, r) <==> x.is_row_of(f, r) by {
        if x.is_row_of(k, r) {
            lemma_one_request(x, live, k, r, q);
        }
        if x.is_row_of(f, r) {
            lemma_one_request(x, live, f, r, q);
        }
    }
}

/// **The single rows are of one request each**, being alone.
pub(crate) proof fn lemma_singles_of_one_request(
    (z, s): (GroupSizes, SeatTables),
    laid: (HloMeaning, HloMeaning),
    x: PagedCall,
    (at, live): ((RunStart, int), int),
)
    requires
        seats_right(z, s, at, live) && laid_out(z, s, laid, (z.groups as int, z.singles, 1)),
    ensures
        of_one_request(rows_laid(laid, z.singles, 1), x, at, live),
{
    let l = rows_laid(laid, z.singles, 1);
    assert forall|m: int, p: int| 0 <= m < l.groups && 0 <= p < l.many implies is_truth(
        #[trigger] told_at((l.counts)(at.0), at.1, (m, p)),
    ) && (l.counts_at(at, (m, p)) ==> stands_with_the_first(l, x, at, live, (m, p))) by {
        lemma_place_holds((z, s), laid, (z.groups as int, z.singles, 1), (at, live), (m, p));
        assert(row_there(laid.0, at, (m, p)) == told_at((l.row)(at.0), at.1, (m, p)));
        assert(row_there(laid.1, at, (m, p)) == told_at((l.counts)(at.0), at.1, (m, p)));
        if l.counts_at(at, (m, p)) {
            let sizes = (z.groups as int, z.singles, 1);
            lemma_counts_live(z, s, laid, sizes, (at, live), (m, p));
        }
    }
    reveal(of_one_request);
}

/// Each row of a step stands alone, and counts if it is a live one.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn stands_alone(l: RowsLaid, at: (RunStart, int), live: int) -> bool {
    forall|m: int|
        0 <= m < l.groups ==> #[trigger] told_at((l.row)(at.0), at.1, (m, 0)) == HloNum::Int(m)
            && told_at((l.counts)(at.0), at.1, (m, 0)) == truth(m < live)
}

/// Whether each row of a step is in front of the end of the last of its `requests` requests, which
/// is where the last one's rows end.
pub(crate) open spec fn live_rows(starts: HloMeaning, requests: u64, rows: u64) -> HloMeaning {
    let to = laid_type(rows, 1);
    let end = means::slice(seq![requests], starts, line_of_i32(1));
    means::compare(
        Order::Lt,
        means::iota(0, to),
        means::broadcast(seq![1usize], end, to),
        Ty { element: Element::Bool, shape: to.shape },
    )
}

/// **The rows that are laid so stand alone**, by tables that are right.
pub(crate) proof fn lemma_live_rows(
    x: PagedCall,
    starts: HloMeaning,
    (requests, rows): (u64, u64),
    (at, live): ((RunStart, int), int),
)
    requires
        x.tables_right(live) && x.chip == at.1 && x.z.requests == requests && rows <= i32::MAX,
        x.xs[4] == starts(at.0) && x.xs[4].ty.shape == seq![(requests + 1) as u64] && requests
            < u64::MAX,
    ensures
        stands_alone(
            rows_laid(
                (means::iota(0, laid_type(rows, 1)), live_rows(starts, requests, rows)),
                rows,
                1,
            ),
            at,
            live,
        ),
{
    let (w, c) = at;
    let l = rows_laid(
        (means::iota(0, laid_type(rows, 1)), live_rows(starts, requests, rows)),
        rows,
        1,
    );
    lemma_table_known(x, live, (4, (requests + 1) as u64, requests as int));
    assert(x.start(requests as int) == live) by {
        reveal(PagedCall::tables_right);
        reveal(PagedCall::rows_by_request);
    }
    assert(index_at(starts(w), c, requests as int) == HloNum::Int(live));
    assert forall|m: int| 0 <= m < l.groups implies #[trigger] told_at((l.row)(w), c, (m, 0))
        == HloNum::Int(m) && told_at((l.counts)(w), c, (m, 0)) == truth(m < live) by {
        reveal(converted);
        reveal(compared);
        let (i, none) = (seq![m, 0int], seq![0int]);
        assert(Seq::new(1, |d: int| i[seq![1usize][d] as int]) =~= none);
        assert(Seq::new(none.len(), |d: int| none[d] + seq![requests][d]) =~= seq![
            requests as int,
        ]);
    }
}

/// **And then each is of one request.**
pub(crate) proof fn lemma_each_of_one_request(
    l: RowsLaid,
    x: PagedCall,
    (at, live): ((RunStart, int), int),
)
    requires
        l.many == 1 && stands_alone(l, at, live),
    ensures
        of_one_request(l, x, at, live),
{
    assert forall|m: int, p: int| 0 <= m < l.groups && 0 <= p < l.many implies is_truth(
        #[trigger] told_at((l.counts)(at.0), at.1, (m, p)),
    ) && (l.counts_at(at, (m, p)) ==> stands_with_the_first(l, x, at, live, (m, p))) by {
        assert(told_at((l.row)(at.0), at.1, (m, 0)) == HloNum::Int(m));
    }
    reveal(of_one_request);
}

// ---------------------------------------------------------------- Where a row stands
/// The calls have the step's tables: the lengths, the first rows, and so many rows.
#[verifier::opaque]
pub open spec fn calls_of_step(
    calls: spec_fn(RunStart, int) -> PagedCall,
    (starts, lens): (HloMeaning, HloMeaning),
    (rows, requests): (u64, u64),
) -> bool {
    &&& requests < u64::MAX && typed_as(starts, line_of_i32((requests + 1) as u64)) && typed_as(
        lens,
        line_of_i32(requests),
    )
    &&& forall|w: RunStart, c: int|
        {
            let x = #[trigger] calls(w, c);
            &&& x.xs[3] == lens(w) && x.xs[4] == starts(w) && x.chip == c
            &&& x.z.rows == rows && x.z.requests == requests && x.z.listed * x.z.page <= i32::MAX
        }
}

/// Each row's request and its position are known, by tables that are right.
#[verifier::opaque]
pub open spec fn each_row_known(
    calls: spec_fn(RunStart, int) -> PagedCall,
    (request, own): (HloMeaning, HloMeaning),
) -> bool {
    forall|w: RunStart, c: int, live: int, t: int, r: int|
        #![trigger calls(w, c).tables_right(live), calls(w, c).is_row_of(t, r)]
        calls(w, c).tables_right(live) && calls(w, c).is_row_of(t, r) ==> index_at(request(w), c, t)
            == HloNum::Int(r) && index_at(own(w), c, t) == HloNum::Int(calls(w, c).position(t, r))
}

/// What a table of the step has at a place is a number.
proof fn lemma_table_known(x: PagedCall, live: int, (table, n, q): (int, u64, int))
    requires
        x.tables_right(live) && 2 <= table < 5 && x.xs[table].ty.shape == seq![n] && 0 <= q < n,
    ensures
        index_at(x.xs[table], x.chip, q) is Int,
{
    reveal(PagedCall::tables_right);
    reveal(PagedCall::tables_known);
    assert(inside(x.xs[table].ty.shape, seq![q])) by {
        reveal(inside);
    }
    assert((x.xs[table].at)(x.chip, seq![q]) is Int);
}

/// **The text that finds where the rows stand finds it for each row of these calls.**
pub(crate) proof fn lemma_each_row_known(
    calls: spec_fn(RunStart, int) -> PagedCall,
    (starts, lens): (HloMeaning, HloMeaning),
    (request, own): (HloMeaning, HloMeaning),
    (rows, requests): (u64, u64),
)
    requires
        calls_of_step(calls, (starts, lens), (rows, requests)),
        rows_stand((starts, lens), (request, own), (rows as int, requests as int)),
    ensures
        each_row_known(calls, (request, own)),
{
    assert forall|w: RunStart, c: int, live: int, t: int, r: int|
        #![trigger calls(w, c).tables_right(live), calls(w, c).is_row_of(t, r)]
        calls(w, c).tables_right(live) && calls(w, c).is_row_of(t, r) implies index_at(
        request(w),
        c,
        t,
    ) == HloNum::Int(r) && index_at(own(w), c, t) == HloNum::Int(calls(w, c).position(t, r)) by {
        let (x, n) = (calls(w, c), requests as int);
        reveal(calls_of_step);
        assert(starts(w).ty == line_of_i32((requests + 1) as u64) && lens(w).ty == line_of_i32(
            requests,
        )) by {
            reveal(typed_as);
        }
        lemma_place_of_row(x, live, t, r);
        lemma_table_known(x, live, (3, requests, r));
        assert(starts_rise(starts(w), c, n)) by {
            reveal(starts_rise);
            assert forall|q: int| 0 <= q <= n implies (#[trigger] index_at(
                starts(w),
                c,
                q,
            )) is Int by {
                lemma_table_known(x, live, (4, (requests + 1) as u64, q));
            }
            reveal(PagedCall::tables_right);
            reveal(PagedCall::rows_by_request);
            assert forall|q: int| 0 <= q < n implies (#[trigger] index_at(starts(w), c, q))->Int_0
                <= index_at(starts(w), c, q + 1)->Int_0 by {
                assert(x.start(q) <= x.start(q + 1));
            }
        }
        assert(x.start(r) == index_at(starts(w), c, r)->Int_0);
        assert(x.start(r + 1) == index_at(starts(w), c, r + 1)->Int_0);
        assert(x.len(r) == index_at(lens(w), c, r)->Int_0);
        assert(stands_in_request((starts(w), lens(w)), c, (t, r))) by {
            reveal(PagedCall::tables_right);
            reveal(PagedCall::lengths_right);
        }
        reveal(rows_stand);
        let _ = index_at(request(w), c, t);
        let _ = index_at(starts(w), c, r);
    }
    reveal(each_row_known);
}

// ---------------------------------------------------------------- What the groups ask
/// What the read is asked for by these groups: each group by its first row, each row by itself.
#[verifier::opaque]
pub open spec fn asks_for(
    q: GroupedRows,
    l: RowsLaid,
    (request, own): (HloMeaning, HloMeaning),
    rows: int,
) -> bool {
    &&& q.counts == l.counts
    &&& forall|w: RunStart, c: int, m: int|
        #![trigger index_at((q.request)(w), c, m)]
        #![trigger index_at((q.first)(w), c, m)]
        0 <= m < l.groups && (told_at((l.row)(w), c, (m, 0)) matches HloNum::Int(f) && 0 <= f
            < rows) ==> {
            let f = l.row_at((w, c), (m, 0));
            &&& index_at((q.request)(w), c, m) == index_at(request(w), c, f)
            &&& index_at((q.first)(w), c, m) == index_at(own(w), c, f)
        }
    &&& forall|w: RunStart, c: int, m: int, p: int|
        0 <= m < l.groups && 0 <= p < l.many && (told_at((l.row)(w), c, (m, p)) matches HloNum::Int(
            k,
        ) && 0 <= k < rows) ==> #[trigger] told_at((q.own)(w), c, (m, p)) == index_at(
            own(w),
            c,
            l.row_at((w, c), (m, p)),
        )
}

/// The first row of each group, as the text takes it.
// verus-lint: allow(no-new-open-spec): the lines of a text, which its builder holds them against
pub open spec fn first_rows(row: HloMeaning, groups: u64) -> HloMeaning {
    means::reshape(means::slice(seq![0u64, 0], row, laid_type(groups, 1)), line_of_i32(groups))
}

/// What stands first in a group.
proof fn lemma_first_row(row: HloMeaning, groups: u64, (w, c): (RunStart, int), m: int)
    requires
        0 <= m < groups,
    ensures
        index_at(first_rows(row, groups)(w), c, m) == told_at(row(w), c, (m, 0)),
{
    let from = seq![0u64, 0];
    let front = means::slice(from, row, laid_type(groups, 1));
    lemma_two(groups, 1, m, 0);
    let one = seq![groups];
    assert(flat(one, seq![m]) == m) by {
        reveal_with_fuel(flat, 2);
        assert(seq![m].drop_last() =~= Seq::<int>::empty());
        assert(one.drop_last() =~= Seq::<u64>::empty());
    }
    assert(front(w).ty.shape == seq![groups, 1u64]);
    assert(unflat(seq![groups, 1u64], m) == seq![m, 0int]);
    let i = seq![m, 0int];
    assert(Seq::new(i.len(), |d: int| i[d] + from[d]) =~= seq![m, 0int]);
}

/// **The text asks for the groups' rows**: it takes the request and the position of each group's
/// first row, and the position of every row.
pub(crate) proof fn lemma_asks_for(
    l: RowsLaid,
    (request, own): (HloMeaning, HloMeaning),
    (rows, groups, many): (u64, u64, u64),
)
    requires
        l.groups == groups && l.many == many && typed_as(l.row, laid_type(groups, many)),
        typed_as(request, line_of_i32(rows)) && typed_as(own, line_of_i32(rows)),
    ensures
        ({
            let (first, line) = (first_rows(l.row, groups), line_of_i32(groups));
            asks_for(
                GroupedRows {
                    request: means::take_rows(request, first, line),
                    first: means::take_rows(own, first, line),
                    own: means::take_rows(own, l.row, laid_type(groups, many)),
                    counts: l.counts,
                },
                l,
                (request, own),
                rows as int,
            )
        }),
{
    let (first, line) = (first_rows(l.row, groups), line_of_i32(groups));
    let (to, none) = (laid_type(groups, many), Seq::<int>::empty());
    reveal(typed_as);
    assert forall|w: RunStart, c: int, m: int|
        0 <= m < l.groups && (told_at((l.row)(w), c, (m, 0)) matches HloNum::Int(f) && 0 <= f
            < rows) implies {
        let f = l.row_at((w, c), (m, 0));
        &&& #[trigger] index_at(means::take_rows(request, first, line)(w), c, m) == index_at(
            request(w),
            c,
            f,
        )
        &&& index_at(means::take_rows(own, first, line)(w), c, m) == index_at(own(w), c, f)
    } by {
        let f = l.row_at((w, c), (m, 0));
        lemma_first_row(l.row, groups, (w, c), m);
        lemma_row_taken(w, request(w), first(w), line, c, m, none);
        lemma_row_taken(w, own(w), first(w), line, c, m, none);
        assert(seq![m] + none =~= seq![m] && seq![f] + none =~= seq![f]);
    }
    assert forall|w: RunStart, c: int, m: int, p: int|
        0 <= m < l.groups && 0 <= p < l.many && (told_at((l.row)(w), c, (m, p)) matches HloNum::Int(
            k,
        ) && 0 <= k < rows) implies #[trigger] told_at(
        means::take_rows(own, l.row, to)(w),
        c,
        (m, p),
    ) == index_at(own(w), c, l.row_at((w, c), (m, p))) by {
        let k = l.row_at((w, c), (m, p));
        lemma_gathered((own, l.row), to, (w, c), (m, p), none);
        assert(seq![m, p] + none =~= seq![m, p] && seq![k] + none =~= seq![k]);
    }
    reveal(asks_for);
}

/// **A row that counts stands in its group at its own position**, and the group begins at that of
/// its first row, which is of the same request.
pub(crate) proof fn lemma_row_in_its_group(
    (z, q): (PageSizes, GroupedRows),
    l: RowsLaid,
    calls: spec_fn(RunStart, int) -> PagedCall,
    (request, own): (HloMeaning, HloMeaning),
    (at, live): ((RunStart, int), int),
    (m, p, r): (int, int, int),
)
    requires
        asks_for(q, l, (request, own), calls(at.0, at.1).z.rows) && each_row_known(
            calls,
            (request, own),
        ),
        z.groups == l.groups && z.rows == l.many,
        calls(at.0, at.1).tables_right(live) && of_one_request(l, calls(at.0, at.1), at, live),
        0 <= m < l.groups && 0 <= p < l.many && l.counts_at(at, (m, p)),
        calls(at.0, at.1).is_row_of(l.row_at(at, (m, p)), r),
    ensures
        calls(at.0, at.1).is_row_of(l.row_at(at, (m, 0)), r),
        row_of_group(
            (z, q),
            calls(at.0, at.1),
            at,
            (m, p),
            (l.row_at(at, (m, p)), r, calls(at.0, at.1).position(l.row_at(at, (m, 0)), r)),
        ),
{
    let (x, k, f) = (calls(at.0, at.1), l.row_at(at, (m, p)), l.row_at(at, (m, 0)));
    assert(stands_with_the_first(l, x, at, live, (m, p))) by {
        reveal(of_one_request);
    }
    assert(x.is_row_of(f, r));
    lemma_place_of_row(x, live, k, r);
    lemma_place_of_row(x, live, f, r);
    assert(index_at(request(at.0), at.1, f) == HloNum::Int(r) && index_at(own(at.0), at.1, f)
        == HloNum::Int(x.position(f, r)) && index_at(own(at.0), at.1, k) == HloNum::Int(
        x.position(k, r),
    )) by {
        reveal(each_row_known);
    }
    reveal(asks_for);
    assert(index_at((q.request)(at.0), at.1, m) == HloNum::Int(r));
    assert(index_at((q.first)(at.0), at.1, m) == HloNum::Int(x.position(f, r)));
    assert(told_at((q.own)(at.0), at.1, (m, p)) == HloNum::Int(x.position(k, r)));
}

} // verus!
