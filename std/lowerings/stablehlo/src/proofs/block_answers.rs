//! **The attention of a whole step, each live row what it is owed** (`gives_each_row`): from one
//! head of one row of a group ([`super::block_kept`]) to every live row of the step.
//!
//! - **The groups' results** (`lemma_places_answer`): each place that counts has its row's answer.
//! - **Each row by itself** (`lemma_each_attends`): the places are the step's rows in their order.
//! - **In groups** (`lemma_groups_attend`): the results come back to their rows by the host's
//!   tables ([`super::block_groups`]).
#[cfg(verus_keep_ghost)]
use super::{
    attention::*, block_asks::*, block_attention::*, block_groups::*, block_kept::*,
    block_of_pages::*, block_rounds::*, block_step::*, block_told::*, last_pages::*, last_rows::*,
    rows::typed_as,
};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*};
use crate::meaning::{HloMeaning, RunStart};
use crate::proofs::{
    block_of_pages::GroupsRead,
    block_rounds::{PieceAt, RoundSizes},
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The places of the groups
/// Number `i` of what place `p` of group `m` got, the groups one behind the other.
pub(crate) open spec fn place_number(
    l: RowsLaid,
    out: HloMeaning,
    at: (RunStart, int),
    (m, p): (int, int),
    i: int,
) -> HloNum {
    at2(out(at.0), at.1, m * l.many + p, i)
}

/// **Each place that counts has its row's answer.**
#[verifier::opaque]
pub(crate) open spec fn places_answer(a: StepAsks, l: RowsLaid, out: HloMeaning) -> bool {
    forall|at: (RunStart, int), live: int, m: int, p: int, r: int, i: int|
        #![trigger of_one_request(l, a.call(at), at, live), a.call(at).is_row_of(l.row_at(at, (m, p)), r), place_number(l, out, at, (m, p), i)]
        at.0.exact && a.lists_right(at, live) && of_one_request(l, a.call(at), at, live) && 0 <= m
            < l.groups && 0 <= p < l.many && l.counts_at(at, (m, p)) && a.call(at).is_row_of(
            l.row_at(at, (m, p)),
            r,
        ) && a.known(at, (l.row_at(at, (m, p)), r)) && 0 <= i < a.count() ==> place_number(
            l,
            out,
            at,
            (m, p),
            i,
        ) == HloNum::Real(a.owed(at, (l.row_at(at, (m, p)), r), i))
}

/// The queries of the groups' rows are those of the step's rows.
#[verifier::opaque]
pub(crate) open spec fn queries_taken(
    query: HloMeaning,
    of: HloMeaning,
    l: RowsLaid,
    rows: int,
) -> bool {
    forall|w: RunStart, c: int, m: int, p: int, h: int, e: int|
        w.exact && 0 <= m < l.groups && 0 <= p < l.many && (told_at(
            (l.row)(w),
            c,
            (m, p),
        ) matches HloNum::Int(k) && 0 <= k < rows) ==> #[trigger] at4(query(w), c, m, p, h, e)
            == at3(of(w), c, l.row_at((w, c), (m, p)), h, e)
}

/// **The text takes them so.**
pub(crate) proof fn lemma_queries_taken(
    (of, given): (HloMeaning, Ty),
    l: RowsLaid,
    (rows, groups, many): (u64, u64, u64),
    to: Ty,
)
    requires
        typed_as(l.row, laid_type(groups, many)) && typed_as(of, given),
        given.shape.len() == 3 && given.shape[0] == rows,
    ensures
        queries_taken(means::take_rows(of, l.row, to), of, l, rows as int),
{
    let query = means::take_rows(of, l.row, to);
    reveal(typed_as);
    assert forall|w: RunStart, c: int, m: int, p: int, h: int, e: int|
        w.exact && 0 <= m < l.groups && 0 <= p < l.many && (told_at(
            (l.row)(w),
            c,
            (m, p),
        ) matches HloNum::Int(k) && 0 <= k < rows) implies #[trigger] at4(query(w), c, m, p, h, e)
        == at3(of(w), c, l.row_at((w, c), (m, p)), h, e) by {
        let (k, rest) = (l.row_at((w, c), (m, p)), seq![h, e]);
        lemma_gathered((of, l.row), to, (w, c), (m, p), rest);
        assert(seq![m, p] + rest =~= seq![m, p, h, e] && seq![k] + rest =~= seq![k, h, e]);
    }
    reveal(queries_taken);
}

/// What stands behind a text's read and its attention, for one layout of the rows.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub ghost struct GroupsAttend {
    /// What is read.
    pub u: GroupsRead,
    /// The sizes of the attention.
    pub z: RoundSizes,
    /// The queries of the groups' rows.
    pub query: HloMeaning,
    /// The one piece, in each run.
    pub piece: spec_fn(RunStart) -> PieceAt,
    /// The request and the position of each row of the step.
    pub stand: (HloMeaning, HloMeaning),
}

impl GroupsAttend {
    /// The piece and the queries have the sizes and the types, in every run.
    #[verifier::opaque]
    pub(crate) open spec fn typed(self) -> bool {
        &&& float_format(self.z.element) && 1 <= self.z.width <= i64::MAX
        &&& self.z.groups * self.z.rows <= u64::MAX && self.z.heads * self.z.width <= u64::MAX
        &&& forall|w: RunStart|
            {
                let (z, p) = (with_places(self.z, #[trigger] (self.piece)(w)), (self.piece)(w));
                &&& (self.query)(w).ty == (Ty { element: z.element, shape: z.wide().shape })
                &&& p.keys.ty == z.kept(z.element) && p.sees.ty == z.seen()
                &&& p.marked matches Some(v) ==> v.ty == z.there()
            }
    }

    /// The piece is what was read.
    #[verifier::opaque]
    pub(crate) open spec fn reads_its_piece(self, a: WindowAsked) -> bool {
        forall|w: RunStart|
            is_piece_of(
                self.u,
                a,
                w,
                (with_places(self.z, p_of(self, w)), #[trigger] p_of(self, w)),
            )
    }

    /// All of it, for what is asked.
    pub(crate) open spec fn holds(self, a: WindowAsked, l: RowsLaid, rows: int) -> bool {
        &&& reads_what_is_asked(self.u, a) && self.reads_its_piece(a)
        &&& self.typed()
        &&& asks_for(self.u.q, l, self.stand, rows) && each_row_known(a.calls, self.stand)
        &&& queries_taken(self.query, a.query, l, rows)
        &&& l.groups == self.z.groups && l.groups == self.u.z.groups && l.many == self.z.rows
        &&& forall|w: RunStart, c: int| (#[trigger] (a.calls)(w, c)).z.rows == rows
    }
}

/// The piece in a run, by a name that can be looked for.
pub(crate) open spec fn p_of(g: GroupsAttend, w: RunStart) -> PieceAt {
    (g.piece)(w)
}

/// **The attention over the pages that the groups read gives each place its row's answer.**
pub(crate) proof fn lemma_places_answer(
    g: GroupsAttend,
    (a, l, out): (WindowAsked, RowsLaid, HloMeaning),
    rows: int,
)
    requires
        g.holds(a, l, rows),
        forall|w: RunStart| #[trigger]
            out(w) == attended_blocks(w, g.z, ((g.query)(w), (a.sink)(w)), seq![(g.piece)(w)]),
    ensures
        places_answer(StepAsks::Window(a), l, out),
{
    let asks = StepAsks::Window(a);
    assert forall|at: (RunStart, int), live: int, m: int, p: int, r: int, i: int|
        #![trigger of_one_request(l, asks.call(at), at, live), asks.call(at).is_row_of(l.row_at(at, (m, p)), r), place_number(l, out, at, (m, p), i)]
        at.0.exact && asks.lists_right(at, live) && of_one_request(l, asks.call(at), at, live) && 0
            <= m < l.groups && 0 <= p < l.many && l.counts_at(at, (m, p)) && asks.call(
            at,
        ).is_row_of(l.row_at(at, (m, p)), r) && asks.known(at, (l.row_at(at, (m, p)), r)) && 0 <= i
            < asks.count() implies place_number(l, out, at, (m, p), i) == HloNum::Real(
        asks.owed(at, (l.row_at(at, (m, p)), r), i),
    ) by {
        lemma_one_place_answers(g, (a, l, rows), (at, live), (m, p, r), i);
        assert(out(at.0) == attended_blocks(
            at.0,
            g.z,
            ((g.query)(at.0), (a.sink)(at.0)),
            seq![(g.piece)(at.0)],
        ));
    }
    reveal(places_answer);
}

/// The rows of group `m`, by their places.
pub(crate) open spec fn rows_of(l: RowsLaid, at: (RunStart, int), m: int) -> spec_fn(int) -> int {
    |b: int| l.row_at(at, (m, b))
}

/// **What a place that counts has for head `h`**: the piece and its sizes, where its row stands,
/// that its group is of one request, and its row's query.
pub(crate) proof fn lemma_place_is_ready(
    g: GroupsAttend,
    (a, l, rows): (WindowAsked, RowsLaid, int),
    (at, live): ((RunStart, int), int),
    (m, p, r): (int, int, int),
    h: int,
)
    requires
        g.holds(a, l, rows) && at.0.exact && (a.calls)(at.0, at.1).tables_right(live),
        of_one_request(l, (a.calls)(at.0, at.1), at, live) && 0 <= m < l.groups && 0 <= p < l.many,
        l.counts_at(at, (m, p)) && (a.calls)(at.0, at.1).is_row_of(l.row_at(at, (m, p)), r),
        0 <= h < a.heads,
    ensures
        ({
            let ((w, c), x, t) = (at, (a.calls)(at.0, at.1), l.row_at(at, (m, p)));
            let (own, q) = (with_places(g.z, (g.piece)(w)), (g.piece)(w));
            let o = x.position(l.row_at(at, (m, 0)), r);
            &&& is_piece_of(g.u, a, w, (own, q))
            &&& sized(own, (g.query)(w), q, HeadAt { c, m, b: p, h })
            &&& row_of_group((g.u.z, g.u.q), x, at, (m, p), (t, r, o))
            &&& is_of_one_request(g.u, x, at, (m, r, o), rows_of(l, at, m))
            &&& forall|n: int|
                0 <= n < a.width ==> #[trigger] at4((g.query)(w), c, m, p, h, n) == at3(
                    (a.query)(w),
                    c,
                    t,
                    h,
                    n,
                )
        }),
        0 < a.window && 0 < a.width && float_format(g.z.element),
        g.z.groups * g.z.rows <= u64::MAX && g.z.heads * g.z.width <= u64::MAX,
        g.z.width == a.width && g.z.heads == a.heads,
{
    let ((w, c), x, piece) = (at, (a.calls)(at.0, at.1), (g.piece)(at.0));
    let (t, query) = (l.row_at(at, (m, p)), (g.query)(w));
    assert(is_piece_of(g.u, a, w, (with_places(g.z, piece), piece))) by {
        reveal(GroupsAttend::reads_its_piece);
        assert(p_of(g, w) == piece);
    }
    lemma_row_in_its_group((g.u.z, g.u.q), l, a.calls, g.stand, (at, live), (m, p, r));
    assert(sized(with_places(g.z, piece), query, piece, HeadAt { c, m, b: p, h })) by {
        reveal(GroupsAttend::typed);
        assert((g.piece)(w) == piece);
    }
    lemma_group_of_one_request(g, (a, l, rows), (at, live), (m, p, r), rows_of(l, at, m));
    assert forall|n: int| 0 <= n < a.width implies #[trigger] at4(query, c, m, p, h, n) == at3(
        (a.query)(w),
        c,
        t,
        h,
        n,
    ) by {
        reveal(queries_taken);
        lemma_row_is_one((a, l), (at, live), (m, p));
        assert(at4((g.query)(w), c, m, p, h, n) == at3((a.query)(w), c, t, h, n));
    }
    reveal(GroupsAttend::typed);
}

/// One number of one place.
proof fn lemma_one_place_answers(
    g: GroupsAttend,
    (a, l, rows): (WindowAsked, RowsLaid, int),
    (at, live): ((RunStart, int), int),
    (m, p, r): (int, int, int),
    i: int,
)
    requires
        g.holds(a, l, rows) && at.0.exact && (a.calls)(at.0, at.1).tables_right(live),
        of_one_request(l, (a.calls)(at.0, at.1), at, live) && 0 <= m < l.groups && 0 <= p < l.many,
        l.counts_at(at, (m, p)) && (a.calls)(at.0, at.1).is_row_of(l.row_at(at, (m, p)), r),
        a.row_known(at, l.row_at(at, (m, p))) && a.request_known(at, r),
        0 <= i < a.heads * a.width,
    ensures
        at2(
            attended_blocks(at.0, g.z, ((g.query)(at.0), (a.sink)(at.0)), seq![(g.piece)(at.0)]),
            at.1,
            m * l.many + p,
            i,
        ) == HloNum::Real(a.answer(at, (l.row_at(at, (m, p)), r, i / a.width), i % a.width)),
{
    let ((w, c), x) = (at, (a.calls)(at.0, at.1));
    assert(0 < a.width) by {
        reveal(GroupsAttend::typed);
        reveal(GroupsAttend::reads_its_piece);
        assert(is_piece_of(g.u, a, w, (with_places(g.z, p_of(g, w)), p_of(g, w))));
    }
    lemma_on_its_page(i, a.heads, a.width);
    let (h, e) = (i / a.width, i % a.width);
    lemma_place_is_ready(g, (a, l, rows), (at, live), (m, p, r), h);
    lemma_place_answers(
        (g.u, a),
        (w, live),
        (g.z, (g.query)(w), (g.piece)(w)),
        (HeadAt { c, m, b: p, h }, e),
        (l.row_at(at, (m, p)), r, x.position(l.row_at(at, (m, 0)), r)),
        rows_of(l, at, m),
    );
    assert(h * a.width + e == i);
}

/// A row that counts is one of the step's.
proof fn lemma_row_is_one(
    (a, l): (WindowAsked, RowsLaid),
    (at, live): ((RunStart, int), int),
    (m, p): (int, int),
)
    requires
        (a.calls)(at.0, at.1).tables_right(live) && of_one_request(
            l,
            (a.calls)(at.0, at.1),
            at,
            live,
        ),
        0 <= m < l.groups && 0 <= p < l.many && l.counts_at(at, (m, p)),
    ensures
        told_at((l.row)(at.0), at.1, (m, p)) == HloNum::Int(l.row_at(at, (m, p))),
        0 <= l.row_at(at, (m, p)) < (a.calls)(at.0, at.1).z.rows,
{
    assert(stands_with_the_first(l, (a.calls)(at.0, at.1), at, live, (m, p))) by {
        reveal(of_one_request);
    }
    reveal(PagedCall::tables_right);
    reveal(PagedCall::rows_by_request);
}

/// The rows of one group, as the read has them.
proof fn lemma_group_of_one_request(
    g: GroupsAttend,
    (a, l, rows): (WindowAsked, RowsLaid, int),
    (at, live): ((RunStart, int), int),
    (m, p, r): (int, int, int),
    step: spec_fn(int) -> int,
)
    requires
        g.holds(a, l, rows) && (a.calls)(at.0, at.1).tables_right(live),
        g.u.z.groups == l.groups && g.u.z.rows == l.many,
        of_one_request(l, (a.calls)(at.0, at.1), at, live) && 0 <= m < l.groups && 0 <= p < l.many,
        l.counts_at(at, (m, p)) && (a.calls)(at.0, at.1).is_row_of(l.row_at(at, (m, p)), r),
        forall|b: int| #[trigger] step(b) == l.row_at(at, (m, b)),
    ensures
        is_of_one_request(
            g.u,
            (a.calls)(at.0, at.1),
            at,
            (m, r, (a.calls)(at.0, at.1).position(l.row_at(at, (m, 0)), r)),
            step,
        ),
{
    let (x, f) = ((a.calls)(at.0, at.1), l.row_at(at, (m, 0)));
    lemma_row_in_its_group((g.u.z, g.u.q), l, a.calls, g.stand, (at, live), (m, p, r));
    assert(g.u.q.counts == l.counts) by {
        reveal(asks_for);
    }
    assert forall|b: int| 0 <= b < g.u.z.rows implies #[trigger] told_at(
        (g.u.q.counts)(at.0),
        at.1,
        (m, b),
    ) == truth(false) || row_of_group(
        (g.u.z, g.u.q),
        x,
        at,
        (m, b),
        (step(b), r, x.position(f, r)),
    ) by {
        assert(is_truth(told_at((l.counts)(at.0), at.1, (m, b)))) by {
            reveal(of_one_request);
        }
        if l.counts_at(at, (m, b)) {
            assert(stands_with_the_first(l, x, at, live, (m, b))) by {
                reveal(of_one_request);
            }
            assert(x.is_row_of(l.row_at(at, (m, b)), r));
            lemma_row_in_its_group((g.u.z, g.u.q), l, a.calls, g.stand, (at, live), (m, b, r));
        }
    }
    reveal(is_of_one_request);
}

// ---------------------------------------------------------------- Every row of the step
/// **Where each row reads for itself, the places are the step's rows**, and each live one has its
/// answer.
pub(crate) proof fn lemma_each_attends(a: StepAsks, l: RowsLaid, out: HloMeaning)
    requires
        places_answer(a, l, out) && l.many == 1,
        forall|w: RunStart, c: int| (#[trigger] (a.near().calls)(w, c)).z.rows == l.groups,
        forall|at: (RunStart, int), live: int| #[trigger]
            a.tables_hold(at, live) ==> stands_alone(l, at, live),
    ensures
        gives_each_row(a, out),
{
    assert forall|at: (RunStart, int), live: int, t: int, r: int, i: int|
        #![trigger a.tables_hold(at, live), a.call(at).is_row_of(t, r), at2(out(at.0), at.1, t, i)]
        at.0.exact && a.tables_hold(at, live) && a.call(at).is_row_of(t, r) && a.known(at, (t, r))
            && 0 <= i < a.count() implies at2(out(at.0), at.1, t, i) == HloNum::Real(
        a.owed(at, (t, r), i),
    ) by {
        let x = a.call(at);
        lemma_live_row(x, live, t, r);
        lemma_each_of_one_request(l, x, (at, live));
        assert(told_at((l.row)(at.0), at.1, (t, 0)) == HloNum::Int(t));
        assert(l.row_at(at, (t, 0)) == t && l.counts_at(at, (t, 0)));
        assert(t * l.many + 0 == t) by {
            vstd::arithmetic::mul::lemma_mul_basics(t);
        }
        reveal(places_answer);
        assert(place_number(l, out, at, (t, 0), i) == at2(out(at.0), at.1, t, i));
    }
    reveal(gives_each_row);
}

/// A row of a request is a live one.
proof fn lemma_live_row(x: PagedCall, live: int, t: int, r: int)
    requires
        x.tables_right(live) && x.is_row_of(t, r),
    ensures
        0 <= t < live <= x.z.rows,
{
    reveal(PagedCall::tables_right);
    lemma_starts_in_order(x, live, r);
    reveal(PagedCall::rows_by_request);
}

/// **Where the host's tables lay the rows in groups, each live row gets what it got at its own
/// place**, and that is its answer.
pub(crate) proof fn lemma_groups_attend(
    a: StepAsks,
    (z, s): (GroupSizes, SeatTables),
    (groups, singles): ((HloMeaning, HloMeaning), (HloMeaning, HloMeaning)),
    (of, out): ((HloMeaning, HloMeaning), HloMeaning),
)
    requires
        a.near().seats == Some((z, s)) && 0 < z.many,
        laid_out(z, s, groups, (0, z.groups, z.many)) && begin_with_their_first(z, s, groups.0),
        laid_out(z, s, singles, (z.groups as int, z.singles, 1)) && rows_back(z, s, of, out),
        places_answer(a, rows_laid(groups, z.groups, z.many), of.0),
        places_answer(a, rows_laid(singles, z.singles, 1), of.1),
        forall|w: RunStart, c: int| 0 <= (#[trigger] (a.near().calls)(w, c)).z.requests,
    ensures
        gives_each_row(a, out),
{
    assert forall|at: (RunStart, int), live: int, t: int, r: int, i: int|
        #![trigger a.tables_hold(at, live), a.call(at).is_row_of(t, r), at2(out(at.0), at.1, t, i)]
        at.0.exact && a.tables_hold(at, live) && a.call(at).is_row_of(t, r) && a.known(at, (t, r))
            && 0 <= i < a.count() implies at2(out(at.0), at.1, t, i) == HloNum::Real(
        a.owed(at, (t, r), i),
    ) by {
        let (x, own) = (a.call(at), own_place(z, s, at, t));
        lemma_live_row(x, live, t, r);
        assert(seat_fits(z, s, at, t)) by {
            reveal(seats_right);
        }
        assert(seq![t] + seq![i] =~= seq![t, i]);
        assert(at2(out(at.0), at.1, t, i) == got(z, s, of, at, t, seq![i])) by {
            reveal(rows_back);
            assert(row_number(out(at.0), at.1, t, seq![i]) == at2(out(at.0), at.1, t, i));
        }
        let (m, p) = own;
        reveal(places_answer);
        if entry(s.seat, at, t) < z.groups {
            let l = rows_laid(groups, z.groups, z.many);
            lemma_groups_of_one_request((z, s), groups, x, (at, live));
            lemma_own_place(z, s, groups, (0, z.groups, z.many), (at, live, t), (m, p));
            assert(l.row_at(at, (m, p)) == t && l.counts_at(at, (m, p)));
            assert(seq![m * z.many + p] + seq![i] =~= seq![m * z.many + p, i]);
            assert(place_number(l, of.0, at, (m, p), i) == got(z, s, of, at, t, seq![i]));
        } else {
            let l = rows_laid(singles, z.singles, 1);
            lemma_singles_of_one_request((z, s), singles, x, (at, live));
            lemma_own_place(z, s, singles, (z.groups as int, z.singles, 1), (at, live, t), (m, p));
            assert(l.row_at(at, (m, p)) == t && l.counts_at(at, (m, p)));
            assert(m * 1 + p == m);
            assert(seq![m] + seq![i] =~= seq![m, i]);
            assert(place_number(l, of.1, at, (m, p), i) == got(z, s, of, at, t, seq![i]));
        }
    }
    reveal(gives_each_row);
}

} // verus!
