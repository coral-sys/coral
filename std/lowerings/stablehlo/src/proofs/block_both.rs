//! **A row's answer over its window and its entries** (`lemma_both_answer`): the attention over the
//! two pieces, the window's ([`super::block_of_pages`]) and that of entries
//! ([`super::block_entries`]), gives each place that counts what its row is owed.
//!
//! The sums over two pieces are the sums over each, added up. The window's is the sum over the
//! positions of the window, the other one the sum over the closed entries that the row reads; and
//! that is how the operator has both.
#[cfg(verus_keep_ghost)]
use super::{
    block_answers::*, block_asks::*, block_attention::*, block_ends::*, block_entries::*,
    block_kept::*, block_of_pages::*, block_rounds::*, block_softmax::*, block_step::*,
    block_told::*, entries_told::*, last_pages::*, last_rows::*, rows::real_of,
};
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// The piece of entries has its types in every run, for an attention of the sizes `z`.
#[verifier::opaque]
pub(crate) open spec fn entries_typed(z: RoundSizes, far: spec_fn(RunStart) -> PieceAt) -> bool {
    forall|w: RunStart|
        {
            let (own, q) = (with_places(z, #[trigger] far(w)), far(w));
            &&& q.keys.ty == own.kept(z.element) && q.sees.ty == own.seen()
            &&& q.marked matches Some(v) ==> v.ty == own.there()
        }
}

/// A piece of entries that shows a row its entries is one that the attention can work with.
proof fn lemma_entries_right(
    a: BlocksAsked,
    l: RowsLaid,
    at: (RunStart, int),
    (m, p, r, h): (int, int, int, int),
    (z, query, q): (RoundSizes, HloValue, PieceAt),
)
    requires
        shows_its_entries(a, l, at, (m, p, r), (z, q)) && 0 <= p < z.rows,
        forall|e: int| 0 <= e < z.width ==> (#[trigger] at4(query, at.1, m, p, h, e)) is Real,
    ensures
        piece_right(z, query, q, HeadAt { c: at.1, m, b: p, h }),
{
    let c = at.1;
    if let Some(v) = q.marked {
        assert forall|k: int|
            0 <= k < z.places && (#[trigger] at3(q.sees, c, m, p, k)) == HloNum::Int(
                1,
            ) implies !is_marked(q, c, m, k) by {
            assert(is_read(z, q, c, m, k));
            assert(at2(v, c, m, k) == HloNum::Int(0));
        }
    }
    reveal(piece_right);
}

/// **One head of one row of a group gets the operator's answer over both**, for number `e`.
proof fn lemma_place_answers_both(
    g: GroupsAttend,
    (a, l, rows): (BlocksAsked, RowsLaid, int),
    far: spec_fn(RunStart) -> PieceAt,
    (at, live): ((RunStart, int), int),
    (m, p, r): (int, int, int),
    (h, e): (int, int),
)
    requires
        g.holds(a.near, l, rows) && entries_typed(g.z, far) && piece_of_entries(a, l, g.z, far),
        at.0.exact && StepAsks::Entries(a).lists_right(at, live),
        of_one_request(l, StepAsks::Entries(a).call(at), at, live),
        0 <= m < l.groups && 0 <= p < l.many && l.counts_at(at, (m, p)),
        StepAsks::Entries(a).call(at).is_row_of(l.row_at(at, (m, p)), r),
        StepAsks::Entries(a).known(at, (l.row_at(at, (m, p)), r)),
        0 <= h < a.near.heads && 0 <= e < a.near.width,
    ensures
        at2(
            attended_blocks(
                at.0,
                g.z,
                ((g.query)(at.0), (a.near.sink)(at.0)),
                seq![(g.piece)(at.0), far(at.0)],
            ),
            at.1,
            m * l.many + p,
            h * a.near.width + e,
        ) == HloNum::Real(a.answer(at, (l.row_at(at, (m, p)), r, h), e)),
{
    let ((w, c), n, z) = (at, a.near, g.z);
    let (x, t, query) = ((n.calls)(w, c), l.row_at(at, (m, p)), (g.query)(w));
    let (own, o) = (x.position(t, r), x.position(l.row_at(at, (m, 0)), r));
    let (near, q, head) = ((g.piece)(w), far(w), HeadAt { c, m, b: p, h });
    let (near_z, far_z, ps) = (with_places(z, near), with_places(z, q), seq![near, q]);
    lemma_place_is_ready(g, (n, l, rows), (at, live), (m, p, r), h);
    let step = rows_of(l, at, m);
    lemma_piece_right((g.u, n), (w, live), (near_z, query, near), head, (t, r, o), step);
    assert forall|i: int| 0 <= i < z.width implies (#[trigger] at4(
        query,
        c,
        m,
        p,
        h,
        i,
    )) is Real by {
        reveal(WindowAsked::row_known);
        assert(at4(query, c, m, p, h, i) == at3((n.query)(w), c, t, h, i));
    }
    assert(shows_its_entries(a, l, at, (m, p, r), (far_z, q))) by {
        reveal(piece_of_entries);
    }
    lemma_entries_right(a, l, at, (m, p, r, h), (far_z, query, q));
    assert(sized(far_z, query, q, head)) by {
        reveal(entries_typed);
        assert(far(w) == q);
    }
    assert(pieces_right(z, query, ps, head)) by {
        assert(ps[0] == near && ps[1] == q);
    }
    let sink = real_of(sink_at((n.sink)(w), c, h));
    assert(((n.sink)(w).at)(c, seq![h]) == HloNum::Real(sink)) by {
        reveal(WindowAsked::row_known);
        assert(sink_at((n.sink)(w), c, h) is Real);
    }
    lemma_attended(w, z, (query, (n.sink)(w)), ps, (head, e), sink);
    let by = scores(query_at(z, query, head), z.width);
    let (s1, s2) = (shown(near_z, near, head), shown(far_z, q, head));
    let both = seq![s1, s2];
    assert(all_shown(z, ps, head) =~= both);
    assert(query_at(z, query, head) =~= n.asks(at, t, h)) by {
        assert forall|i: int| 0 <= i < z.width implies query_at(z, query, head)[i]
            == #[trigger] n.asks(at, t, h)[i] by {
            assert(at4(query, c, m, p, h, i) == at3((n.query)(w), c, t, h, i));
        }
    }
    assert(z.width == n.width as u64);
    let pulls = a.pulls(at, (t, h));
    assert(exponentials(by) =~= pulls);
    assert(weighed(by, e) =~= (|y: Tensor| pulls(y) * y[e]));
    let from = reads_from(own, n.window);
    lemma_piece_stretch((g.u, n), (w, live), (near_z, near), head, (t, r, o));
    let first = place_in_pages(g.u.z, o, from);
    let many = (own + 1 - from) as nat;
    assert(0 <= from && from + many == own + 1);
    assert forall|f: spec_fn(Tensor) -> real| #[trigger]
        over_all(both, f) == a.over(at, (t, r), f) by {
        lemma_over_the_window((s1, first), (n, at, r), (from, many), f);
        assert(both.drop_last() =~= seq![s1] && both.last() == s2);
        assert(s2.over(f) == over_its_entries(a, at, (t, r), f));
    }
}

/// **The attention over both pieces gives each place its row's answer.**
pub(crate) proof fn lemma_both_answer(
    g: GroupsAttend,
    far: spec_fn(RunStart) -> PieceAt,
    (a, l, out): (BlocksAsked, RowsLaid, HloMeaning),
    rows: int,
)
    requires
        g.holds(a.near, l, rows) && entries_typed(g.z, far) && piece_of_entries(a, l, g.z, far),
        forall|w: RunStart| #[trigger]
            out(w) == attended_blocks(
                w,
                g.z,
                ((g.query)(w), (a.near.sink)(w)),
                seq![(g.piece)(w), far(w)],
            ),
    ensures
        places_answer(StepAsks::Entries(a), l, out),
{
    let asks = StepAsks::Entries(a);
    assert forall|at: (RunStart, int), live: int, m: int, p: int, r: int, i: int|
        #![trigger of_one_request(l, asks.call(at), at, live), asks.call(at).is_row_of(l.row_at(at, (m, p)), r), place_number(l, out, at, (m, p), i)]
        at.0.exact && asks.lists_right(at, live) && of_one_request(l, asks.call(at), at, live) && 0
            <= m < l.groups && 0 <= p < l.many && l.counts_at(at, (m, p)) && asks.call(
            at,
        ).is_row_of(l.row_at(at, (m, p)), r) && asks.known(at, (l.row_at(at, (m, p)), r)) && 0 <= i
            < asks.count() implies place_number(l, out, at, (m, p), i) == HloNum::Real(
        asks.owed(at, (l.row_at(at, (m, p)), r), i),
    ) by {
        let n = a.near;
        assert(0 < n.width) by {
            reveal(GroupsAttend::typed);
            reveal(GroupsAttend::reads_its_piece);
            assert(is_piece_of(g.u, n, at.0, (with_places(g.z, p_of(g, at.0)), p_of(g, at.0))));
        }
        lemma_on_its_page(i, n.heads, n.width);
        let (h, e) = (i / n.width, i % n.width);
        lemma_place_answers_both(g, (a, l, rows), far, (at, live), (m, p, r), (h, e));
        assert(h * n.width + e == i);
        assert(out(at.0) == attended_blocks(
            at.0,
            g.z,
            ((g.query)(at.0), (n.sink)(at.0)),
            seq![(g.piece)(at.0), far(at.0)],
        ));
    }
    reveal(places_answer);
}

} // verus!
