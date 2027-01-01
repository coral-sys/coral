//! **What the attention over a group's pages gives a row is the operator's answer over the row's
//! window** (`lemma_place_answers`): the pages that were read show the row its window
//! ([`super::block_of_pages`]), the softmax over what is shown is the operator's quotient
//! ([`super::block_attention`]), and the sum over the stretch of places is the sum over the
//! positions ([`super::block_window`]).
#[cfg(verus_keep_ghost)]
use crate::ir::float_format;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    block_attention::*, block_ends::*, block_of_pages::*, block_rounds::*, block_softmax::*,
    block_told::*, block_window::*, last_pages::*, rows::real_of,
};
#[cfg(verus_keep_ghost)]
use coral_math::sum::*;
#[cfg(verus_keep_ghost)]
use coral_real_axioms::exp;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// A sum over the one piece that shows a row its window is the sum over the window's positions.
pub(crate) proof fn lemma_over_the_window(
    (s, first): (ShownPlaces, int),
    (a, place, r): (WindowAsked, (RunStart, int), int),
    (from, n): (int, nat),
    f: spec_fn(Tensor) -> real,
)
    requires
        stretch(s, first, Seq::new(n, |m: int| a.row(place, r, from + m))),
    ensures
        over_all(seq![s], f) == sum_range(|j: int| f(a.row(place, r, j)), from, from + n),
{
    let row = |m: int| a.row(place, r, from + m);
    assert(last_of(row, n, n) =~= Seq::new(n, |m: int| a.row(place, r, from + m)));
    lemma_window((s, first), (row, n, n), f);
    let (by, of) = (|m: int| f(row(m)), |j: int| f(a.row(place, r, j)));
    assert(over_all(seq![s], f) == sum_range(by, 0, n as int));
    assert forall|m: int| 0 <= m < n implies #[trigger] by(m) == of(m + from) by {
        assert(m + from == from + m);
    }
    lemma_sum_range_shift(of, by, from, 0, n as int);
}

/// **One head of one row of a group gets the operator's answer over its window**, for number `e`.
pub(crate) proof fn lemma_place_answers(
    (u, a): (GroupsRead, WindowAsked),
    (w, live): (RunStart, int),
    (z, query, p): (RoundSizes, HloValue, PieceAt),
    (at, e): (HeadAt, int),
    (t, r, o): (int, int, int),
    step: spec_fn(int) -> int,
)
    requires
        w.exact && reads_what_is_asked(u, a) && (a.calls)(w, at.c).tables_right(live),
        float_format(z.element) && is_piece_of(u, a, w, (with_places(z, p), p)),
        sized(with_places(z, p), query, p, at),
        row_of_group((u.z, u.q), (a.calls)(w, at.c), (w, at.c), (at.m, at.b), (t, r, o)),
        is_of_one_request(u, (a.calls)(w, at.c), (w, at.c), (at.m, r, o), step),
        a.request_known((w, at.c), r) && a.row_known((w, at.c), t),
        forall|x: int|
            0 <= x < a.width ==> #[trigger] at4(query, at.c, at.m, at.b, at.h, x) == at3(
                (a.query)(w),
                at.c,
                t,
                at.h,
                x,
            ),
        0 <= e < z.width && 0 < a.window,
        z.groups * z.rows <= u64::MAX && z.heads * z.width <= u64::MAX,
    ensures
        at2(
            attended_blocks(w, z, (query, (a.sink)(w)), seq![p]),
            at.c,
            at.m * z.rows + at.b,
            at.h * z.width + e,
        ) == HloNum::Real(a.answer((w, at.c), (t, r, at.h), e)),
{
    let (own_z, place, ps) = (with_places(z, p), (w, at.c), seq![p]);
    let own = (a.calls)(w, at.c).position(t, r);
    let (from, s) = (reads_from(own, a.window), shown(own_z, p, at));
    let n = (own + 1 - from) as nat;
    let sink = real_of(sink_at((a.sink)(w), at.c, at.h));
    assert(((a.sink)(w).at)(at.c, seq![at.h]) == HloNum::Real(sink)) by {
        reveal(WindowAsked::row_known);
        assert(sink_at((a.sink)(w), at.c, at.h) is Real);
    }
    lemma_piece_right((u, a), (w, live), (own_z, query, p), at, (t, r, o), step);
    assert(pieces_right(z, query, ps, at));
    lemma_attended(w, z, (query, (a.sink)(w)), ps, (at, e), sink);
    assert(all_shown(z, ps, at) =~= seq![s]);
    // The query of the place is the row's own.
    let by = scores(query_at(z, query, at), z.width);
    assert(query_at(z, query, at) =~= a.asks(place, t, at.h)) by {
        assert forall|x: int| 0 <= x < z.width implies query_at(z, query, at)[x]
            == #[trigger] a.asks(place, t, at.h)[x] by {
            assert(at4(query, at.c, at.m, at.b, at.h, x) == at3((a.query)(w), at.c, t, at.h, x));
        }
    }
    assert(z.width as int == a.width && z.width == a.width as u64);
    // And its places are its window.
    lemma_piece_stretch((u, a), (w, live), (own_z, p), at, (t, r, o));
    let first = place_in_pages(u.z, o, from);
    assert(0 <= from && from + n == own + 1) by {
        assert(0 <= o <= own);
    }
    lemma_over_the_window((s, first), (a, place, r), (from, n), weighed(by, e));
    lemma_over_the_window((s, first), (a, place, r), (from, n), exponentials(by));
    let (over, under) = (
        |j: int| a.pull(place, (t, r, at.h), j) * a.row(place, r, j)[e],
        |j: int| a.pull(place, (t, r, at.h), j),
    );
    lemma_sum_range_ext(|j: int| weighed(by, e)(a.row(place, r, j)), over, from, own + 1);
    lemma_sum_range_ext(|j: int| exponentials(by)(a.row(place, r, j)), under, from, own + 1);
}

} // verus!
