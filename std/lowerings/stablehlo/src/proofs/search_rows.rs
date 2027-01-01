//! **The scores of all rows of a step, made some rows at a time** (`scored` in
//! [`crate::emit::search`]): each row has, at each place, the score of the entry that stands there
//! for its own text (`scored_so`). A piece takes its rows out of the step's, and the entries of
//! each row's text beside it; the pieces lie one behind the other.
#[cfg(verus_keep_ghost)]
use super::{last_rows::*, rows::real_of, search_scores::*};
#[cfg(verus_keep_ghost)]
use crate::builder::{lengths_left, sliced_from, together};
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use coral_math::sum::{lemma_sum_range_ext, sum_range};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::lemma_fundamental_div_mod,
    mul::{
        lemma_mul_basics, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
        lemma_mul_nonnegative,
    },
};
use vstd::prelude::*;

verus! {

/// What the rows ask, and the entries of every text, `[texts, places, width]`.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub ghost struct AskedValues {
    /// `[rows, heads, width]`.
    pub query: HloMeaning,
    /// `[rows, heads]`.
    pub weights: HloMeaning,
    /// `[rows]`: each row's text.
    pub text: HloMeaning,
    /// The entries.
    pub entries: HloMeaning,
}

/// How many texts there are, beside the sizes of the scores of all rows.
pub(crate) open spec fn asked_typed(
    z: ScoreSizes,
    texts: u64,
    x: AskedValues,
    of: (Element, Element),
    w: RunStart,
) -> bool {
    &&& (x.query)(w).ty == (Ty { element: of.0, shape: seq![z.rows, z.heads, z.width] })
    &&& (x.weights)(w).ty == (Ty { element: of.1, shape: seq![z.rows, z.heads] })
    &&& (x.text)(w).ty == (Ty { element: Element::I32, shape: seq![z.rows] })
    &&& (x.entries)(w).ty == (Ty { element: of.0, shape: seq![texts, z.places, z.width] })
}

/// **What entry `j` of text `r` is worth to row `t`**: over the heads, what each adds.
pub(crate) open spec fn worth_to_row(
    z: ScoreSizes,
    x: AskedValues,
    (w, c): (RunStart, int),
    (t, r, j): (int, int, int),
) -> real {
    sum_range(
        |h: int|
            head_adds(
                line_at(x.query, w, c, (t, h), z.width),
                line_at(x.entries, w, c, (r, j), z.width),
                real_of(told_at((x.weights)(w), c, (t, h))),
            ),
        0,
        z.heads as int,
    )
}

/// The row's queries and weights are numbers.
#[verifier::opaque]
pub(crate) open spec fn row_asks(
    z: ScoreSizes,
    x: AskedValues,
    (w, c): (RunStart, int),
    t: int,
) -> bool {
    &&& forall|h: int| 0 <= h < z.heads ==> #[trigger] line_known(x.query, w, c, (t, h), z.width)
    &&& forall|h: int| 0 <= h < z.heads ==> (#[trigger] told_at((x.weights)(w), c, (t, h))) is Real
}

/// Row `t` of the step stands at row `t - from` of `out`, and has there at place `j` the score of
/// entry `j` of its text `r`, if that is numbers.
pub(crate) open spec fn scored_so(
    z: ScoreSizes,
    texts: u64,
    x: AskedValues,
    (from, many): (int, int),
    out: HloMeaning,
    at: (RunStart, int),
    (t, r, j): (int, int, int),
) -> bool {
    let (w, c) = at;
    w.exact && from <= t < from + many && 0 <= t < z.rows && 0 <= r < texts && 0 <= j < z.places
        && index_at((x.text)(w), c, t) == HloNum::Int(r) && row_asks(z, x, at, t) && line_known(
        x.entries,
        w,
        c,
        (r, j),
        z.width,
    ) ==> told_at(out(w), c, (t - from, j)) == HloNum::Real(worth_to_row(z, x, at, (t, r, j)))
}

/// **`out` has the scores of the rows `from .. from + many`.**
#[verifier::opaque]
pub(crate) open spec fn rows_right(
    z: ScoreSizes,
    texts: u64,
    x: AskedValues,
    of: (int, int),
    out: HloMeaning,
) -> bool {
    forall|at: (RunStart, int), i: (int, int, int)| #[trigger]
        scored_so(z, texts, x, of, out, at, i)
}

// ---------------------------------------------------------------- A piece
/// What a piece of `n` rows from `from` on is made of: the rows' own, and their texts' entries.
pub(crate) open spec fn piece_of(
    z: ScoreSizes,
    x: AskedValues,
    (from, n): (u64, u64),
    of: (Element, Element),
) -> (HloMeaning, HloMeaning, HloMeaning) {
    let text = means::slice(
        sliced_from(1, 0, from),
        x.text,
        Ty { element: Element::I32, shape: seq![n] },
    );
    let weights = means::slice(
        sliced_from(2, 0, from),
        x.weights,
        Ty { element: of.1, shape: seq![n, z.heads] },
    );
    (
        means::slice(
            sliced_from(3, 0, from),
            x.query,
            Ty { element: of.0, shape: seq![n, z.heads, z.width] },
        ),
        if of.1 is F32 {
            weights
        } else {
            means::convert(weights, Ty { element: Element::F32, shape: seq![n, z.heads] })
        },
        means::take_rows(x.entries, text, Ty { element: of.0, shape: seq![n, z.places, z.width] }),
    )
}

/// The rows of a piece, and what stands beside them.
proof fn lemma_piece_reads(
    (z, texts): (ScoreSizes, u64),
    x: AskedValues,
    ((from, n), of): ((u64, u64), (Element, Element)),
    (w, c): (RunStart, int),
    (s, r): (int, int),
)
    requires
        w.exact && asked_typed(z, texts, x, of, w) && 0 <= r < texts,
        index_at((x.text)(w), c, from + s) == HloNum::Int(r),
    ensures
        ({
            let (query, weights, own) = piece_of(z, x, (from, n), of);
            &&& forall|h: int, e: int| #[trigger]
                number_at(query(w), c, (s, h), e) == number_at((x.query)(w), c, (from + s, h), e)
            &&& forall|j: int, e: int| #[trigger]
                number_at(own(w), c, (s, j), e) == number_at((x.entries)(w), c, (r, j), e)
            &&& forall|h: int|
                told_at((x.weights)(w), c, (from + s, h)) is Real ==> #[trigger] told_at(
                    weights(w),
                    c,
                    (s, h),
                ) == told_at((x.weights)(w), c, (from + s, h))
        }),
{
    let (query, weights, own) = piece_of(z, x, (from, n), of);
    let (one, two, three) = (
        sliced_from(1, 0, from),
        sliced_from(2, 0, from),
        sliced_from(3, 0, from),
    );
    let text = means::slice(one, x.text, Ty { element: Element::I32, shape: seq![n] });
    assert forall|h: int, e: int| #[trigger]
        number_at(query(w), c, (s, h), e) == number_at((x.query)(w), c, (from + s, h), e) by {
        let i = seq![s, h, e];
        assert(Seq::new(3, |d: int| i[d] + three[d]) =~= seq![from + s, h, e]);
    }
    assert((text(w).at)(c, seq![s]) == HloNum::Int(r)) by {
        assert(Seq::new(1, |d: int| seq![s][d] + one[d]) =~= seq![from + s]);
    }
    assert forall|j: int, e: int| #[trigger]
        number_at(own(w), c, (s, j), e) == number_at((x.entries)(w), c, (r, j), e) by {
        let i = seq![s, j, e];
        assert(i.take(1) =~= seq![s] && seq![r] + i.skip(1) =~= seq![r, j, e]);
    }
    assert forall|h: int|
        told_at((x.weights)(w), c, (from + s, h)) is Real implies #[trigger] told_at(
        weights(w),
        c,
        (s, h),
    ) == told_at((x.weights)(w), c, (from + s, h)) by {
        let i = seq![s, h];
        assert(Seq::new(2, |d: int| i[d] + two[d]) =~= seq![from + s, h]);
        reveal(converted);
    }
}

/// **A piece has its rows' scores.**
pub(crate) proof fn lemma_piece_right(
    (z, texts): (ScoreSizes, u64),
    x: AskedValues,
    ((from, n), of): ((u64, u64), (Element, Element)),
)
    requires
        from + n <= z.rows && forall|w: RunStart| #[trigger] asked_typed(z, texts, x, of, w),
    ensures
        rows_right(
            z,
            texts,
            x,
            (from as int, n as int),
            rows_scored(ScoreSizes { rows: n, ..z }, piece_of(z, x, (from, n), of)),
        ),
{
    let (y, given) = (ScoreSizes { rows: n, ..z }, piece_of(z, x, (from, n), of));
    let (query, weights, own) = given;
    let out = rows_scored(y, given);
    assert forall|at: (RunStart, int), i: (int, int, int)| #[trigger]
        scored_so(z, texts, x, (from as int, n as int), out, at, i) by {
        let ((w, c), (t, r, j)) = (at, i);
        let s = t - from;
        assert(asked_typed(z, texts, x, of, w));
        if w.exact && from <= t < from + n && 0 <= r < texts && 0 <= j < z.places && index_at(
            (x.text)(w),
            c,
            t,
        ) == HloNum::Int(r) && row_asks(z, x, at, t) && line_known(
            x.entries,
            w,
            c,
            (r, j),
            z.width,
        ) {
            lemma_piece_reads((z, texts), x, ((from, n), of), (w, c), (s, r));
            reveal(row_asks);
            assert forall|h: int| 0 <= h < z.heads implies #[trigger] line_known(
                query,
                w,
                c,
                (s, h),
                z.width,
            ) && told_at(weights(w), c, (s, h)) is Real by {
                assert(line_known(x.query, w, c, (t, h), z.width));
                assert(told_at((x.weights)(w), c, (t, h)) is Real);
            }
            assert forall|h: int| 0 <= h < z.heads implies (#[trigger] told_at(
                weights(w),
                c,
                (s, h),
            )) is Real by {
                assert(line_known(query, w, c, (s, h), z.width));
            }
            lemma_scored_at(y, given, (w, c), (s, j));
            let mine = |h: int|
                head_adds(
                    line_at(query, w, c, (s, h), z.width),
                    line_at(own, w, c, (s, j), z.width),
                    real_of(told_at(weights(w), c, (s, h))),
                );
            let theirs = |h: int|
                head_adds(
                    line_at(x.query, w, c, (t, h), z.width),
                    line_at(x.entries, w, c, (r, j), z.width),
                    real_of(told_at((x.weights)(w), c, (t, h))),
                );
            assert forall|h: int| 0 <= h < z.heads implies #[trigger] mine(h) == theirs(h) by {
                assert(line_at(query, w, c, (s, h), z.width) =~= line_at(
                    x.query,
                    w,
                    c,
                    (t, h),
                    z.width,
                ));
                assert(line_at(own, w, c, (s, j), z.width) =~= line_at(
                    x.entries,
                    w,
                    c,
                    (r, j),
                    z.width,
                ));
                assert(told_at((x.weights)(w), c, (t, h)) is Real);
            }
            lemma_sum_range_ext(mine, theirs, 0, z.heads as int);
        }
    }
    reveal(rows_right);
}

// ---------------------------------------------------------------- The pieces together
/// In pieces of equal length, one behind the other, element `i` is in piece `i[0] / many`.
proof fn lemma_behind_equal(parts: Seq<HloValue>, many: int, c: int, i: HloIndex, q: int, s: int)
    requires
        0 <= q < parts.len() && 0 <= s < many && i.len() > 0 && i[0] == q * many + s,
        forall|k: int| 0 <= k < parts.len() ==> (#[trigger] parts[k]).ty.shape[0] == many,
    ensures
        behind(parts, 0, c, i) == (parts[q].at)(c, i.update(0, s)),
    decreases parts.len(),
{
    assert(parts[0].ty.shape[0] == many);
    reveal_with_fuel(behind, 2);
    if q == 0 {
        lemma_mul_basics(many);
        assert(i.update(0, s) =~= i);
    } else {
        let (rest, next) = (parts.drop_first(), i.update(0, i[0] - many));
        lemma_mul_is_distributive_add_other_way(many, q - 1, 1);
        lemma_mul_basics(many);
        lemma_mul_nonnegative(q - 1, many);
        assert forall|k: int| 0 <= k < rest.len() implies (#[trigger] rest[k]).ty.shape[0]
            == many by {
            assert(rest[k] == parts[k + 1]);
        }
        lemma_behind_equal(rest, many, c, next, q - 1, s);
        assert(next.update(0, s) =~= i.update(0, s));
    }
}

/// **The pieces one behind the other have every row's scores.**
pub(crate) proof fn lemma_all_rows_right(
    (z, texts): (ScoreSizes, u64),
    x: AskedValues,
    (pieces, many): (Seq<HloMeaning>, u64),
)
    requires
        0 < many && z.rows == pieces.len() * many,
        forall|k: int, w: RunStart|
            0 <= k < pieces.len() ==> (#[trigger] pieces[k](w)).ty == (Ty {
                element: Element::F32,
                shape: seq![many, z.places],
            }),
        forall|k: int|
            #![trigger pieces[k]]
            0 <= k < pieces.len() ==> rows_right(z, texts, x, (k * many, many as int), pieces[k]),
    ensures
        rows_right(z, texts, x, (0, z.rows as int), means::concatenate(0, pieces, z.all())),
{
    let out = means::concatenate(0, pieces, z.all());
    let all = (0int, z.rows as int);
    assert forall|at: (RunStart, int), i: (int, int, int)| #[trigger]
        scored_so(z, texts, x, all, out, at, i) by {
        let ((w, c), (t, r, j)) = (at, i);
        let (q, s) = (t / many as int, t % many as int);
        if w.exact && 0 <= t < z.rows {
            lemma_on_its_page(t, pieces.len() as int, many as int);
            lemma_fundamental_div_mod(t, many as int);
            lemma_mul_is_commutative(many as int, q);
            let parts = means::all_in(pieces, w);
            assert forall|k: int| 0 <= k < parts.len() implies (#[trigger] parts[k]).ty.shape[0]
                == many by {
                assert(parts[k] == pieces[k](w));
            }
            lemma_behind_equal(parts, many as int, c, seq![t, j], q, s);
            assert(seq![t, j].update(0, s) =~= seq![s, j]);
            assert(told_at(out(w), c, (t, j)) == told_at(pieces[q](w), c, (s, j)));
            assert(rows_right(z, texts, x, (q * many, many as int), pieces[q]));
            reveal(rows_right);
            assert(scored_so(z, texts, x, (q * many, many as int), pieces[q], at, i));
        }
    }
    reveal(rows_right);
}

/// Pieces of one type and `many` rows have together as many rows as all of them.
pub(crate) proof fn lemma_equal_together(tys: Seq<Ty>, many: int)
    requires
        forall|k: int| 0 <= k < tys.len() ==> (#[trigger] tys[k]).shape[0] == many,
    ensures
        together(tys, 0) == tys.len() * many,
    decreases tys.len(),
{
    if tys.len() > 0 {
        let less = tys.drop_last();
        assert forall|k: int| 0 <= k < less.len() implies (#[trigger] less[k]).shape[0] == many by {
            assert(less[k] == tys[k]);
        }
        lemma_equal_together(less, many);
        assert(tys.last() == tys[tys.len() - 1]);
        lemma_mul_is_distributive_add_other_way(many, less.len() as int, 1);
        lemma_mul_basics(many);
    } else {
        lemma_mul_basics(many);
    }
}

/// What is left of `[rows, heads, n]` behind a product over the rows, and behind a sum over the
/// heads.
pub(crate) proof fn lemma_heads_left(rows: u64, heads: u64, n: u64)
    ensures
        lengths_left(seq![rows, heads, n], seq![0usize] + seq![2usize]) == seq![heads],
        lengths_left(seq![rows, heads, n], seq![1usize]) == seq![rows, n],
{
    let (s, d, mid) = (seq![rows, heads, n], seq![0usize] + seq![2usize], seq![1usize]);
    reveal_with_fuel(left_of, 4);
    assert(d[0] == 0usize && d[1] == 2usize && mid[0] == 1usize);
    assert(d.contains(0usize) && d.contains(2usize) && !d.contains(1usize));
    assert(mid.contains(1usize) && !mid.contains(0usize) && !mid.contains(2usize));
    assert(left_of(3, d) =~= seq![1int]);
    assert(left_of(3, mid) =~= seq![0int, 2]);
    assert(lengths_left(s, d) =~= seq![heads]);
    assert(lengths_left(s, mid) =~= seq![rows, n]);
}

} // verus!
