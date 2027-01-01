//! `coral/rotate-pairs`: what the lowering in [`crate::emit::dense`] makes of each head is the head
//! turned pair by pair, neighbours being a pair, over the exact reals.
//!
//! As in [`super::rotate`], whose heads and places these are, but that the lowering computes on an
//! array of four dimensions: the lines of all rows, the heads, the pairs, the two of a pair. A
//! row has one angle a pair.
#[cfg(verus_keep_ghost)]
use crate::builder::sliced_from;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Ty, UnaryOperation};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{elements::*, moves::*, norm::*, rotate::*, rows::*};
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_digits, lemma_index_digits, lemma_row, lemma_split_digits, row};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_commutative, lemma_mul_nonnegative,
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    places::{by_row, lemma_by_row_at},
    rotate::{rotate_pairs_exact, turned_pair_heads, turned_pairs, RotatePairs},
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// The heads of all rows as an array of pairs, in f32.
pub(crate) open spec fn pairs_ty(s: HeadRows) -> Ty {
    Ty {
        element: Element::F32,
        shape: seq![(s.rows * s.places) as u64, s.heads, (s.dim as int / 2) as u64, 2],
    }
}

/// One of the two of each pair.
pub(crate) open spec fn sides_ty(s: HeadRows) -> Ty {
    Ty {
        element: Element::F32,
        shape: seq![(s.rows * s.places) as u64, s.heads, (s.dim as int / 2) as u64, 1],
    }
}

/// Where number `q` of the head stands in the array of pairs.
pub(crate) open spec fn pair_index(s: HeadRows, at: HeadPlace, q: int) -> HloIndex {
    seq![at.i * s.places + at.p, at.h, q / 2, q % 2]
}

/// Number `q` of the head, in the array of pairs.
pub(crate) open spec fn pair_cell(m: HloMeaning, s: HeadRows, at: HeadPlace, q: int) -> HloNum {
    (m(at.w).at)(at.c, pair_index(s, at, q))
}

/// The number of the row that is the angle of number `q` of a head of place `at.p`.
pub(crate) open spec fn angle_of(s: HeadRows, at: HeadPlace, q: int) -> int {
    at.p * (s.dim as int / 2) + q / 2
}

/// A place in the array of heads and in that of pairs is one.
proof fn lemma_four(lines: u64, heads: u64, dim: u64, a: int, h: int, q: int)
    requires
        0 <= a < lines && 0 <= h < heads && 0 <= q < dim,
        dim as int % 2 == 0,
    ensures
        ({
            let half = (dim as int / 2) as u64;
            let (three, four) = (seq![lines, heads, dim], seq![lines, heads, half, 2u64]);
            let (i, j) = (seq![a, h, q], seq![a, h, q / 2, q % 2]);
            flat(four, j) == flat(three, i) && (unflat(three, flat(three, i)) == i ==> unflat(
                four,
                flat(three, i),
            ) == j)
        }),
{
    let half = (dim as int / 2) as u64;
    let (three, four) = (seq![lines, heads, dim], seq![lines, heads, half, 2u64]);
    let (i, j) = (seq![a, h, q], seq![a, h, q / 2, q % 2]);
    let two = seq![lines, heads];
    let n = flat(two, seq![a, h]);
    assert(three.drop_last() =~= two && i.drop_last() =~= seq![a, h]);
    assert(flat(three, i) == n * dim + q);
    let less = seq![lines, heads, half];
    assert(four.drop_last() =~= less && j.drop_last() =~= seq![a, h, q / 2]);
    assert(less.drop_last() =~= two && seq![a, h, q / 2].drop_last() =~= seq![a, h]);
    assert(flat(less, seq![a, h, q / 2]) == n * half + q / 2);
    assert(flat(four, j) == (n * half + q / 2) * 2 + q % 2);
    assert((n * half) * 2 == n * dim) by {
        lemma_mul_is_associative(n, half as int, 2);
    }
    assert((n * half + q / 2) * 2 + q % 2 == n * dim + q);
    let k = flat(three, i);
    if unflat(three, k) == i {
        let rest = unflat(two, k / dim as int);
        assert(unflat(three, k) == rest.push(k % dim as int));
        assert(rest =~= unflat(three, k).drop_last());
        assert(rest =~= seq![a, h]);
        assert(0 <= n) by {
            reveal_with_fuel(flat, 3);
            assert(seq![a, h].drop_last() =~= seq![a] && two.drop_last() =~= seq![lines]);
            assert(flat(seq![lines], seq![a]) == a);
            lemma_mul_nonnegative(a, heads as int);
        }
        lemma_split_digits(n as nat, q as nat, dim as nat);
        assert(k / 2 == n * half + q / 2 && k % 2 == q % 2);
        lemma_split_digits(n as nat, (q / 2) as nat, half as nat);
        assert(unflat(less, k / 2) == rest.push(q / 2));
        assert(unflat(four, k) == unflat(less, k / 2).push(q % 2));
        assert(unflat(four, k) =~= j);
    }
}

/// A row's angles are counted, since its numbers are.
proof fn lemma_half_counts(s: HeadRows)
    requires
        heads_count(s),
    ensures
        s.places * (s.dim as int / 2) <= u64::MAX,
{
    lemma_mul_inequality(s.dim as int / 2, s.dim as int, s.places as int);
    lemma_mul_is_commutative(s.places as int, s.dim as int / 2);
    lemma_mul_is_commutative(s.places as int, s.dim as int);
}

/// Number `q` of a head, in the rows and in the array of pairs.
proof fn lemma_pairs_of_rows(
    s: HeadRows,
    in_rows: HloMeaning,
    pairs: HloMeaning,
    to: (Ty, Ty),
    at: HeadPlace,
    q: int,
)
    requires
        heads_count(s) && in_heads(s, at, q),
        typed_as(in_rows, to.0) && to.0.shape == head_rows_shape(s),
        typed_as(pairs, to.1) && to.1.shape == pairs_ty(s).shape,
    ensures
        pairs == means::reshape(in_rows, to.1) ==> pair_cell(pairs, s, at, q) == cell(
            in_rows(at.w),
            at.c,
            at.i,
            in_row(s, at, q),
        ),
        in_rows == means::reshape(pairs, to.0) ==> cell(in_rows(at.w), at.c, at.i, in_row(s, at, q))
            == pair_cell(pairs, s, at, q),
{
    let (all, per) = ((s.rows * s.places) as u64, (s.heads * s.dim) as u64);
    let (a, r) = (at.i * s.places + at.p, at.h * s.dim + q);
    lemma_in_row(s, at, q);
    crate::proofs::indices::lemma_line_place(s.rows, s.places, per, at.i, at.p, r);
    lemma_three(all, s.heads, s.dim, a, at.h, q);
    let three = seq![all, s.heads, s.dim];
    let index = seq![a, at.h, q];
    let k = flat(three, index);
    lemma_four(all, s.heads, s.dim, a, at.h, q);
    assert(in_rows(at.w).ty.shape == head_rows_shape(s) && pairs(at.w).ty.shape == pairs_ty(
        s,
    ).shape) by {
        reveal(typed_as);
    }
    assert(rows_of(s.rows, s.places, per) == head_rows_shape(s));
    assert(flat(head_rows_shape(s), seq![at.i, in_row(s, at, q)]) == k);
    assert(unflat(three, k) == index);
    assert(unflat(head_rows_shape(s), k) == seq![at.i, in_row(s, at, q)]);
}

// ---------------------------------------------------------------- A side times the angles
/// **`out` is `side` with both numbers of each pair times the row's factor for the pair**, the same
/// for all heads of a place.
#[verifier::opaque]
pub(crate) open spec fn times_pair_angles(
    out: HloMeaning,
    side: HloMeaning,
    factors: HloMeaning,
    s: HeadRows,
) -> bool {
    forall|at: HeadPlace, q: int|
        in_heads(s, at, q) && pair_cell(side, s, at, q) is Real && is_known(
            factors(at.w).ty.element,
            cell(factors(at.w), at.c, at.i, angle_of(s, at, q)),
        ) ==> #[trigger] pair_cell(out, s, at, q) == HloNum::Real(
            real_of(pair_cell(side, s, at, q)) * real_of(
                cell(factors(at.w), at.c, at.i, angle_of(s, at, q)),
            ),
        )
}

/// What the calls for one side make.
pub(crate) proof fn lemma_times_pair_angles(v: SideValues, s: HeadRows, given: Ty)
    requires
        heads_count(s),
        ({
            let half = (s.dim as int / 2) as u64;
            let lines = lines_of((s.rows * s.places) as u64, half);
            &&& typed_as(v.factors, given) && given.shape == rows_of(s.rows, s.places, half)
            &&& typed_as(v.same, Ty { element: Element::F32, shape: given.shape })
            &&& typed_as(v.lines, lines) && regrouped(v.lines, v.same, given.shape, lines)
        }),
        same_numbers(v.same, v.factors),
        v.out == means::binary(
            BinaryOperation::Multiply,
            v.side,
            means::broadcast(seq![0usize, 2usize], v.lines, pairs_ty(s)),
            pairs_ty(s),
        ),
    ensures
        times_pair_angles(v.out, v.side, v.factors, s),
{
    let half = (s.dim as int / 2) as u64;
    lemma_half_counts(s);
    reveal(times_pair_angles);
    assert forall|at: HeadPlace, q: int|
        in_heads(s, at, q) && pair_cell(v.side, s, at, q) is Real && is_known(
            (v.factors)(at.w).ty.element,
            cell((v.factors)(at.w), at.c, at.i, angle_of(s, at, q)),
        ) implies #[trigger] pair_cell(v.out, s, at, q) == HloNum::Real(
        real_of(pair_cell(v.side, s, at, q)) * real_of(
            cell((v.factors)(at.w), at.c, at.i, angle_of(s, at, q)),
        ),
    ) by {
        reveal(typed_as);
        let (index, dims) = (pair_index(s, at, q), seq![0usize, 2usize]);
        let (a, m) = (at.i * s.places + at.p, q / 2);
        assert(Seq::new(dims.len(), |d: int| index[dims[d] as int]) =~= seq![a, m]);
        assert((v.same)(at.w).ty.shape == rows_of(s.rows, s.places, half));
        assert((v.lines)(at.w).ty == lines_of((s.rows * s.places) as u64, half));
        lemma_regrouped(
            LinedRows { rows: s.rows, places: s.places, width: half },
            v.same,
            v.lines,
            RowPlace { w: at.w, c: at.c, i: at.i, p: at.p },
            m,
        );
        let factor = cell((v.factors)(at.w), at.c, at.i, at.p * half + m);
        assert(cell((v.same)(at.w), at.c, at.i, at.p * half + m) == HloNum::Real(real_of(factor)))
            by {
            reveal(same_numbers);
        }
        assert(cell((v.lines)(at.w), at.c, a, m) == HloNum::Real(real_of(factor)));
        reveal(two);
        reveal(two_reals);
    }
}

// ---------------------------------------------------------------- The pairs changed over
/// The other number of the pair of number `q`.
pub(crate) open spec fn partner(q: int) -> int {
    if q % 2 == 0 {
        q + 1
    } else {
        q - 1
    }
}

/// It, negated where it comes to the pair's front.
pub(crate) open spec fn pair_signed(q: int, x: real) -> real {
    if q % 2 == 0 {
        -x
    } else {
        x
    }
}

/// **`out` is each head of `x` with the two of each pair changed over**, the one that comes to the
/// front negated.
#[verifier::opaque]
pub(crate) open spec fn pairs_crossed(out: HloMeaning, x: HloMeaning, s: HeadRows) -> bool {
    forall|at: HeadPlace, q: int|
        in_heads(s, at, q) && pair_cell(x, s, at, partner(q)) is Real ==> #[trigger] pair_cell(
            out,
            s,
            at,
            q,
        ) == HloNum::Real(pair_signed(q, real_of(pair_cell(x, s, at, partner(q)))))
}

/// What the lowering makes of the pairs `x` for the sines.
pub(crate) open spec fn pairs_crossed_calls(x: HloMeaning, s: HeadRows) -> HloMeaning {
    let first = means::slice(sliced_from(4, 3, 0), x, sides_ty(s));
    let second = means::slice(sliced_from(4, 3, 1), x, sides_ty(s));
    let minus = means::unary(UnaryOperation::Negate, second, sides_ty(s));
    means::concatenate(3, seq![minus, first], pairs_ty(s))
}

/// Its calls change the pairs over.
pub(crate) proof fn lemma_pairs_crossed(x: HloMeaning, s: HeadRows)
    requires
        s.dim as int % 2 == 0,
    ensures
        pairs_crossed(pairs_crossed_calls(x, s), x, s),
{
    reveal(pairs_crossed);
    let first = means::slice(sliced_from(4, 3, 0), x, sides_ty(s));
    let second = means::slice(sliced_from(4, 3, 1), x, sides_ty(s));
    let minus = means::unary(UnaryOperation::Negate, second, sides_ty(s));
    let out = pairs_crossed_calls(x, s);
    assert forall|at: HeadPlace, q: int|
        in_heads(s, at, q) && pair_cell(x, s, at, partner(q)) is Real implies #[trigger] pair_cell(
        out,
        s,
        at,
        q,
    ) == HloNum::Real(pair_signed(q, real_of(pair_cell(x, s, at, partner(q))))) by {
        let (w, c) = (at.w, at.c);
        let parts = means::all_in(seq![minus, first], w);
        let index = pair_index(s, at, q);
        let front = seq![at.i * s.places + at.p, at.h, q / 2, 0int];
        assert(parts.len() == 2 && parts[0] == minus(w) && parts[1] == first(w));
        assert(parts[0].ty.shape[3] == 1 && parts[1].ty.shape[3] == 1);
        reveal_with_fuel(behind, 3);
        if q % 2 == 0 {
            assert(index =~= front);
            assert(behind(parts, 3, c, index) == (minus(w).at)(c, index));
            let from = sliced_from(4, 3, 1);
            assert(from =~= seq![0u64, 0u64, 0u64, 1u64]);
            assert(Seq::new(front.len(), |d: int| front[d] + from[d]) =~= pair_index(s, at, q + 1));
            reveal(one);
        } else {
            assert(index.update(3, index[3] - parts[0].ty.shape[3]) =~= front);
            assert(parts.drop_first()[0] == first(w));
            assert(behind(parts, 3, c, index) == (first(w).at)(c, front));
            let from = sliced_from(4, 3, 0);
            assert(from =~= seq![0u64, 0u64, 0u64, 0u64]);
            assert(Seq::new(front.len(), |d: int| front[d] + from[d]) =~= pair_index(s, at, q - 1));
        }
    }
}

// ---------------------------------------------------------------- The operator's value
/// Number `q` of a head of the operator's value.
proof fn lemma_pair_turned(
    words: Seq<nat>,
    ins: Seq<Seq<Tensor>>,
    s: HeadRows,
    at: HeadPlace,
    q: int,
)
    requires
        words.len() == 4 && words[0] == s.places && words[1] == s.heads && words[2] == s.dim,
        rotate_pairs_exact(words, ins) is Some,
        heads_count(s) && in_heads(s, at, q),
    ensures
        ({
            let (x, c, n) = (ins[0][0], ins[1][0], ins[2][0]);
            let k = angle_of(s, at, q);
            rotate_pairs_exact(words, ins)->0[in_row(s, at, q)] == x[in_row(s, at, q)] * c[k]
                + pair_signed(q, x[in_row(s, at, partner(q))]) * n[k]
        }),
{
    let (places, heads, dim, half) = (words[0], words[1], words[2], words[2] / 2);
    let per = heads * dim;
    let (x, c, n) = (ins[0][0], ins[1][0], ins[2][0]);
    let (p, h, m) = (at.p as nat, at.h as nat, (q / 2) as nat);
    lemma_in_row(s, at, q);
    let of = |k: int, width: nat, p: nat| row(ins[k][0], width, p);
    let f = |p: nat|
        turned_pair_heads(of(0, heads * dim, p), of(1, half, p), of(2, half, p), heads, dim);
    assert(rotate_pairs_exact(words, ins) == Some(by_row(places, per, f)));
    let r = at.h * s.dim + q;
    lemma_by_row_at(places, per, f, p, r as nat);
    lemma_row(x, places, per, p);
    lemma_row(c, places, half, p);
    lemma_row(n, places, half, p);
    let (mine, cos, sin) = (row(x, per, p), row(c, half, p), row(n, half, p));
    let g = |h: nat| turned_pairs(row(mine, dim, h), cos, sin);
    assert(turned_pair_heads(mine, cos, sin, heads, dim) == by_row(heads, dim, g));
    lemma_by_row_at(heads, dim, g, h, q as nat);
    lemma_row(mine, heads, dim, h);
    let head = row(mine, dim, h);
    let o = partner(q);
    lemma_digits(h, heads, o as nat, dim);
    assert(head[q] == mine[h * dim + q] && head[o] == mine[h * dim + o]);
    assert(mine[h * dim + q] == x[in_row(s, at, q)]);
    assert(mine[h * dim + o] == x[in_row(s, at, o)]);
    assert(cos[q / 2] == c[(p * half + m) as int] && sin[q / 2] == n[(p * half + m) as int]);
}

/// What is asked of the lowering's values. `across`: the pairs changed over.
#[verifier::opaque]
pub(crate) open spec fn rotates_pairs(
    v: RotateValues,
    s: HeadRows,
    given: (Ty, Ty, Ty),
    e: Element,
) -> bool {
    let angles = rows_of(s.rows, s.places, (s.dim as int / 2) as u64);
    &&& heads_count(s) && float_format(e)
    &&& typed_as(v.x, given.0) && given.0.shape == head_rows_shape(s)
    &&& typed_as(v.cosines, given.1) && given.1.shape == angles
    &&& typed_as(v.sines, given.2) && given.2.shape == angles
    &&& typed_as(v.same, Ty { element: Element::F32, shape: head_rows_shape(s) })
    &&& same_numbers(v.same, v.x)
    &&& typed_as(v.heads, pairs_ty(s)) && v.heads == means::reshape(v.same, pairs_ty(s))
    &&& pairs_crossed(v.across, v.heads, s)
    &&& times_pair_angles(v.first, v.heads, v.cosines, s)
    &&& times_pair_angles(v.second, v.across, v.sines, s)
    &&& same_numbers(v.stored, means::binary(BinaryOperation::Add, v.first, v.second, pairs_ty(s)))
    &&& typed_as(v.stored, Ty { element: e, shape: pairs_ty(s).shape })
    &&& typed_as(v.out, Ty { element: e, shape: head_rows_shape(s) })
    &&& v.out == means::reshape(v.stored, Ty { element: e, shape: head_rows_shape(s) })
}

/// A number of a row is known, and it is the operand's.
proof fn lemma_of_row(x: HloMeaning, to: Ty, width: u64, of: (RunStart, int, int), r: int)
    requires
        typed_as(x, to) && to.shape.len() == 2 && to.shape[1] == width && 0 <= r < width,
        is_row(x(of.0), of.1, of.2),
    ensures
        is_known(x(of.0).ty.element, cell(x(of.0), of.1, of.2, r)),
        real_of(cell(x(of.0), of.1, of.2, r)) == row_of(x(of.0), of.1, of.2)[r],
{
    reveal(typed_as);
    reveal(is_row);
    reveal(row_of);
}

/// One number of the result.
proof fn lemma_one_pair_turned(
    v: RotateValues,
    s: HeadRows,
    given: (Ty, Ty, Ty),
    e: Element,
    at: HeadPlace,
    q: int,
)
    requires
        rotates_pairs(v, s, given, e),
        in_heads(s, at, q),
        is_row((v.x)(at.w), at.c, at.i),
        is_row((v.cosines)(at.w), at.c, at.i),
        is_row((v.sines)(at.w), at.c, at.i),
    ensures
        ({
            let (x, c, n) = (
                row_of((v.x)(at.w), at.c, at.i),
                row_of((v.cosines)(at.w), at.c, at.i),
                row_of((v.sines)(at.w), at.c, at.i),
            );
            let k = angle_of(s, at, q);
            cell((v.out)(at.w), at.c, at.i, in_row(s, at, q)) == HloNum::Real(
                x[in_row(s, at, q)] * c[k] + pair_signed(q, x[in_row(s, at, partner(q))]) * n[k],
            )
        }),
{
    reveal(rotates_pairs);
    let (o, half) = (partner(q), (s.dim as int / 2) as u64);
    let same_ty = Ty { element: Element::F32, shape: head_rows_shape(s) };
    let (x, c, n) = (
        row_of((v.x)(at.w), at.c, at.i),
        row_of((v.cosines)(at.w), at.c, at.i),
        row_of((v.sines)(at.w), at.c, at.i),
    );
    let (k, of) = (angle_of(s, at, q), (at.w, at.c, at.i));
    lemma_in_row(s, at, q);
    lemma_in_row(s, at, o);
    lemma_digits(at.p as nat, s.places as nat, (q / 2) as nat, half as nat);
    lemma_half_counts(s);
    assert forall|j: int| #![auto] j == q || j == o implies pair_cell(v.heads, s, at, j)
        == HloNum::Real(x[in_row(s, at, j)]) by {
        let r = in_row(s, at, j);
        lemma_pairs_of_rows(s, v.same, v.heads, (same_ty, pairs_ty(s)), at, j);
        lemma_of_row(v.x, given.0, (s.places * (s.heads * s.dim)) as u64, of, r);
        reveal(same_numbers);
        assert(((v.same)(at.w).at)(at.c, seq![at.i, r]) == HloNum::Real(x[r]));
    }
    lemma_of_row(v.cosines, given.1, (s.places * half) as u64, of, k);
    lemma_of_row(v.sines, given.2, (s.places * half) as u64, of, k);
    let turned_x = pair_signed(q, x[in_row(s, at, o)]);
    assert(pair_cell(v.across, s, at, q) == HloNum::Real(turned_x)) by {
        reveal(pairs_crossed);
    }
    let (left, right) = (x[in_row(s, at, q)] * c[k], turned_x * n[k]);
    assert(pair_cell(v.first, s, at, q) == HloNum::Real(left) && pair_cell(v.second, s, at, q)
        == HloNum::Real(right)) by {
        reveal(times_pair_angles);
    }
    let sum = means::binary(BinaryOperation::Add, v.first, v.second, pairs_ty(s));
    assert(pair_cell(sum, s, at, q) == HloNum::Real(left + right)) by {
        reveal(two);
        reveal(two_reals);
    }
    assert(pair_cell(v.stored, s, at, q) == pair_cell(sum, s, at, q)) by {
        reveal(same_numbers);
    }
    let out_ty = Ty { element: e, shape: head_rows_shape(s) };
    let stored_ty = Ty { element: e, shape: pairs_ty(s).shape };
    lemma_pairs_of_rows(s, v.out, v.stored, (out_ty, stored_ty), at, q);
}

/// **The whole of it is the operator's value**, for each item on each chip.
pub(crate) proof fn lemma_pairs_rotated(
    words: Seq<nat>,
    s: HeadRows,
    v: RotateValues,
    given: (Ty, Ty, Ty),
    e: Element,
)
    requires
        words.len() == 4 && words[0] == s.places && words[1] == s.heads && words[2] == s.dim,
        rotates_pairs(v, s, given, e),
    ensures
        lowers::<RotatePairs>(words, s.rows as int, as_rows(seq![v.x, v.cosines, v.sines]), v.out),
{
    reveal(tensors_at);
    let xs = as_rows(seq![v.x, v.cosines, v.sines]);
    reveal(lowers);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < s.rows implies #[trigger] lowers_at::<RotatePairs>(
        words,
        xs,
        v.out,
        w,
        c,
        i,
    ) by {
        reveal(lowers_at);
        let ins = tensors_of(xs, w, c, i);
        if all_known(xs, w, c, i) && rotate_pairs_exact(words, ins) is Some {
            assert(is_row((v.x)(w), c, i) && is_row((v.cosines)(w), c, i) && is_row(
                (v.sines)(w),
                c,
                i,
            )) by {
                reveal(all_known);
                reveal(tensor_of);
                assert(tensor_of(xs[0], w, c, i) is Some);
                assert(tensor_of(xs[1], w, c, i) is Some);
                assert(tensor_of(xs[2], w, c, i) is Some);
            }
            lemma_row_pairs_turned(words, s, v, given, e, (w, c, i));
        }
    }
}

/// The row of one item.
proof fn lemma_row_pairs_turned(
    words: Seq<nat>,
    s: HeadRows,
    v: RotateValues,
    given: (Ty, Ty, Ty),
    e: Element,
    of: (RunStart, int, int),
)
    requires
        words.len() == 4 && words[0] == s.places && words[1] == s.heads && words[2] == s.dim,
        rotates_pairs(v, s, given, e),
        of.0.exact && 0 <= of.2 < s.rows,
        is_row((v.x)(of.0), of.1, of.2),
        is_row((v.cosines)(of.0), of.1, of.2),
        is_row((v.sines)(of.0), of.1, of.2),
        rotate_pairs_exact(words, row_inputs(v, of)) is Some,
    ensures
        is_row((v.out)(of.0), of.1, of.2),
        row_of((v.out)(of.0), of.1, of.2) == rotate_pairs_exact(words, row_inputs(v, of))->0,
{
    reveal(tensors_at);
    let (w, c, i) = of;
    let ins = row_inputs(v, of);
    let want = rotate_pairs_exact(words, ins)->0;
    let per = s.heads * s.dim;
    let count = s.places * per;
    assert(want.len() == count) by {
        coral_op_dense::places::lemma_by_row_lens();
    }
    assert(ins[0][0] == row_of((v.x)(w), c, i) && ins[1][0] == row_of((v.cosines)(w), c, i)
        && ins[2][0] == row_of((v.sines)(w), c, i)) by {
        reveal(tensor_of);
    }
    assert((v.out)(w).ty.shape == head_rows_shape(s) && heads_count(s) && float_format(
        (v.out)(w).ty.element,
    )) by {
        reveal(rotates_pairs);
        reveal(typed_as);
    }
    assert forall|k: int| 0 <= k < count implies #[trigger] cell((v.out)(w), c, i, k)
        == HloNum::Real(want[k]) by {
        lemma_index_digits(k as nat, s.places as nat, per as nat);
        let (p, r) = (k / per, k % per);
        lemma_index_digits(r as nat, s.heads as nat, s.dim as nat);
        let (h, q) = (r / s.dim as int, r % s.dim as int);
        let at = HeadPlace { w, c, i, p, h };
        assert(in_row(s, at, q) == k);
        lemma_one_pair_turned(v, s, given, e, at, q);
        lemma_pair_turned(words, ins, s, at, q);
    }
    assert(is_row((v.out)(w), c, i)) by {
        reveal(is_row);
    }
    assert(row_of((v.out)(w), c, i) =~= want) by {
        reveal(row_of);
    }
}

/// How many numbers an array of pairs has.
pub(crate) proof fn lemma_pair_sizes(s: HeadRows)
    requires
        heads_count(s),
    ensures
        volume(pairs_ty(s).shape) == volume(head_rows_shape(s)),
{
    let half = (s.dim as int / 2) as u64;
    let all = (s.rows * s.places) as u64;
    let (four, less) = (pairs_ty(s).shape, seq![all, s.heads, half]);
    lemma_head_sizes(all, s.heads, half);
    lemma_sizes(s.rows, (s.places * (s.heads * s.dim)) as u64);
    assert(four.drop_last() =~= less);
    assert(volume(four) == volume(less) * 2);
    let (r, p, h, m) = (s.rows as int, s.places as int, s.heads as int, half as int);
    lemma_mul_is_associative((r * p), h * m, 2);
    lemma_mul_is_associative(h, m, 2);
    lemma_mul_is_associative(r, p, h * s.dim);
}

} // verus!
