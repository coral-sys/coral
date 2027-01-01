//! `rms-norm`: what the lowering in [`crate::emit::dense`] makes of each place's line is the
//! operator's value on it.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Fold, Number, Ty, UnaryOperation};
use crate::meaning::{HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::{elements::*, indices::*, rows::*};
#[cfg(verus_keep_ghost)]
use coral_math::{
    norm::{lemma_rmsnorm, mean_square, rms_divisor, rmsnorm, rmsnorm_ok},
    real::root,
    sum::{lemma_sum_range_ext, sum, sum_range},
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    norm::{normed_at, rms_norm_exact, RmsNorm},
    places::{by_row, lemma_by_row_at, lemma_by_row_len},
};
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_row, row};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use coral_math::{
    index::{lemma_real_mul_assoc, lemma_real_mul_comm},
    vector::{lemma_quotient_multiple, lemma_quotient_times},
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::lemma_small_mod,
    mul::{lemma_mul_equality_converse, lemma_mul_is_commutative},
};
use vstd::prelude::*;

verus! {

/// `lines` lines of `width` numbers.
pub(crate) open spec fn lines_of(lines: u64, width: u64) -> Ty {
    Ty { element: Element::F32, shape: seq![lines, width] }
}

/// One number a line.
pub(crate) open spec fn one_each(lines: u64) -> Ty {
    Ty { element: Element::F32, shape: seq![lines] }
}

/// Rows as lines: each of the `rows` rows is `places` lines of `width` numbers.
pub ghost struct LinedRows {
    /// The rows, one an item.
    pub rows: u64,
    /// The lines of a row.
    pub places: u64,
    /// The numbers of a line.
    pub width: u64,
}

/// The norm of `lines` lines of `width` numbers, with the epsilon `over / under`.
pub ghost struct LineNorm {
    /// The lines of all rows.
    pub lines: u64,
    /// The numbers of a line.
    pub width: u64,
    /// The epsilon's numerator.
    pub over: i64,
    /// The epsilon's denominator.
    pub under: u64,
}

/// One line on one chip of a run.
pub ghost struct OneLine {
    /// What the program started from.
    pub w: RunStart,
    /// The chip.
    pub c: int,
    /// The line, among those of all rows.
    pub a: int,
}

/// The same line by its row: place `p` of item `i`.
pub ghost struct RowPlace {
    /// What the program started from.
    pub w: RunStart,
    /// The chip.
    pub c: int,
    /// The item.
    pub i: int,
    /// The place.
    pub p: int,
}

/// One over the root of the mean square of each of the lines `x` and the epsilon.
pub(crate) open spec fn one_over_root(
    lines: u64,
    width: u64,
    over: i64,
    under: u64,
    x: HloMeaning,
) -> HloMeaning {
    let (all, one) = (lines_of(lines, width), one_each(lines));
    let squares = means::binary(BinaryOperation::Multiply, x, x, all);
    let total = means::reduce(Fold::Add, seq![1usize], squares, one);
    let mean = means::binary(
        BinaryOperation::Divide,
        total,
        means::constant(Number::Int(width as i64), one),
        one,
    );
    let under_root = means::binary(
        BinaryOperation::Add,
        mean,
        means::constant(Number::Ratio(over, under), one),
        one,
    );
    means::unary(UnaryOperation::Rsqrt, under_root, one)
}

/// The lines `x`, each over that root.
pub(crate) open spec fn over_root(
    lines: u64,
    width: u64,
    over: i64,
    under: u64,
    x: HloMeaning,
) -> HloMeaning {
    let all = lines_of(lines, width);
    let factor = means::broadcast(seq![0usize], one_over_root(lines, width, over, under, x), all);
    means::binary(BinaryOperation::Multiply, x, factor, all)
}

/// What the lowering makes of the lines `x` and the weight `weight`, before its result goes back to
/// rows.
pub(crate) open spec fn normed(
    lines: u64,
    width: u64,
    over: i64,
    under: u64,
    x: HloMeaning,
    weight: HloMeaning,
) -> HloMeaning {
    let all = lines_of(lines, width);
    means::binary(
        BinaryOperation::Multiply,
        over_root(lines, width, over, under, x),
        means::broadcast(seq![1usize], weight, all),
        all,
    )
}

/// `x / r * w`, with the quotient taken first.
proof fn lemma_factor_first(x: real, w: real, r: real)
    requires
        r > 0real,
    ensures
        x * (1real / r) * w == x * w / r,
{
    let u = 1real / r;
    lemma_quotient_times(1real, r);
    // `(x u w) r` is `x w`, so `x u w` is `x w / r`.
    lemma_real_mul_assoc(x * u, w, r);
    lemma_real_mul_comm(w, r);
    lemma_real_mul_assoc(x * u, r, w);
    lemma_real_mul_assoc(x, u, r);
    lemma_quotient_multiple(x * u * w, r);
}

/// The mean of the squares of a line, as the lowering takes it.
pub(crate) proof fn lemma_mean(
    lines: u64,
    width: u64,
    x: HloMeaning,
    w: RunStart,
    c: int,
    a: int,
    line: Tensor,
)
    requires
        w.exact,
        0 < width <= i64::MAX,
        x(w).ty == lines_of(lines, width),
        line.len() == width,
        forall|q: int| 0 <= q < width ==> #[trigger] cell(x(w), c, a, q) == HloNum::Real(line[q]),
    ensures
        ({
            let (all, one) = (lines_of(lines, width), one_each(lines));
            let squares = means::binary(BinaryOperation::Multiply, x, x, all);
            let total = means::reduce(Fold::Add, seq![1usize], squares, one);
            let mean = means::binary(
                BinaryOperation::Divide,
                total,
                means::constant(Number::Int(width as i64), one),
                one,
            );
            (mean(w).at)(c, seq![a]) == HloNum::Real(mean_square(line))
        }),
{
    let (all, one) = (lines_of(lines, width), one_each(lines));
    let squares = means::binary(BinaryOperation::Multiply, x, x, all);
    let v = squares(w);
    let g = |k: int|
        (v.at)(
            c,
            woven(
                v.ty.shape.len(),
                seq![1usize],
                unflat(lengths(v.ty.shape, seq![1usize]), k),
                seq![a],
            ),
        );
    let own = Seq::new(line.len(), |i: int| line[i] * line[i]);
    let f = |k: int| own[k];
    lemma_length_of_line(lines, width);
    reveal(two);
    reveal(two_reals);
    reveal(number);
    reveal(reduce);
    assert forall|k: int| 0 <= k < width implies #[trigger] g(k) == HloNum::Real(f(k)) by {
        lemma_along(width, k, a);
        assert(cell(x(w), c, a, k) == HloNum::Real(line[k]));
        assert(g(k) == (v.at)(c, seq![a, k]));
    }
    lemma_folded_sum(Element::F32, g, f, width as int);
    assert(sum(own) == sum_range(f, 0, width as int));
    assert((width as i64) as real == width as real);
}

/// **One line on one chip**: the operator's value for its numbers, if the root that it divides by
/// is there.
pub(crate) proof fn lemma_line(
    n: LineNorm,
    x: HloMeaning,
    weight: HloMeaning,
    at: OneLine,
    line: Tensor,
    gains: Tensor,
)
    requires
        at.w.exact,
        0 < n.width <= i64::MAX,
        n.under > 0,
        x(at.w).ty == lines_of(n.lines, n.width),
        line.len() == n.width,
        gains.len() == n.width,
        forall|q: int|
            0 <= q < n.width ==> #[trigger] cell(x(at.w), at.c, at.a, q) == HloNum::Real(line[q]),
        forall|q: int|
            0 <= q < n.width ==> (#[trigger] (weight(at.w).at)(at.c, seq![q])) == HloNum::Real(
                gains[q],
            ),
        rmsnorm(line, gains, n.over as real / n.under as real) is Some,
    ensures
        forall|q: int|
            0 <= q < n.width ==> #[trigger] cell(
                normed(n.lines, n.width, n.over, n.under, x, weight)(at.w),
                at.c,
                at.a,
                q,
            ) == HloNum::Real(rmsnorm(line, gains, n.over as real / n.under as real)->0[q]),
{
    let (lines, width, over, under) = (n.lines, n.width, n.over, n.under);
    let (w, c, a) = (at.w, at.c, at.a);
    let eps = over as real / under as real;
    lemma_mean(lines, width, x, w, c, a, line);
    lemma_rmsnorm(line, gains, eps);
    let r = rms_divisor(line, eps)->0;
    reveal(two);
    reveal(two_reals);
    reveal(number);
    reveal(one);
    assert forall|q: int| 0 <= q < width implies #[trigger] cell(
        normed(lines, width, over, under, x, weight)(w),
        c,
        a,
        q,
    ) == HloNum::Real(rmsnorm(line, gains, eps)->0[q]) by {
        let i = seq![a, q];
        assert(cell(x(w), c, a, q) == HloNum::Real(line[q]));
        assert(Seq::new(seq![0usize].len(), |d: int| i[seq![0usize][d] as int]) =~= seq![a]);
        assert(Seq::new(seq![1usize].len(), |d: int| i[seq![1usize][d] as int]) =~= seq![q]);
        lemma_factor_first(line[q], gains[q], r);
    }
}

/// The values of the lowering that its proof speaks of, in their order.
pub ghost struct NormValues {
    /// The rows, as they are given.
    pub x: HloMeaning,
    /// The weight, as it is given.
    pub weight: HloMeaning,
    /// The rows in f32.
    pub same: HloMeaning,
    /// The same as lines, one a place.
    pub lines: HloMeaning,
    /// The weight in f32.
    pub gains: HloMeaning,
    /// The result as lines, in the format that it is stored in.
    pub out_lines: HloMeaning,
    /// The result as rows.
    pub out: HloMeaning,
}

/// `y`, of type `to`, has the numbers of `x` in the same order: a `reshape`, or `x` itself where
/// the shapes are one.
pub(crate) open spec fn regrouped(y: HloMeaning, x: HloMeaning, from: Seq<u64>, to: Ty) -> bool {
    if from == to.shape {
        y == x
    } else {
        y == means::reshape(x, to)
    }
}

/// Rows of `places * width` numbers.
pub(crate) open spec fn rows_of(rows: u64, places: u64, width: u64) -> Seq<u64> {
    seq![rows, (places * width) as u64]
}

/// The volume of two lengths.
pub(crate) proof fn lemma_sizes(a: u64, b: u64)
    ensures
        volume([a, b]@) == a * b,
        volume(seq![a, b]) == a * b,
{
    let s = seq![a, b];
    reveal_with_fuel(volume, 3);
    assert([a, b]@ =~= s);
    assert(s.drop_last() =~= seq![a]);
    assert(seq![a].drop_last() =~= Seq::<u64>::empty());
}

/// Folding away dimension 1 of two leaves the first length.
pub(crate) proof fn lemma_one_line_left(all: u64, width: u64)
    ensures
        crate::builder::lengths_left(seq![all, width], seq![1usize]) == seq![all],
{
    reveal_with_fuel(left_of, 3);
    let dims = seq![1usize];
    assert(dims[0] == 1usize);
    assert(dims.contains(1usize) && !dims.contains(0usize));
    assert(left_of(1, dims) =~= seq![0int]);
    assert(crate::builder::lengths_left(seq![all, width], dims) =~= seq![all]);
}

/// Element `q` of place `p` of item `i`, in rows and in lines: of integers in both readings.
pub(crate) proof fn lemma_regrouped(
    s: LinedRows,
    in_rows: HloMeaning,
    in_lines: HloMeaning,
    at: RowPlace,
    q: int,
)
    requires
        at.w.exact || !float_format(in_rows(at.w).ty.element) && !float_format(
            in_lines(at.w).ty.element,
        ),
        0 <= at.i < s.rows,
        0 <= at.p < s.places,
        0 <= q < s.width,
        s.rows * s.places <= u64::MAX,
        s.places * s.width <= u64::MAX,
        in_rows(at.w).ty.shape == seq![s.rows, (s.places * s.width) as u64],
        in_lines(at.w).ty.shape == seq![(s.rows * s.places) as u64, s.width],
    ensures
        regrouped(in_lines, in_rows, in_rows(at.w).ty.shape, in_lines(at.w).ty) ==> cell(
            in_lines(at.w),
            at.c,
            at.i * s.places + at.p,
            q,
        ) == cell(in_rows(at.w), at.c, at.i, at.p * s.width + q),
        regrouped(in_rows, in_lines, in_lines(at.w).ty.shape, in_rows(at.w).ty) ==> cell(
            in_rows(at.w),
            at.c,
            at.i,
            at.p * s.width + q,
        ) == cell(in_lines(at.w), at.c, at.i * s.places + at.p, q),
{
    let (rows, places, width) = (s.rows, s.places, s.width);
    let (i, p) = (at.i, at.p);
    lemma_line_place(rows, places, width, i, p, q);
    let (a, b) = (seq![rows, (places * width) as u64], seq![(rows * places) as u64, width]);
    if a == b {
        assert(a[1] == b[1]);
        lemma_mul_is_commutative(places as int, width as int);
        lemma_mul_equality_converse(width as int, places as int, 1);
    }
}

/// The weight in f32 has the weight's numbers.
pub(crate) proof fn lemma_gains_given(
    weight: HloMeaning,
    gains: HloMeaning,
    width: u64,
    w: RunStart,
    c: int,
)
    requires
        w.exact,
        weight(w).ty.shape == seq![width],
        is_flat(weight(w), c),
        same_numbers(gains, weight),
    ensures
        flat_of(weight(w), c).len() == width,
        forall|k: int|
            0 <= k < width ==> (#[trigger] (gains(w).at)(c, seq![k])) == HloNum::Real(
                flat_of(weight(w), c)[k],
            ),
{
    lemma_one_length(width);
    reveal(flat_of);
    assert forall|k: int| 0 <= k < width implies (#[trigger] (gains(w).at)(c, seq![k]))
        == HloNum::Real(flat_of(weight(w), c)[k]) by {
        lemma_one_place(width, k);
        reveal(is_flat);
        assert(is_known(weight(w).ty.element, (weight(w).at)(c, unflat(seq![width], k))));
        reveal(same_numbers);
    }
}

/// Line `i * places + p` has the numbers of place `p` of item `i`.
pub(crate) proof fn lemma_line_given(
    s: LinedRows,
    x: HloMeaning,
    same: HloMeaning,
    lines: HloMeaning,
    at: RowPlace,
)
    requires
        at.w.exact,
        0 <= at.i < s.rows && 0 <= at.p < s.places,
        s.rows * s.places <= u64::MAX && s.places * s.width <= u64::MAX,
        x(at.w).ty.shape == rows_of(s.rows, s.places, s.width),
        same(at.w).ty.shape == x(at.w).ty.shape,
        lines(at.w).ty.shape == seq![(s.rows * s.places) as u64, s.width],
        is_row(x(at.w), at.c, at.i),
        same_numbers(same, x),
        regrouped(lines, same, same(at.w).ty.shape, lines(at.w).ty),
    ensures
        forall|k: int|
            0 <= k < s.width ==> #[trigger] cell(lines(at.w), at.c, at.i * s.places + at.p, k)
                == HloNum::Real(row_of(x(at.w), at.c, at.i)[at.p * s.width + k]),
{
    let (rows, places, width) = (s.rows, s.places, s.width);
    let (w, c, i, p) = (at.w, at.c, at.i, at.p);
    assert forall|k: int| 0 <= k < width implies #[trigger] cell(lines(w), c, i * places + p, k)
        == HloNum::Real(row_of(x(w), c, i)[p * width + k]) by {
        lemma_line_place(rows, places, width, i, p, k);
        lemma_regrouped(s, same, lines, at, k);
        assert(is_known(x(w).ty.element, cell(x(w), c, i, p * width + k)) && real_of(
            cell(x(w), c, i, p * width + k),
        ) == row_of(x(w), c, i)[p * width + k]) by {
            reveal(is_row);
            reveal(row_of);
        }
        reveal(same_numbers);
        assert((same(w).at)(c, seq![i, p * width + k]) == HloNum::Real(
            real_of((x(w).at)(c, seq![i, p * width + k])),
        ));
    }
}

/// The volume of one length.
proof fn lemma_one_length(width: u64)
    ensures
        volume(seq![width]) == width,
{
    reveal_with_fuel(volume, 2);
    assert(seq![width].drop_last() =~= Seq::<u64>::empty());
}

/// **The whole of it is the operator's value**, for each item on each chip.
pub(crate) proof fn lemma_norm_of_calls(
    words: Seq<nat>,
    s: LinedRows,
    over: i64,
    under: u64,
    v: NormValues,
    given: (Ty, Ty),
    stored: Element,
)
    requires
        words.len() == 5 && words[0] == s.places && words[1] == s.width && words[2] == over
            && words[3] == under,
        0 < s.width <= i64::MAX && under > 0 && float_format(stored),
        s.rows * s.places <= u64::MAX && s.places * s.width <= u64::MAX,
        typed_as(v.x, given.0) && given.0.shape == rows_of(s.rows, s.places, s.width),
        typed_as(v.weight, given.1) && given.1.shape == seq![s.width],
        typed_as(v.same, Ty { element: Element::F32, shape: rows_of(s.rows, s.places, s.width) }),
        typed_as(v.gains, Ty { element: Element::F32, shape: seq![s.width] }),
        typed_as(v.lines, lines_of((s.rows * s.places) as u64, s.width)),
        typed_as(
            v.out_lines,
            Ty { element: stored, shape: seq![(s.rows * s.places) as u64, s.width] },
        ),
        typed_as(v.out, Ty { element: stored, shape: rows_of(s.rows, s.places, s.width) }),
        same_numbers(v.same, v.x) && same_numbers(v.gains, v.weight),
        regrouped(
            v.lines,
            v.same,
            rows_of(s.rows, s.places, s.width),
            lines_of((s.rows * s.places) as u64, s.width),
        ),
        same_numbers(
            v.out_lines,
            normed((s.rows * s.places) as u64, s.width, over, under, v.lines, v.gains),
        ),
        regrouped(
            v.out,
            v.out_lines,
            seq![(s.rows * s.places) as u64, s.width],
            Ty { element: stored, shape: rows_of(s.rows, s.places, s.width) },
        ),
    ensures
        lowers::<RmsNorm>(
            words,
            s.rows as int,
            seq![OperandMeaning::Rows(v.x), OperandMeaning::Flat(v.weight)],
            v.out,
        ),
{
    reveal(tensors_at);
    reveal(typed_as);
    let (rows, places, width) = (s.rows, s.places, s.width);
    let (x, weight, same, lines, gains, out_lines, out) = (
        v.x,
        v.weight,
        v.same,
        v.lines,
        v.gains,
        v.out_lines,
        v.out,
    );
    let xs = seq![OperandMeaning::Rows(x), OperandMeaning::Flat(weight)];
    let all = (rows * places) as u64;
    let made = normed(all, width, over, under, lines, gains);
    let eps = over as real / under as real;
    reveal(lowers);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < rows implies #[trigger] lowers_at::<RmsNorm>(
        words,
        xs,
        out,
        w,
        c,
        i,
    ) by {
        reveal(lowers_at);
        reveal(rms_norm_exact);
        let ins = tensors_of(xs, w, c, i);
        if all_known(xs, w, c, i) && rms_norm_exact(words, ins) is Some {
            reveal(all_known);
            reveal(tensor_of);
            assert(tensor_of(xs[0], w, c, i) is Some && tensor_of(xs[1], w, c, i) is Some);
            let (t, g) = (row_of(x(w), c, i), flat_of(weight(w), c));
            assert(ins[0][0] == t && ins[1][0] == g);
            assert(x(w).ty.shape == rows_of(rows, places, width) && weight(w).ty.shape == seq![
                width,
            ]);
            assert(same(w).ty.shape == x(w).ty.shape && gains(w).ty.shape == seq![width]);
            assert(lines(w).ty == lines_of(all, width));
            assert(out_lines(w).ty.shape == seq![all, width] && out(w).ty.shape == x(w).ty.shape);
            lemma_length_of_line(all, width);
            assert(t.len() == places * width && g.len() == width) by {
                reveal(row_of);
                reveal(flat_of);
            }
            let f = |p: nat| normed_at(words, ins, p)->Some_0;
            let want = rms_norm_exact(words, ins)->0;
            lemma_gains_given(weight, gains, width, w, c);
            lemma_by_row_len(places as nat, width as nat, f);
            assert forall|e: int| 0 <= e < places * width implies #[trigger] cell(out(w), c, i, e)
                == HloNum::Real(want[e]) by {
                lemma_split_row(places, width, e);
                let (p, q) = (e / width as int, e % width as int);
                let a = i * places + p;
                lemma_row(t, places as nat, width as nat, p as nat);
                let line = row(t, width as nat, p as nat);
                assert(normed_at(words, ins, p as nat) is Some);
                let place = RowPlace { w, c, i, p };
                lemma_line_given(s, x, same, lines, place);
                assert(words[2] as real == over as real && words[3] as real == under as real);
                lemma_line(
                    LineNorm { lines: all, width, over, under },
                    lines,
                    gains,
                    OneLine { w, c, a },
                    line,
                    g,
                );
                lemma_regrouped(s, out, out_lines, place, q);
                assert(cell(made(w), c, a, q) == HloNum::Real(rmsnorm(line, g, eps)->0[q]));
                assert(cell(out_lines(w), c, a, q) == cell(made(w), c, a, q)) by {
                    reveal(same_numbers);
                }
                lemma_by_row_at(places as nat, width as nat, f, p as nat, q as nat);
            }
            assert(is_row(out(w), c, i)) by {
                reveal(is_row);
            }
            assert(row_of(out(w), c, i) =~= want) by {
                reveal(row_of);
            }
        }
    }
}

/// The index of element `k` of a list.
pub(crate) proof fn lemma_one_place(width: u64, k: int)
    requires
        0 <= k < width,
    ensures
        unflat(seq![width], k) == seq![k],
{
    reveal_with_fuel(unflat, 2);
    assert(seq![width].drop_last() =~= Seq::<u64>::empty());
    lemma_small_mod(k as nat, width as nat);
    assert(unflat(seq![width], k) =~= seq![k]);
}

} // verus!
