//! `coral/rms-scale`: `coral/rms-norm` with a weight of ones.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Number, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::rows::*;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_math::{
    index::{lemma_index_digits, lemma_row, row},
    norm::{lemma_rmsnorm, mean_square, rms_divisor, rmsnorm},
    real::{lemma_over_pos, lemma_root, lemma_root_exists, lemma_square, root},
    vector::lemma_mean_square_nonneg,
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    norm::{normed_at, rms_norm_exact, RmsNorm},
    places::{by_row, lemma_each_is_one},
};
#[cfg(verus_keep_ghost)]
use coral_op_shaped::{
    rms_scale::{spread, RmsScale},
    shaped::ShapedOp,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// A weight of ones.
pub(crate) open spec fn ones(to: Ty) -> HloMeaning {
    means::constant(Number::Int(1), to)
}

/// So many ones.
spec fn so_many_ones(width: nat) -> Tensor {
    Seq::new(width, |k: int| 1real)
}

/// The weight is ones.
proof fn lemma_ones(to: Ty, width: u64, w: RunStart, c: int)
    requires
        w.exact && float_format(to.element) && to.shape == seq![width],
    ensures
        is_flat(ones(to)(w), c),
        flat_of(ones(to)(w), c) == so_many_ones(width as nat),
{
    let v = ones(to)(w);
    reveal_with_fuel(volume, 2);
    assert(seq![width].drop_last() =~= Seq::<u64>::empty());
    assert(volume(to.shape) == width);
    reveal(is_flat);
    reveal(flat_of);
    assert forall|k: int| 0 <= k < width implies #[trigger] (v.at)(c, unflat(to.shape, k))
        == HloNum::Real(1real) by {
        reveal(number);
        assert(1i64 as real == 1real);
    }
    assert(flat_of(v, c) =~= so_many_ones(width as nat));
}

/// **The divisor is there**: the root of a number above 0.
proof fn lemma_divisor(x: Tensor, eps: real)
    requires
        x.len() > 0 && eps > 0real,
    ensures
        rms_divisor(x, eps) == Some(spread(x, eps)),
{
    lemma_mean_square_nonneg(x);
    let all = mean_square(x) + eps;
    lemma_root_exists(all);
    let r = root(2, all)->0;
    lemma_root(2, all, r);
    lemma_square(r);
    assert(r != 0real);
}

/// One row over its divisor, by both formulas.
proof fn lemma_one_row(x: Tensor, eps: real)
    requires
        x.len() > 0 && eps > 0real,
    ensures
        rmsnorm(x, so_many_ones(x.len()), eps) is Some,
        rmsnorm(x, so_many_ones(x.len()), eps)->0.len() == x.len(),
        forall|k: int|
            0 <= k < x.len() ==> #[trigger] rmsnorm(x, so_many_ones(x.len()), eps)->0[k] == x[k]
                / spread(x, eps),
{
    lemma_divisor(x, eps);
    lemma_rmsnorm(x, so_many_ones(x.len()), eps);
    assert forall|k: int| 0 <= k < x.len() implies #[trigger] rmsnorm(
        x,
        so_many_ones(x.len()),
        eps,
    )->0[k] == x[k] / spread(x, eps) by {
        assert(x[k] * so_many_ones(x.len())[k] == x[k]);
    }
}

/// The two operators give one tensor the same.
proof fn lemma_one_tensor(words: Seq<nat>, t: Tensor)
    requires
        words.len() == 5 && words[1] > 0 && words[2] > 0 && words[3] > 0,
        t.len() == words[0] * words[1],
    ensures
        ({
            let with = seq![seq![t], seq![so_many_ones(words[1])]];
            &&& rms_norm_exact(words, with) is Some
            &&& rms_norm_exact(words, with) == <ShapedOp<RmsScale> as OpSpec>::exact(
                words,
                seq![seq![t]],
            ) || <ShapedOp<RmsScale> as OpSpec>::exact(words, seq![seq![t]]) is None
        }),
{
    let (places, width) = (words[0], words[1]);
    let eps = words[2] as real / words[3] as real;
    let (bare, with) = (seq![seq![t]], seq![seq![t], seq![so_many_ones(width)]]);
    lemma_over_pos(words[2] as real, words[3] as real);
    lemma_each_is_one(with, 2);
    assert forall|p: nat| p < places implies #[trigger] normed_at(words, with, p) is Some
        && normed_at(words, with, p) == rmsnorm(row(t, width, p), so_many_ones(width), eps) && row(
        t,
        width,
        p,
    ).len() == width by {
        lemma_row(t, places, width, p);
        lemma_one_row(row(t, width, p), eps);
    }
    reveal(rms_norm_exact);
    reveal(by_row);
    let (norm, scale) = (
        rms_norm_exact(words, with)->0,
        <ShapedOp<RmsScale> as OpSpec>::exact(words, bare)->0,
    );
    if <ShapedOp<RmsScale> as OpSpec>::exact(words, bare) is Some {
        assert forall|k: int| 0 <= k < places * width implies norm[k] == scale[k] by {
            lemma_index_digits(k as nat, places, width);
            let (p, q) = ((k / width as int) as nat, k % width as int);
            let own = row(t, width, p);
            assert(normed_at(words, with, p) is Some);
            lemma_one_row(own, eps);
            assert(norm[k] == (normed_at(words, with, p)->Some_0)[q]);
            lemma_row(t, places, width, p);
            assert(p * width + q == k);
            assert(own[q] == t[p * width + q]);
        }
        assert(norm =~= scale);
    }
}

/// **`rms-norm` with that weight is the operator's value.**
pub(crate) proof fn lemma_rms_scale(
    words: Seq<nat>,
    rows: int,
    x: HloMeaning,
    to: Ty,
    out: HloMeaning,
)
    requires
        words.len() == 5 && 0 < words[1] <= u64::MAX && words[2] > 0 && words[3] > 0,
        float_format(to.element) && to.shape == seq![words[1] as u64],
        lowers::<RmsNorm>(
            words,
            rows,
            seq![OperandMeaning::Rows(x), OperandMeaning::Flat(ones(to))],
            out,
        ),
    ensures
        lowers::<ShapedOp<RmsScale>>(words, rows, seq![OperandMeaning::Rows(x)], out),
{
    reveal(tensors_at);
    let bare = seq![OperandMeaning::Rows(x)];
    let with = seq![OperandMeaning::Rows(x), OperandMeaning::Flat(ones(to))];
    reveal(lowers);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < rows implies #[trigger] lowers_at::<
        ShapedOp<RmsScale>,
    >(words, bare, out, w, c, i) by {
        assert(lowers_at::<RmsNorm>(words, with, out, w, c, i));
        reveal(lowers_at);
        if all_known(bare, w, c, i) {
            reveal(all_known);
            reveal(tensor_of);
            assert(tensors_at(bare[0], w, c, i) is Some);
            lemma_ones(to, words[1] as u64, w, c);
            assert forall|a: int| 0 <= a < with.len() implies (#[trigger] tensors_at(
                with[a],
                w,
                c,
                i,
            )) is Some by {
                assert(a == 0 || a == 1);
            }
            let ins = tensors_of(bare, w, c, i);
            let t = ins[0][0];
            assert(ins =~= seq![seq![t]]);
            assert(tensors_of(with, w, c, i) =~= seq![seq![t], seq![so_many_ones(words[1])]]);
            if <ShapedOp<RmsScale> as OpSpec>::exact(words, ins) is Some {
                assert(ins[0][0].len() == words[0] * words[1]);
                lemma_one_tensor(words, t);
            }
        }
    }
}

} // verus!
