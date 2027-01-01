//! `coral/unrotate-pairs`: `coral/rotate-pairs` at one place, with each sine negated.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty, UnaryOperation};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{elements::*, moves::as_rows, rows::*};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_index_digits, lemma_real_distrib, lemma_real_mul_comm, lemma_row, row};
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    places::{by_row, lemma_each_is_one},
    rotate::{rotate_pairs_exact, turned_pair_heads, turned_pairs, RotatePairs},
};
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::{one_tensor_each, ShapedOp};
#[cfg(verus_keep_ghost)]
use coral_op_sparse_attention::attend::UnrotatePairs;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_basics;
use vstd::prelude::*;

verus! {

/// Each number of `x` negated.
pub(crate) open spec fn turned_back(x: HloMeaning, to: Ty) -> HloMeaning {
    means::unary(UnaryOperation::Negate, x, to)
}

/// Each number negated.
spec fn negated(t: Tensor) -> Tensor {
    Seq::new(t.len(), |e: int| -t[e])
}

/// One row of the sines.
proof fn lemma_negated_row(
    given: HloMeaning,
    (ty, to): (Ty, Ty),
    same: HloMeaning,
    (w, c, i): (RunStart, int, int),
)
    requires
        w.exact && float_format(to.element) && typed_as(given, ty) && ty.shape == to.shape,
        same_numbers(same, given) && is_row(given(w), c, i),
    ensures
        is_row(turned_back(same, to)(w), c, i),
        row_of(turned_back(same, to)(w), c, i) == negated(row_of(given(w), c, i)),
{
    let (v, t) = (given(w), row_of(given(w), c, i));
    let out = turned_back(same, to)(w);
    assert(v.ty == ty) by {
        reveal(typed_as);
    }
    assert(v.ty.shape.len() == 2 && t.len() == v.ty.shape[1]) by {
        reveal(is_row);
        reveal(row_of);
    }
    assert forall|e: int| 0 <= e < t.len() implies #[trigger] cell(out, c, i, e) == HloNum::Real(
        negated(t)[e],
    ) by {
        assert(cell(same(w), c, i, e) == HloNum::Real(t[e])) by {
            reveal(is_row);
            reveal(row_of);
            reveal(same_numbers);
            assert(is_known(v.ty.element, cell(v, c, i, e)));
        }
        reveal(one);
    }
    lemma_row_is(out, c, i, negated(t));
}

/// The two operators give the same, if the first has a value.
proof fn lemma_turned_back(words: Seq<nat>, x: Tensor, cos: Tensor, sin: Tensor)
    requires
        words.len() == 3 && words[1] % 2 == 0,
        x.len() == words[0] * words[1],
        cos.len() == words[1] / 2 && sin.len() == words[1] / 2,
        <ShapedOp<UnrotatePairs> as OpSpec>::exact(
            words,
            seq![seq![x], seq![cos], seq![sin]],
        ) is Some,
    ensures
        rotate_pairs_exact(
            seq![1, words[0], words[1], words[2]],
            seq![seq![x], seq![cos], seq![negated(sin)]],
        ) == <ShapedOp<UnrotatePairs> as OpSpec>::exact(words, seq![seq![x], seq![cos], seq![sin]]),
{
    let (heads, dim, back) = (words[0], words[1], negated(sin));
    let own = seq![1, heads, dim, words[2]];
    let (ins, turned) = (seq![seq![x], seq![cos], seq![sin]], seq![seq![x], seq![cos], seq![back]]);
    let all = heads * dim;
    lemma_each_is_one(turned, 3);
    reveal(by_row);
    lemma_mul_basics(all as int);
    lemma_mul_basics((dim / 2) as int);
    assert(x.len() == 1 * all && back.len() == dim / 2);
    lemma_row(x, 1, all, 0);
    lemma_row(cos, 1, dim / 2, 0);
    lemma_row(back, 1, dim / 2, 0);
    assert(row(x, all, 0) =~= x && row(cos, dim / 2, 0) =~= cos && row(back, dim / 2, 0) =~= back);
    assert(turned[0][0].len() == 1 * all && turned[1][0].len() == 1 * (dim / 2)
        && turned[2][0].len() == 1 * (dim / 2));
    let (a, b) = (
        rotate_pairs_exact(own, turned)->0,
        <ShapedOp<UnrotatePairs> as OpSpec>::exact(words, ins)->0,
    );
    assert forall|k: int| 0 <= k < all implies a[k] == b[k] by {
        lemma_index_digits(k as nat, heads, dim);
        assert(k / all as int == 0 && k % all as int == k) by {
            vstd::arithmetic::div_mod::lemma_small_mod(k as nat, all);
            vstd::arithmetic::div_mod::lemma_basic_div(k, all as int);
        }
        let (h, e) = ((k / dim as int) as nat, k % dim as int);
        lemma_row(x, heads, dim, h);
        let own = row(x, dim, h);
        assert(a[k] == turned_pair_heads(x, cos, back, heads, dim)[k]);
        assert(a[k] == turned_pairs(own, cos, back)[e]);
        assert(0 <= e / 2 < sin.len());
        let across = if e % 2 == 0 {
            own[e + 1]
        } else {
            -own[e - 1]
        };
        let s = sin[e / 2];
        let other = if e % 2 == 0 {
            -own[e + 1]
        } else {
            own[e - 1]
        };
        assert(back[e / 2] == -s && other == -across);
        lemma_both_negated(across, s);
        assert(other * back[e / 2] == across * s);
        assert(a[k] == own[e] * cos[e / 2] + other * back[e / 2]);
        assert(b[k] == own[e] * cos[e / 2] + across * s);
    }
    assert(a =~= b);
}

/// Two negated numbers have the same product.
proof fn lemma_both_negated(a: real, b: real)
    ensures
        (-a) * (-b) == a * b,
{
    let (x, y) = (-a, -b);
    // `x (y + b)` and `b (x + a)` are both 0.
    lemma_real_distrib(x, y, b);
    lemma_real_distrib(b, x, a);
    assert(y + b == 0real && x + a == 0real);
    assert(x * 0real == 0real && b * 0real == 0real);
    lemma_real_mul_comm(x, b);
    lemma_real_mul_comm(a, b);
}

/// **`rotate-pairs` with those sines is the operator's value.**
pub(crate) proof fn lemma_unrotated(
    words: Seq<nat>,
    rows: int,
    (x, cos, sin): (HloMeaning, HloMeaning, HloMeaning),
    (ty, to): (Ty, Ty),
    same: HloMeaning,
    out: HloMeaning,
)
    requires
        words.len() == 3 && words[1] % 2 == 0,
        float_format(to.element) && typed_as(sin, ty) && ty.shape == to.shape,
        same_numbers(same, sin),
        lowers::<RotatePairs>(
            seq![1, words[0], words[1], words[2]],
            rows,
            as_rows(seq![x, cos, turned_back(same, to)]),
            out,
        ),
    ensures
        lowers::<ShapedOp<UnrotatePairs>>(words, rows, as_rows(seq![x, cos, sin]), out),
{
    reveal(tensors_at);
    let given = as_rows(seq![x, cos, sin]);
    let turned = as_rows(seq![x, cos, turned_back(same, to)]);
    let own = seq![1, words[0], words[1], words[2]];
    reveal(lowers);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < rows implies #[trigger] lowers_at::<
        ShapedOp<UnrotatePairs>,
    >(words, given, out, w, c, i) by {
        assert(lowers_at::<RotatePairs>(own, turned, out, w, c, i));
        reveal(lowers_at);
        if all_known(given, w, c, i) {
            reveal(all_known);
            reveal(tensor_of);
            assert(tensors_at(given[0], w, c, i) is Some && tensors_at(given[1], w, c, i) is Some
                && tensors_at(given[2], w, c, i) is Some);
            lemma_negated_row(sin, (ty, to), same, (w, c, i));
            assert forall|a: int| 0 <= a < turned.len() implies (#[trigger] tensors_at(
                turned[a],
                w,
                c,
                i,
            )) is Some by {
                assert(a == 0 || a == 1 || a == 2);
            }
            let ins = tensors_of(given, w, c, i);
            let (t, k, s) = (ins[0][0], ins[1][0], ins[2][0]);
            assert(ins =~= seq![seq![t], seq![k], seq![s]]);
            assert(tensors_of(turned, w, c, i) =~= seq![seq![t], seq![k], seq![negated(s)]]);
            if <ShapedOp<UnrotatePairs> as OpSpec>::exact(words, ins) is Some {
                assert(ins[0][0].len() == words[0] * words[1] && ins[1][0].len() == words[1] / 2
                    && ins[2][0].len() == words[1] / 2);
                lemma_turned_back(words, t, k, s);
            }
        }
    }
}

} // verus!
