//! `coral/grouped-matmul` of one group is `coral/matmul` at one place, with the same words.
#[cfg(verus_keep_ghost)]
use crate::meaning::{HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::rows::*;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_math::{
    index::{lemma_index_digits, row},
    linalg::xmv,
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    linear::{matmul_exact, Matmul},
    places::{by_row, lemma_each_is_one},
};
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::{one_tensor_each, ShapedOp};
#[cfg(verus_keep_ghost)]
use coral_op_sparse_attention::attend::GroupedMatmul;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// The two operators give the same, if the first has a value.
proof fn lemma_one_product(words: Seq<nat>, ins: Seq<Seq<Tensor>>)
    requires
        words.len() == 4 && words[0] == 1,
        <ShapedOp<GroupedMatmul> as OpSpec>::exact(words, ins) is Some,
    ensures
        matmul_exact(words, ins) == <ShapedOp<GroupedMatmul> as OpSpec>::exact(words, ins),
{
    let (out, inner) = (words[1], words[2]);
    assert(ins.len() == 2 && ins[0].len() == 1 && ins[1].len() == 1) by {
        reveal(one_tensor_each);
    }
    assert(ins[0][0].len() == 1 * inner && ins[1][0].len() == 1 * out * inner);
    lemma_each_is_one(ins, 2);
    let (x, m) = (ins[0][0], ins[1][0]);
    reveal(by_row);
    let (a, b) = (
        matmul_exact(words, ins)->0,
        <ShapedOp<GroupedMatmul> as OpSpec>::exact(words, ins)->0,
    );
    assert forall|k: int| 0 <= k < 1 * out implies a[k] == b[k] by {
        lemma_index_digits(k as nat, 1, out);
        assert(k / out as int == 0 && k % out as int == k);
        assert(a[k] == xmv(m, out, inner, row(x, inner, 0))[k]);
        reveal(xmv);
    }
    assert(a =~= b);
}

/// **So the product is the operator's value.**
pub(crate) proof fn lemma_one_group(
    words: Seq<nat>,
    rows: int,
    xs: Seq<OperandMeaning>,
    out: HloMeaning,
)
    requires
        words.len() == 4 && words[0] == 1,
        lowers::<Matmul>(words, rows, xs, out),
    ensures
        lowers::<ShapedOp<GroupedMatmul>>(words, rows, xs, out),
{
    reveal(lowers);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < rows implies #[trigger] lowers_at::<
        ShapedOp<GroupedMatmul>,
    >(words, xs, out, w, c, i) by {
        assert(lowers_at::<Matmul>(words, xs, out, w, c, i));
        reveal(lowers_at);
        let ins = tensors_of(xs, w, c, i);
        if <ShapedOp<GroupedMatmul> as OpSpec>::exact(words, ins) is Some {
            lemma_one_product(words, ins);
        }
    }
}

} // verus!
