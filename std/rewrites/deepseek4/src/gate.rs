//! The split of `coral/cut-gated-silu`, number by number: each comes from its own number of the
//! gate and its own number of the up projection.
#[cfg(verus_keep_ghost)]
use crate::by_rows::*;
use crate::law::V4;
#[cfg(verus_keep_ghost)]
use coral_rewrite_dense::partition::by_rows::RowWork;
use coral_rewrite_dense::partition::by_rows::{first_counts, Read, RowOp};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use coral_rewrite_dense::partition::law::PartitionRefusal;
#[cfg(verus_keep_ghost)]
use coral_math::vector::silu;
use coral_op_shaped::cut_gated_silu::CutGatedSilu;
#[cfg(verus_keep_ghost)]
use coral_op_shaped::cut_gated_silu::{at_most, within};
use coral_op_shaped::shaped::ShapedOp;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_row, row};
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::one_tensor_each;
use vstd::prelude::*;

verus! {

/// Words after the length: the limit as numerator and denominator, format.
impl RowOp<V4> for ShapedOp<CutGatedSilu> {
    open spec fn takes(more: Seq<u64>) -> bool {
        more.len() == 3 && more[1] >= 1
    }

    open spec fn words(rows: nat, more: Seq<u64>) -> Seq<nat> {
        seq![rows] + attr_words(more)
    }

    open spec fn form(more: Seq<u64>) -> RowWork {
        let limit = more[0] as nat as real / more[1] as nat as real;
        RowWork {
            reads: seq![Read::Rows(1), Read::Rows(1)],
            out: 1,
            value: |x: Seq<Tensor>| seq![silu(at_most(x[0][0], limit)) * within(x[1][0], limit)],
        }
    }

    proof fn lemma_by_rows(rows: nat, more: Seq<u64>, ins: Seq<Seq<Tensor>>) {
        let form = Self::form(more);
        reveal(one_tensor_each);
        vstd::arithmetic::mul::lemma_mul_basics(rows as int);
        assert(sized_by::<CutGatedSilu>(rows, more, form, ins));
        if form.fits(rows, ins) {
            reveal(RowWork::fits);
            let (g, u) = (ins[0][0], ins[1][0]);
            assert(g.len() == form.reads[0].len(rows) && u.len() == form.reads[1].len(rows));
            assert forall|i: int| 0 <= i < rows * form.out implies #[trigger] number_of_row::<
                CutGatedSilu,
            >(rows, more, form, ins, i) by {
                let r = i as nat;
                vstd::arithmetic::mul::lemma_mul_basics(i);
                lemma_row(g, rows, 1, r);
                lemma_row(u, rows, 1, r);
                assert(i / 1 == i && i % 1 == 0);
                assert(row(g, 1, r)[0] == g[i] && row(u, 1, r)[0] == u[i]);
                assert(form.at(ins, r)[0] == row(g, 1, r) && form.at(ins, r)[1] == row(u, 1, r));
            }
        }
        lemma_shaped::<CutGatedSilu>(rows, more, form, ins);
    }

    fn rows_of(words: &[u64]) -> (r: Option<(u64, Vec<u64>)>) {
        first_counts(words)
    }

    fn sizes(more: &[u64]) -> (r: Result<(Vec<Read>, u64), PartitionRefusal>) {
        if more.len() != 3 || more[0] == 0 || more[1] == 0 {
            return Err(PartitionRefusal::UnknownSplit);
        }
        let reads = vec![Read::Rows(1), Read::Rows(1)];
        assert(reads@ =~= Self::form(more@).reads);
        Ok((reads, 1))
    }
}

} // verus!
