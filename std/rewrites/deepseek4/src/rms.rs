//! The split of `coral/rms-scale` by heads: a row is a head, and the scale of a head's numbers
//! comes from that head alone.
#[cfg(verus_keep_ghost)]
use crate::by_rows::*;
use crate::law::V4;
#[cfg(verus_keep_ghost)]
use coral_rewrite_dense::partition::by_rows::RowWork;
use coral_rewrite_dense::partition::by_rows::{first_counts, Read, RowOp};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use coral_rewrite_dense::partition::law::PartitionRefusal;
use coral_op_shaped::rms_scale::RmsScale;
#[cfg(verus_keep_ghost)]
use coral_op_shaped::rms_scale::spread;
use coral_op_shaped::shaped::ShapedOp;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_index_digits, lemma_row, row};
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::one_tensor_each;
use vstd::prelude::*;

verus! {

/// Words after the rows: width, epsilon as numerator and denominator, format.
impl RowOp<V4> for ShapedOp<RmsScale> {
    open spec fn takes(more: Seq<u64>) -> bool {
        more.len() == 4 && more[0] >= 1 && more[2] >= 1
    }

    open spec fn words(rows: nat, more: Seq<u64>) -> Seq<nat> {
        seq![rows] + attr_words(more)
    }

    open spec fn form(more: Seq<u64>) -> RowWork {
        RowWork {
            reads: seq![Read::Rows(more[0])],
            out: more[0] as nat,
            value: |x: Seq<Tensor>|
                Seq::new(
                    more[0] as nat,
                    |j: int|
                        x[0][j] / spread(x[0], more[1] as nat as real / more[2] as nat as real),
                ),
        }
    }

    proof fn lemma_by_rows(rows: nat, more: Seq<u64>, ins: Seq<Seq<Tensor>>) {
        let form = Self::form(more);
        let d = more[0] as nat;
        reveal(one_tensor_each);
        assert(sized_by::<RmsScale>(rows, more, form, ins));
        if form.fits(rows, ins) {
            reveal(RowWork::fits);
            let x = ins[0][0];
            assert(x.len() == form.reads[0].len(rows));
            assert forall|i: int| 0 <= i < rows * form.out implies #[trigger] number_of_row::<
                RmsScale,
            >(rows, more, form, ins, i) by {
                lemma_index_digits(i as nat, rows, d);
                let r = (i / d as int) as nat;
                lemma_row(x, rows, d, r);
                assert(row(x, d, r)[i % d as int] == x[i]);
                assert(form.at(ins, r)[0] == row(x, d, r));
            }
        }
        lemma_shaped::<RmsScale>(rows, more, form, ins);
    }

    fn rows_of(words: &[u64]) -> (r: Option<(u64, Vec<u64>)>) {
        first_counts(words)
    }

    fn sizes(more: &[u64]) -> (r: Result<(Vec<Read>, u64), PartitionRefusal>) {
        if more.len() != 4 {
            return Err(PartitionRefusal::UnknownSplit);
        }
        if more[0] == 0 || more[1] == 0 || more[2] == 0 {
            return Err(PartitionRefusal::NormWords);
        }
        let reads = vec![Read::Rows(more[0])];
        assert(reads@ =~= Self::form(more@).reads);
        Ok((reads, more[0]))
    }
}

} // verus!
