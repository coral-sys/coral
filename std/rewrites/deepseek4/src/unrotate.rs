//! The split of `coral/unrotate-pairs` by heads: every head is rotated back by the same angles,
//! whose cosines and sines each part reads whole.
#[cfg(verus_keep_ghost)]
use crate::by_rows::*;
use crate::law::V4;
#[cfg(verus_keep_ghost)]
use coral_rewrite_dense::partition::by_rows::RowWork;
use coral_rewrite_dense::partition::by_rows::{first_counts, Read, RowOp};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use coral_rewrite_dense::partition::law::PartitionRefusal;
use coral_op_sparse_attention::attend::UnrotatePairs;
use coral_op_shaped::shaped::ShapedOp;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_index_digits, lemma_row, row};
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::one_tensor_each;
use vstd::prelude::*;

verus! {

/// The head `x` rotated back, by its cosines `c` and sines `s`.
// verus-lint: allow(no-new-open-spec): what the op computes, by name; the op's lemma unfolds it
pub open spec fn turned_back(x: Tensor, c: Tensor, s: Tensor) -> Tensor {
    Seq::new(
        x.len(),
        |e: int|
            x[e] * c[e / 2] + (if e % 2 == 0 {
                x[e + 1]
            } else {
                -x[e - 1]
            }) * s[e / 2],
    )
}

/// Words after the heads: the numbers of a head, format.
impl RowOp<V4> for ShapedOp<UnrotatePairs> {
    open spec fn takes(more: Seq<u64>) -> bool {
        more.len() == 2 && more[0] >= 2 && more[0] % 2 == 0
    }

    open spec fn words(rows: nat, more: Seq<u64>) -> Seq<nat> {
        seq![rows] + attr_words(more)
    }

    open spec fn form(more: Seq<u64>) -> RowWork {
        RowWork {
            reads: seq![Read::Rows(more[0]), Read::Whole(more[0] / 2), Read::Whole(more[0] / 2)],
            out: more[0] as nat,
            value: |x: Seq<Tensor>| turned_back(x[0], x[1], x[2]),
        }
    }

    proof fn lemma_by_rows(rows: nat, more: Seq<u64>, ins: Seq<Seq<Tensor>>) {
        let form = Self::form(more);
        let d = more[0] as nat;
        reveal(one_tensor_each);
        assert(sized_by::<UnrotatePairs>(rows, more, form, ins));
        if form.fits(rows, ins) {
            reveal(RowWork::fits);
            let x = ins[0][0];
            assert(x.len() == form.reads[0].len(rows));
            assert forall|i: int| 0 <= i < rows * form.out implies #[trigger] number_of_row::<
                UnrotatePairs,
            >(rows, more, form, ins, i) by {
                lemma_index_digits(i as nat, rows, d);
                let r = (i / d as int) as nat;
                lemma_row(x, rows, d, r);
                assert(form.at(ins, r)[0] == row(x, d, r) && form.at(ins, r)[1] == ins[1][0]
                    && form.at(ins, r)[2] == ins[2][0]);
            }
        }
        lemma_shaped::<UnrotatePairs>(rows, more, form, ins);
    }

    fn rows_of(words: &[u64]) -> (r: Option<(u64, Vec<u64>)>) {
        first_counts(words)
    }

    #[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
    fn sizes(more: &[u64]) -> (r: Result<(Vec<Read>, u64), PartitionRefusal>) {
        if more.len() != 2 || more[0] < 2 || more[0] % 2 != 0 {
            return Err(PartitionRefusal::UnknownSplit);
        }
        let half = more[0] / 2;
        let reads = vec![Read::Rows(more[0]), Read::Whole(half), Read::Whole(half)];
        assert(reads@ =~= Self::form(more@).reads);
        Ok((reads, more[0]))
    }
}

} // verus!
