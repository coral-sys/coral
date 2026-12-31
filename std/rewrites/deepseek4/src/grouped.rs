//! The split of `coral/grouped-matmul` by groups: a group has its own numbers of the row and its
//! own rows of the weight, so a part reads those of its groups from both.
#[cfg(verus_keep_ghost)]
use crate::by_rows::*;
use crate::law::V4;
#[cfg(verus_keep_ghost)]
use coral_rewrite_dense::partition::by_rows::RowWork;
use coral_rewrite_dense::partition::by_rows::{first_counts, Read, RowOp};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use coral_rewrite_dense::partition::law::PartitionRefusal;
use coral_rewrite_dense::partition::small_ops::product;
#[cfg(verus_keep_ghost)]
use coral_math::{index::row, linalg::xdot};
use coral_op_sparse_attention::attend::GroupedMatmul;
use coral_op_shaped::shaped::ShapedOp;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_rewrite_dense::partition::by_rows::lemma_row_of_place;
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_index_digits;
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::one_tensor_each;
use vstd::prelude::*;

verus! {

/// Words after the groups: numbers out of a group, numbers into it, format.
impl RowOp<V4> for ShapedOp<GroupedMatmul> {
    open spec fn takes(more: Seq<u64>) -> bool {
        more.len() == 3 && more[0] >= 1 && more[1] >= 1 && more[0] * more[1] <= u64::MAX
    }

    open spec fn words(rows: nat, more: Seq<u64>) -> Seq<nat> {
        seq![rows] + attr_words(more)
    }

    open spec fn form(more: Seq<u64>) -> RowWork {
        RowWork {
            reads: seq![Read::Rows(more[1]), Read::Rows((more[0] * more[1]) as u64)],
            out: more[0] as nat,
            value: |x: Seq<Tensor>|
                Seq::new(more[0] as nat, |j: int| xdot(row(x[1], more[1] as nat, j as nat), x[0])),
        }
    }

    proof fn lemma_by_rows(rows: nat, more: Seq<u64>, ins: Seq<Seq<Tensor>>) {
        let form = Self::form(more);
        let (m, n) = (more[0] as nat, more[1] as nat);
        reveal(one_tensor_each);
        vstd::arithmetic::mul::lemma_mul_is_associative(rows as int, m as int, n as int);
        assert((more[0] * more[1]) as u64 == m * n);
        assert(sized_by::<GroupedMatmul>(rows, more, form, ins));
        if form.fits(rows, ins) {
            reveal(RowWork::fits);
            let (x, t) = (ins[0][0], ins[1][0]);
            assert(x.len() == form.reads[0].len(rows) && t.len() == form.reads[1].len(rows));
            assert forall|i: int| 0 <= i < rows * form.out implies #[trigger] number_of_row::<
                GroupedMatmul,
            >(rows, more, form, ins, i) by {
                lemma_index_digits(i as nat, rows, m);
                let (r, j) = ((i / m as int) as nat, (i % m as int) as nat);
                // Row `i` of the weight is row `j` of what group `r` has of it.
                lemma_row_of_place(t, rows, m, n, r, j);
                assert(r * m + j == i);
                assert(form.at(ins, r)[0] == row(x, n, r) && form.at(ins, r)[1] == row(
                    t,
                    m * n,
                    r,
                ));
            }
        }
        lemma_shaped::<GroupedMatmul>(rows, more, form, ins);
    }

    fn rows_of(words: &[u64]) -> (r: Option<(u64, Vec<u64>)>) {
        first_counts(words)
    }

    fn sizes(more: &[u64]) -> (r: Result<(Vec<Read>, u64), PartitionRefusal>) {
        if more.len() != 3 || more[0] == 0 || more[1] == 0 {
            return Err(PartitionRefusal::UnknownSplit);
        }
        let weight = match product(more[0], more[1]) {
            Some(v) => v,
            None => return Err(PartitionRefusal::TooLarge),
        };
        let reads = vec![Read::Rows(more[1]), Read::Rows(weight)];
        assert(reads@ =~= Self::form(more@).reads);
        Ok((reads, more[0]))
    }
}

} // verus!
