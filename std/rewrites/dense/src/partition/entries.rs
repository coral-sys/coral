//! The operators of an image encoder as ops that work row by row ([`RowOp`]). A row of a product is
//! one input row times the whole matrix. A row of a layer norm is one input row with the whole
//! weight and the whole bias. A row of a sum or of the GELU is one number. For a run that is
//! repeated, each repetition is a row, and all of them read the same input.
use crate::partition::by_rows::{first_counts, Dense, Read, RowOp};
#[cfg(verus_keep_ghost)]
use crate::partition::by_rows::RowWork;
use crate::partition::law::PartitionRefusal;
#[cfg(verus_keep_ghost)]
use crate::partition::norm::{epsilon, lemma_normed, norm_takes};
use crate::partition::small_ops::product;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_row, row};
#[cfg(verus_keep_ghost)]
use coral_math::linalg::xmv;
#[cfg(verus_keep_ghost)]
use coral_math::norm::rmsnorm;
#[cfg(verus_keep_ghost)]
use coral_math::sum::{lemma_sum_range_ext, sum_range};
#[cfg(verus_keep_ghost)]
use coral_op_dense::copy::columns_of;
use coral_op_dense::copy::RepeatSlice;
#[cfg(verus_keep_ghost)]
use coral_op_dense::gated::gelu_tanh;
use coral_op_dense::gelu::GeluTanh;
use coral_op_dense::layer_norm::LayerNorm;
#[cfg(verus_keep_ghost)]
use coral_op_dense::layer_norm::{centred, layer_norm_exact, layer_normed_at};
#[cfg(verus_keep_ghost)]
use coral_op_dense::linear::{add_exact, added};
use coral_op_dense::linear::{Add, Matmul};
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::{by_row, lemma_by_row_at, lemma_by_row_ext, lemma_by_row_len, single};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// The words of a product after its rows: the rows of the matrix, its columns, the number format.
/// The size of the matrix fits in a word.
// verus-lint: allow(no-new-open-spec): what a product's split must hold; the check ensures it and the split's lemma unfolds it
pub open spec fn product_takes(more: Seq<u64>) -> bool {
    more.len() == 3 && more[0] * more[1] <= u64::MAX
}

/// `coral/matmul` by its rows: each row is the whole matrix times one row of the input.
impl RowOp<Dense> for Matmul {
    open spec fn takes(more: Seq<u64>) -> bool {
        product_takes(more)
    }

    open spec fn words(rows: nat, more: Seq<u64>) -> Seq<nat> {
        seq![rows] + attr_words(more)
    }

    open spec fn form(more: Seq<u64>) -> RowWork {
        RowWork {
            reads: seq![Read::Rows(more[1]), Read::Whole((more[0] * more[1]) as u64)],
            out: more[0] as nat,
            value: |x: Seq<Tensor>| xmv(x[1], more[0] as nat, more[1] as nat, x[0]),
        }
    }

    proof fn lemma_by_rows(rows: nat, more: Seq<u64>, ins: Seq<Seq<Tensor>>) {
        let (w, form) = (seq![rows] + attr_words(more), Self::form(more));
        reveal(RowWork::fits);
        reveal(single);
        assert(form.reads[0].len(rows) == w[0] * w[2] && form.reads[1].len(rows) == w[1] * w[2]);
        if form.fits(rows, ins) {
            assert(ins[0][0].len() == form.reads[0].len(rows) && ins[1][0].len()
                == form.reads[1].len(rows));
            let f = |p: nat| xmv(ins[1][0], w[1], w[2], row(ins[0][0], w[2], p));
            lemma_by_row_ext(rows, form.out, f, |r: nat| (form.value)(form.at(ins, r)));
        } else if single(ins, 2) && ins[0][0].len() == w[0] * w[2] && ins[1][0].len() == w[1]
            * w[2] {
            assert forall|i: int| 0 <= i < form.reads.len() implies (#[trigger] ins[i])[0].len()
                == form.reads[i].len(rows) by {
                assert(i == 0 || i == 1);
            }
        }
    }

    fn rows_of(words: &[u64]) -> (r: Option<(u64, Vec<u64>)>) {
        first_counts(words)
    }

    fn sizes(more: &[u64]) -> (r: Result<(Vec<Read>, u64), PartitionRefusal>) {
        if more.len() != 3 {
            return Err(PartitionRefusal::UnknownSplit);
        }
        let matrix = match product(more[0], more[1]) {
            Some(v) => v,
            None => return Err(PartitionRefusal::TooLarge),
        };
        let reads = vec![Read::Rows(more[1]), Read::Whole(matrix)];
        assert(reads@ =~= Self::form(more@).reads);
        Ok((reads, more[0]))
    }
}

/// One row of a layer norm. It has a value for the words of `norm_takes`, whose epsilon is
/// positive.
// verus-lint: allow(no-new-open-spec): what the op computes, by name; the op's lemma unfolds it
pub open spec fn layer_normed(more: Seq<u64>, x: Seq<Tensor>) -> Tensor {
    let y = rmsnorm(centred(x[0]), x[1], epsilon(more))->Some_0;
    Seq::new(more[0] as nat, |i: int| y[i] + x[2][i])
}

/// `coral/layer-norm`: a row is one row of the input, with the weight and the bias read whole.
impl RowOp<Dense> for LayerNorm {
    open spec fn takes(more: Seq<u64>) -> bool {
        norm_takes(more)
    }

    open spec fn words(rows: nat, more: Seq<u64>) -> Seq<nat> {
        seq![rows] + attr_words(more)
    }

    open spec fn form(more: Seq<u64>) -> RowWork {
        RowWork {
            reads: seq![Read::Rows(more[0]), Read::Whole(more[0]), Read::Whole(more[0])],
            out: more[0] as nat,
            value: |x: Seq<Tensor>| layer_normed(more, x),
        }
    }

    proof fn lemma_by_rows(rows: nat, more: Seq<u64>, ins: Seq<Seq<Tensor>>) {
        let (w, form, dim) = (seq![rows] + attr_words(more), Self::form(more), more[0] as nat);
        reveal(RowWork::fits);
        reveal(single);
        reveal(layer_norm_exact);
        assert(form.reads[0].len(rows) == rows * dim && form.reads[1].len(rows) == dim
            && form.reads[2].len(rows) == dim);
        if form.fits(rows, ins) {
            assert(ins[0][0].len() == rows * dim && ins[1][0].len() == dim && ins[2][0].len()
                == dim);
            assert forall|p: nat| p < rows implies #[trigger] layer_normed_at(
                w,
                ins,
                p,
            ) is Some by {
                let x = row(ins[0][0], dim, p);
                lemma_row(ins[0][0], rows, dim, p);
                lemma_normed(more, centred(x), ins[1][0]);
            }
            let f = |p: nat| layer_normed_at(w, ins, p)->Some_0;
            let g = |r: nat| (form.value)(form.at(ins, r));
            assert forall|p: nat| p < rows implies #[trigger] f(p) == g(p) by {
                let x = form.at(ins, p);
                assert(layer_normed_at(w, ins, p) is Some);
                assert(x[0] == row(ins[0][0], dim, p) && x[1] == ins[1][0] && x[2] == ins[2][0]);
                assert(f(p) =~= g(p));
            }
            lemma_by_row_ext(rows, dim, f, g);
        } else if single(ins, 3) && ins[0][0].len() == rows * dim && ins[1][0].len() == dim
            && ins[2][0].len() == dim {
            assert forall|i: int| 0 <= i < form.reads.len() implies (#[trigger] ins[i])[0].len()
                == form.reads[i].len(rows) by {
                assert(i == 0 || i == 1 || i == 2);
            }
        }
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
        let reads = vec![Read::Rows(more[0]), Read::Whole(more[0]), Read::Whole(more[0])];
        assert(reads@ =~= Self::form(more@).reads);
        Ok((reads, more[0]))
    }
}

/// A result with one number per row is the tensor of those numbers.
proof fn lemma_one_number_per_row(rows: nat, f: spec_fn(nat) -> Tensor, t: Tensor)
    requires
        t.len() == rows,
        forall|i: nat| i < rows ==> #[trigger] f(i)[0] == t[i as int],
    ensures
        by_row(rows, 1, f) == t,
{
    let s = by_row(rows, 1, f);
    lemma_by_row_len(rows, 1, f);
    assert forall|i: int| 0 <= i < rows implies s[i] == t[i] by {
        lemma_by_row_at(rows, 1, f, i as nat, 0);
        assert(f(i as nat)[0] == t[i]);
    }
    assert(s =~= t);
}

/// `coral/gelu-tanh`: a row is one number.
impl RowOp<Dense> for GeluTanh {
    open spec fn takes(more: Seq<u64>) -> bool {
        more.len() == 1
    }

    open spec fn words(rows: nat, more: Seq<u64>) -> Seq<nat> {
        seq![rows] + attr_words(more)
    }

    open spec fn form(more: Seq<u64>) -> RowWork {
        RowWork {
            reads: seq![Read::Rows(1)],
            out: 1,
            value: |x: Seq<Tensor>| seq![gelu_tanh(x[0][0])],
        }
    }

    proof fn lemma_by_rows(rows: nat, more: Seq<u64>, ins: Seq<Seq<Tensor>>) {
        let form = Self::form(more);
        reveal(RowWork::fits);
        reveal(single);
        assert(form.reads[0].len(rows) == rows * 1);
        if form.fits(rows, ins) {
            let (x, f) = (ins[0][0], |r: nat| (form.value)(form.at(ins, r)));
            assert(x.len() == form.reads[0].len(rows));
            let t = Seq::new(rows, |i: int| gelu_tanh(x[i]));
            assert forall|i: nat| i < rows implies #[trigger] f(i)[0] == t[i as int] by {
                lemma_row(x, rows, 1, i);
                assert(form.at(ins, i)[0] == row(x, 1, i));
                assert(row(x, 1, i)[0] == x[i * 1 + 0int]);
            }
            lemma_one_number_per_row(rows, f, t);
        } else if single(ins, 1) && ins[0][0].len() == rows {
            assert forall|i: int| 0 <= i < form.reads.len() implies (#[trigger] ins[i])[0].len()
                == form.reads[i].len(rows) by {
                assert(i == 0);
            }
        }
    }

    fn rows_of(words: &[u64]) -> (r: Option<(u64, Vec<u64>)>) {
        first_counts(words)
    }

    fn sizes(more: &[u64]) -> (r: Result<(Vec<Read>, u64), PartitionRefusal>) {
        if more.len() != 1 {
            return Err(PartitionRefusal::UnknownSplit);
        }
        let reads = vec![Read::Rows(1)];
        assert(reads@ =~= Self::form(more@).reads);
        Ok((reads, 1))
    }
}

/// The most terms that a split sum may have. It bounds the list of reads that `Add::sizes` builds.
pub const TERMS: u64 = 16;

/// `coral/add`: a row is one number of each term.
impl RowOp<Dense> for Add {
    open spec fn takes(more: Seq<u64>) -> bool {
        more.len() == 2 && more[0] <= TERMS
    }

    open spec fn words(rows: nat, more: Seq<u64>) -> Seq<nat> {
        seq![rows] + attr_words(more)
    }

    open spec fn form(more: Seq<u64>) -> RowWork {
        RowWork {
            reads: Seq::new(more[0] as nat, |k: int| Read::Rows(1)),
            out: 1,
            value: |x: Seq<Tensor>| seq![sum_range(|k: int| x[k][0], 0, more[0] as int)],
        }
    }

    proof fn lemma_by_rows(rows: nat, more: Seq<u64>, ins: Seq<Seq<Tensor>>) {
        let (w, form, n) = (seq![rows] + attr_words(more), Self::form(more), more[0] as nat);
        reveal(RowWork::fits);
        reveal(single);
        reveal(add_exact);
        assert(w[0] == rows && w[1] == n);
        assert forall|k: int| 0 <= k < n implies #[trigger] form.reads[k].len(rows) == rows by {
            assert(rows * 1 == rows);
        }
        if form.fits(rows, ins) {
            assert forall|k: int| 0 <= k < n implies (#[trigger] ins[k])[0].len() == rows by {
                assert(ins[k][0].len() == form.reads[k].len(rows));
            }
            let (f, t) = (
                |r: nat| (form.value)(form.at(ins, r)),
                Seq::new(rows, |i: int| added(ins, n, i)),
            );
            assert forall|i: nat| i < rows implies #[trigger] f(i)[0] == t[i as int] by {
                let x = form.at(ins, i);
                let (a, b) = (|k: int| x[k][0], |k: int| ins[k][0][i as int]);
                assert forall|k: int| 0 <= k < n implies #[trigger] a(k) == b(k) by {
                    lemma_row(ins[k][0], rows, 1, i);
                    assert(x[k] == row(ins[k][0], 1, i));
                    assert(row(ins[k][0], 1, i)[0] == ins[k][0][i * 1 + 0int]);
                }
                lemma_sum_range_ext(a, b, 0, n as int);
            }
            lemma_one_number_per_row(rows, f, t);
        } else if add_exact(w, ins) is Some {
            assert forall|i: int| 0 <= i < form.reads.len() implies (#[trigger] ins[i])[0].len()
                == form.reads[i].len(rows) by {}
        }
    }

    fn rows_of(words: &[u64]) -> (r: Option<(u64, Vec<u64>)>) {
        first_counts(words)
    }

    fn sizes(more: &[u64]) -> (r: Result<(Vec<Read>, u64), PartitionRefusal>) {
        if more.len() != 2 || more[0] > TERMS {
            return Err(PartitionRefusal::UnknownSplit);
        }
        let mut reads: Vec<Read> = Vec::new();
        let mut k: u64 = 0;
        while k < more[0]
            invariant
                more@.len() == 2,
                k <= more@[0],
                reads@.len() == k,
                forall|i: int| 0 <= i < k ==> #[trigger] reads@[i] == Read::Rows(1),
            decreases more@[0] - k,
        {
            reads.push(Read::Rows(1));
            k += 1;
        }
        assert(reads@ =~= Self::form(more@).reads);
        Ok((reads, 1))
    }
}

/// `coral/repeat-slice`: a row is one repetition of the run. The last word counts the repetitions,
/// and every row reads the whole input.
impl RowOp<Dense> for RepeatSlice {
    open spec fn takes(more: Seq<u64>) -> bool {
        more.len() == 3
    }

    open spec fn words(rows: nat, more: Seq<u64>) -> Seq<nat> {
        attr_words(more).push(rows)
    }

    open spec fn form(more: Seq<u64>) -> RowWork {
        RowWork {
            reads: seq![Read::Whole(more[0])],
            out: more[2] as nat,
            value: |x: Seq<Tensor>| columns_of(x[0], more[1] as nat, more[2] as nat),
        }
    }

    proof fn lemma_by_rows(rows: nat, more: Seq<u64>, ins: Seq<Seq<Tensor>>) {
        let (w, form) = (attr_words(more).push(rows), Self::form(more));
        reveal(RowWork::fits);
        reveal(single);
        assert(w[0] == more[0] && w[1] == more[1] && w[2] == more[2] && w[3] == rows);
        assert(form.reads[0].len(rows) == w[0]);
        if form.fits(rows, ins) {
            assert(ins[0][0].len() == form.reads[0].len(rows));
            let f = |r: nat| columns_of(ins[0][0], w[1], w[2]);
            lemma_by_row_ext(rows, form.out, f, |r: nat| (form.value)(form.at(ins, r)));
        } else if single(ins, 1) && ins[0][0].len() == w[0] {
            assert forall|i: int| 0 <= i < form.reads.len() implies (#[trigger] ins[i])[0].len()
                == form.reads[i].len(rows) by {
                assert(i == 0);
            }
        }
    }

    fn rows_of(words: &[u64]) -> (r: Option<(u64, Vec<u64>)>) {
        if words.len() != 4 {
            return None;
        }
        let more = vec![words[0], words[1], words[2]];
        assert(attr_words(words@) =~= attr_words(more@).push(words@[3] as nat));
        Some((words[3], more))
    }

    fn sizes(more: &[u64]) -> (r: Result<(Vec<Read>, u64), PartitionRefusal>) {
        if more.len() != 3 {
            return Err(PartitionRefusal::UnknownSplit);
        }
        let reads = vec![Read::Whole(more[0])];
        assert(reads@ =~= Self::form(more@).reads);
        Ok((reads, more[2]))
    }
}

} // verus!
