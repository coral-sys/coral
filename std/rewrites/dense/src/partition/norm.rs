//! The two norms as ops that work row by row ([`RowOp`]). A row is a head, and every head is scaled
//! by the same weight, which each part reads whole. The two differ only in the weight that they
//! apply: `rms-norm` applies the stored weight, `rms-norm-plus-one` applies the stored weight
//! plus 1.
//!
//! A row has a value only if its mean square plus epsilon is positive. So the check requires a
//! positive epsilon: then every row has a value, and if one part is defined, so is the whole.
use crate::partition::by_rows::{first_counts, Dense, Read, RowOp};
#[cfg(verus_keep_ghost)]
use crate::partition::by_rows::RowWork;
use crate::partition::law::PartitionRefusal;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_row, row};
#[cfg(verus_keep_ghost)]
use coral_math::norm::{lemma_rmsnorm, mean_square, rmsnorm};
#[cfg(verus_keep_ghost)]
use coral_math::real::{lemma_root, lemma_root_exists, lemma_square, root};
#[cfg(verus_keep_ghost)]
use coral_math::vector::{lemma_fraction_nonneg, lemma_mean_square_nonneg, lemma_quotient_times};
use coral_op_dense::norm::RmsNorm;
#[cfg(verus_keep_ghost)]
use coral_op_dense::norm::{normed_at, rms_norm_exact};
use coral_op_dense::norm_plus_one::RmsNormPlusOne;
#[cfg(verus_keep_ghost)]
use coral_op_dense::norm_plus_one::plus_one;
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::{lemma_by_row_ext, single};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use vstd::prelude::*;

verus! {

/// The words of a norm after its row count: the entries of a head (and of the weight), epsilon's
/// numerator and denominator, and the format. If the first three are positive, every row has a
/// value.
// verus-lint: allow(no-new-open-spec): what a norm's split must hold; the check ensures it and the split's lemma unfolds it
pub open spec fn norm_takes(more: Seq<u64>) -> bool {
    more.len() == 4 && more[0] >= 1 && more[1] >= 1 && more[2] >= 1
}

/// Epsilon, from its numerator and denominator.
// verus-lint: allow(no-new-open-spec): what a norm's split must hold; the check ensures it and the split's lemma unfolds it
pub open spec fn epsilon(more: Seq<u64>) -> real {
    more[1] as nat as real / more[2] as nat as real
}

/// What a norm computes for one head. The stored weight is read whole, and `applied` makes of it
/// the weight that is applied.
// verus-lint: allow(no-new-open-spec): what the op computes, by name; the op's lemma unfolds it
pub open spec fn norm_form(more: Seq<u64>, applied: spec_fn(Tensor) -> Tensor) -> RowWork {
    RowWork {
        reads: seq![Read::Rows(more[0]), Read::Whole(more[0])],
        out: more[0] as nat,
        value: |x: Seq<Tensor>| rmsnorm(x[0], applied(x[1]), epsilon(more))->Some_0,
    }
}

/// **Every head has a value**, since epsilon is positive.
pub proof fn lemma_normed(more: Seq<u64>, v: Tensor, w: Tensor)
    requires
        norm_takes(more),
        v.len() == more[0],
        w.len() == more[0],
    ensures
        rmsnorm(v, w, epsilon(more)) is Some,
{
    let (a, b, m) = (more[1] as nat as real, more[2] as nat as real, mean_square(v));
    let s = m + epsilon(more);
    lemma_mean_square_nonneg(v);
    lemma_fraction_nonneg(more[1] as nat, more[2] as nat);
    lemma_quotient_times(a, b);
    if epsilon(more) == 0real {
        assert(epsilon(more) * b == a);
        assert(0real * b == 0real);
    }
    lemma_root_exists(s);
    let r = root(2, s)->Some_0;
    lemma_root(2, s, r);
    lemma_square(r);
    assert(0real * 0real == 0real);
    lemma_rmsnorm(v, w, epsilon(more));
}

/// `norm_form` gives the value of either norm, if `applied` keeps the weight's length.
proof fn lemma_norm_rows(
    rows: nat,
    more: Seq<u64>,
    applied: spec_fn(Tensor) -> Tensor,
    ins: Seq<Seq<Tensor>>,
)
    requires
        norm_takes(more),
        forall|t: Tensor| (#[trigger] applied(t)).len() == t.len(),
    ensures
        single(ins, 2) ==> rms_norm_exact(
            seq![rows] + attr_words(more),
            seq![ins[0], seq![applied(ins[1][0])]],
        ) == norm_form(more, applied).exact(rows, ins),
        !single(ins, 2) ==> norm_form(more, applied).exact(rows, ins) is None,
{
    let (w, form) = (seq![rows] + attr_words(more), norm_form(more, applied));
    reveal(RowWork::fits);
    reveal(single);
    reveal(rms_norm_exact);
    if single(ins, 2) {
        let (t, g, dim) = (ins[0][0], applied(ins[1][0]), more[0] as nat);
        let made = seq![ins[0], seq![g]];
        assert(form.reads[0].len(rows) == rows * dim && form.reads[1].len(rows) == dim);
        if t.len() == rows * dim && ins[1][0].len() == dim {
            assert(form.fits(rows, ins));
            let (a, b) = (
                |p: nat| normed_at(w, made, p)->Some_0,
                |r: nat| (form.value)(form.at(ins, r)),
            );
            assert forall|p: nat| p < rows implies #[trigger] normed_at(w, made, p) is Some by {
                lemma_row(t, rows, dim, p);
                lemma_normed(more, row(t, dim, p), g);
            }
            assert forall|p: nat| p < rows implies #[trigger] a(p) == b(p) by {
                assert(form.at(ins, p)[0] == row(t, dim, p) && form.at(ins, p)[1] == ins[1][0]);
            }
            lemma_by_row_ext(rows, dim, a, b);
        } else {
            assert(ins[0][0].len() != form.reads[0].len(rows) || ins[1][0].len()
                != form.reads[1].len(rows));
        }
    }
}

/// [`RowOp::sizes`] for either norm.
fn norm_sizes(more: &[u64]) -> (r: Result<(Vec<Read>, u64), PartitionRefusal>)
    ensures
        r matches Ok(z) ==> norm_takes(more@) && z.0@ == seq![
            Read::Rows(more@[0]),
            Read::Whole(more@[0]),
        ] && z.1 == more@[0],
{
    if more.len() != 4 {
        return Err(PartitionRefusal::UnknownSplit);
    }
    if more[0] == 0 || more[1] == 0 || more[2] == 0 {
        return Err(PartitionRefusal::NormWords);
    }
    let reads = vec![Read::Rows(more[0]), Read::Whole(more[0])];
    assert(reads@ =~= seq![Read::Rows(more@[0]), Read::Whole(more@[0])]);
    Ok((reads, more[0]))
}

/// `coral/rms-norm`: applies the weight as it is stored.
impl RowOp<Dense> for RmsNorm {
    open spec fn takes(more: Seq<u64>) -> bool {
        norm_takes(more)
    }

    open spec fn words(rows: nat, more: Seq<u64>) -> Seq<nat> {
        seq![rows] + attr_words(more)
    }

    open spec fn form(more: Seq<u64>) -> RowWork {
        norm_form(more, |t: Tensor| t)
    }

    proof fn lemma_by_rows(rows: nat, more: Seq<u64>, ins: Seq<Seq<Tensor>>) {
        reveal(rms_norm_exact);
        reveal(single);
        lemma_norm_rows(rows, more, |t: Tensor| t, ins);
        if single(ins, 2) {
            assert(ins =~= seq![ins[0], seq![ins[1][0]]]) by {
                assert(ins[1] =~= seq![ins[1][0]]);
            }
        }
    }

    fn rows_of(words: &[u64]) -> (r: Option<(u64, Vec<u64>)>) {
        first_counts(words)
    }

    fn sizes(more: &[u64]) -> (r: Result<(Vec<Read>, u64), PartitionRefusal>) {
        norm_sizes(more)
    }
}

/// `coral/rms-norm-plus-one`: applies the stored weight plus 1.
impl RowOp<Dense> for RmsNormPlusOne {
    open spec fn takes(more: Seq<u64>) -> bool {
        norm_takes(more)
    }

    open spec fn words(rows: nat, more: Seq<u64>) -> Seq<nat> {
        seq![rows] + attr_words(more)
    }

    open spec fn form(more: Seq<u64>) -> RowWork {
        norm_form(more, |t: Tensor| plus_one(t))
    }

    proof fn lemma_by_rows(rows: nat, more: Seq<u64>, ins: Seq<Seq<Tensor>>) {
        lemma_norm_rows(rows, more, |t: Tensor| plus_one(t), ins);
    }

    fn rows_of(words: &[u64]) -> (r: Option<(u64, Vec<u64>)>) {
        first_counts(words)
    }

    fn sizes(more: &[u64]) -> (r: Result<(Vec<Read>, u64), PartitionRefusal>) {
        norm_sizes(more)
    }
}

} // verus!
