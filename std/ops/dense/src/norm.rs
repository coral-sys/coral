//! Root-mean-square normalization.
use crate::places::{check_number_format, lens_are, product};
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use crate::witness::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_row, row};
#[cfg(verus_keep_ghost)]
use coral_math::{
    norm::{lemma_rmsnorm, mean_square, rmsnorm},
    vector::{lemma_fraction_nonneg, lemma_mean_square_nonneg},
};
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, one_each};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

verus! {

/// `coral/rms-norm`. Words: places, width, epsilon's numerator, epsilon's denominator, format.
/// Inputs: `places` rows of `width`; a weight of `width`. Element `i` of a result row is
/// `x[i] * weight[i] / sqrt(mean of x's squares + epsilon)`.
pub struct RmsNorm;

/// The bound on the weight: its elements are at most `2^16` in magnitude. It is the operator's, so
/// it holds on every device and for each kernel that has a norm inside. No kernel contract states
/// it: the facts that a contract asks for are about integers. The limit comes from how norm kernels
/// compute, Llama 3.1's on the MI210 and, from the same source, on the H100: `x * scale * weight`
/// in f32 from left to right. So `x * scale` loses digits near zero, and a larger weight can turn
/// that loss into an error beyond the bound that the kernels are tested against. That `2^16` is
/// small enough was calculated by hand, neither proved nor tested
/// (`docs/guarantee/50d-non-finite-values.md`).
pub const RMS_NORM_WEIGHT: PortBound = PortBound::AtMost { exp: 16, case: "norm.weight_edge" };

/// The value at place `p`, `None` where the root does not exist or is zero.
// verus-lint: allow(no-new-open-spec): the meaning of `rms-norm` at one place
pub open spec fn normed_at(w: Seq<nat>, ins: Seq<Seq<Tensor>>, p: nat) -> Option<Tensor> {
    rmsnorm(row(ins[0][0], w[1], p), ins[1][0], w[2] as real / w[3] as real)
}

/// **The root is taken of a number that is not negative**: a mean of squares plus an epsilon, whose
/// two words are positive by `wf`.
pub proof fn lemma_root_argument(w: Seq<nat>, x: Tensor)
    requires
        RmsNorm::wf(w),
        x.len() == w[1],
    ensures
        mean_square(x) + w[2] as real / w[3] as real >= 0real,
{
    lemma_mean_square_nonneg(x);
    lemma_fraction_nonneg(w[2], w[3]);
}

/// The value of `rms-norm`.
#[verifier::opaque]
pub open spec fn rms_norm_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    let (places, width) = (w[0], w[1]);
    if single(ins, 2) && ins[0][0].len() == places * width && ins[1][0].len() == width && (forall|
        p: nat,
    |
        p < places ==> #[trigger] normed_at(w, ins, p) is Some) {
        Some(by_row(places, width, |p: nat| normed_at(w, ins, p)->Some_0))
    } else {
        None
    }
}

/// `rms-norm` has a value on some inputs of these lengths: those with every element
/// `rooted(epsilon)`.
pub(crate) proof fn lemma_norm_witness(w: Seq<nat>, lens: Seq<u64>)
    requires
        RmsNorm::wf(w),
        lens.len() == 2 && lens[0] == w[0] * w[1] && lens[1] == w[1],
    ensures
        one_each(inputs(lens, rooted(w[2] as real / w[3] as real)), lens),
        rms_norm_exact(w, inputs(lens, rooted(w[2] as real / w[3] as real))) is Some,
{
    let eps = w[2] as real / w[3] as real;
    let (c, ins) = (rooted(eps), inputs(lens, rooted(eps)));
    reveal(rms_norm_exact);
    lemma_inputs(lens, c);
    lemma_fraction_nonneg(w[2], w[3]);
    lemma_rooted(w[1], eps);
    assert(ins[0][0] == level(lens[0] as nat, c) && ins[1][0] == level(lens[1] as nat, c));
    assert forall|p: nat| p < w[0] implies #[trigger] normed_at(w, ins, p) is Some by {
        lemma_row(ins[0][0], w[0], w[1], p);
        assert(row(ins[0][0], w[1], p) =~= level(w[1], c));
        lemma_rmsnorm(row(ins[0][0], w[1], p), ins[1][0], eps);
    }
}

/// **Whether `rms-norm` has a value does not depend on the weight's elements**, only on how many
/// there are.
pub(crate) proof fn lemma_norm_any_weight(w: Seq<nat>, ins: Seq<Seq<Tensor>>, weight: Tensor)
    requires
        rms_norm_exact(w, ins) is Some,
        weight.len() == w[1],
    ensures
        rms_norm_exact(w, seq![ins[0], seq![weight]]) is Some,
{
    reveal(rms_norm_exact);
    reveal(single);
    let other = seq![ins[0], seq![weight]];
    let eps = w[2] as real / w[3] as real;
    assert forall|p: nat| p < w[0] implies #[trigger] normed_at(w, other, p) is Some by {
        assert(normed_at(w, ins, p) is Some);
        lemma_rmsnorm(row(ins[0][0], w[1], p), ins[1][0], eps);
        lemma_rmsnorm(row(ins[0][0], w[1], p), weight, eps);
    }
}

impl Named for RmsNorm {
    open spec fn id() -> Seq<char> {
        "coral/rms-norm"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/rms-norm"
    }
}

impl OpSpec for RmsNorm {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (seq![PortBound::Unlimited, RMS_NORM_WEIGHT], None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        let first = vec![PortBound::Unlimited, RMS_NORM_WEIGHT];
        assert(first@ =~= seq![PortBound::Unlimited, RMS_NORM_WEIGHT]);
        (first, None)
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Rounded
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Rounded)
    }

    fn may_hand_on(_w: &[u64]) -> (r: bool) {
        false
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0x3e,
            0x61,
            0xe9,
            0xb0,
            0xcc,
            0x07,
            0x19,
            0xc7,
            0xc9,
            0x4a,
            0x5d,
            0xc7,
            0xca,
            0xd5,
            0x20,
            0xac,
            0x55,
            0xe7,
            0x9f,
            0x4c,
            0xce,
            0xb8,
            0x75,
            0xf7,
            0x77,
            0xf2,
            0xad,
            0x31,
            0x46,
            0xff,
            0x3b,
            0x52,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 5 && w[0] >= 1 && w[1] >= 1 && w[2] >= 1 && w[3] >= 1 && (w[4] == 0 || w[4] == 1)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        rms_norm_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        proof {
            reveal(rms_norm_exact);
            lemma_by_row_lens();
        }
        Self::check(w)?;
        let want = [product(w[0], w[1]), Some(w[1])];
        if lens_are(lens, &want) {
            proof {
                assert(want@[0] == Some(lens@[0]) && want@[1] == Some(lens@[1]));
                lemma_norm_witness(attr_words(w@), lens@);
            }
            product(w[0], w[1])
        } else {
            None
        }
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 5 && w[0] >= 1 && w[1] >= 1 && w[2] >= 1 && w[3] >= 1 && check_number_format(
            w[4],
        ) {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

} // verus!
