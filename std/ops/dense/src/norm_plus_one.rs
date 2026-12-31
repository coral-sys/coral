//! Root-mean-square normalization by `1 + weight`: some models store a norm's weight as its
//! distance from 1.
use crate::norm::RmsNorm;
#[cfg(verus_keep_ghost)]
use crate::norm::{lemma_norm_any_weight, lemma_norm_witness, rms_norm_exact};
use crate::places::{lens_are, product};
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use crate::witness::*;
#[cfg(verus_keep_ghost)]
use crate::examples::example_rms_norm;
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

verus! {

/// `coral/rms-norm-plus-one`. It has the words and inputs of `coral/rms-norm`, but the weight is
/// stored as `w` and applied as `1 + w`. Element `i` of a result row is
/// `x[i] * (1 + w[i]) / sqrt(mean of x's squares + epsilon)`.
pub struct RmsNormPlusOne;

/// The bound on the stored weight: its elements are at most `2^15` in magnitude, so `1 + w` is
/// within `rms-norm`'s limit of `2^16`.
pub const RMS_NORM_PLUS_ONE_WEIGHT: PortBound = PortBound::AtMost {
    exp: 15,
    case: "norm_plus_one.weight_edge",
};

/// The weight that is applied: 1 more than the stored one, element by element.
// verus-lint: allow(no-new-open-spec): the one difference between `rms-norm-plus-one` and `rms-norm`
pub open spec fn plus_one(w: Tensor) -> Tensor {
    Seq::new(w.len(), |i: int| 1real + w[i])
}

/// The value of `rms-norm-plus-one`: `rms-norm`'s, with the applied weight.
// verus-lint: allow(no-new-open-spec): the meaning of `rms-norm-plus-one`
pub open spec fn plus_one_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    if single(ins, 2) {
        rms_norm_exact(w, seq![ins[0], seq![plus_one(ins[1][0])]])
    } else {
        None
    }
}

/// `rms-norm-plus-one` has a value on some inputs of these lengths: those with every element
/// `rooted(epsilon)`.
proof fn lemma_plus_one_witness(w: Seq<nat>, lens: Seq<u64>)
    requires
        RmsNorm::wf(w),
        lens.len() == 2 && lens[0] == w[0] * w[1] && lens[1] == w[1],
    ensures
        plus_one_exact(w, inputs(lens, rooted(w[2] as real / w[3] as real))) is Some,
{
    let ins = inputs(lens, rooted(w[2] as real / w[3] as real));
    lemma_inputs(lens, rooted(w[2] as real / w[3] as real));
    lemma_norm_witness(w, lens);
    lemma_norm_any_weight(w, ins, plus_one(ins[1][0]));
}

/// **A stored weight of 6 and 13 is applied as 7 and 14**, the weight in the example of `rms-norm`.
pub proof fn example_rms_norm_plus_one()
    ensures
        RmsNormPlusOne::exact(
            seq![1, 2, 24, 1, 0],
            seq![seq![seq![7real, 1real]], seq![seq![6real, 13real]]],
        ) == Some(seq![7real, 2real]),
{
    let ins = seq![seq![seq![7real, 1real]], seq![seq![6real, 13real]]];
    reveal(single);
    example_rms_norm();
    assert(plus_one(ins[1][0]) =~= seq![7real, 14real]);
}

impl Named for RmsNormPlusOne {
    open spec fn id() -> Seq<char> {
        "coral/rms-norm-plus-one"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/rms-norm-plus-one"
    }
}

impl OpSpec for RmsNormPlusOne {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (seq![PortBound::Unlimited, RMS_NORM_PLUS_ONE_WEIGHT], None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        let first = vec![PortBound::Unlimited, RMS_NORM_PLUS_ONE_WEIGHT];
        assert(first@ =~= seq![PortBound::Unlimited, RMS_NORM_PLUS_ONE_WEIGHT]);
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
            0x77,
            0x8a,
            0x41,
            0x46,
            0x4f,
            0x47,
            0xbd,
            0x0c,
            0xa2,
            0x89,
            0xb3,
            0x23,
            0x48,
            0x24,
            0x25,
            0x41,
            0x9f,
            0x41,
            0xb6,
            0x9c,
            0x17,
            0x9d,
            0xfc,
            0x04,
            0x1e,
            0x50,
            0x6e,
            0x84,
            0xe4,
            0x2a,
            0xfe,
            0x5c,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        RmsNorm::wf(w)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        plus_one_exact(w, ins)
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
                lemma_plus_one_witness(attr_words(w@), lens@);
            }
            product(w[0], w[1])
        } else {
            None
        }
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        RmsNorm::check(w)
    }
}

} // verus!
