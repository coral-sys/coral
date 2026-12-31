//! The weighted sum of the chosen experts' results.
use crate::places::{check_number_format, lens_are, product};
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use crate::witness::*;
#[cfg(verus_keep_ghost)]
use coral_math::linalg::xwsum;
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound, unlimited_exec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, unlimited};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

verus! {

/// `coral/expert-sum`. Words: chosen, width, format. Inputs: `chosen` weights; `chosen` rows of
/// `width`. The result is the sum of the rows, each times its weight.
pub struct ExpertSum;

/// The value of `expert-sum`.
#[verifier::opaque]
pub open spec fn expert_sum_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    if single(ins, 2) && ins[0][0].len() == w[0] && ins[1][0].len() == w[0] * w[1] {
        Some(xwsum(ins[0][0], ins[1][0], w[1]))
    } else {
        None
    }
}

impl Named for ExpertSum {
    open spec fn id() -> Seq<char> {
        "coral/expert-sum"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/expert-sum"
    }
}

impl OpSpec for ExpertSum {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(2), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(2), None)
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
            0x8f,
            0x29,
            0xab,
            0xc7,
            0x35,
            0x0f,
            0xb2,
            0xc3,
            0x6c,
            0x23,
            0x59,
            0x79,
            0x14,
            0xc5,
            0x42,
            0x4e,
            0x82,
            0x49,
            0xef,
            0x4d,
            0xae,
            0x23,
            0x1b,
            0xe3,
            0x13,
            0xd2,
            0xee,
            0x0c,
            0xad,
            0x10,
            0x3a,
            0x18,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 3 && w[0] >= 1 && w[1] >= 1 && (w[2] == 0 || w[2] == 1)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        expert_sum_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        proof {
            reveal(expert_sum_exact);
            reveal(xwsum);
        }
        Self::check(w)?;
        let want = [Some(w[0]), product(w[0], w[1])];
        if lens_are(lens, &want) {
            proof {
                lemma_inputs(lens@, 0real);
                assert(want@[0] == Some(lens@[0]) && want@[1] == Some(lens@[1]));
                assert(expert_sum_exact(attr_words(w@), inputs(lens@, 0real)) is Some);
            }
            Some(w[1])
        } else {
            None
        }
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 3 && w[0] >= 1 && w[1] >= 1 && check_number_format(w[2]) {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

} // verus!
