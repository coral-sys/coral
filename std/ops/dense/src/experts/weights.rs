//! The weights of the chosen experts.
use crate::places::{check_number_format, lens_are};
#[cfg(verus_keep_ghost)]
use crate::experts::{expert_scores, lemma_expert_score_pos, names_experts};
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use crate::witness::*;
#[cfg(verus_keep_ghost)]
use coral_math::sum::{lemma_sum_range_pos, sum};
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound, unlimited_exec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, unlimited};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

verus! {

/// `coral/expert-weights`. Words: experts, chosen, score, normalized, the factor's numerator and
/// denominator, format. Inputs: a row of `experts` logits; the numbers of the `chosen` experts.
/// Element `j` is the factor times the score of the `j`-th chosen expert, divided by the sum of all
/// chosen experts' scores if `normalized` is 1. A bias that the choice adds is not part of any
/// weight. The operator does not require the numbers to differ: a graph feeds it the result of
/// `expert-choice`.
pub struct ExpertWeights;

/// The scores of the chosen experts, in their order.
// verus-lint: allow(no-new-open-spec): what `expert-weights` divides
pub open spec fn chosen_scores(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Tensor {
    Seq::new(w[1], |j: int| expert_scores(w[2], ins[0][0])[ins[1][0][j].floor()])
}

/// The value of `expert-weights`.
#[verifier::opaque]
pub open spec fn expert_weights_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    if single(ins, 2) && ins[0][0].len() == w[0] && ins[1][0].len() == w[1] && names_experts(
        ins[1][0],
        w[0],
    ) {
        let v = chosen_scores(w, ins);
        let whole = if w[3] == 1 {
            sum(v)
        } else {
            1real
        };
        Some(Seq::new(w[1], |j: int| (w[4] as real / w[5] as real) * v[j] / whole))
    } else {
        None
    }
}

/// **The sum of the chosen scores, by which normalized weights are divided, is positive.**
pub proof fn lemma_chosen_sum_pos(w: Seq<nat>, ins: Seq<Seq<Tensor>>)
    requires
        ExpertWeights::wf(w),
        ins[0][0].len() == w[0] && ins[1][0].len() == w[1],
        names_experts(ins[1][0], w[0]),
    ensures
        sum(chosen_scores(w, ins)) > 0real,
{
    let v = chosen_scores(w, ins);
    let f = |j: int| v[j];
    assert forall|j: int| 0 <= j < v.len() implies #[trigger] f(j) > 0real by {
        reveal(names_experts);
        assert(0 <= ins[1][0][j].floor() < w[0]);
        lemma_expert_score_pos(w[2], ins[0][0], ins[1][0][j].floor());
    }
    lemma_sum_range_pos(f, 0, v.len() as int, 0);
}

impl Named for ExpertWeights {
    open spec fn id() -> Seq<char> {
        "coral/expert-weights"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/expert-weights"
    }
}

impl OpSpec for ExpertWeights {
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
            0x85,
            0xd0,
            0x3c,
            0x06,
            0x16,
            0x9a,
            0x86,
            0xf0,
            0xb1,
            0x3d,
            0x43,
            0x17,
            0x86,
            0x5e,
            0xcd,
            0x0f,
            0xce,
            0x1b,
            0x75,
            0x28,
            0x16,
            0xe9,
            0xee,
            0x7d,
            0x0e,
            0x5c,
            0x25,
            0x5a,
            0xbc,
            0x37,
            0x0f,
            0xff,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        &&& w.len() == 7
        &&& 1 <= w[1] <= w[0]
        &&& (w[2] == 0 || w[2] == 1) && (w[3] == 0 || w[3] == 1)
        &&& w[4] >= 1 && w[5] >= 1
        &&& w[6] == 0 || w[6] == 1
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        expert_weights_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        proof {
            reveal(expert_weights_exact);
        }
        Self::check(w)?;
        let want = [Some(w[0]), Some(w[1])];
        if lens_are(lens, &want) {
            proof {
                lemma_inputs(lens@, 0real);
                assert(want@[0] == Some(lens@[0]) && want@[1] == Some(lens@[1]));
                let ins = inputs(lens@, 0real);
                assert(ins[0][0] == level(lens@[0] as nat, 0real) && ins[1][0] == level(
                    lens@[1] as nat,
                    0real,
                ));
                assert(names_experts(ins[1][0], w@[0] as nat)) by {
                    reveal(names_experts);
                    assert(0real.floor() == 0);
                }
                assert(expert_weights_exact(attr_words(w@), ins) is Some);
            }
            Some(w[1])
        } else {
            None
        }
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 7 && w[1] >= 1 && w[1] <= w[0] && w[2] <= 1 && w[3] <= 1 && w[4] >= 1 && w[5]
            >= 1 && check_number_format(w[6]) {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

} // verus!
