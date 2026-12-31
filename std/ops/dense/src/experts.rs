//! **Mixture of experts**: which experts a row takes ([`choice`]), their weights ([`weights`]), the
//! product of the row with each taken expert's matrix ([`product`]), and the weighted sum of the
//! results ([`sum`]). The activation inside an expert and an expert that every row takes are
//! `gated-silu`, `matmul` and `add`.
//!
//! The taken experts are a value that the other three operators read, so their results are judged
//! for the experts that were taken. The order in which a kernel works through the experts is not a
//! value of the graph.
//!
//! Every input of the four operators takes any value (`ports`). A kernel that needs a limit on an
//! input needs that limit in `ports`.
#[cfg(verus_keep_ghost)]
use crate::copy::is_whole;
#[cfg(verus_keep_ghost)]
use coral_math::vector::{lemma_quotient_pos, lemma_softmax_den_pos, softmax, softmax_den};
#[cfg(verus_keep_ghost)]
use coral_real_axioms::{axiom_exp_pos, exp};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

pub mod choice;
pub mod examples;
pub mod product;
pub mod sum;
pub mod weights;

verus! {

/// Each expert's score from the row's logits: with `score` 0 the softmax, and otherwise the
/// logistic function of its own logit.
// verus-lint: allow(no-new-open-spec): the meaning of the two score words
pub open spec fn expert_scores(score: nat, logits: Tensor) -> Tensor {
    if score == 0 {
        softmax(logits)
    } else {
        Seq::new(logits.len(), |i: int| 1real / (1real + exp(-logits[i])))
    }
}

/// Every element of `ids` is the number of an expert: a whole number from 0 up to, but not
/// including, `experts`.
#[verifier::opaque]
pub open spec fn names_experts(ids: Tensor, experts: nat) -> bool {
    forall|j: int|
        0 <= j < ids.len() ==> is_whole(#[trigger] ids[j], ids[j].floor()) && 0 <= ids[j].floor()
            < experts
}

/// Every score is positive.
pub proof fn lemma_expert_score_pos(score: nat, logits: Tensor, i: int)
    requires
        0 <= i < logits.len(),
    ensures
        expert_scores(score, logits)[i] > 0real,
{
    let (a, d) = if score == 0 {
        lemma_softmax_den_pos(logits);
        axiom_exp_pos(logits[i]);
        (exp(logits[i]), softmax_den(logits))
    } else {
        axiom_exp_pos(-logits[i]);
        (1real, 1real + exp(-logits[i]))
    };
    lemma_quotient_pos(a, d);
}

} // verus!
