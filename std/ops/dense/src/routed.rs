//! **DeepSeek-V4's router**: which experts a row goes to and the weight of each. An expert's score
//! is the root of the softplus of its logit. The choice adds a bias to the scores; the weights do
//! not include it.
#[cfg(verus_keep_ghost)]
use crate::choice::*;
#[cfg(verus_keep_ghost)]
use crate::experts::names_experts;
use crate::places::{check_number_format, lens_are};
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use crate::witness::*;
#[cfg(verus_keep_ghost)]
use coral_math::{
    real::{root, softplus},
    sum::sum,
};
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound, unlimited_exec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, one_each, unlimited};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

verus! {

/// `coral/routed-choice`. Words: experts, chosen. Inputs: a row of `experts` logits; a bias for
/// each expert. The result is the numbers of `chosen` different experts, in any order. They are the
/// best by score plus bias, as `chooses` states it, within the slack of
/// [`ROUTED_CHOICE_SLACK_BITS`]. So of two experts whose ranking values differ by at most twice the
/// slack, either may be taken.
pub struct RoutedChoice;

/// How far a kernel's score may lie from the exact one: `2^-ROUTED_CHOICE_SLACK_BITS`, which is
/// `2^-12`. A router that computes `log(1 + exp(x))` in 32 bits rounds `1 + exp(x)` by up to
/// `2^-24`, and the root of that is `2^-12`: it gives 0 for every `exp(x)` up to `2^-24`. The slack
/// is a chosen number that each kernel is tested against. The proofs use it written out, as
/// `routed_slack`.
pub const ROUTED_CHOICE_SLACK_BITS: u32 = 12;

/// The slack of a routed choice, `2^-12`.
// verus-lint: allow(no-new-open-spec): one number, part of the rule of a choice
pub open spec fn routed_slack() -> real {
    1real / 4096real
}

/// The score of each expert: the root of the softplus of its logit.
// verus-lint: allow(no-new-open-spec): the meaning of the router's score
pub open spec fn routed_scores(logits: Tensor) -> Tensor {
    Seq::new(logits.len(), |i: int| root(2, softplus(logits[i]))->Some_0)
}

/// What the experts are ranked by: the score plus the bias.
// verus-lint: allow(no-new-open-spec): what `routed-choice` ranks by
pub open spec fn routed_ranking(ins: Seq<Seq<Tensor>>) -> Tensor {
    Seq::new(ins[0][0].len(), |i: int| routed_scores(ins[0][0])[i] + ins[1][0][i])
}

/// The inputs are one logit and one bias for each expert.
#[verifier::opaque]
pub open spec fn routed_choice_fits(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
    single(ins, 2) && ins[0][0].len() == w[0] && ins[1][0].len() == w[0]
}

impl Named for RoutedChoice {
    open spec fn id() -> Seq<char> {
        "coral/routed-choice"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/routed-choice"
    }
}

impl OpSpec for RoutedChoice {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(2), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(2), None)
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Decision
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Decision)
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0x1d,
            0xe4,
            0x78,
            0xa3,
            0x72,
            0x2d,
            0xc7,
            0xb6,
            0x99,
            0xa8,
            0x70,
            0x6c,
            0x3f,
            0xb6,
            0xec,
            0x49,
            0xe2,
            0x9a,
            0x1d,
            0x1f,
            0xb3,
            0xcd,
            0xa7,
            0xad,
            0xfa,
            0xd2,
            0x93,
            0xc6,
            0x69,
            0xec,
            0xa5,
            0x14,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 2 && 1 <= w[1] <= w[0]
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Discrete
    }

    /// No single choice is exact: close scores leave several acceptable ones.
    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        None
    }

    open spec fn decides(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) -> bool {
        routed_choice_fits(w, ins) && chooses(routed_ranking(ins), w[1], routed_slack(), out)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        Self::check(w)?;
        if !lens_are(lens, &[Some(w[0]), Some(w[0])]) {
            return None;
        }
        proof {
            let (v, ins) = (attr_words(w@), inputs(lens@, 0real));
            lemma_inputs(lens@, 0real);
            assert(ins[0][0] == level(lens@[0] as nat, 0real) && ins[1][0] == level(
                lens@[1] as nat,
                0real,
            ));
            assert(routed_choice_fits(v, ins)) by {
                reveal(routed_choice_fits);
            }
            let s = routed_ranking(ins);
            assert(s.len() == v[0]);
            assert forall|i: int, e: int| 0 <= i < s.len() && 0 <= e < s.len() implies s[i]
                == s[e] by {}
            lemma_level_scores(s, v[1], routed_slack());
            assert(one_each(ins, lens@) && Self::exact(v, ins) is None);
            assert(Self::decides(v, ins, names_in(counted(v[1]), v[1])) && names_in(
                counted(v[1]),
                v[1],
            ).len() == w@[1]);
        }
        Some(w[1])
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 2 && w[1] >= 1 && w[1] <= w[0] {
            Some(OpKind::Discrete)
        } else {
            None
        }
    }
}

/// `coral/routed-weights`. Words: experts, chosen, the factor's numerator and denominator, format.
/// Inputs: a row of `experts` logits; the numbers of the `chosen` experts. Element `j` is the
/// factor times the score of the `j`-th chosen expert, divided by the sum of all chosen experts'
/// scores. The bias that the choice adds is not part of any weight. The operator does not require
/// the numbers to differ: a graph feeds it the result of `routed-choice`.
///
/// **That the sum is not 0 is not proved.** It is true, since the exponential is positive and
/// increasing, but that it is increasing is not among the facts that Coral assumes.
///
/// **For logits far below 0 a kernel's result is not near this one.** vLLM's kernels compute
/// `log(1 + exp(x))` in 32 bits, so each score may be off by `2^-12`, as
/// [`ROUTED_CHOICE_SLACK_BITS`] says, and is 0 for a logit below about -16.6. If one chosen expert
/// has a large score, that changes a weight only by about as much. If all chosen experts have small
/// scores, the weights come out different, and if all their scores are 0 such a kernel gives 0 for
/// every weight, not weights that add up to the factor. The class `Rounded` puts no number on how
/// near a kernel comes, so no claim says otherwise. The test
/// `a_routers_score_in_32_bits_lies_within_the_slack` (`tests/experts.rs`) computes these cases.
pub struct RoutedWeights;

/// The scores of the chosen experts, in their order.
// verus-lint: allow(no-new-open-spec): what `routed-weights` divides
pub open spec fn routed_chosen(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Tensor {
    Seq::new(w[1], |j: int| routed_scores(ins[0][0])[ins[1][0][j].floor()])
}

/// The value of `routed-weights`.
#[verifier::opaque]
pub open spec fn routed_weights_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    if single(ins, 2) && ins[0][0].len() == w[0] && ins[1][0].len() == w[1] && names_experts(
        ins[1][0],
        w[0],
    ) {
        let v = routed_chosen(w, ins);
        Some(Seq::new(w[1], |j: int| (w[2] as real / w[3] as real) * v[j] / sum(v)))
    } else {
        None
    }
}

impl Named for RoutedWeights {
    open spec fn id() -> Seq<char> {
        "coral/routed-weights"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/routed-weights"
    }
}

impl OpSpec for RoutedWeights {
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
            0xb5,
            0x30,
            0x45,
            0xfe,
            0x8b,
            0x9c,
            0xfd,
            0x76,
            0x97,
            0x5d,
            0x45,
            0xe2,
            0xa3,
            0xc6,
            0x0b,
            0xdf,
            0xd2,
            0x2c,
            0x42,
            0xbd,
            0x59,
            0x9a,
            0x73,
            0x78,
            0x9a,
            0xbb,
            0x97,
            0x7e,
            0xa0,
            0xfb,
            0xe4,
            0x31,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        &&& w.len() == 5
        &&& 1 <= w[1] <= w[0]
        &&& w[2] >= 1 && w[3] >= 1
        &&& w[4] == 0 || w[4] == 1
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        routed_weights_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        proof {
            reveal(routed_weights_exact);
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
                assert(routed_weights_exact(attr_words(w@), ins) is Some);
            }
            Some(w[1])
        } else {
            None
        }
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 5 && w[1] >= 1 && w[1] <= w[0] && w[2] >= 1 && w[3] >= 1
            && check_number_format(w[4]) {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

} // verus!
