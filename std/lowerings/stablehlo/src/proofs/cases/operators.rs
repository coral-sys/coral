//! **A row is the operator of its id and its words, and no other** ([`crate::proofs::operators`]).
#[cfg(verus_keep_ghost)]
use crate::proofs::operators::stands_for;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_op_dense::feed_token::FeedToken;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{OperatorSemantics, Tensor};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
use vstd::prelude::*;

verus! {

/// **Other words are another operator**: over 10 tokens the number 7 is one, over 5 it is none.
proof fn other_words_are_refused(p: OperatorSemantics, op: OpId)
    requires
        stands_for::<FeedToken>(p, op, seq![10]),
    ensures
        !stands_for::<FeedToken>(p, op, seq![5]),
{
    let ins = seq![seq![seq![7real]], Seq::<Tensor>::empty()];
    reveal(stands_for);
    assert(7real.floor() == 7);
    assert(FeedToken::exact(seq![10], ins) == Some(seq![7real]));
    assert(FeedToken::exact(seq![5], ins) == Some(seq![0real]));
    assert(seq![7real][0] != seq![0real][0]);
    assert((p.exact)(op, ins) == Some(seq![7real]));
}

} // verus!
#[cfg(test)]
mod tests {
    use crate::proofs::operators::{known_operator, ProvedOperator};

    /// The operators that Llama's merged steps name, nine more, and two ids that are not known.
    #[test]
    fn an_id_is_told_by_its_whole_text() {
        let rows = [
            ("coral/add", Some(ProvedOperator::Add)),
            ("coral/attention", Some(ProvedOperator::Attention)),
            (
                "coral/attention-scaled",
                Some(ProvedOperator::AttentionScaled),
            ),
            ("coral/concat", Some(ProvedOperator::Concat)),
            ("coral/feed-word", Some(ProvedOperator::FeedToken)),
            ("coral/gated-sigmoid", Some(ProvedOperator::GatedSigmoid)),
            ("coral/expert-choice", Some(ProvedOperator::ExpertChoice)),
            ("coral/expert-product", Some(ProvedOperator::ExpertProduct)),
            ("coral/expert-sum", Some(ProvedOperator::ExpertSum)),
            ("coral/expert-weights", Some(ProvedOperator::ExpertWeights)),
            ("coral/gated-gelu-tanh", Some(ProvedOperator::GatedGelu)),
            ("coral/gated-silu", Some(ProvedOperator::GatedSilu)),
            ("coral/lookup", Some(ProvedOperator::Lookup)),
            ("coral/lookup-rows", Some(ProvedOperator::LookupRows)),
            ("coral/matmul", Some(ProvedOperator::Matmul)),
            ("coral/repeat-slice", Some(ProvedOperator::RepeatSlice)),
            ("coral/rms-norm", Some(ProvedOperator::RmsNorm)),
            ("coral/rotate", Some(ProvedOperator::Rotate)),
            ("coral/rotate-pairs", Some(ProvedOperator::RotatePairs)),
            ("coral/sample", Some(ProvedOperator::Sample)),
            (
                "coral/rms-norm-plus-one",
                Some(ProvedOperator::RmsNormPlusOne),
            ),
            ("coral/scale", Some(ProvedOperator::Scale)),
            ("coral/slice", Some(ProvedOperator::Slice)),
            ("coral/cut-gated-silu", Some(ProvedOperator::CutGatedSilu)),
            ("coral/grouped-matmul", Some(ProvedOperator::GroupedMatmul)),
            ("coral/rms-scale", Some(ProvedOperator::RmsScale)),
            ("coral/unrotate-pairs", Some(ProvedOperator::UnrotatePairs)),
            ("coral/block-entry", Some(ProvedOperator::BlockEntry)),
            ("coral/attend-blocks", Some(ProvedOperator::AttendBlocks)),
            (
                "coral/attend-taken-blocks",
                Some(ProvedOperator::AttendTakenBlocks),
            ),
            ("coral/lookup-back", Some(ProvedOperator::LookupBack)),
            ("coral/lookup-in-block", Some(ProvedOperator::LookupInBlock)),
            ("coral/block-scores", Some(ProvedOperator::BlockScores)),
            ("coral/entries-of-part", Some(ProvedOperator::EntriesOfPart)),
            (
                "coral/choice-by-scores",
                Some(ProvedOperator::ChoiceByScores),
            ),
            ("coral/quant-mx", Some(ProvedOperator::QuantMx)),
            (
                "coral/rounded-experts-and-product",
                Some(ProvedOperator::ExpertsAndProduct),
            ),
            ("coral/mx-codes", Some(ProvedOperator::MxCodes)),
            ("coral/mx-scales", Some(ProvedOperator::MxScales)),
            ("coral/routed-choice", Some(ProvedOperator::RoutedChoice)),
            ("coral/routed-weights", Some(ProvedOperator::RoutedWeights)),
            ("coral/hyper-in", Some(ProvedOperator::HyperIn)),
            ("coral/hyper-last", Some(ProvedOperator::HyperLast)),
            ("coral/hyper-out", Some(ProvedOperator::HyperOut)),
            ("coral/hyper-weights", Some(ProvedOperator::HyperWeights)),
            ("coral/mla-attend-latent", None),
            ("coral/matmu", None),
        ];
        for (id, known) in rows {
            assert_eq!(known_operator(id), known, "{id}");
        }
    }
}
