//! **The conditions of a text's promise can hold**
//! (`module_is_right`): for any two tables whose codecs have one row
//! a format there are a model and a reading of bytes that they stand for, and pinned kernels that
//! keep to what is believed of all of a module's calls at once ([`crate::proofs::known_kernels`]).
//! So no condition is one that nothing meets. That there is a launch and a run of it beside them is
//! [`super::promise`]'s, for a small program.
#[cfg(verus_keep_ghost)]
use crate::checked::{
    tables::*,
    unit::text::{calls_keep, draws_tokens, module_is_right},
};
#[cfg(verus_keep_ghost)]
use crate::compose::formats::{
    has_row_of, lemma_row_of_format, names_format, one_row_each, row_of_format,
};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Module};
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    border::{element_of, little_endian, ByteReading},
    num::{of_pattern, width, HloNum},
    readings::*,
    unit::meets_unit,
    wire::read_contract,
};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attended::decoded_by,
    floats::{decodes_float, layout_of_float},
    known_kernels::{known_kernels, lemma_a_modules_calls_keep, lemma_every_call_keeps},
    operators::*,
    table_reads::lemma_made_row,
    words::word_in,
};
#[cfg(verus_keep_ghost)]
use coral_math::field::field_val;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::{
    data::RegisteredSpec,
    plugin::op::{acceptable, attr_words, OpSpec},
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    activation::GatedSilu,
    attention::Attend,
    attention_scaled::AttendScaled,
    copy::{Concat, Lookup, RepeatSlice, Slice},
    feed_token::FeedToken,
    gate::GatedSigmoid,
    experts::{
        choice::ExpertChoice, product::ExpertProduct, sum::ExpertSum, weights::ExpertWeights,
    },
    gated::GatedGeluTanh,
    linear::{Add, Matmul},
    lookup_rows::LookupRows,
    norm::RmsNorm,
    norm_plus_one::RmsNormPlusOne,
    recurrent::{
        conv::{ConvShift, ConvStep},
        delta::{GatedDelta, GatedDeltaRead},
    },
    rotate::{Rotate, RotatePairs},
    routed::{RoutedChoice, RoutedWeights},
    sample::Sample,
    scale::Scale,
};
#[cfg(verus_keep_ghost)]
use coral_op_quant::{
    experts_and_product::ExpertsAndProduct,
    mx::QuantMx,
    mx_parts::{MxCodes, MxScales, PartOp},
};
#[cfg(verus_keep_ghost)]
use coral_op_hyper_connections::mixing::{HyperIn, HyperLast, HyperOut, HyperWeights};
#[cfg(verus_keep_ghost)]
use coral_op_shaped::{cut_gated_silu::CutGatedSilu, rms_scale::RmsScale, shaped::ShapedOp};
#[cfg(verus_keep_ghost)]
use coral_op_sparse_attention::{
    attend::{AttendBlocks, GroupedMatmul, UnrotatePairs},
    entry::{BlockEntry, LookupBack, LookupInBlock},
    taken::AttendTakenBlocks,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::{codec::scalar_mul, library::decodes_word};
#[cfg(verus_keep_ghost)]
use coral_plan_schema::data::{ContractWire, RegisteredSpecWire};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{decode_word, word_width};
#[cfg(verus_keep_ghost)]
use coral_spec::model::{
    eval::{CodecEnv, CodecId, OperatorSemantics, Scalar, Sem, Tensor},
    graph::OpId,
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::choice_by_scores::{BlockScores, ChoiceByScores, EntriesOfPart};
use vstd::prelude::*;

pub mod every_format;
pub mod numbers;

verus! {

// ---------------------------------------------------------------- The tables
/// Every operator is `A` with these words.
spec fn one_operator<A: OpSpec>(words: Seq<nat>) -> OperatorSemantics {
    OperatorSemantics {
        exact: |op: OpId, ins: Seq<Seq<Tensor>>| A::exact(words, ins),
        rel: |op: OpId, ins: Seq<Seq<Tensor>>, t: Tensor| acceptable::<A>(words, ins, t),
    }
}

/// Every operator is this one.
spec fn known_operators(k: ProvedOperator, words: Seq<nat>) -> OperatorSemantics {
    match k {
        ProvedOperator::Add => one_operator::<Add>(words),
        ProvedOperator::Attention => one_operator::<Attend>(words),
        ProvedOperator::AttentionScaled => one_operator::<AttendScaled>(words),
        ProvedOperator::Concat => one_operator::<Concat>(words),
        ProvedOperator::FeedToken => one_operator::<FeedToken>(words),
        ProvedOperator::GatedSigmoid => one_operator::<GatedSigmoid>(words),
        ProvedOperator::GatedGelu => one_operator::<GatedGeluTanh>(words),
        ProvedOperator::GatedSilu => one_operator::<GatedSilu>(words),
        ProvedOperator::Lookup => one_operator::<Lookup>(words),
        ProvedOperator::LookupRows => one_operator::<LookupRows>(words),
        ProvedOperator::Matmul => one_operator::<Matmul>(words),
        ProvedOperator::RepeatSlice => one_operator::<RepeatSlice>(words),
        ProvedOperator::RmsNorm => one_operator::<RmsNorm>(words),
        ProvedOperator::RmsNormPlusOne => one_operator::<RmsNormPlusOne>(words),
        ProvedOperator::ConvShift => one_operator::<ConvShift>(words),
        ProvedOperator::ConvStep => one_operator::<ConvStep>(words),
        ProvedOperator::GatedDelta => one_operator::<GatedDelta>(words),
        ProvedOperator::GatedDeltaRead => one_operator::<GatedDeltaRead>(words),
        ProvedOperator::ExpertChoice => one_operator::<ExpertChoice>(words),
        ProvedOperator::ExpertProduct => one_operator::<ExpertProduct>(words),
        ProvedOperator::ExpertSum => one_operator::<ExpertSum>(words),
        ProvedOperator::ExpertWeights => one_operator::<ExpertWeights>(words),
        ProvedOperator::Rotate => one_operator::<Rotate>(words),
        ProvedOperator::RotatePairs => one_operator::<RotatePairs>(words),
        ProvedOperator::Sample => one_operator::<Sample>(words),
        ProvedOperator::Scale => one_operator::<Scale>(words),
        ProvedOperator::Slice => one_operator::<Slice>(words),
        ProvedOperator::CutGatedSilu => one_operator::<ShapedOp<CutGatedSilu>>(words),
        ProvedOperator::GroupedMatmul => one_operator::<ShapedOp<GroupedMatmul>>(words),
        ProvedOperator::RmsScale => one_operator::<ShapedOp<RmsScale>>(words),
        ProvedOperator::RoutedChoice => one_operator::<RoutedChoice>(words),
        ProvedOperator::RoutedWeights => one_operator::<RoutedWeights>(words),
        ProvedOperator::UnrotatePairs => one_operator::<ShapedOp<UnrotatePairs>>(words),
        ProvedOperator::BlockEntry => one_operator::<ShapedOp<BlockEntry>>(words),
        ProvedOperator::AttendBlocks => one_operator::<ShapedOp<AttendBlocks>>(words),
        ProvedOperator::AttendTakenBlocks => one_operator::<ShapedOp<AttendTakenBlocks>>(words),
        ProvedOperator::LookupBack => one_operator::<ShapedOp<LookupBack>>(words),
        ProvedOperator::LookupInBlock => one_operator::<ShapedOp<LookupInBlock>>(words),
        ProvedOperator::BlockScores => one_operator::<BlockScores>(words),
        ProvedOperator::EntriesOfPart => one_operator::<EntriesOfPart>(words),
        ProvedOperator::ChoiceByScores => one_operator::<ChoiceByScores>(words),
        ProvedOperator::QuantMx => one_operator::<QuantMx>(words),
        ProvedOperator::ExpertsAndProduct => one_operator::<ExpertsAndProduct>(words),
        ProvedOperator::MxCodes => one_operator::<PartOp<MxCodes>>(words),
        ProvedOperator::MxScales => one_operator::<PartOp<MxScales>>(words),
        ProvedOperator::HyperIn => one_operator::<ShapedOp<HyperIn>>(words),
        ProvedOperator::HyperLast => one_operator::<ShapedOp<HyperLast>>(words),
        ProvedOperator::HyperOut => one_operator::<ShapedOp<HyperOut>>(words),
        ProvedOperator::HyperWeights => one_operator::<ShapedOp<HyperWeights>>(words),
    }
}

/// The proved operators, each once.
spec fn all_proved() -> Seq<ProvedOperator> {
    seq![
        ProvedOperator::Add,
        ProvedOperator::Attention,
        ProvedOperator::AttentionScaled,
        ProvedOperator::Concat,
        ProvedOperator::ConvShift,
        ProvedOperator::ConvStep,
        ProvedOperator::FeedToken,
        ProvedOperator::GatedDelta,
        ProvedOperator::GatedDeltaRead,
        ProvedOperator::ExpertChoice,
        ProvedOperator::ExpertProduct,
        ProvedOperator::ExpertSum,
        ProvedOperator::ExpertWeights,
        ProvedOperator::GatedSigmoid,
        ProvedOperator::GatedGelu,
        ProvedOperator::GatedSilu,
        ProvedOperator::Lookup,
        ProvedOperator::LookupRows,
        ProvedOperator::Matmul,
        ProvedOperator::RepeatSlice,
        ProvedOperator::RmsNorm,
        ProvedOperator::RmsNormPlusOne,
        ProvedOperator::Rotate,
        ProvedOperator::RotatePairs,
        ProvedOperator::Sample,
        ProvedOperator::Scale,
        ProvedOperator::Slice,
        ProvedOperator::CutGatedSilu,
        ProvedOperator::GroupedMatmul,
        ProvedOperator::RmsScale,
        ProvedOperator::RoutedChoice,
        ProvedOperator::RoutedWeights,
        ProvedOperator::UnrotatePairs,
        ProvedOperator::BlockEntry,
        ProvedOperator::AttendBlocks,
        ProvedOperator::AttendTakenBlocks,
        ProvedOperator::LookupBack,
        ProvedOperator::LookupInBlock,
        ProvedOperator::BlockScores,
        ProvedOperator::EntriesOfPart,
        ProvedOperator::ChoiceByScores,
        ProvedOperator::QuantMx,
        ProvedOperator::ExpertsAndProduct,
        ProvedOperator::MxCodes,
        ProvedOperator::MxScales,
        ProvedOperator::HyperIn,
        ProvedOperator::HyperLast,
        ProvedOperator::HyperOut,
        ProvedOperator::HyperWeights,
    ]
}

/// The last of the first `n` of them whose id this is; the first of all, if none is.
spec fn named(id: Seq<char>, n: nat) -> ProvedOperator
    decreases n,
{
    if n == 0 {
        ProvedOperator::Add
    } else if all_proved()[n - 1].id() == id {
        all_proved()[n - 1]
    } else {
        named(id, (n - 1) as nat)
    }
}

/// It has that id, where one of them has.
proof fn lemma_named(id: Seq<char>, n: nat, j: int)
    requires
        0 <= j < n <= all_proved().len(),
        all_proved()[j].id() == id,
    ensures
        named(id, n).id() == id,
    decreases n,
{
    if all_proved()[n - 1].id() != id {
        lemma_named(id, (n - 1) as nat, j);
    }
}

/// Each proved operator is one of them.
proof fn lemma_one_of_all(k: ProvedOperator) -> (j: int)
    ensures
        0 <= j < all_proved().len() && all_proved()[j] == k,
{
    match k {
        ProvedOperator::Add => 0,
        ProvedOperator::Attention => 1,
        ProvedOperator::AttentionScaled => 2,
        ProvedOperator::Concat => 3,
        ProvedOperator::ConvShift => 4,
        ProvedOperator::ConvStep => 5,
        ProvedOperator::FeedToken => 6,
        ProvedOperator::GatedDelta => 7,
        ProvedOperator::GatedDeltaRead => 8,
        ProvedOperator::ExpertChoice => 9,
        ProvedOperator::ExpertProduct => 10,
        ProvedOperator::ExpertSum => 11,
        ProvedOperator::ExpertWeights => 12,
        ProvedOperator::GatedSigmoid => 13,
        ProvedOperator::GatedGelu => 14,
        ProvedOperator::GatedSilu => 15,
        ProvedOperator::Lookup => 16,
        ProvedOperator::LookupRows => 17,
        ProvedOperator::Matmul => 18,
        ProvedOperator::RepeatSlice => 19,
        ProvedOperator::RmsNorm => 20,
        ProvedOperator::RmsNormPlusOne => 21,
        ProvedOperator::Rotate => 22,
        ProvedOperator::RotatePairs => 23,
        ProvedOperator::Sample => 24,
        ProvedOperator::Scale => 25,
        ProvedOperator::Slice => 26,
        ProvedOperator::CutGatedSilu => 27,
        ProvedOperator::GroupedMatmul => 28,
        ProvedOperator::RmsScale => 29,
        ProvedOperator::RoutedChoice => 30,
        ProvedOperator::RoutedWeights => 31,
        ProvedOperator::UnrotatePairs => 32,
        ProvedOperator::BlockEntry => 33,
        ProvedOperator::AttendBlocks => 34,
        ProvedOperator::AttendTakenBlocks => 35,
        ProvedOperator::LookupBack => 36,
        ProvedOperator::LookupInBlock => 37,
        ProvedOperator::BlockScores => 38,
        ProvedOperator::EntriesOfPart => 39,
        ProvedOperator::ChoiceByScores => 40,
        ProvedOperator::QuantMx => 41,
        ProvedOperator::ExpertsAndProduct => 42,
        ProvedOperator::MxCodes => 43,
        ProvedOperator::MxScales => 44,
        ProvedOperator::HyperIn => 45,
        ProvedOperator::HyperLast => 46,
        ProvedOperator::HyperOut => 47,
        ProvedOperator::HyperWeights => 48,
    }
}

/// The operators that row `n` of the table names. No two proved operators have one id
/// (`lemma_one_name`), so the last of them that has it is the one.
spec fn of_row(ops: Seq<RegisteredSpecWire>, n: nat) -> OperatorSemantics {
    let k = named(ops[n as int].id@, all_proved().len());
    known_operators(k, attr_words(ops[n as int].attributes@))
}

/// Each row of the table is the operator of its name.
spec fn row_by_row(ops: Seq<RegisteredSpecWire>) -> OperatorSemantics {
    OperatorSemantics {
        exact: |op: OpId, ins: Seq<Seq<Tensor>>| (of_row(ops, op.0).exact)(op, ins),
        rel: |op: OpId, ins: Seq<Seq<Tensor>>, t: Tensor| (of_row(ops, op.0).rel)(op, ins, t),
    }
}

/// The length of an operator's id, and the first two letters behind `coral/`.
spec fn mark(k: ProvedOperator) -> (nat, char, char) {
    match k {
        ProvedOperator::Add => (9, 'a', 'd'),
        ProvedOperator::Attention => (15, 'a', 't'),
        ProvedOperator::AttentionScaled => (22, 'a', 't'),
        ProvedOperator::Concat => (12, 'c', 'o'),
        ProvedOperator::FeedToken => (15, 'f', 'e'),
        ProvedOperator::GatedGelu => (21, 'g', 'a'),
        ProvedOperator::GatedSilu => (16, 'g', 'a'),
        ProvedOperator::Lookup => (12, 'l', 'o'),
        ProvedOperator::LookupRows => (17, 'l', 'o'),
        ProvedOperator::Matmul => (12, 'm', 'a'),
        ProvedOperator::RepeatSlice => (18, 'r', 'e'),
        ProvedOperator::RmsNorm => (14, 'r', 'm'),
        ProvedOperator::RmsNormPlusOne => (23, 'r', 'm'),
        ProvedOperator::Rotate => (12, 'r', 'o'),
        ProvedOperator::RotatePairs => (18, 'r', 'o'),
        ProvedOperator::Sample => (12, 's', 'a'),
        ProvedOperator::Scale => (11, 's', 'c'),
        ProvedOperator::Slice => (11, 's', 'l'),
        ProvedOperator::CutGatedSilu => (20, 'c', 'u'),
        ProvedOperator::GroupedMatmul => (20, 'g', 'r'),
        ProvedOperator::RmsScale => (15, 'r', 'm'),
        ProvedOperator::RoutedChoice => (19, 'r', 'o'),
        ProvedOperator::RoutedWeights => (20, 'r', 'o'),
        ProvedOperator::UnrotatePairs => (20, 'u', 'n'),
        ProvedOperator::BlockEntry => (17, 'b', 'l'),
        ProvedOperator::AttendBlocks => (19, 'a', 't'),
        ProvedOperator::AttendTakenBlocks => (25, 'a', 't'),
        ProvedOperator::LookupBack => (17, 'l', 'o'),
        ProvedOperator::LookupInBlock => (21, 'l', 'o'),
        ProvedOperator::BlockScores => (18, 'b', 'l'),
        ProvedOperator::EntriesOfPart => (21, 'e', 'n'),
        ProvedOperator::ChoiceByScores => (22, 'c', 'h'),
        ProvedOperator::QuantMx => (14, 'q', 'u'),
        ProvedOperator::ExpertsAndProduct => (33, 'r', 'o'),
        ProvedOperator::MxCodes => (14, 'm', 'x'),
        ProvedOperator::MxScales => (15, 'm', 'x'),
        ProvedOperator::HyperIn => (14, 'h', 'y'),
        ProvedOperator::HyperLast => (16, 'h', 'y'),
        ProvedOperator::HyperOut => (15, 'h', 'y'),
        ProvedOperator::HyperWeights => (19, 'h', 'y'),
        ProvedOperator::GatedSigmoid => (19, 'g', 'a'),
        ProvedOperator::ConvShift => (16, 'c', 'o'),
        ProvedOperator::ConvStep => (15, 'c', 'o'),
        ProvedOperator::GatedDelta => (17, 'g', 'a'),
        ProvedOperator::GatedDeltaRead => (22, 'g', 'a'),
        ProvedOperator::ExpertChoice => (19, 'e', 'x'),
        ProvedOperator::ExpertProduct => (20, 'e', 'x'),
        ProvedOperator::ExpertSum => (16, 'e', 'x'),
        ProvedOperator::ExpertWeights => (20, 'e', 'x'),
    }
}

/// The id has that mark.
proof fn lemma_mark(k: ProvedOperator)
    ensures
        k.id().len() == mark(k).0 && k.id()[6] == mark(k).1 && k.id()[7] == mark(k).2,
        // Two that are as long and begin alike.
        k is ExpertProduct ==> k.id()[13] == 'p',
        k is ExpertWeights ==> k.id()[13] == 'w',
        k is LookupRows ==> k.id()[13] == 'r',
        k is LookupBack ==> k.id()[13] == 'b',
{
    reveal(ProvedOperator::id);
    reveal_strlit("coral/add");
    reveal_strlit("coral/attention");
    reveal_strlit("coral/attention-scaled");
    reveal_strlit("coral/concat");
    reveal_strlit("coral/feed-word");
    reveal_strlit("coral/gated-sigmoid");
    reveal_strlit("coral/gated-gelu-tanh");
    reveal_strlit("coral/gated-silu");
    reveal_strlit("coral/lookup");
    reveal_strlit("coral/lookup-rows");
    reveal_strlit("coral/matmul");
    reveal_strlit("coral/repeat-slice");
    reveal_strlit("coral/rms-norm");
    reveal_strlit("coral/rms-norm-plus-one");
    reveal_strlit("coral/conv-shift");
    reveal_strlit("coral/conv-step");
    reveal_strlit("coral/gated-delta");
    reveal_strlit("coral/gated-delta-read");
    reveal_strlit("coral/expert-choice");
    reveal_strlit("coral/expert-product");
    reveal_strlit("coral/expert-sum");
    reveal_strlit("coral/expert-weights");
    reveal_strlit("coral/rotate");
    reveal_strlit("coral/rotate-pairs");
    reveal_strlit("coral/sample");
    reveal_strlit("coral/scale");
    reveal_strlit("coral/slice");
    reveal_strlit("coral/cut-gated-silu");
    reveal_strlit("coral/grouped-matmul");
    reveal_strlit("coral/rms-scale");
    reveal_strlit("coral/routed-choice");
    reveal_strlit("coral/routed-weights");
    reveal_strlit("coral/unrotate-pairs");
    reveal_strlit("coral/block-entry");
    reveal_strlit("coral/attend-blocks");
    reveal_strlit("coral/attend-taken-blocks");
    reveal_strlit("coral/lookup-back");
    reveal_strlit("coral/lookup-in-block");
    reveal_strlit("coral/block-scores");
    reveal_strlit("coral/entries-of-part");
    reveal_strlit("coral/choice-by-scores");
    reveal_strlit("coral/quant-mx");
    reveal_strlit("coral/rounded-experts-and-product");
    reveal_strlit("coral/mx-codes");
    reveal_strlit("coral/mx-scales");
    reveal_strlit("coral/hyper-in");
    reveal_strlit("coral/hyper-last");
    reveal_strlit("coral/hyper-out");
    reveal_strlit("coral/hyper-weights");
    match k {
        ProvedOperator::Add => {
            assert(k.id() == "coral/add"@);
        },
        ProvedOperator::Attention => {
            assert(k.id() == "coral/attention"@);
        },
        ProvedOperator::AttentionScaled => {
            assert(k.id() == "coral/attention-scaled"@);
        },
        ProvedOperator::Concat => {
            assert(k.id() == "coral/concat"@);
        },
        ProvedOperator::FeedToken => {
            assert(k.id() == "coral/feed-word"@);
        },
        ProvedOperator::GatedSigmoid => {
            assert(k.id() == "coral/gated-sigmoid"@);
        },
        ProvedOperator::GatedGelu => {
            assert(k.id() == "coral/gated-gelu-tanh"@);
        },
        ProvedOperator::GatedSilu => {
            assert(k.id() == "coral/gated-silu"@);
        },
        ProvedOperator::Lookup => {
            assert(k.id() == "coral/lookup"@);
        },
        ProvedOperator::LookupRows => {
            assert(k.id() == "coral/lookup-rows"@);
        },
        ProvedOperator::Matmul => {
            assert(k.id() == "coral/matmul"@);
        },
        ProvedOperator::RepeatSlice => {
            assert(k.id() == "coral/repeat-slice"@);
        },
        ProvedOperator::RmsNorm => {
            assert(k.id() == "coral/rms-norm"@);
        },
        ProvedOperator::RmsNormPlusOne => {
            assert(k.id() == "coral/rms-norm-plus-one"@);
        },
        ProvedOperator::ConvShift => {
            assert(k.id() == "coral/conv-shift"@);
        },
        ProvedOperator::ConvStep => {
            assert(k.id() == "coral/conv-step"@);
        },
        ProvedOperator::GatedDelta => {
            assert(k.id() == "coral/gated-delta"@);
        },
        ProvedOperator::GatedDeltaRead => {
            assert(k.id() == "coral/gated-delta-read"@);
        },
        ProvedOperator::ExpertChoice => {
            assert(k.id() == "coral/expert-choice"@);
        },
        ProvedOperator::ExpertProduct => {
            assert(k.id() == "coral/expert-product"@);
        },
        ProvedOperator::ExpertSum => {
            assert(k.id() == "coral/expert-sum"@);
        },
        ProvedOperator::ExpertWeights => {
            assert(k.id() == "coral/expert-weights"@);
        },
        ProvedOperator::Rotate => {
            assert(k.id() == "coral/rotate"@);
        },
        ProvedOperator::RotatePairs => {
            assert(k.id() == "coral/rotate-pairs"@);
        },
        ProvedOperator::Sample => {
            coral_op_dense::sample::lemma_sample_id();
            assert(k.id() == "coral/sample"@);
        },
        ProvedOperator::Scale => {
            assert(k.id() == "coral/scale"@);
        },
        ProvedOperator::Slice => {
            assert(k.id() == "coral/slice"@);
        },
        ProvedOperator::CutGatedSilu => {
            assert(k.id() == "coral/cut-gated-silu"@);
        },
        ProvedOperator::GroupedMatmul => {
            assert(k.id() == "coral/grouped-matmul"@);
        },
        ProvedOperator::RmsScale => {
            assert(k.id() == "coral/rms-scale"@);
        },
        ProvedOperator::RoutedChoice => {
            assert(k.id() == "coral/routed-choice"@);
        },
        ProvedOperator::RoutedWeights => {
            assert(k.id() == "coral/routed-weights"@);
        },
        ProvedOperator::UnrotatePairs => {
            assert(k.id() == "coral/unrotate-pairs"@);
        },
        ProvedOperator::BlockEntry => {
            assert(k.id() == "coral/block-entry"@);
        },
        ProvedOperator::AttendBlocks => {
            assert(k.id() == "coral/attend-blocks"@);
        },
        ProvedOperator::AttendTakenBlocks => {
            assert(k.id() == "coral/attend-taken-blocks"@);
        },
        ProvedOperator::LookupBack => {
            assert(k.id() == "coral/lookup-back"@);
        },
        ProvedOperator::LookupInBlock => {
            assert(k.id() == "coral/lookup-in-block"@);
        },
        ProvedOperator::BlockScores => {
            assert(k.id() == "coral/block-scores"@);
        },
        ProvedOperator::EntriesOfPart => {
            assert(k.id() == "coral/entries-of-part"@);
        },
        ProvedOperator::ChoiceByScores => {
            assert(k.id() == "coral/choice-by-scores"@);
        },
        ProvedOperator::QuantMx => {
            assert(k.id() == "coral/quant-mx"@);
        },
        ProvedOperator::ExpertsAndProduct => {
            assert(k.id() == "coral/rounded-experts-and-product"@);
        },
        ProvedOperator::MxCodes => {
            assert(k.id() == "coral/mx-codes"@);
        },
        ProvedOperator::MxScales => {
            assert(k.id() == "coral/mx-scales"@);
        },
        ProvedOperator::HyperIn => {
            assert(k.id() == "coral/hyper-in"@);
        },
        ProvedOperator::HyperLast => {
            assert(k.id() == "coral/hyper-last"@);
        },
        ProvedOperator::HyperOut => {
            assert(k.id() == "coral/hyper-out"@);
        },
        ProvedOperator::HyperWeights => {
            assert(k.id() == "coral/hyper-weights"@);
        },
    }
}

/// So two known operators have two names.
proof fn lemma_one_name(a: ProvedOperator, b: ProvedOperator)
    requires
        a.id() == b.id(),
    ensures
        a == b,
{
    reveal(ProvedOperator::id);
    lemma_mark(a);
    lemma_mark(b);
}

/// **Those operators are what the table names**, for the plan's own table of the same rows.
proof fn lemma_row_by_row(ops: Seq<RegisteredSpecWire>, table: Seq<RegisteredSpec>)
    requires
        same_rows(ops, table),
    ensures
        reads_operators(row_by_row(ops), table),
{
    reveal(ProvedOperator::stands);
    reveal(ProvedOperator::id);
    reveal(same_rows);
    reveal(reads_operators);
    let p = row_by_row(ops);
    assert forall|k: ProvedOperator, n: int|
        0 <= n < table.len() && table[n].id@ == k.id() implies #[trigger] k.stands(
        p,
        OpId(n as nat),
        attr_words(table[n].attributes@),
    ) by {
        assert(ops[n].id@ == table[n].id@ && ops[n].attributes@ == table[n].attributes@);
        let j = lemma_one_of_all(k);
        lemma_named(ops[n].id@, all_proved().len(), j);
        lemma_one_name(named(ops[n].id@, all_proved().len()), k);
        reveal(stands_for);
    }
}

// verus-lint: allow(bytes): how a reading takes the bytes of a number is the subject here
/// What row `n` takes the bytes of one element for: a whole number as the core reads a word, an f32
/// as its format says, and all others for `float`.
spec fn of_one_element(
    codecs: Seq<RegisteredSpecWire>,
    float: Scalar,
    n: int,
    b: Seq<u8>,
) -> Scalar {
    let id = codecs[n].id@;
    let word = |e: Element| Scalar::Finite(decode_word(word_in(e)->0, b) as real);
    if names_format(id, Element::I32) {
        word(Element::I32)
    } else if names_format(id, Element::U32) {
        word(Element::U32)
    } else if names_format(id, Element::I64) {
        word(Element::I64)
    } else if names_format(id, Element::U8) {
        word(Element::U8)
    } else if names_format(id, Element::F32) {
        field_val(layout_of_float(Element::F32), little_endian(b) as nat)
    } else {
        float
    }
}

// verus-lint: allow(bytes): how a reading takes the bytes of a number is the subject here
/// What a row of a weight's numbers takes a code and a scale for: the product of what the rows of
/// the two elements take them for, and no number where the table lacks one of these.
spec fn of_code_and_scale(codecs: Seq<RegisteredSpecWire>, (a, b): (Seq<u8>, Seq<u8>)) -> Scalar {
    if has_row_of(codecs, Element::F8E4M3Fn) && has_row_of(codecs, Element::F32) {
        scalar_mul(
            of_value(CellReading::Code, a),
            field_val(layout_of_float(Element::F32), little_endian(b) as nat),
        )
    } else {
        Scalar::NonFinite
    }
}

// verus-lint: allow(bytes): how a reading takes the bytes of a number is the subject here
/// What a row whose numbers are made of a whole number's value takes its bytes for, as `r` says.
spec fn of_value(r: CellReading, b: Seq<u8>) -> Scalar {
    r.number(seq![of_pattern(r.cells()[0], little_endian(b))])
}

/// How a row's numbers are made of one value, if they are.
spec fn value_reading(row: RegisteredSpecWire) -> Option<CellReading> {
    let (id, words) = (row.id@, attr_words(row.attributes@));
    if id == "coral/ue8m0"@ {
        Some(CellReading::Power)
    } else if id == "coral/fp8-e4m3"@ {
        Some(CellReading::Code)
    } else if words.len() != 2 || words[0] > words[1] {
        None
    } else if id == "coral/u8-within"@ {
        Some(CellReading::ByteWithin(words[0] as int, words[1] as int))
    } else if id == "coral/i64-within"@ {
        Some(CellReading::Within(words[0] as int, words[1] as int))
    } else {
        None
    }
}

/// Codecs that read so.
spec fn plain_codecs(codecs: Seq<RegisteredSpecWire>, float: Scalar) -> CodecEnv {
    CodecEnv {
        decode: |c: CodecId, lane: int, cells: Seq<Seq<u8>>|
            if is_weight_row(codecs[c.0 as int]) {
                of_code_and_scale(codecs, (cells[0], cells[1]))
            } else {
                match value_reading(codecs[c.0 as int]) {
                    Some(r) => of_value(r, cells[0]),
                    None => of_one_element(codecs, float, c.0 as int, cells[0]),
                }
            },
        float: ISet::empty(),
    }
}

/// The ids of the formats, each of its own length but for three.
proof fn lemma_ids()
    ensures
        "coral/bf16"@.len() == 10 && "coral/f32"@.len() == 9 && "coral/i32"@.len() == 9
            && "coral/u32"@.len() == 9 && "coral/i64"@.len() == 9 && "coral/fp8-e4m3"@.len() == 14,
        "coral/u8"@.len() == 8 && "coral/fp8-e4m3-blk"@.len() == 18 && "coral/ue8m0"@.len() == 11
            && "coral/u8-within"@.len() == 15 && "coral/i64-within"@.len() == 16,
{
    reveal_strlit("coral/bf16");
    reveal_strlit("coral/f32");
    reveal_strlit("coral/i32");
    reveal_strlit("coral/u32");
    reveal_strlit("coral/i64");
    reveal_strlit("coral/u8");
    reveal_strlit("coral/fp8-e4m3");
    reveal_strlit("coral/fp8-e4m3-blk");
    reveal_strlit("coral/ue8m0");
    reveal_strlit("coral/u8-within");
    reveal_strlit("coral/i64-within");
}

/// A row whose numbers are made of a value has one reading, that one.
proof fn lemma_one_value_reading(row: RegisteredSpecWire, r: CellReading)
    requires
        is_value_row(row, r),
    ensures
        value_reading(row) == Some(r) && !is_weight_row(row),
{
    lemma_ids();
}

/// **What they take a row's bytes for**, a kind of rows each: whoever speaks of them uses these
/// three, and not how a row is looked up. First a row whose numbers are made of a value.
// verus-lint: allow(bytes): how a reading takes the bytes of a number is the subject here
proof fn lemma_value_of_row(
    codecs: Seq<RegisteredSpecWire>,
    float: Scalar,
    n: int,
    r: CellReading,
    b: Seq<u8>,
)
    requires
        0 <= n < codecs.len() && is_value_row(codecs[n], r),
    ensures
        (plain_codecs(codecs, float).decode)(CodecId(n as nat), 0, seq![b]) == of_value(r, b),
{
    lemma_one_value_reading(codecs[n], r);
    assert(seq![b][0] == b);
}

/// Then a weight's row.
// verus-lint: allow(bytes): how a reading takes the bytes of a number is the subject here
proof fn lemma_weight_of_row(
    codecs: Seq<RegisteredSpecWire>,
    float: Scalar,
    n: int,
    (a, b): (Seq<u8>, Seq<u8>),
)
    requires
        0 <= n < codecs.len() && is_weight_row(codecs[n]),
    ensures
        (plain_codecs(codecs, float).decode)(CodecId(n as nat), 0, seq![a, b]) == of_code_and_scale(
            codecs,
            (a, b),
        ),
{
    assert(seq![a, b][0] == a && seq![a, b][1] == b);
}

/// And one of an element's own numbers.
// verus-lint: allow(bytes): how a reading takes the bytes of a number is the subject here
proof fn lemma_element_of_row(
    codecs: Seq<RegisteredSpecWire>,
    float: Scalar,
    (n, e): (int, Element),
    cells: Seq<Seq<u8>>,
)
    requires
        0 <= n < codecs.len() && names_format(codecs[n].id@, e) && !(e is F8E4M3Fn),
    ensures
        (plain_codecs(codecs, float).decode)(CodecId(n as nat), 0, cells) == (match word_in(e) {
            Some(k) => Scalar::Finite(decode_word(k, cells[0]) as real),
            None => if e is F32 {
                field_val(layout_of_float(Element::F32), little_endian(cells[0]) as nat)
            } else {
                float
            },
        }),
{
    lemma_ids();
    assert(value_reading(codecs[n]) is None && !is_weight_row(codecs[n]));
    assert forall|f: Element| #[trigger] names_format(codecs[n].id@, f) implies f == e by {
        lemma_one_format(codecs[n].id@, f, e);
    }
    let id = codecs[n].id@;
    assert(names_format(id, Element::I32) == (e is I32) && names_format(id, Element::U32) == (
    e is U32));
    assert(names_format(id, Element::I64) == (e is I64) && names_format(id, Element::F32) == (
    e is F32));
}

/// **They give a weight in codes the product of its code and its scale**, each as they read it, and
/// every other made number as its reading says.
proof fn lemma_made_rows_read_plainly(
    codecs: Seq<RegisteredSpecWire>,
    float: Scalar,
    rd: ByteReading,
)
    requires
        one_row_each(codecs) && rd.codecs == plain_codecs(codecs, float),
        rd.codec == (|e: Element| row_of_format(codecs, e)),
    ensures
        forall|n: int, r: CellReading|
            0 <= n < codecs.len() && #[trigger] is_value_row(codecs[n], r) ==> reads_by(
                rd,
                CodecId(n as nat),
                r,
            ),
        has_row_of(codecs, Element::F8E4M3Fn) && has_row_of(codecs, Element::F32) ==> forall|n: int|

            0 <= n < codecs.len() && #[trigger] is_weight_row(codecs[n]) ==> reads_by(
                rd,
                CodecId(n as nat),
                CellReading::Weighed,
            ),
{
    assert forall|n: int, r: CellReading|
        0 <= n < codecs.len() && #[trigger] is_value_row(codecs[n], r) implies reads_by(
        rd,
        CodecId(n as nat),
        r,
    ) by {
        reveal(reads_by);
        assert(r.cells().len() == 1 && !float_format(r.cells()[0]));
        assert forall|bytes: Seq<Seq<u8>>| bytes.len() == r.cells().len() implies #[trigger] (
        rd.codecs.decode)(CodecId(n as nat), 0, bytes) == r.number(
            Seq::new(r.cells().len(), |k: int| element_of(rd, r.cells()[k], bytes[k])),
        ) by {
            lemma_value_of_row(codecs, float, n, r, bytes[0]);
            assert(bytes =~= seq![bytes[0]]);
        }
    }
    if has_row_of(codecs, Element::F8E4M3Fn) && has_row_of(codecs, Element::F32) {
        assert forall|n: int|
            0 <= n < codecs.len() && #[trigger] is_weight_row(codecs[n]) implies reads_by(
            rd,
            CodecId(n as nat),
            CellReading::Weighed,
        ) by {
            lemma_weight_reads_plainly(codecs, float, rd, n);
        }
    }
}

/// A weight's row.
proof fn lemma_weight_reads_plainly(
    codecs: Seq<RegisteredSpecWire>,
    float: Scalar,
    rd: ByteReading,
    n: int,
)
    requires
        one_row_each(codecs) && rd.codecs == plain_codecs(codecs, float),
        rd.codec == (|e: Element| row_of_format(codecs, e)),
        has_row_of(codecs, Element::F8E4M3Fn) && has_row_of(codecs, Element::F32),
        0 <= n < codecs.len() && is_weight_row(codecs[n]),
    ensures
        reads_by(rd, CodecId(n as nat), CellReading::Weighed),
{
    let (code, scale) = (Element::F8E4M3Fn, Element::F32);
    assert(has_row_of(codecs, code) && has_row_of(codecs, scale));
    let (r, c) = (CellReading::Weighed, CodecId(n as nat));
    reveal(has_row_of);
    let x = choose|x: int| 0 <= x < codecs.len() && #[trigger] names_format(codecs[x].id@, code);
    let y = choose|y: int| 0 <= y < codecs.len() && #[trigger] names_format(codecs[y].id@, scale);
    lemma_row_of_format(codecs, x, code);
    lemma_row_of_format(codecs, y, scale);
    assert(is_value_row(codecs[x], CellReading::Code));
    reveal(reads_by);
    assert forall|bytes: Seq<Seq<u8>>| bytes.len() == r.cells().len() implies #[trigger] (
    rd.codecs.decode)(c, 0, bytes) == r.number(
        Seq::new(r.cells().len(), |k: int| element_of(rd, r.cells()[k], bytes[k])),
    ) by {
        let (a, b) = (bytes[0], bytes[1]);
        assert(bytes =~= seq![a, b] && seq![b][0] == b);
        lemma_weight_of_row(codecs, float, n, (a, b));
        lemma_value_of_row(codecs, float, x, CellReading::Code, a);
        lemma_element_of_row(codecs, float, (y, scale), seq![b]);
    }
}

/// An id names one format.
proof fn lemma_one_format(id: Seq<char>, a: Element, b: Element)
    requires
        names_format(id, a) && names_format(id, b),
    ensures
        a == b,
{
    reveal_strlit("coral/bf16");
    reveal_strlit("coral/f32");
    reveal_strlit("coral/i32");
    reveal_strlit("coral/u32");
    reveal_strlit("coral/i64");
    reveal_strlit("coral/u8");
    reveal_strlit("coral/fp8-e4m3");
    assert("coral/fp8-e4m3"@.len() == 14);
    assert("coral/bf16"@.len() == 10 && "coral/f32"@.len() == 9 && "coral/i32"@.len() == 9
        && "coral/u32"@.len() == 9 && "coral/i64"@.len() == 9 && "coral/u8"@.len() == 8);
    assert("coral/f32"@[6] == 'f' && "coral/i32"@[6] == 'i' && "coral/u32"@[6] == 'u'
        && "coral/i64"@[6] == 'i');
    assert("coral/i32"@[7] == '3' && "coral/i64"@[7] == '6');
}

/// **The conditions can hold together**, whatever the two tables and the module's calls are, if the
/// codecs have one row a format, which the check asks; that of a module that draws tokens too, if
/// one of the rows is f32's, which it asks as well. So the lines on rows whose numbers are made of
/// an element hold beside the others, for a table with every one of them.
pub proof fn lemma_the_conditions_can_hold(
    m: Module,
    ops: Seq<RegisteredSpecWire>,
    codecs: Seq<RegisteredSpecWire>,
) -> (r: (Sem, ByteReading))
    requires
        one_row_each(codecs),
    ensures
        reads_the_tables(r.0, r.1, ops, codecs) && calls_keep(m, r.1),
        has_row_of(codecs, Element::F32) ==> f32_is_its_format(r.1),
{
    lemma_they_hold_with(m, ops, codecs, Scalar::NonFinite)
}

/// They hold with a reading that takes the bytes of every bf16 for `float`, and those of an f32 for
/// what its format says.
proof fn lemma_they_hold_with(
    m: Module,
    ops: Seq<RegisteredSpecWire>,
    codecs: Seq<RegisteredSpecWire>,
    float: Scalar,
) -> (r: (Sem, ByteReading))
    requires
        one_row_each(codecs),
    ensures
        reads_the_tables(r.0, r.1, ops, codecs) && calls_keep(m, r.1),
        has_row_of(codecs, Element::F32) ==> f32_is_its_format(r.1),
        r.1.codecs == plain_codecs(codecs, float),
        r.1.codec == (|e: Element| row_of_format(codecs, e)),
{
    reveal(reads_the_tables);
    let sem = Sem { policy: row_by_row(ops), codecs: plain_codecs(codecs, float) };
    let bare = ByteReading {
        codecs: sem.codecs,
        codec: |e: Element| row_of_format(codecs, e),
        kernels: arbitrary(),
    };
    let rd = ByteReading { kernels: known_kernels(decoded_by(bare)), ..bare };
    assert(decoded_by(rd) =~= decoded_by(bare));
    lemma_every_call_keeps(rd);
    lemma_a_modules_calls_keep(m, rd);
    assert forall|table: Seq<RegisteredSpec>| #[trigger]
        same_rows(ops, table) implies reads_operators(sem.policy, table) by {
        lemma_row_by_row(ops, table);
    }
    assert(reads_codecs(rd, codecs)) by {
        reveal(reads_codecs);
        lemma_made_rows_read_plainly(codecs, float, rd);
        assert forall|n: int, e: Element|
            0 <= n < codecs.len() && #[trigger] names_format(codecs[n].id@, e) implies {
            &&& (rd.codec)(e) == CodecId(n as nat)
            &&& word_in(e) matches Some(k) ==> decodes_word(rd.codecs, CodecId(n as nat), k)
        } by {
            lemma_row_of_format(codecs, n, e);
            if word_in(e) is Some {
                let (c, k) = (CodecId(n as nat), word_in(e)->0);
                reveal(decodes_word);
                assert forall|b: Seq<u8>| b.len() == word_width(k) implies #[trigger] (
                rd.codecs.decode)(c, 0, seq![b]) == Scalar::Finite(decode_word(k, b) as real) by {
                    lemma_element_of_row(codecs, float, (n, e), seq![b]);
                    assert(seq![b][0] == b);
                }
            }
        }
    }
    if has_row_of(codecs, Element::F32) {
        reveal(has_row_of);
        let n = choose|n: int|
            0 <= n < codecs.len() && #[trigger] names_format(codecs[n].id@, Element::F32);
        lemma_row_of_format(codecs, n, Element::F32);
        assert(f32_is_its_format(rd)) by {
            reveal(decodes_float);
            assert forall|b: Seq<u8>| b.len() == 4 implies #[trigger] (rd.codecs.decode)(
                CodecId(n as nat),
                0,
                seq![b],
            ) == field_val(layout_of_float(Element::F32), little_endian(b) as nat) by {
                lemma_element_of_row(codecs, float, (n, Element::F32), seq![b]);
                assert(seq![b][0] == b);
            }
        }
    }
    (sem, rd)
}

// verus-lint: allow(bytes): how a reading takes the bytes of a number is the subject here
/// **A reading that takes a made number for another than its row says fails the condition**,
/// whatever the other number is and however it came about: another scale read, or the scale read as
/// something else, or a byte taken for a number outside the row's bounds.
proof fn another_number_fails_the_condition(
    rd: ByteReading,
    codecs: Seq<RegisteredSpecWire>,
    n: int,
    r: CellReading,
    bytes: Seq<Seq<u8>>,
)
    requires
        0 <= n < codecs.len(),
        is_value_row(codecs[n], r) || (r is Weighed && is_weight_row(codecs[n]) && has_row_of(
            codecs,
            Element::F8E4M3Fn,
        ) && has_row_of(codecs, Element::F32)),
        bytes.len() == r.cells().len(),
        forall|k: int| 0 <= k < bytes.len() ==> (#[trigger] bytes[k]).len() == width(r.cells()[k]),
        (rd.codecs.decode)(CodecId(n as nat), 0, bytes) != r.number(
            Seq::new(r.cells().len(), |k: int| element_of(rd, r.cells()[k], bytes[k])),
        ),
    ensures
        !reads_codecs(rd, codecs),
{
    if reads_codecs(rd, codecs) {
        lemma_made_row(rd, codecs, n, r);
        reveal(reads_by);
    }
}

/// What the reading takes the bytes of a bf16 for.
// verus-lint: allow(bytes): how a reading takes the bytes of a number is the subject here
spec fn as_bf16(rd: ByteReading, bytes: Seq<u8>) -> Scalar {
    (rd.codecs.decode)((rd.codec)(Element::Bf16), 0, seq![bytes])
}

/// **The conditions of the promise do not say which number the bytes of a bf16 are**: there are two
/// readings that take the same bytes for two things, and a right module meets its contract by both.
/// Whoever adds to `reads_the_tables` or to [`module_is_right`] that bf16 is read as its format is
/// makes this false.
proof fn lemma_bf16_is_left_open(
    m: Module,
    c: ContractWire,
    ops: Seq<RegisteredSpecWire>,
    codecs: Seq<RegisteredSpecWire>,
    n: int,
    bytes: Seq<u8>,
) -> (r: ((Sem, ByteReading), (Sem, ByteReading)))
    requires
        one_row_each(codecs),
        0 <= n < codecs.len() && codecs[n].id@ == "coral/bf16"@,
        draws_tokens(m) ==> has_row_of(codecs, Element::F32),
    ensures
        reads_the_tables(r.0.0, r.0.1, ops, codecs) && calls_keep(m, r.0.1),
        reads_the_tables(r.1.0, r.1.1, ops, codecs) && calls_keep(m, r.1.1),
        as_bf16(r.0.1, bytes) != as_bf16(r.1.1, bytes),
        module_is_right(m, c, ops, codecs) ==> {
            let (p, k) = (m.program(), read_contract(c));
            meets_unit(p, k, r.0.0, r.0.1, ops) && meets_unit(p, k, r.1.0, r.1.1, ops)
        },
{
    let id = codecs[n].id@;
    assert(names_format(id, Element::Bf16));
    lemma_row_of_format(codecs, n, Element::Bf16);
    let one = lemma_they_hold_with(m, ops, codecs, Scalar::NonFinite);
    let two = lemma_they_hold_with(m, ops, codecs, Scalar::Finite(0real));
    lemma_element_of_row(codecs, Scalar::NonFinite, (n, Element::Bf16), seq![bytes]);
    lemma_element_of_row(codecs, Scalar::Finite(0real), (n, Element::Bf16), seq![bytes]);
    assert(as_bf16(one.1, bytes) == Scalar::NonFinite);
    assert(as_bf16(two.1, bytes) == Scalar::Finite(0real));
    reveal(module_is_right);
    (one, two)
}

} // verus!
