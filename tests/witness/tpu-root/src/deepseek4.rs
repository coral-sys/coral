//! **The operators of DeepSeek-V4's root on a mesh** (`V4MeshOperators`): in each plan that its
//! start took, a row with the id of an operator that the check of a text knows is that operator
//! (`lemma_deepseek4_table_read`), and so what the check took for granted of the plan's tables
//! holds (`lemma_deepseek4_tables_are_read`). Of the operators that the check knows V4's list has
//! some; each of the others is named here, and the list has not its name, so no row has it
//! (`lemma_not_held` of the emitter's proofs).
//!
//! A new operator of the check is one line here: among those that the list has, or with its id
//! among those that it has not.
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_texts::{
    expert_list::lemma_served_expert_tables, whole_plan::tables_are_read,
};
#[cfg(verus_keep_ghost)]
use coral_format_tensor::lists::{DenseCodecs, WithFp4ExpertCodecs};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::{
    data::{GraphData, RegisteredSpec},
    plugin::{op::PlaceIn, specs::op_specs_ok},
};
#[cfg(verus_keep_ghost)]
use coral_lowering_stablehlo::{
    meaning::KernelResults,
    proofs::{
        not_held::{lemma_not_held, name_mark, Marked},
        operators::*,
        table_reads::has_one_row_of_each,
    },
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    activation::GatedSilu,
    attention::Attend,
    attention_scaled::AttendScaled,
    choice_by_scores::{BlockScores, ChoiceByScores, EntriesOfPart},
    copy::{Concat, Lookup, RepeatSlice, Slice},
    experts::{
        choice::ExpertChoice, product::ExpertProduct, sum::ExpertSum, weights::ExpertWeights,
    },
    feed_token::FeedToken,
    gate::GatedSigmoid,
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
use coral_op_hyper_connections::mixing::{HyperIn, HyperLast, HyperOut, HyperWeights};
#[cfg(verus_keep_ghost)]
use coral_op_quant::{
    experts_and_product::ExpertsAndProduct,
    mx::QuantMx,
    mx_parts::{MxCodes, MxScales, PartOp},
};
#[cfg(verus_keep_ghost)]
use coral_op_shaped::{cut_gated_silu::CutGatedSilu, rms_scale::RmsScale, shaped::ShapedOp};
#[cfg(verus_keep_ghost)]
use coral_op_sparse_attention::{
    attend::{AttendBlocks, GroupedMatmul, UnrotatePairs},
    entry::{BlockEntry, LookupBack, LookupInBlock},
    taken::AttendTakenBlocks,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::data::DeploymentWire;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::{from_wire::plan_is, verify::library_facts, ServedLibrary};
#[cfg(verus_keep_ghost)]
use coral_rewrite_deepseek4::lists::{V4MeshHeld, V4MeshOperators};
#[cfg(verus_keep_ghost)]
use coral_spec::{
    execution::plan_verifier::env_matches,
    model::eval::{OperatorSemantics, Sem},
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the list has
/// Those that the dense list has too.
proof fn lemma_plain_rows(p: OperatorSemantics, ops: Seq<RegisteredSpec>)
    requires
        policy_of_table::<V4MeshOperators>(p, ops),
    ensures
        rows_are::<Add>(p, ops),
        rows_are::<Concat>(p, ops),
        rows_are::<FeedToken>(p, ops),
        rows_are::<Lookup>(p, ops),
        rows_are::<Matmul>(p, ops),
        rows_are::<RepeatSlice>(p, ops),
        rows_are::<RmsNorm>(p, ops),
        rows_are::<RotatePairs>(p, ops),
        rows_are::<Sample>(p, ops),
        rows_are::<Slice>(p, ops),
{
    lemma_rows_are::<V4MeshOperators, Add, PlaceIn<V4MeshHeld, Add>>(ops);
    lemma_rows_are::<V4MeshOperators, Concat, PlaceIn<V4MeshHeld, Concat>>(ops);
    lemma_rows_are::<V4MeshOperators, FeedToken, PlaceIn<V4MeshHeld, FeedToken>>(ops);
    lemma_rows_are::<V4MeshOperators, Lookup, PlaceIn<V4MeshHeld, Lookup>>(ops);
    lemma_rows_are::<V4MeshOperators, Matmul, PlaceIn<V4MeshHeld, Matmul>>(ops);
    lemma_rows_are::<V4MeshOperators, RepeatSlice, PlaceIn<V4MeshHeld, RepeatSlice>>(ops);
    lemma_rows_are::<V4MeshOperators, RmsNorm, PlaceIn<V4MeshHeld, RmsNorm>>(ops);
    lemma_rows_are::<V4MeshOperators, RotatePairs, PlaceIn<V4MeshHeld, RotatePairs>>(ops);
    lemma_rows_are::<V4MeshOperators, Sample, PlaceIn<V4MeshHeld, Sample>>(ops);
    lemma_rows_are::<V4MeshOperators, Slice, PlaceIn<V4MeshHeld, Slice>>(ops);
}

/// And all those that it has not: they are V4's own.
proof fn lemma_own_rows(p: OperatorSemantics, ops: Seq<RegisteredSpec>)
    requires
        policy_of_table::<V4MeshOperators>(p, ops),
    ensures
        others_are(p, ops),
{
    reveal(others_are);
    lemma_rows_are::<
        V4MeshOperators,
        ShapedOp<CutGatedSilu>,
        PlaceIn<V4MeshHeld, ShapedOp<CutGatedSilu>>,
    >(ops);
    lemma_rows_are::<
        V4MeshOperators,
        ShapedOp<GroupedMatmul>,
        PlaceIn<V4MeshHeld, ShapedOp<GroupedMatmul>>,
    >(ops);
    lemma_rows_are::<V4MeshOperators, ShapedOp<RmsScale>, PlaceIn<V4MeshHeld, ShapedOp<RmsScale>>>(
        ops,
    );
    lemma_rows_are::<V4MeshOperators, RoutedChoice, PlaceIn<V4MeshHeld, RoutedChoice>>(ops);
    lemma_rows_are::<V4MeshOperators, RoutedWeights, PlaceIn<V4MeshHeld, RoutedWeights>>(ops);
    lemma_rows_are::<
        V4MeshOperators,
        ShapedOp<UnrotatePairs>,
        PlaceIn<V4MeshHeld, ShapedOp<UnrotatePairs>>,
    >(ops);
    lemma_rows_are::<
        V4MeshOperators,
        ShapedOp<BlockEntry>,
        PlaceIn<V4MeshHeld, ShapedOp<BlockEntry>>,
    >(ops);
    lemma_rows_are::<
        V4MeshOperators,
        ShapedOp<AttendBlocks>,
        PlaceIn<V4MeshHeld, ShapedOp<AttendBlocks>>,
    >(ops);
    lemma_rows_are::<
        V4MeshOperators,
        ShapedOp<AttendTakenBlocks>,
        PlaceIn<V4MeshHeld, ShapedOp<AttendTakenBlocks>>,
    >(ops);
    lemma_rows_are::<
        V4MeshOperators,
        ShapedOp<LookupBack>,
        PlaceIn<V4MeshHeld, ShapedOp<LookupBack>>,
    >(ops);
    lemma_rows_are::<
        V4MeshOperators,
        ShapedOp<LookupInBlock>,
        PlaceIn<V4MeshHeld, ShapedOp<LookupInBlock>>,
    >(ops);
    lemma_rows_are::<V4MeshOperators, BlockScores, PlaceIn<V4MeshHeld, BlockScores>>(ops);
    lemma_rows_are::<V4MeshOperators, EntriesOfPart, PlaceIn<V4MeshHeld, EntriesOfPart>>(ops);
    lemma_rows_are::<V4MeshOperators, ChoiceByScores, PlaceIn<V4MeshHeld, ChoiceByScores>>(ops);
    lemma_rows_are::<V4MeshOperators, QuantMx, PlaceIn<V4MeshHeld, QuantMx>>(ops);
    lemma_rows_are::<V4MeshOperators, ExpertsAndProduct, PlaceIn<V4MeshHeld, ExpertsAndProduct>>(
        ops,
    );
    lemma_rows_are::<V4MeshOperators, PartOp<MxCodes>, PlaceIn<V4MeshHeld, PartOp<MxCodes>>>(ops);
    lemma_rows_are::<V4MeshOperators, PartOp<MxScales>, PlaceIn<V4MeshHeld, PartOp<MxScales>>>(ops);
    lemma_rows_are::<V4MeshOperators, ShapedOp<HyperIn>, PlaceIn<V4MeshHeld, ShapedOp<HyperIn>>>(
        ops,
    );
    lemma_rows_are::<
        V4MeshOperators,
        ShapedOp<HyperLast>,
        PlaceIn<V4MeshHeld, ShapedOp<HyperLast>>,
    >(ops);
    lemma_rows_are::<V4MeshOperators, ShapedOp<HyperOut>, PlaceIn<V4MeshHeld, ShapedOp<HyperOut>>>(
        ops,
    );
    lemma_rows_are::<
        V4MeshOperators,
        ShapedOp<HyperWeights>,
        PlaceIn<V4MeshHeld, ShapedOp<HyperWeights>>,
    >(ops);
}

// ---------------------------------------------------------------- What it has not
/// The list has no name with a mark that is none of its names'.
proof fn lemma_list_lacks(mark: (nat, char, char))
    requires
        mark != (11, 'i', 'u'),
        mark != (12, 'w', 'h'),
        mark != (12, 'l', 'u'),
        mark != (12, 'm', 'u'),
        mark != (9, 'a', 'd'),
        mark != (14, 'r', 'r'),
        mark != (18, 'r', 'c'),
        mark != (12, 'c', 'a'),
        mark != (18, 'r', 'r'),
        mark != (12, 's', 'l'),
        mark != (19, 'h', 't'),
        mark != (16, 'h', 's'),
        mark != (14, 'h', 'i'),
        mark != (15, 'h', 'u'),
        mark != (15, 'r', 'l'),
        mark != (17, 'b', 'r'),
        mark != (21, 'l', 'c'),
        mark != (17, 'l', 'c'),
        mark != (19, 'a', 'k'),
        mark != (25, 'a', 'k'),
        mark != (20, 'u', 'r'),
        mark != (20, 'g', 'u'),
        mark != (19, 'r', 'c'),
        mark != (20, 'r', 't'),
        mark != (18, 'b', 'e'),
        mark != (22, 'c', 'e'),
        mark != (20, 'c', 'l'),
        mark != (14, 'q', 'm'),
        mark != (14, 'm', 'e'),
        mark != (15, 'm', 'e'),
        mark != (33, 'r', 'c'),
        mark != (15, 'f', 'r'),
        mark != (11, 's', 'c'),
        mark != (19, 's', 'c'),
        mark != (15, 'f', 'e'),
        mark != (16, 'f', 'e'),
        mark != (21, 'r', 't'),
        mark != (21, 'e', 'r'),
        mark != (20, 's', 'a'),
    ensures
        V4MeshOperators::lacks(mark),
{
    reveal_strlit("coral/input");
    reveal_strlit("coral/weight");
    reveal_strlit("coral/lookup");
    reveal_strlit("coral/matmul");
    reveal_strlit("coral/add");
    reveal_strlit("coral/rms-norm");
    reveal_strlit("coral/repeat-slice");
    reveal_strlit("coral/concat");
    reveal_strlit("coral/rotate-pairs");
    reveal_strlit("coral/sample");
    reveal_strlit("coral/hyper-weights");
    reveal_strlit("coral/hyper-last");
    reveal_strlit("coral/hyper-in");
    reveal_strlit("coral/hyper-out");
    reveal_strlit("coral/rms-scale");
    reveal_strlit("coral/block-entry");
    reveal_strlit("coral/lookup-in-block");
    reveal_strlit("coral/lookup-back");
    reveal_strlit("coral/attend-blocks");
    reveal_strlit("coral/attend-taken-blocks");
    reveal_strlit("coral/unrotate-pairs");
    reveal_strlit("coral/grouped-matmul");
    reveal_strlit("coral/routed-choice");
    reveal_strlit("coral/routed-weights");
    reveal_strlit("coral/block-scores");
    reveal_strlit("coral/choice-by-scores");
    reveal_strlit("coral/cut-gated-silu");
    reveal_strlit("coral/quant-mx");
    reveal_strlit("coral/mx-codes");
    reveal_strlit("coral/mx-scales");
    reveal_strlit("coral/rounded-experts-and-product");
    reveal_strlit("coral/feed-word");
    reveal_strlit("coral/slice");
    reveal_strlit("coral/section-slice");
    reveal_strlit("coral/fp4-tiles");
    reveal_strlit("coral/fp4-scales");
    reveal_strlit("coral/rounded-experts");
    reveal_strlit("coral/entries-of-part");
    reveal_strlit("coral/section-concat");
    coral_op_dense::sample::lemma_sample_id();
}

/// No row is one of the operators that only other models have.
proof fn lemma_no_row_is_anothers(p: OperatorSemantics, ops: Seq<RegisteredSpec>, g: GraphData)
    requires
        op_specs_ok::<V4MeshOperators>(ops, g),
    ensures
        rows_are::<Attend>(p, ops),
        rows_are::<AttendScaled>(p, ops),
        rows_are::<ConvShift>(p, ops),
        rows_are::<ConvStep>(p, ops),
        rows_are::<GatedDelta>(p, ops),
        rows_are::<GatedDeltaRead>(p, ops),
        rows_are::<ExpertChoice>(p, ops),
        rows_are::<ExpertProduct>(p, ops),
        rows_are::<ExpertSum>(p, ops),
        rows_are::<ExpertWeights>(p, ops),
        rows_are::<GatedSigmoid>(p, ops),
        rows_are::<GatedGeluTanh>(p, ops),
        rows_are::<GatedSilu>(p, ops),
        rows_are::<LookupRows>(p, ops),
        rows_are::<RmsNormPlusOne>(p, ops),
        rows_are::<Rotate>(p, ops),
        rows_are::<Scale>(p, ops),
{
    reveal_strlit("coral/attention");
    lemma_list_lacks(name_mark("coral/attention"@));
    lemma_not_held::<V4MeshOperators, Attend>(p, ops, g);
    reveal_strlit("coral/attention-scaled");
    lemma_list_lacks(name_mark("coral/attention-scaled"@));
    lemma_not_held::<V4MeshOperators, AttendScaled>(p, ops, g);
    reveal_strlit("coral/conv-shift");
    lemma_list_lacks(name_mark("coral/conv-shift"@));
    lemma_not_held::<V4MeshOperators, ConvShift>(p, ops, g);
    reveal_strlit("coral/conv-step");
    lemma_list_lacks(name_mark("coral/conv-step"@));
    lemma_not_held::<V4MeshOperators, ConvStep>(p, ops, g);
    reveal_strlit("coral/gated-delta");
    lemma_list_lacks(name_mark("coral/gated-delta"@));
    lemma_not_held::<V4MeshOperators, GatedDelta>(p, ops, g);
    reveal_strlit("coral/gated-delta-read");
    lemma_list_lacks(name_mark("coral/gated-delta-read"@));
    lemma_not_held::<V4MeshOperators, GatedDeltaRead>(p, ops, g);
    reveal_strlit("coral/expert-choice");
    lemma_list_lacks(name_mark("coral/expert-choice"@));
    lemma_not_held::<V4MeshOperators, ExpertChoice>(p, ops, g);
    reveal_strlit("coral/expert-product");
    lemma_list_lacks(name_mark("coral/expert-product"@));
    lemma_not_held::<V4MeshOperators, ExpertProduct>(p, ops, g);
    reveal_strlit("coral/expert-sum");
    lemma_list_lacks(name_mark("coral/expert-sum"@));
    lemma_not_held::<V4MeshOperators, ExpertSum>(p, ops, g);
    reveal_strlit("coral/expert-weights");
    lemma_list_lacks(name_mark("coral/expert-weights"@));
    lemma_not_held::<V4MeshOperators, ExpertWeights>(p, ops, g);
    reveal_strlit("coral/gated-sigmoid");
    lemma_list_lacks(name_mark("coral/gated-sigmoid"@));
    lemma_not_held::<V4MeshOperators, GatedSigmoid>(p, ops, g);
    reveal_strlit("coral/gated-gelu-tanh");
    lemma_list_lacks(name_mark("coral/gated-gelu-tanh"@));
    lemma_not_held::<V4MeshOperators, GatedGeluTanh>(p, ops, g);
    reveal_strlit("coral/gated-silu");
    lemma_list_lacks(name_mark("coral/gated-silu"@));
    lemma_not_held::<V4MeshOperators, GatedSilu>(p, ops, g);
    reveal_strlit("coral/lookup-rows");
    lemma_list_lacks(name_mark("coral/lookup-rows"@));
    lemma_not_held::<V4MeshOperators, LookupRows>(p, ops, g);
    reveal_strlit("coral/rms-norm-plus-one");
    lemma_list_lacks(name_mark("coral/rms-norm-plus-one"@));
    lemma_not_held::<V4MeshOperators, RmsNormPlusOne>(p, ops, g);
    reveal_strlit("coral/rotate");
    lemma_list_lacks(name_mark("coral/rotate"@));
    lemma_not_held::<V4MeshOperators, Rotate>(p, ops, g);
    reveal_strlit("coral/scale");
    lemma_list_lacks(name_mark("coral/scale"@));
    lemma_not_held::<V4MeshOperators, Scale>(p, ops, g);
}

// ---------------------------------------------------------------- The plan's tables
/// **Each row of a known operator is that operator**, in a table that the plan's verifier took over
/// this list.
pub proof fn lemma_deepseek4_table_read(
    p: OperatorSemantics,
    ops: Seq<RegisteredSpec>,
    g: GraphData,
)
    requires
        policy_of_table::<V4MeshOperators>(p, ops) && op_specs_ok::<V4MeshOperators>(ops, g),
    ensures
        reads_operators(p, ops),
{
    lemma_plain_rows(p, ops);
    lemma_own_rows(p, ops);
    lemma_no_row_is_anothers(p, ops, g);
    reveal(others_are);
    reveal(rows_are);
    reveal(ProvedOperator::id);
    reveal(ProvedOperator::stands);
    reveal(reads_operators);
}

/// **What the check took for granted of the plan's tables holds** of every plan that a server of
/// DeepSeek-V4 said yes to.
pub proof fn lemma_deepseek4_tables_are_read<
    L: ServedLibrary<Ops = V4MeshOperators, Codecs = WithFp4ExpertCodecs<DenseCodecs>>,
>(w: DeploymentWire, d: DeploymentData, sem: Sem, kernels: KernelResults)
    requires
        plan_is(w, d) && library_facts::<L>(d) && env_matches(L::env(d), sem),
    ensures
        tables_are_read(w, sem, kernels),
{
    if has_one_row_of_each(w.policy.codecs@) {
        lemma_policy_of_table::<L>(d);
        lemma_deepseek4_table_read(L::env(d).policy, d.policy.ops@, d.reference_graph);
        lemma_served_expert_tables::<L>(w, d, sem, kernels);
    }
}

} // verus!
