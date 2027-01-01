//! **The operator that a row of the plan's table names is the one whose lowering was proved.** A
//! contract names an operator by its number in that table. The row there has an id, `coral/matmul`,
//! and words. A lemma about a text speaks of the operator by its type, `Matmul`.
//!
//! What a row means is the plan's own word for it (`operator_semantics_of`): the first entry of the
//! linked list that has the row's id, at the row's words. So one lemma is enough for all operators
//! (`lemma_rows_are`): where the list holds `A`, and no two entries have one id, each row with
//! `A`'s id is `A`. That no two have one is what the plan's verifier asks of its library first
//! (`check_ids`), and it is needed: of two entries with one id the later one is never meant.
//!
//! **Which policy that is** is said by `policy_of_table`: the one that the server's own list makes
//! of the deployment's own table. The plan's verifier gives it (`lemma_policy_of_table`).
//!
//! [`ProvedOperator`] has the operators whose lowerings are shown to be right, or are about to be,
//! for running code to tell them apart (`known_operator`). It is not every operator that a server
//! has: a row of another one is told by `None`. A new one is one line in the list, in `id`, in
//! `stands` and in `known_operator`; the compiler asks for the first three.
//!
//! **And what is asked of its rows**: an operator that the dense list holds is a line in
//! `lemma_table_read`; any other is one in `others_are`, and for the servers over the dense list,
//! which have not its name, three in `lemma_no_dense_row_is_another` ([`super::not_held`]).
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::{GraphData, RegisteredSpec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::{
    law::operator_semantics_of,
    list::{ids_distinct, lemma_index_of_entry},
    specs::op_specs_ok,
    op::{acceptable, attr_words, At, Holds, OpList, OpSpec, PlaceIn},
};
use coral_graph_ir::plugin::{list::Named, text::same_text};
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
use coral_op_quant::{
    experts_and_product::ExpertsAndProduct,
    mx::QuantMx,
    mx_parts::{MxCodes, MxScales, PartOp},
};
use coral_op_hyper_connections::mixing::{HyperIn, HyperLast, HyperOut, HyperWeights};
use coral_op_shaped::{cut_gated_silu::CutGatedSilu, rms_scale::RmsScale, shaped::ShapedOp};
use coral_op_sparse_attention::{
    attend::{AttendBlocks, GroupedMatmul, UnrotatePairs},
    entry::{BlockEntry, LookupBack, LookupInBlock},
    taken::AttendTakenBlocks,
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::operators::{DenseOperators, DensePositions};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::{verify::library_facts, ServedLibrary};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{OperatorSemantics, Sem, Tensor};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
use coral_op_dense::choice_by_scores::{BlockScores, ChoiceByScores, EntriesOfPart};
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::proofs::{compose::is_operator, not_held::lemma_no_dense_row_is_another};

verus! {

/// **Operator number `op` of the policy `p` is `A` with these words**: it has `A`'s exact value and
/// accepts what `A` accepts, also where `A` is a choice.
#[verifier::opaque]
pub open spec fn stands_for<A: OpSpec>(p: OperatorSemantics, op: OpId, words: Seq<nat>) -> bool {
    &&& forall|ins: Seq<Seq<Tensor>>| #[trigger] (p.exact)(op, ins) == A::exact(words, ins)
    &&& forall|ins: Seq<Seq<Tensor>>, t: Tensor| #[trigger]
        (p.rel)(op, ins, t) == acceptable::<A>(words, ins, t)
}

/// **Each row of the table with `A`'s id is `A`**, with the row's words.
#[verifier::opaque]
pub open spec fn rows_are<A: OpSpec>(p: OperatorSemantics, ops: Seq<RegisteredSpec>) -> bool {
    forall|n: int|
        0 <= n < ops.len() && ops[n].id@ == A::id() ==> #[trigger] stands_for::<A>(
            p,
            OpId(n as nat),
            attr_words(ops[n].attributes@),
        )
}

/// **A row is the operator that its id names**, in what a table means over a list that holds the
/// operator at the place `I`, whatever else is in the table and in the list.
pub proof fn lemma_rows_are<O: At<A, I>, A: OpSpec, I>(ops: Seq<RegisteredSpec>)
    requires
        ids_distinct::<O>(),
    ensures
        rows_are::<A>(operator_semantics_of::<O>(ops), ops),
{
    let p = operator_semantics_of::<O>(ops);
    <O as At<A, I>>::lemma_at();
    let k = <O as At<A, I>>::pos() as int;
    lemma_index_of_entry::<O>(k);
    reveal(rows_are);
    assert forall|n: int|
        0 <= n < ops.len() && ops[n].id@ == A::id() implies #[trigger] stands_for::<A>(
        p,
        OpId(n as nat),
        attr_words(ops[n].attributes@),
    ) by {
        let (op, w) = (OpId(n as nat), attr_words(ops[n].attributes@));
        assert(O::index_of(ops[n].id@) == k);
        reveal(stands_for);
        reveal(operator_semantics_of);
        assert forall|ins: Seq<Seq<Tensor>>| #[trigger] (p.exact)(op, ins) == A::exact(w, ins) by {
            assert((p.exact)(op, ins) == O::exact_at(k, w, ins));
        }
        assert forall|ins: Seq<Seq<Tensor>>, t: Tensor| #[trigger]
            (p.rel)(op, ins, t) == acceptable::<A>(w, ins, t) by {
            assert((p.rel)(op, ins, t) == O::rel_at(k, w, ins, t));
        }
    }
}

/// An operator that is no choice is what a node's lemma asks for.
pub proof fn lemma_is_operator<A: OpSpec>(sem: Sem, op: OpId, words: Seq<nat>)
    requires
        stands_for::<A>(sem.policy, op, words),
        !(A::class(words) is Decision),
    ensures
        is_operator::<A>(sem, op, words),
{
    reveal(stands_for);
    reveal(is_operator);
}

// ---------------------------------------------------------------- For running code
/// An operator that a lowering here is proved for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ProvedOperator {
    /// `coral/add`.
    Add,
    /// `coral/attention`.
    Attention,
    /// `coral/attention-scaled`.
    AttentionScaled,
    /// `coral/concat`.
    Concat,
    /// `coral/conv-shift`.
    ConvShift,
    /// `coral/conv-step`.
    ConvStep,
    /// `coral/feed-word`.
    FeedToken,
    /// `coral/gated-delta`.
    GatedDelta,
    /// `coral/gated-delta-read`.
    GatedDeltaRead,
    /// `coral/expert-choice`.
    ExpertChoice,
    /// `coral/expert-product`.
    ExpertProduct,
    /// `coral/expert-sum`.
    ExpertSum,
    /// `coral/expert-weights`.
    ExpertWeights,
    /// `coral/gated-sigmoid`.
    GatedSigmoid,
    /// `coral/gated-gelu-tanh`.
    GatedGelu,
    /// `coral/gated-silu`.
    GatedSilu,
    /// `coral/lookup`.
    Lookup,
    /// `coral/lookup-rows`.
    LookupRows,
    /// `coral/matmul`.
    Matmul,
    /// `coral/repeat-slice`.
    RepeatSlice,
    /// `coral/rms-norm`.
    RmsNorm,
    /// `coral/rms-norm-plus-one`.
    RmsNormPlusOne,
    /// `coral/rotate`.
    Rotate,
    /// `coral/rotate-pairs`.
    RotatePairs,
    /// `coral/sample`.
    Sample,
    /// `coral/scale`.
    Scale,
    /// `coral/slice`.
    Slice,
    /// `coral/cut-gated-silu`.
    CutGatedSilu,
    /// `coral/grouped-matmul`.
    GroupedMatmul,
    /// `coral/rms-scale`.
    RmsScale,
    /// `coral/routed-choice`.
    RoutedChoice,
    /// `coral/routed-weights`.
    RoutedWeights,
    /// `coral/unrotate-pairs`.
    UnrotatePairs,
    /// `coral/block-entry`.
    BlockEntry,
    /// `coral/attend-blocks`.
    AttendBlocks,
    /// `coral/attend-taken-blocks`.
    AttendTakenBlocks,
    /// `coral/lookup-back`.
    LookupBack,
    /// `coral/lookup-in-block`.
    LookupInBlock,
    /// `coral/block-scores`.
    BlockScores,
    /// `coral/entries-of-part`.
    EntriesOfPart,
    /// `coral/choice-by-scores`.
    ChoiceByScores,
    /// `coral/quant-mx`.
    QuantMx,
    /// `coral/rounded-experts-and-product`.
    ExpertsAndProduct,
    /// `coral/mx-codes`.
    MxCodes,
    /// `coral/mx-scales`.
    MxScales,
    /// `coral/hyper-in`.
    HyperIn,
    /// `coral/hyper-last`.
    HyperLast,
    /// `coral/hyper-out`.
    HyperOut,
    /// `coral/hyper-weights`.
    HyperWeights,
}

impl ProvedOperator {
    /// Its id.
    #[verifier::opaque]
    pub open spec fn id(self) -> Seq<char> {
        match self {
            ProvedOperator::Add => Add::id(),
            ProvedOperator::Attention => Attend::id(),
            ProvedOperator::AttentionScaled => AttendScaled::id(),
            ProvedOperator::Concat => Concat::id(),
            ProvedOperator::ConvShift => ConvShift::id(),
            ProvedOperator::ConvStep => ConvStep::id(),
            ProvedOperator::FeedToken => FeedToken::id(),
            ProvedOperator::GatedDelta => GatedDelta::id(),
            ProvedOperator::GatedDeltaRead => GatedDeltaRead::id(),
            ProvedOperator::ExpertChoice => ExpertChoice::id(),
            ProvedOperator::ExpertProduct => ExpertProduct::id(),
            ProvedOperator::ExpertSum => ExpertSum::id(),
            ProvedOperator::ExpertWeights => ExpertWeights::id(),
            ProvedOperator::GatedSigmoid => GatedSigmoid::id(),
            ProvedOperator::GatedGelu => GatedGeluTanh::id(),
            ProvedOperator::GatedSilu => GatedSilu::id(),
            ProvedOperator::Lookup => Lookup::id(),
            ProvedOperator::LookupRows => LookupRows::id(),
            ProvedOperator::Matmul => Matmul::id(),
            ProvedOperator::RepeatSlice => RepeatSlice::id(),
            ProvedOperator::RmsNorm => RmsNorm::id(),
            ProvedOperator::RmsNormPlusOne => RmsNormPlusOne::id(),
            ProvedOperator::Rotate => Rotate::id(),
            ProvedOperator::RotatePairs => RotatePairs::id(),
            ProvedOperator::Sample => Sample::id(),
            ProvedOperator::Scale => Scale::id(),
            ProvedOperator::Slice => Slice::id(),
            ProvedOperator::CutGatedSilu => <ShapedOp<CutGatedSilu> as Named>::id(),
            ProvedOperator::GroupedMatmul => <ShapedOp<GroupedMatmul> as Named>::id(),
            ProvedOperator::RmsScale => <ShapedOp<RmsScale> as Named>::id(),
            ProvedOperator::RoutedChoice => RoutedChoice::id(),
            ProvedOperator::RoutedWeights => RoutedWeights::id(),
            ProvedOperator::UnrotatePairs => <ShapedOp<UnrotatePairs> as Named>::id(),
            ProvedOperator::BlockEntry => <ShapedOp<BlockEntry> as Named>::id(),
            ProvedOperator::AttendBlocks => <ShapedOp<AttendBlocks> as Named>::id(),
            ProvedOperator::AttendTakenBlocks => <ShapedOp<AttendTakenBlocks> as Named>::id(),
            ProvedOperator::LookupBack => <ShapedOp<LookupBack> as Named>::id(),
            ProvedOperator::LookupInBlock => <ShapedOp<LookupInBlock> as Named>::id(),
            ProvedOperator::BlockScores => BlockScores::id(),
            ProvedOperator::EntriesOfPart => EntriesOfPart::id(),
            ProvedOperator::ChoiceByScores => ChoiceByScores::id(),
            ProvedOperator::QuantMx => QuantMx::id(),
            ProvedOperator::ExpertsAndProduct => ExpertsAndProduct::id(),
            ProvedOperator::MxCodes => <PartOp<MxCodes> as Named>::id(),
            ProvedOperator::MxScales => <PartOp<MxScales> as Named>::id(),
            ProvedOperator::HyperIn => <ShapedOp<HyperIn> as Named>::id(),
            ProvedOperator::HyperLast => <ShapedOp<HyperLast> as Named>::id(),
            ProvedOperator::HyperOut => <ShapedOp<HyperOut> as Named>::id(),
            ProvedOperator::HyperWeights => <ShapedOp<HyperWeights> as Named>::id(),
        }
    }

    /// Operator number `op` of the policy is this one with these words (`stands_for`).
    #[verifier::opaque]
    pub open spec fn stands(self, p: OperatorSemantics, op: OpId, words: Seq<nat>) -> bool {
        match self {
            ProvedOperator::Add => stands_for::<Add>(p, op, words),
            ProvedOperator::Attention => stands_for::<Attend>(p, op, words),
            ProvedOperator::AttentionScaled => stands_for::<AttendScaled>(p, op, words),
            ProvedOperator::Concat => stands_for::<Concat>(p, op, words),
            ProvedOperator::ConvShift => stands_for::<ConvShift>(p, op, words),
            ProvedOperator::ConvStep => stands_for::<ConvStep>(p, op, words),
            ProvedOperator::GatedDelta => stands_for::<GatedDelta>(p, op, words),
            ProvedOperator::GatedDeltaRead => stands_for::<GatedDeltaRead>(p, op, words),
            ProvedOperator::ExpertChoice => stands_for::<ExpertChoice>(p, op, words),
            ProvedOperator::ExpertProduct => stands_for::<ExpertProduct>(p, op, words),
            ProvedOperator::ExpertSum => stands_for::<ExpertSum>(p, op, words),
            ProvedOperator::ExpertWeights => stands_for::<ExpertWeights>(p, op, words),
            ProvedOperator::FeedToken => stands_for::<FeedToken>(p, op, words),
            ProvedOperator::GatedSigmoid => stands_for::<GatedSigmoid>(p, op, words),
            ProvedOperator::GatedGelu => stands_for::<GatedGeluTanh>(p, op, words),
            ProvedOperator::GatedSilu => stands_for::<GatedSilu>(p, op, words),
            ProvedOperator::Lookup => stands_for::<Lookup>(p, op, words),
            ProvedOperator::LookupRows => stands_for::<LookupRows>(p, op, words),
            ProvedOperator::Matmul => stands_for::<Matmul>(p, op, words),
            ProvedOperator::RepeatSlice => stands_for::<RepeatSlice>(p, op, words),
            ProvedOperator::RmsNorm => stands_for::<RmsNorm>(p, op, words),
            ProvedOperator::RmsNormPlusOne => stands_for::<RmsNormPlusOne>(p, op, words),
            ProvedOperator::Rotate => stands_for::<Rotate>(p, op, words),
            ProvedOperator::RotatePairs => stands_for::<RotatePairs>(p, op, words),
            ProvedOperator::Sample => stands_for::<Sample>(p, op, words),
            ProvedOperator::Scale => stands_for::<Scale>(p, op, words),
            ProvedOperator::Slice => stands_for::<Slice>(p, op, words),
            ProvedOperator::CutGatedSilu => stands_for::<ShapedOp<CutGatedSilu>>(p, op, words),
            ProvedOperator::GroupedMatmul => stands_for::<ShapedOp<GroupedMatmul>>(p, op, words),
            ProvedOperator::RmsScale => stands_for::<ShapedOp<RmsScale>>(p, op, words),
            ProvedOperator::RoutedChoice => stands_for::<RoutedChoice>(p, op, words),
            ProvedOperator::RoutedWeights => stands_for::<RoutedWeights>(p, op, words),
            ProvedOperator::UnrotatePairs => stands_for::<ShapedOp<UnrotatePairs>>(p, op, words),
            ProvedOperator::BlockEntry => stands_for::<ShapedOp<BlockEntry>>(p, op, words),
            ProvedOperator::AttendBlocks => stands_for::<ShapedOp<AttendBlocks>>(p, op, words),
            ProvedOperator::AttendTakenBlocks => stands_for::<ShapedOp<AttendTakenBlocks>>(
                p,
                op,
                words,
            ),
            ProvedOperator::LookupBack => stands_for::<ShapedOp<LookupBack>>(p, op, words),
            ProvedOperator::LookupInBlock => stands_for::<ShapedOp<LookupInBlock>>(p, op, words),
            ProvedOperator::BlockScores => stands_for::<BlockScores>(p, op, words),
            ProvedOperator::EntriesOfPart => stands_for::<EntriesOfPart>(p, op, words),
            ProvedOperator::ChoiceByScores => stands_for::<ChoiceByScores>(p, op, words),
            ProvedOperator::QuantMx => stands_for::<QuantMx>(p, op, words),
            ProvedOperator::ExpertsAndProduct => stands_for::<ExpertsAndProduct>(p, op, words),
            ProvedOperator::MxCodes => stands_for::<PartOp<MxCodes>>(p, op, words),
            ProvedOperator::MxScales => stands_for::<PartOp<MxScales>>(p, op, words),
            ProvedOperator::HyperIn => stands_for::<ShapedOp<HyperIn>>(p, op, words),
            ProvedOperator::HyperLast => stands_for::<ShapedOp<HyperLast>>(p, op, words),
            ProvedOperator::HyperOut => stands_for::<ShapedOp<HyperOut>>(p, op, words),
            ProvedOperator::HyperWeights => stands_for::<ShapedOp<HyperWeights>>(p, op, words),
        }
    }
}

/// **Each row of the table that has a known operator's id is that operator**, with its words. It is
/// what the check of a unit asks of the policy that the contract is read by.
#[verifier::opaque]
pub open spec fn reads_operators(p: OperatorSemantics, ops: Seq<RegisteredSpec>) -> bool {
    forall|k: ProvedOperator, n: int|
        0 <= n < ops.len() && ops[n].id@ == k.id() ==> #[trigger] k.stands(
            p,
            OpId(n as nat),
            attr_words(ops[n].attributes@),
        )
}

/// **The policy `p` is what the list `O` makes of the table `ops`**, and no two operators of the
/// list have one id. A contract is read by such a policy: that of the server's own list and of the
/// deployment's own table.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn policy_of_table<O: OpList>(
    p: OperatorSemantics,
    ops: Seq<RegisteredSpec>,
) -> bool {
    ids_distinct::<O>() && p == operator_semantics_of::<O>(ops)
}

/// **The plan's verifier gives it**: what it keeps of a deployment that it said yes to
/// (`library_facts`), for the policy of the environment that the deployment is served in.
pub proof fn lemma_policy_of_table<L: ServedLibrary>(d: DeploymentData)
    requires
        library_facts::<L>(d),
    ensures
        policy_of_table::<L::Ops>(L::env(d).policy, d.policy.ops@),
{
}

/// Each row of a known operator that is none of the dense ones is that operator. Where a server's
/// list has no such name there is no such row (`super::not_held`).
#[verifier::opaque]
pub open spec fn others_are(p: OperatorSemantics, ops: Seq<RegisteredSpec>) -> bool {
    &&& rows_are::<ShapedOp<CutGatedSilu>>(p, ops)
    &&& rows_are::<ShapedOp<GroupedMatmul>>(p, ops)
    &&& rows_are::<ShapedOp<RmsScale>>(p, ops)
    &&& rows_are::<RoutedChoice>(p, ops)
    &&& rows_are::<RoutedWeights>(p, ops)
    &&& rows_are::<ShapedOp<UnrotatePairs>>(p, ops)
    &&& rows_are::<ShapedOp<BlockEntry>>(p, ops)
    &&& rows_are::<ShapedOp<AttendBlocks>>(p, ops)
    &&& rows_are::<ShapedOp<AttendTakenBlocks>>(p, ops)
    &&& rows_are::<ShapedOp<LookupBack>>(p, ops)
    &&& rows_are::<ShapedOp<LookupInBlock>>(p, ops)
    &&& rows_are::<BlockScores>(p, ops)
    &&& rows_are::<EntriesOfPart>(p, ops)
    &&& rows_are::<ChoiceByScores>(p, ops)
    &&& rows_are::<QuantMx>(p, ops)
    &&& rows_are::<ExpertsAndProduct>(p, ops)
    &&& rows_are::<PartOp<MxCodes>>(p, ops)
    &&& rows_are::<PartOp<MxScales>>(p, ops)
    &&& rows_are::<ShapedOp<HyperIn>>(p, ops)
    &&& rows_are::<ShapedOp<HyperLast>>(p, ops)
    &&& rows_are::<ShapedOp<HyperOut>>(p, ops)
    &&& rows_are::<ShapedOp<HyperWeights>>(p, ops)
}

/// **Such a policy reads each known row as its operator**, over any list that holds the operators.
pub proof fn lemma_table_read<O, H>(p: OperatorSemantics, ops: Seq<RegisteredSpec>) where
    O: OpList + At<Add, PlaceIn<H, Add>> + At<Attend, PlaceIn<H, Attend>> + At<
        AttendScaled,
        PlaceIn<H, AttendScaled>,
    > + At<Concat, PlaceIn<H, Concat>> + At<ConvShift, PlaceIn<H, ConvShift>> + At<
        ConvStep,
        PlaceIn<H, ConvStep>,
    > + At<GatedDelta, PlaceIn<H, GatedDelta>> + At<
        GatedDeltaRead,
        PlaceIn<H, GatedDeltaRead>,
    > + At<ExpertChoice, PlaceIn<H, ExpertChoice>> + At<
        ExpertProduct,
        PlaceIn<H, ExpertProduct>,
    > + At<ExpertSum, PlaceIn<H, ExpertSum>> + At<ExpertWeights, PlaceIn<H, ExpertWeights>> + At<
        FeedToken,
        PlaceIn<H, FeedToken>,
    > + At<GatedSigmoid, PlaceIn<H, GatedSigmoid>> + At<GatedSilu, PlaceIn<H, GatedSilu>> + At<
        GatedGeluTanh,
        PlaceIn<H, GatedGeluTanh>,
    > + At<Lookup, PlaceIn<H, Lookup>> + At<LookupRows, PlaceIn<H, LookupRows>> + At<
        Matmul,
        PlaceIn<H, Matmul>,
    > + At<RepeatSlice, PlaceIn<H, RepeatSlice>> + At<RmsNorm, PlaceIn<H, RmsNorm>> + At<
        RmsNormPlusOne,
        PlaceIn<H, RmsNormPlusOne>,
    > + At<Rotate, PlaceIn<H, Rotate>> + At<RotatePairs, PlaceIn<H, RotatePairs>> + At<
        Sample,
        PlaceIn<H, Sample>,
    > + At<Scale, PlaceIn<H, Scale>> + At<Slice, PlaceIn<H, Slice>>,
    H: Holds<Add> + Holds<Attend> + Holds<AttendScaled> + Holds<Concat> + Holds<ConvShift> + Holds<
        ConvStep,
    > + Holds<GatedDelta> + Holds<GatedDeltaRead> + Holds<ExpertChoice> + Holds<
        ExpertProduct,
    > + Holds<ExpertSum> + Holds<ExpertWeights> + Holds<FeedToken> + Holds<GatedSigmoid> + Holds<
        GatedGeluTanh,
    > + Holds<GatedSilu> + Holds<Lookup> + Holds<LookupRows> + Holds<Matmul> + Holds<
        RepeatSlice,
    > + Holds<RmsNorm> + Holds<RmsNormPlusOne> + Holds<Rotate> + Holds<RotatePairs> + Holds<
        Sample,
    > + Holds<Scale> + Holds<Slice>,

    requires
        policy_of_table::<O>(p, ops),
        others_are(p, ops),
    ensures
        reads_operators(p, ops),
{
    reveal(others_are);
    lemma_rows_are::<O, Add, PlaceIn<H, Add>>(ops);
    lemma_rows_are::<O, Attend, PlaceIn<H, Attend>>(ops);
    lemma_rows_are::<O, AttendScaled, PlaceIn<H, AttendScaled>>(ops);
    lemma_rows_are::<O, Concat, PlaceIn<H, Concat>>(ops);
    lemma_rows_are::<O, ConvShift, PlaceIn<H, ConvShift>>(ops);
    lemma_rows_are::<O, ConvStep, PlaceIn<H, ConvStep>>(ops);
    lemma_rows_are::<O, GatedDelta, PlaceIn<H, GatedDelta>>(ops);
    lemma_rows_are::<O, GatedDeltaRead, PlaceIn<H, GatedDeltaRead>>(ops);
    lemma_rows_are::<O, ExpertChoice, PlaceIn<H, ExpertChoice>>(ops);
    lemma_rows_are::<O, ExpertProduct, PlaceIn<H, ExpertProduct>>(ops);
    lemma_rows_are::<O, ExpertSum, PlaceIn<H, ExpertSum>>(ops);
    lemma_rows_are::<O, ExpertWeights, PlaceIn<H, ExpertWeights>>(ops);
    lemma_rows_are::<O, FeedToken, PlaceIn<H, FeedToken>>(ops);
    lemma_rows_are::<O, GatedSigmoid, PlaceIn<H, GatedSigmoid>>(ops);
    lemma_rows_are::<O, GatedGeluTanh, PlaceIn<H, GatedGeluTanh>>(ops);
    lemma_rows_are::<O, GatedSilu, PlaceIn<H, GatedSilu>>(ops);
    lemma_rows_are::<O, Lookup, PlaceIn<H, Lookup>>(ops);
    lemma_rows_are::<O, LookupRows, PlaceIn<H, LookupRows>>(ops);
    lemma_rows_are::<O, Matmul, PlaceIn<H, Matmul>>(ops);
    lemma_rows_are::<O, RepeatSlice, PlaceIn<H, RepeatSlice>>(ops);
    lemma_rows_are::<O, RmsNorm, PlaceIn<H, RmsNorm>>(ops);
    lemma_rows_are::<O, RmsNormPlusOne, PlaceIn<H, RmsNormPlusOne>>(ops);
    lemma_rows_are::<O, Rotate, PlaceIn<H, Rotate>>(ops);
    lemma_rows_are::<O, RotatePairs, PlaceIn<H, RotatePairs>>(ops);
    lemma_rows_are::<O, Sample, PlaceIn<H, Sample>>(ops);
    lemma_rows_are::<O, Scale, PlaceIn<H, Scale>>(ops);
    lemma_rows_are::<O, Slice, PlaceIn<H, Slice>>(ops);
    reveal(rows_are);
    reveal(ProvedOperator::id);
    reveal(ProvedOperator::stands);
    reveal(reads_operators);
}

/// **The list of the dense operators holds all others**, and the names that it has not no row has,
/// in a table that the plan's verifier took (`op_specs_ok`).
pub proof fn lemma_dense_table_read(p: OperatorSemantics, ops: Seq<RegisteredSpec>, g: GraphData)
    requires
        policy_of_table::<DenseOperators>(p, ops) && op_specs_ok::<DenseOperators>(ops, g),
    ensures
        reads_operators(p, ops),
{
    lemma_no_dense_row_is_another(p, ops, g);
    lemma_table_read::<DenseOperators, DensePositions>(p, ops);
}

/// **Which operator has this id**; `None` for one that is not known here.
#[must_use]
pub fn known_operator(id: &str) -> (r: Option<ProvedOperator>)
    ensures
        r matches Some(k) ==> id@ == k.id(),
        r is None ==> forall|k: ProvedOperator| id@ != #[trigger] k.id(),
{
    proof {
        reveal(ProvedOperator::stands);
    }
    proof {
        reveal(ProvedOperator::id);
    }
    if same_text(id, Add::id_exec()) {
        Some(ProvedOperator::Add)
    } else if same_text(id, Attend::id_exec()) {
        Some(ProvedOperator::Attention)
    } else if same_text(id, AttendScaled::id_exec()) {
        Some(ProvedOperator::AttentionScaled)
    } else if same_text(id, Concat::id_exec()) {
        Some(ProvedOperator::Concat)
    } else if same_text(id, ConvShift::id_exec()) {
        Some(ProvedOperator::ConvShift)
    } else if same_text(id, ConvStep::id_exec()) {
        Some(ProvedOperator::ConvStep)
    } else if same_text(id, GatedDelta::id_exec()) {
        Some(ProvedOperator::GatedDelta)
    } else if same_text(id, GatedDeltaRead::id_exec()) {
        Some(ProvedOperator::GatedDeltaRead)
    } else if same_text(id, ExpertChoice::id_exec()) {
        Some(ProvedOperator::ExpertChoice)
    } else if same_text(id, ExpertProduct::id_exec()) {
        Some(ProvedOperator::ExpertProduct)
    } else if same_text(id, ExpertSum::id_exec()) {
        Some(ProvedOperator::ExpertSum)
    } else if same_text(id, ExpertWeights::id_exec()) {
        Some(ProvedOperator::ExpertWeights)
    } else if same_text(id, FeedToken::id_exec()) {
        Some(ProvedOperator::FeedToken)
    } else if same_text(id, GatedSigmoid::id_exec()) {
        Some(ProvedOperator::GatedSigmoid)
    } else if same_text(id, GatedGeluTanh::id_exec()) {
        Some(ProvedOperator::GatedGelu)
    } else if same_text(id, GatedSilu::id_exec()) {
        Some(ProvedOperator::GatedSilu)
    } else if same_text(id, Lookup::id_exec()) {
        Some(ProvedOperator::Lookup)
    } else if same_text(id, LookupRows::id_exec()) {
        Some(ProvedOperator::LookupRows)
    } else if same_text(id, Matmul::id_exec()) {
        Some(ProvedOperator::Matmul)
    } else if same_text(id, RepeatSlice::id_exec()) {
        Some(ProvedOperator::RepeatSlice)
    } else if same_text(id, RmsNorm::id_exec()) {
        Some(ProvedOperator::RmsNorm)
    } else if same_text(id, RmsNormPlusOne::id_exec()) {
        Some(ProvedOperator::RmsNormPlusOne)
    } else if same_text(id, Rotate::id_exec()) {
        Some(ProvedOperator::Rotate)
    } else if same_text(id, RotatePairs::id_exec()) {
        Some(ProvedOperator::RotatePairs)
    } else if same_text(id, Sample::id_exec()) {
        Some(ProvedOperator::Sample)
    } else if same_text(id, Scale::id_exec()) {
        Some(ProvedOperator::Scale)
    } else if same_text(id, Slice::id_exec()) {
        Some(ProvedOperator::Slice)
    } else if same_text(id, <ShapedOp<CutGatedSilu> as Named>::id_exec()) {
        Some(ProvedOperator::CutGatedSilu)
    } else if same_text(id, <ShapedOp<GroupedMatmul> as Named>::id_exec()) {
        Some(ProvedOperator::GroupedMatmul)
    } else if same_text(id, <ShapedOp<RmsScale> as Named>::id_exec()) {
        Some(ProvedOperator::RmsScale)
    } else if same_text(id, RoutedChoice::id_exec()) {
        Some(ProvedOperator::RoutedChoice)
    } else if same_text(id, RoutedWeights::id_exec()) {
        Some(ProvedOperator::RoutedWeights)
    } else if same_text(id, <ShapedOp<UnrotatePairs> as Named>::id_exec()) {
        Some(ProvedOperator::UnrotatePairs)
    } else if same_text(id, <ShapedOp<BlockEntry> as Named>::id_exec()) {
        Some(ProvedOperator::BlockEntry)
    } else if same_text(id, <ShapedOp<AttendBlocks> as Named>::id_exec()) {
        Some(ProvedOperator::AttendBlocks)
    } else if same_text(id, <ShapedOp<AttendTakenBlocks> as Named>::id_exec()) {
        Some(ProvedOperator::AttendTakenBlocks)
    } else if same_text(id, <ShapedOp<LookupBack> as Named>::id_exec()) {
        Some(ProvedOperator::LookupBack)
    } else if same_text(id, <ShapedOp<LookupInBlock> as Named>::id_exec()) {
        Some(ProvedOperator::LookupInBlock)
    } else if same_text(id, BlockScores::id_exec()) {
        Some(ProvedOperator::BlockScores)
    } else if same_text(id, EntriesOfPart::id_exec()) {
        Some(ProvedOperator::EntriesOfPart)
    } else if same_text(id, ChoiceByScores::id_exec()) {
        Some(ProvedOperator::ChoiceByScores)
    } else if same_text(id, QuantMx::id_exec()) {
        Some(ProvedOperator::QuantMx)
    } else if same_text(id, ExpertsAndProduct::id_exec()) {
        Some(ProvedOperator::ExpertsAndProduct)
    } else if same_text(id, <PartOp<MxCodes> as Named>::id_exec()) {
        Some(ProvedOperator::MxCodes)
    } else if same_text(id, <PartOp<MxScales> as Named>::id_exec()) {
        Some(ProvedOperator::MxScales)
    } else if same_text(id, <ShapedOp<HyperIn> as Named>::id_exec()) {
        Some(ProvedOperator::HyperIn)
    } else if same_text(id, <ShapedOp<HyperLast> as Named>::id_exec()) {
        Some(ProvedOperator::HyperLast)
    } else if same_text(id, <ShapedOp<HyperOut> as Named>::id_exec()) {
        Some(ProvedOperator::HyperOut)
    } else if same_text(id, <ShapedOp<HyperWeights> as Named>::id_exec()) {
        Some(ProvedOperator::HyperWeights)
    } else {
        None
    }
}

/// **Row `n` is the operator that `known_operator` says**, in a policy that reads the table so.
pub proof fn lemma_known(p: OperatorSemantics, ops: Seq<RegisteredSpec>, n: int, k: ProvedOperator)
    requires
        reads_operators(p, ops),
        0 <= n < ops.len() && ops[n].id@ == k.id(),
    ensures
        k.stands(p, OpId(n as nat), attr_words(ops[n].attributes@)),
{
    reveal(ProvedOperator::stands);
    reveal(ProvedOperator::id);
    reveal(reads_operators);
}

} // verus!
