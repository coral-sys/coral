//! **DeepSeek-V4's operators and the laws of their split over GPUs, as lists** that its serving
//! roots name. The operators are those of its two families (`coral-op-sparse-attention`,
//! `coral-op-hyper-connections`) and of `coral-op-shaped`, the rounded ones (`coral-op-quant`), and
//! the dense ones that its graph uses, with the two of its drafter: one list serves the model alone
//! and with its drafter. The lists are in this crate because no operator crate may use another,
//! `coral-op-shaped` excepted.
use crate::law::PartitionDeepSeek4;
use coral_rewrite_quant::experts_and_product::PartitionExpertsAndProduct;
use coral_op_shaped::rms_scale::RmsScale;
use coral_op_sparse_attention::attend::{AttendBlock, AttendBlocks, GroupedMatmul, UnrotatePairs};
use coral_op_sparse_attention::taken::AttendTakenBlocks;
use coral_op_sparse_attention::entry::{BlockEntry, Hadamard, LookupBack, LookupInBlock};
use coral_op_hyper_connections::mixing::{HyperIn, HyperLast, HyperOut, HyperWeights};
use coral_op_shaped::cut_gated_silu::CutGatedSilu;
use coral_op_shaped::shaped::ShapedOp;
use coral_op_dense::choice::BlockChoice;
use coral_op_dense::choice_by_scores::{BlockScores, ChoiceByScores, EntriesOfPart};
use coral_op_dense::choice_in_parts::{BlockChoicePart, ChoiceOfParts};
use coral_op_dense::copy::{Concat, Lookup, RepeatSlice, Slice};
use coral_op_dense::feed_token::FeedToken;
use coral_op_dense::leaf::{ClientWord, Weight};
use coral_op_dense::linear::{Add, Matmul};
use coral_op_dense::mean_rows::MeanRows;
use coral_op_dense::norm::RmsNorm;
use coral_op_dense::rotate::RotatePairs;
use coral_op_dense::routed::{RoutedChoice, RoutedWeights};
use coral_op_dense::sample::Sample;
use coral_op_dense::sections::{SectionConcat, SectionSlice};
use coral_op_quant::humming::card_scales::Fp4Scales;
use coral_op_quant::experts::RoundedExperts;
use coral_op_quant::experts_and_product::ExpertsAndProduct;
use coral_op_quant::mx::QuantMx;
use coral_op_quant::mx_parts::{MxCodes, MxScales, PartOp};
use coral_op_quant::humming::tiled::Fp4Tiles;
use coral_graph_ir::{list, operators};

operators! {
    /// The operators. The first two are the drafter's: the mean of a row's copies, from which it
    /// goes on, and its attention over a block of draft tokens. **The node of that attention reads
    /// no token of the block after its own**, and the kernel reads them all, as its contract says.
    /// So the drafter's graph does not give the kernel's value, and its plans claim none. No graph
    /// of the model itself names this operator.
    ///
    /// The model's graph names none of the last seven either. They are needed by other parts:
    /// - The decode rule that samples one token needs `FeedToken`.
    /// - The host's kernels, which copy the weights, need the two slices.
    /// - The split of a raw row by its halves needs the slice by sections and `SectionConcat`.
    /// - The split of the experts needs `Fp4Tiles` and `Fp4Scales`, for the form in which a GPU
    ///   holds the experts' bytes, and `RoundedExperts`, the experts without the product beside
    ///   them, because it asks the law of that operator.
    pub type V4Operators = [
        MeanRows,
        ShapedOp<AttendBlock>,
        ClientWord,
        Weight,
        Lookup,
        Matmul,
        Add,
        RmsNorm,
        RepeatSlice,
        Concat,
        RotatePairs,
        Sample,
        ShapedOp<HyperWeights>,
        ShapedOp<HyperLast>,
        ShapedOp<HyperIn>,
        ShapedOp<HyperOut>,
        ShapedOp<RmsScale>,
        ShapedOp<BlockEntry>,
        ShapedOp<LookupInBlock>,
        ShapedOp<LookupBack>,
        ShapedOp<AttendBlocks>,
        ShapedOp<UnrotatePairs>,
        ShapedOp<GroupedMatmul>,
        ShapedOp<Hadamard>,
        RoutedChoice,
        RoutedWeights,
        BlockChoice,
        BlockChoicePart,
        ChoiceOfParts,
        ShapedOp<CutGatedSilu>,
        QuantMx,
        PartOp<MxCodes>,
        PartOp<MxScales>,
        ExpertsAndProduct,
        FeedToken,
        Slice,
        SectionSlice,
        SectionConcat,
        Fp4Tiles,
        Fp4Scales,
        RoundedExperts,
    ];
    /// The position of each operator in the list.
    pub struct V4Held;
}

/// The laws: the split of the experts, whose weights a GPU holds in a form of its own, together
/// with the product beside them; and the split of every other operator, the drafter's attention
/// included.
pub type V4Laws =
    list![PartitionExpertsAndProduct<V4Held>, PartitionDeepSeek4<V4Held, ShapedOp<AttendBlock>>];

operators! {
    /// The operators for chips that share one program. The search in parts gives scores and one
    /// operator chooses by them, and the attention over chosen entries reads the choice as truths:
    /// so a unit that does all of it has one choice to show. The drafter's operators, the search
    /// in parts that choose, and the experts in tiles are not here.
    pub type V4MeshOperators = [
        ClientWord,
        Weight,
        Lookup,
        Matmul,
        Add,
        RmsNorm,
        RepeatSlice,
        Concat,
        RotatePairs,
        Sample,
        ShapedOp<HyperWeights>,
        ShapedOp<HyperLast>,
        ShapedOp<HyperIn>,
        ShapedOp<HyperOut>,
        ShapedOp<RmsScale>,
        ShapedOp<BlockEntry>,
        ShapedOp<LookupInBlock>,
        ShapedOp<LookupBack>,
        ShapedOp<AttendBlocks>,
        ShapedOp<AttendTakenBlocks>,
        ShapedOp<UnrotatePairs>,
        ShapedOp<GroupedMatmul>,
        RoutedChoice,
        RoutedWeights,
        BlockScores,
        EntriesOfPart,
        ChoiceByScores,
        ShapedOp<CutGatedSilu>,
        QuantMx,
        PartOp<MxCodes>,
        PartOp<MxScales>,
        ExpertsAndProduct,
        FeedToken,
        Slice,
        SectionSlice,
        SectionConcat,
        Fp4Tiles,
        Fp4Scales,
        RoundedExperts,
    ];
    /// The position of each operator in the list.
    pub struct V4MeshHeld;
}

/// The split of every operator but the experts, the attention over taken entries included.
pub type V4MeshSplit = PartitionDeepSeek4<V4MeshHeld, ShapedOp<AttendTakenBlocks>>;

/// The laws for them.
pub type V4MeshLaws = list![PartitionExpertsAndProduct<V4MeshHeld>, V4MeshSplit];
