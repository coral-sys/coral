//! What the engine is made of. [`Engine`]: the operators of the outside RWKV-7 and of the outside
//! Mamba-2 in one library, with Coral's that the two use, so one engine serves both. Neither
//! model's author has such a library.
//!
//! [`without_square_relu`] is the same engine by an author who forgot an operator. RWKV-7 uses it,
//! so that engine refuses RWKV-7 by the operator's name. It still takes Mamba-2.
use coral_decode_rules::token::sample_one::SampleOne;
use coral_format_tensor::numeric::{F32, I32, I64, U32};
use coral_op_dense::activation::GatedSilu;
use coral_op_dense::copy::{Lookup, Slice};
use coral_op_dense::feed_token::FeedToken;
use coral_op_dense::leaf::{ClientWord, Weight};
use coral_op_dense::linear::{Add, Matmul};
use coral_op_dense::norm::RmsNorm;
use coral_op_dense::recurrent::conv::ConvShift;
use coral_op_dense::sample::Sample;
use coral_op_dense::sections::SectionSlice;
use coral_plan_ir::plugin::kernels::NoKernels;
use coral_plan_ir::plugin::Plugins;
use coral_graph_ir::{list, operators};
use coral_plan_dataflow::kept_states::KeptStates;
use coral_plan_dataflow::std_stores::{KeptBufferParts, KeptPages, KeptPicks};
use mamba2_ops::meanings as mamba2;
use rwkv7_ops::meanings as rwkv7;

operators! {
    /// The operators: those that both models use, RWKV-7's, Mamba-2's, and the two that no graph
    /// names (the step rule asks for `FeedToken`, the host's kernel for `SectionSlice`).
    pub type Operators = [
        ClientWord,
        Weight,
        Lookup,
        Matmul,
        Add,
        Sample,
        Slice,
        rwkv7::GroupNormOp,
        rwkv7::TokenMixOp,
        rwkv7::LowRankOp,
        rwkv7::StateStepOp,
        rwkv7::StateReadOp,
        rwkv7::TimeOutOp,
        rwkv7::SquareReluOp,
        RmsNorm,
        GatedSilu,
        ConvShift,
        mamba2::ConvOp,
        mamba2::StateStepOp,
        mamba2::StateReadOp,
        FeedToken,
        SectionSlice,
    ];
    /// Where the list holds each.
    pub struct Held;
}

/// The step rule: one token a step.
pub type Rule = SampleOne<Operators, Held>;

/// What a deployment keeps from step to step: a state for each request. The session's own three
/// kinds stand before it, as every library with a kind of its own lists them.
pub type Kept = list![KeptPages, KeptBufferParts, KeptPicks, KeptStates];

/// The engine's library, with the kernels `K` that its root declares. Without one it has none, and
/// no plan with a kernel opens.
pub type Engine<K = NoKernels> =
    Plugins<Operators, (), list![F32, I32, I64, U32], list![Rule], Kept, K>;

/// The engine that lacks one operator.
pub mod without_square_relu {
    use super::*;

    operators! {
        /// The operators of [`super::Operators`] but for RWKV-7's `SquareReluOp`.
        pub type Operators = [
            ClientWord,
            Weight,
            Lookup,
            Matmul,
            Add,
            Sample,
            Slice,
            rwkv7::GroupNormOp,
            rwkv7::TokenMixOp,
            rwkv7::LowRankOp,
            rwkv7::StateStepOp,
            rwkv7::StateReadOp,
            rwkv7::TimeOutOp,
            RmsNorm,
            GatedSilu,
            ConvShift,
            mamba2::ConvOp,
            mamba2::StateStepOp,
            mamba2::StateReadOp,
            FeedToken,
            SectionSlice,
        ];
        /// Where the list holds each.
        pub struct Held;
    }

    /// The step rule, over this list.
    pub type Rule = SampleOne<Operators, Held>;

    /// The library, all else as [`super::Engine`].
    pub type Engine<K = NoKernels> =
        Plugins<Operators, (), list![F32, I32, I64, U32], list![Rule], Kept, K>;
}
