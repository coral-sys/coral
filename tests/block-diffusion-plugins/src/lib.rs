//! **The library of a block-diffusion model**: its operators, number formats and step rule.
#![forbid(unsafe_code)]
use coral_decode_rules::block::families::{BlockIds, BlockMarks, BlockPlaces, Unmask};
use coral_decode_rules::block::BlockRefine;
use coral_format_tensor::numeric::{F32, I64};
use coral_kernel_host::fill::FillKernel;
use coral_op_dense::activation::GatedSilu;
use coral_op_dense::attention::Attend;
use coral_op_dense::copy::{Lookup, RepeatSlice};
use coral_op_dense::leaf::{ClientWord, Weight};
use coral_op_dense::linear::{Add, Matmul};
use coral_op_dense::norm::RmsNorm;
use coral_graph_ir::{list, operators};
use coral_plan_ir::plugin::kernels::NoKernels;
use coral_plan_dataflow::std_stores::StdPlugins;
use vstd::prelude::*;

operators! {
    /// The operators: the dense ones it uses and those of the block rule.
    type Operators = [
        ClientWord,
        Weight,
        Lookup,
        Matmul,
        RmsNorm,
        Add,
        RepeatSlice,
        GatedSilu,
        Attend,
        BlockIds,
        BlockPlaces,
        BlockMarks,
        Unmask,
    ];
    /// Where the list holds each operator, for a rule that needs it.
    pub struct BlockHeld;
}

/// The step rule, which finds its operators in the list.
pub type Rounds = BlockRefine<BlockHeld>;

/// **The library.** `K` names the kernels of the root's card; without one it declares none.
pub type BlockLibrary<K = NoKernels> = StdPlugins<Operators, (), list![F32, I64], list![Rounds], K>;

verus! {

/// **The host's own work in this library's plans**: it copies whole. The library has no `Slice`, so
/// no weight is cut.
pub fn host_kernel() -> FillKernel {
    FillKernel
}

} // verus!
