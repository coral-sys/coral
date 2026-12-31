//! What the deployment links: its operators, number formats and step rule, by type. The files that
//! both examples share ask for them by the names of the token example, which only this crate sees;
//! from outside it is `BlockLinked`.
use crate::toy_op::{BlockOps, BlockRule};
use coral_format_tensor::numeric::{F32, U32};
use coral_graph_ir::list;
use super::kernels::BlockKernels;
use coral_plan_ir::plugin::Plugins;
use coral_plan_dataflow::std_stores::StdStores;

/// The operators.
pub(crate) type OneOps = BlockOps;

/// The number formats, by number.
pub(crate) type Formats = list![U32, F32];

/// The step rule: a block of places, filled over rounds.
pub(crate) type OneRule = BlockRule;

/// Everything the plan verifier and verified startup read by type, the target's made-up kernel with
/// it.
pub type BlockLinked = Plugins<OneOps, (), Formats, list![OneRule], StdStores, BlockKernels>;

/// The same, by the name that the shared files use.
pub(crate) type OneLinked = BlockLinked;
