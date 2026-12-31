//! What the deployment links: the token example's operators and step rule, and the builder's number
//! formats.
use crate::made_kernels::OneKernels;
use coral_format_tensor::numeric::{F32, I32, I64, U32};
use coral_graph_ir::list;
use coral_plan_ir::plugin::library::Plugins;
use coral_plan_dataflow::std_stores::StdStores;

pub use crate::linked::{OneHeld, OneOps, OneRule};

/// The number formats, by number.
pub type Formats = list![F32, I32, I64, U32];

/// Everything the plan verifier and verified startup read by type.
pub type OneLinked = Plugins<OneOps, (), Formats, list![OneRule], StdStores, OneKernels>;
