//! What the deployment links: its operators, number formats, step rule and kernels, by type.
use crate::made_kernels::OneKernels;
use coral_decode_rules::token::sample_one::SampleOne;
use coral_format_tensor::numeric::{I64, U32};
use coral_op_dense::copy::Lookup;
use coral_op_dense::feed_token::FeedToken;
use coral_op_dense::leaf::{ClientWord, Weight};
use coral_op_dense::sample::Sample;
use coral_graph_ir::{list, operators};
use coral_plan_ir::plugin::library::Plugins;
use coral_plan_dataflow::std_stores::StdStores;

operators! {
    /// The operators.
    pub type OneOps = [Sample, ClientWord, Weight, Lookup, FeedToken];
    /// Where the list holds each of them.
    pub struct OneHeld;
}

/// The number formats, by number.
pub type Formats = list![U32, I64];

/// The step rule: one token a step.
pub type OneRule = SampleOne<OneOps, OneHeld>;

/// Everything the plan verifier and verified startup read by type.
pub type OneLinked = Plugins<OneOps, (), Formats, list![OneRule], StdStores, OneKernels>;
