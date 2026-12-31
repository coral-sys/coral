//! What the tests of this crate check plans with: operators, number formats and a step rule, as an
//! author from outside puts them together.
#![forbid(unsafe_code)]

use coral_decode_rules::token::sample_one::SampleOne;
use coral_format_tensor::numeric::{F32, I32, I64, U32};
use coral_op_dense::copy::Lookup;
use coral_op_dense::feed_token::FeedToken;
use coral_op_dense::leaf::{ClientWord, Weight};
use coral_op_dense::sample::Sample;
use coral_plan_ir::plugin::Plugins;
use coral_graph_ir::{list, operators};

operators! {
    /// The operators of a table and a sampler. The model has no `FeedToken`: the rule asks that the
    /// list holds it.
    pub type Operators = [Sample, ClientWord, Weight, Lookup, FeedToken];
    /// Where the list holds each.
    pub struct Held;
}

/// The library: no law of rewrites, the formats of the model, and the rule of one token a step.
pub type Library =
    Plugins<Operators, (), list![F32, I32, I64, U32], list![SampleOne<Operators, Held>]>;
