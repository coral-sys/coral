//! A rewritten graph is checked against its reference graph, from outside and with no plan.
#![forbid(unsafe_code)]
#![allow(
    clippy::result_large_err,
    reason = "a refusal carries what a user reads"
)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

use coral_graph_verifier::rewrites::check_rewrites;
use coral_rewrite_dense::partition::law::Partition;
use coral_op_dense::activation::GatedSilu;
use coral_op_dense::attention::Attend;
use coral_op_dense::attention_rows::AttendRows;
use coral_op_dense::attention_scaled::AttendScaled;
use coral_op_dense::copy::{Concat, Lookup, RepeatSlice, Slice};
use coral_op_dense::experts::product::ExpertProduct;
use coral_op_dense::gate::GatedSigmoid;
use coral_op_dense::gated::GatedGeluTanh;
use coral_op_dense::gelu::GeluTanh;
use coral_op_dense::layer_norm::LayerNorm;
use coral_op_dense::leaf::{ClientWord, Weight};
use coral_op_dense::linear::{Add, Matmul};
use coral_op_dense::lookup_rows::LookupRows;
use coral_op_dense::norm::RmsNorm;
use coral_op_dense::norm_plus_one::RmsNormPlusOne;
use coral_op_dense::rotate::Rotate;
use coral_graph_ir::data::{GraphData, RewriteData};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::cert_den;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::operator_semantics_of;
use coral_graph_ir::plugin::specs::GraphSpecs;
use coral_graph_ir::refusal::GraphRefusal;
use coral_graph_ir::{list, operators};
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::lemma_rewrites_keep_reference;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::rewrites_keep_reference;
use vstd::prelude::*;

operators! {
    /// The operators: the two leaves of the graph, and what the law of splits speaks of.
    pub type Operators = [
        ClientWord,
        Weight,
        Matmul,
        Add,
        Slice,
        Concat,
        Rotate,
        GatedSilu,
        Attend,
        RmsNormPlusOne,
        GatedGeluTanh,
        AttendScaled,
        RmsNorm,
        GatedSigmoid,
        ExpertProduct,
        LayerNorm,
        GeluTanh,
        RepeatSlice,
        AttendRows,
        Lookup,
        LookupRows,
    ];
    /// Where the list holds each.
    pub struct Held;
}

/// The laws: how an operator is split.
pub type Laws = list![Partition<Held>];

verus! {

/// Whether `rewrites` may be made in the graph `reference`. An accepted one computes the reference
/// graph's values, under what the operators mean.
pub fn check(reference: &GraphData, rewrites: &[RewriteData], rows: &GraphSpecs) -> (r: Result<
    (),
    GraphRefusal,
>)
    ensures
        r is Ok ==> rewrites_keep_reference(
            operator_semantics_of::<Operators>(rows.ops@),
            reference.den(),
            cert_den(rewrites@),
        ),
{
    let mut steps = 0;
    let r = check_rewrites::<Operators, Laws>(reference, rewrites, rows, &mut steps);
    proof {
        if r is Ok {
            lemma_rewrites_keep_reference(
                operator_semantics_of::<Operators>(rows.ops@),
                reference.den(),
                cert_den(rewrites@),
            );
        }
    }
    r
}

} // verus!
#[cfg(test)]
mod tests;
