//! A planner of a third party, in plain Rust. It decides in which order and on which streams the
//! work of a model runs, where each value lies in memory and what waits for what ([`schedule`]),
//! and writes that down as a plan in Coral's plain data ([`plan`]). Nobody trusts it: Coral's plan
//! verifier reads what it wrote.
#![forbid(unsafe_code)]

pub mod contract;
pub mod model;
pub mod plan;
pub mod schedule;

use coral_plan_schema::data::DeploymentWire;
use coral_plan_schema::model::ReferenceModelWire;
use schedule::{choose, Strategy};

/// The plans of `model` by `strategy`: the one that serves one token of one request, then the one
/// that loads the weights.
///
/// # Errors
/// The graph has a form that this planner does not know, named in the text.
pub fn planned(model: &ReferenceModelWire, strategy: Strategy) -> Result<DeploymentWire, String> {
    plan::write(model, &choose(&model.data.graph, strategy)?)
}
