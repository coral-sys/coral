//! coral-plan-verifier: checks a deployment plan before anything runs it. A pure-CPU library with
//! no GPU, driver or server in it.
//!
//! ```
//! use coral_plan_verifier::{verify_deployment, DeploymentData, ModelData, OriginData, Refusal, ServedLibrary, VerifiedDeployment};
//!
//! fn accept<'a, L: ServedLibrary>(model: &'a ModelData, plan: &'a DeploymentData, origins: &[Option<OriginData>]) -> Result<VerifiedDeployment<'a, L>, Refusal> {
//!     verify_deployment::<L>(model, plan, origins)
//! }
//! ```
//!
//! # What each check gives
//!
//! - [`verify_plan`] checks the graphs and the plans. The plan's reference graph is the one of the
//!   model that the caller gives. The rewrite certificate is well formed, and the library's laws
//!   justify each rewrite it uses. Every plan computes nodes of the optimized graph, each from the
//!   values that the graph names, and no two accesses without an order conflict.
//!   [`VerifiedPlan::sealed_facts`] brings this into a proof as `verify::verified`, and
//!   [`VerifiedPlan::rule_facts`] the facts about the plans that an engine needs beside it.
//! - [`verify_deployment`] does the same, and then asks that each unit runs an instance of a kernel
//!   that the library declares, or is host-built work or a checked copy. An engine serves from its
//!   result alone.
//!
//! **The graph check is a part of this, and by itself says less.**
//! `coral_graph_verifier::check_admissible` looks at a graph and its certificate with no plan. It
//! shows that the rewrites are well formed: parts cover their range, lengths are whole, the
//! rewritten graph has no cycle. That a rewrite keeps the model's values needs its law to be true
//! as well, which the library check gives. Both together, as in a [`VerifiedPlan`], are what
//! `coral_theorems::optimization::eval::lemma_rewrites_keep_reference` asks.
//!
//! # What the caller gives, and what stays trusted
//!
//! - The plan ([`DeploymentData`]) and the origins of its contracts ([`OriginData`]) are proposals.
//!   Nothing in them is believed: a wrong one is refused.
//! - The model ([`ModelData`]) is the specification. That it is the authors' model is the caller's
//!   word.
//! - The library ([`ServedLibrary`]) lists the operators, laws, formats, decode rules, kinds of
//!   state and kernels. What they mean is their definition; a law is proved in its own crate.
//! - That a kernel does what its declaration says, and that the GPU and its driver work, is trusted
//!   and not checked here.
//!
//! # When a plan is refused, and how long a result lives
//!
//! The checks run in a fixed order, that of [`Rule::KernelDeclared`] last. The first that fails
//! gives the [`Refusal`]: its rule, its cause, the place and the numbers. A refusal is a value and
//! never a panic. A result borrows the model and the plan for as long as it lives, so neither can
//! change under it.
//!
//! Only these functions make a result. A client cannot write one down:
//!
//! ```compile_fail,E0451
//! use coral_plan_verifier::{ServedLibrary, VerifiedDeployment, VerifiedPlan};
//! fn forge<'a, L: ServedLibrary>(plan: VerifiedPlan<'a, L>) -> VerifiedDeployment<'a, L> {
//!     VerifiedDeployment { plan }
//! }
//! ```
//!
//! The names at the root are the same items as at their own paths, `verify` here and
//! `coral_plan_ir`, which stay.
#![forbid(unsafe_code)]
#![allow(
    clippy::result_large_err,
    reason = "a Refusal is built once, on the error path, and carries the site and values a user reads; boxing it buys nothing"
)]
#![cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for enum variants that carry data; plain cargo still checks every written item"
    )
)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "spec-only imports erased by plain cargo")
)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        dead_code,
        reason = "fields read only by spec functions, erased by plain cargo"
    )
)]

// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

pub mod accesses_in_frame;
pub mod conflicts_ordered;
pub mod conflict_lemmas;
pub mod conflict_seal;
pub mod conflicts;
pub mod const_len;
pub mod formats;
pub mod from_wire;
pub mod int_carry;
pub mod join;
pub mod joints_ordered;
pub mod model_same;
pub mod model_wire;
mod longer_contract;
pub mod more_asked;
pub mod only_upload;
pub mod output_fact;
pub mod own_devices;
pub mod own_reads_wire;
pub mod read_back;
pub mod staged_copy;
pub mod storage_core;
pub mod verify;
pub mod writers_ordered;

// What a caller of the two checks names, at one path: the same definitions as where they stand.
pub use crate::verify::{verify_deployment, verify_plan, OriginData, VerifiedDeployment, VerifiedPlan};
pub use coral_plan_ir::data::DeploymentData;
pub use coral_plan_ir::model::ModelData;
pub use coral_plan_ir::refusal::{Refusal, Rule};
pub use coral_plan_dataflow::served_library::ServedLibrary;
