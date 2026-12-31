//! One tiny block diffusion deployment on one GPU, and a real session of it. The aim is a proof
//! that what the release claim assumes does not contradict itself for the block rule. The files
//! outside `session` say the deployment, its first round and what each call does. All of it is
//! proofs but the plan data and the driving code of `session`.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        unused_variables,
        dead_code,
        reason = "ghost-only items erased by plain cargo"
    )
)]
// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

mod args;
mod bytes;
mod facts;
// The general half of the host row's proof, one text for the example crates: a witness crate may
// not depend on another.
#[path = "../../miniature/src/host_past.rs"]
mod host_past;
mod meets;
mod model;
mod plans;
mod ran;
mod round_values;
mod rule_from_list;
mod run;
pub mod session;
mod startup_graph;
mod startup_shape;
mod toy_op;
mod trace;
mod unit_met;
mod values;
