//! One unit of an execution plan as one StableHLO module.
//!
//! [`emit()`] reads the unit's contract, which says which operators it computes and which bytes its
//! ports read and write; the module computes the same, by plain StableHLO operations or by a pinned
//! kernel ([`calls`]). Every chip of the mesh runs the same module, on its own arrays ([`layout`]).
//!
//! What a program means, and the statement that it meets its unit's contract, stand in [`meaning`];
//! `README.md` says what of it is proved. What is claimed of an emitted program stands on the page
//! of each target in `docs/guarantee/`.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

// Planted negative controls only: plain cargo must never build a sabotaged crate (publish.py checks
// this guard).
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

// What Verus knows of the plain types that a plan describes a program with, and of a contract's.
use coral_plan_ir as _;
use coral_plan_verifier as _;

pub mod builder;
pub mod calls;
#[cfg(test)]
mod cases;
pub mod checked;
mod compose;
pub mod emit;
pub mod head;
pub mod ids;
pub mod ir;
pub mod layout;
pub mod meaning;
pub mod proofs;
#[cfg(test)]
mod tests;
mod text;
pub mod why;

pub use compose::{emit, emit_with_notes};
pub use ir::Module;
pub use why::EmitError;
