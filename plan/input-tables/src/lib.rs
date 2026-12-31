//! coral-plan-input-tables: a part of the engine, a step's block: a list of columns of words, kept
//! from step to step and written in place. It knows nothing of plans or facts: which columns a plan
//! has, and what a block that says so means, are `coral-runtime-table-checks`'.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

pub mod column;
pub mod contiguous_copy;
mod contiguous_copy_proof;
pub mod layout;
pub mod table;
pub mod word;
