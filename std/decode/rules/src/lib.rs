//! **Coral's decode rules** (`std/decode/rules`): how a request advances step by step, and what its
//! client was promised.
//!
//! - [`token`]: the left-to-right token rules: one token a step (`SampleOne`), cut at a stop token
//!   and the budget, each token a pick the `Sample` op accepts.
//! - [`block`]: block refinement: a block of places filled in any order over several rounds
//!   (`BlockRefine`).
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        unused_variables,
        reason = "ghost-only items and the values only they read are erased by plain cargo"
    )
)]

// Planted negative controls only: plain cargo must never build a sabotaged crate (publish.py checks
// this guard).
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

pub mod block;
pub mod token;
