//! coral-witness-root-caller: what a checked caller of a serving root can conclude from the root's
//! contracts and lemmas alone, for each root of a language model: [`mi210`] calls
//! `coral-shared-mi210`, [`mi210_pictures`] calls `coral-gemma3-mi210-session`, [`h100`] calls
//! `coral-shared-h100`, [`h100_fp8`] calls `coral-qwen36-h100-fp8-session`, and [`h100_deepseek4`]
//! calls `coral-deepseek4-h100-session`, by one text (`calls.rs`). And [`claimed`] calls
//! `coral-runtime-serving` itself, and draws from its contracts the release claim of the very items
//! that it was given. [`claim_alone`] has the release claim and nothing else. Outside the claim:
//! nothing that ships depends on this crate. [`read_back`] calls `coral-runtime-serving`'s one
//! theorem, and says what a client read in the words of the rule that the session runs, tokens or
//! blocks. [`rows_alone`] reads the claim itself: which step a row that a call computes is.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "spec-only imports erased by plain cargo")
)]
#![allow(
    clippy::duplicate_mod,
    reason = "one text of calls, compiled once for each root"
)]

// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

pub mod claim_alone;
pub mod claimed;
pub mod h100;
pub mod h100_deepseek4;
pub mod h100_fp8;
pub mod mi210;
pub mod mi210_pictures;
pub mod read_back;
pub mod rows_alone;
