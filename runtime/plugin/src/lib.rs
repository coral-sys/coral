//! Coral startup: the open traits that a plugin implements, and the engine's own form of a request
//! and its output (`plugin`). A plugin depends on this crate and on `coral-spec`, never on
//! `coral-runtime-execution`; only a policy uses the engine. The plan verifier is a crate of its
//! own, `coral-plan-verifier`.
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

pub mod device_order;
pub mod plugin;

/// What the author of a step rule names: the rule's trait, with what it takes and gives.
/// `tests/external/plugin/src/rule.rs` has a whole rule. The words of its specification are in
/// [`plugin`]; the traits of a device's backend are in [`plugin::backend`].
///
/// A Verus build also exports `GhostAdvance`, `GhostCandidates`, `GhostCommit` and `GhostCut` (what
/// the four are to a specification), `Delivered` (one entry of what was delivered) and `Deliveries`
/// (all of them). They have no executable form, so a crate that plain cargo builds too imports them
/// under `#[cfg(verus_keep_ghost)]`.
pub use plugin::{
    Advance, Candidates, Chunk, Commit, CommitOutput, Depths, Ending, Few, StepOutput, Request,
    StepRule, TensorData, TensorRef,
};
#[cfg(verus_keep_ghost)]
pub use plugin::{GhostAdvance, GhostCandidates, GhostCommit, GhostCut, Delivered, Deliveries};
