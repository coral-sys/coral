//! coral-spec: the words of the release claim.
//!
//! - [`claim`]: what is claimed of a served session (`release_claim`) and of one run of it
//!   (`run_serves`). Begin here.
//! - [`model`]: what a model computes: its graph (`graph`), the values of a graph (`eval`,
//!   `value`), and what explains a value (`explanation`).
//! - [`serving`]: what a client asks and gets: requests and their auxiliary inputs, where a decode
//!   rule meets the graph (`links`), and responses.
//! - [`optimization`]: the checked rewrites of a model's graph, and that they keep its exact
//!   values.
//! - [`execution`]: what a server runs: memory, kernel contracts, sealed plans (`plan_verifier`),
//!   the devices of a collective (`communicators`), what is assumed of host work (`host`), and the
//!   invocation of a session (`run`, `session`).
//!
//! The claim reads every definition here, and nothing else stands here but three lemmas about a
//! private field (`tools/claim_home.py`): the core theorems and their proofs are in coral-theorems.
//! Depends only on vstd; plugin crates use only this public API (no hidden or feature-gated items).
#![forbid(unsafe_code)]

// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);
pub mod model;
pub mod optimization;
pub mod execution;
pub mod serving;
pub mod claim;
