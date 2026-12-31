//! Independent external Verus consumer and negative controls for the narrow serving specification.
//!
//! This crate exercises the generic serving specification (`Event`, `Response`, `Semantics`,
//! `prefix`, `answered`, `ordered_tokens`, `allowed_by`, `answer_allowed`) on small standalone
//! models without importing Coral's internal graph, planner, runtime, or hardware modules.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

pub mod form_of_rewrite;
pub mod invisible_round;
pub mod negative_controls;
pub mod one_rewrite;
pub mod seed_sensitive;
pub mod tiny_model;
