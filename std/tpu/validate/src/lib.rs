//! **Whether a compiled TPU program is what its operators' definitions say**: the part of a checker
//! that says what this means. The program of the chips and the definitions, each for one request,
//! are lists of lines in one language (`coral_tpu_program`). A tag says which element of a
//! definition each element of a value is ([`tags`]), and [`check::check`] gives a yes that is
//! proved to mean that every tag holds. This check has no rule for a line: it takes the tags that
//! its caller answers for, and refuses every other. It names no operator and no model.
#![forbid(unsafe_code)]
#![allow(
    clippy::ptr_arg,
    clippy::manual_range_contains,
    clippy::match_like_matches_macro,
    clippy::manual_map,
    clippy::len_zero,
    clippy::vec_init_then_push,
    non_shorthand_field_patterns,
    unused_variables,
    reason = "a proof speaks of a vector's view and length, the prover takes no closure here, and some names are read by the proof alone"
)]

// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

pub mod apart;
pub mod check;
pub mod every_run;
pub mod linear;
mod moves;
mod never_lost;
pub mod own_tags;
mod points;
mod reads;
mod rules;
pub mod tags;
