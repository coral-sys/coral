//! What the emitter proves of a text, in the words of the backend that runs the file compiled from
//! it.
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

pub mod codecs;
pub mod copies;
pub mod example;
pub mod expert_list;
pub mod kinds_alike;
pub mod launch;
pub mod one_digest;
pub mod program;
pub mod program_lines;
pub mod reading;
pub mod readings;
pub mod right;
pub mod whole_plan;
pub mod witness;
