//! coral-runtime-output-streams: a part of the engine, the stream of each request: what is pushed
//! to it, in which order, and its end. `coral-runtime-execution` puts the parts together into the
//! session and states the end-to-end theorem.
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

pub mod release;
pub mod emit;
pub mod handoff;
pub mod stream;
