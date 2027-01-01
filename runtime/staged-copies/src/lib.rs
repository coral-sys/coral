//! coral-runtime-staged-copies: a part of the engine, what a GPU's log of submitted entries leaves
//! in its memory, and the channel by which the steps' entries deliver the bytes of one region of a
//! GPU. `coral-runtime-execution` puts the parts together into the session and states the
//! end-to-end theorem.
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

pub mod channel;
pub mod log;
