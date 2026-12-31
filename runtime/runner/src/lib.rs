//! coral-runtime-runner: a part of the engine, the runner that submits a plan's events and proves
//! their order, and the loader of checkpoint files. `coral-runtime-execution` puts the parts
//! together into the session and states the end-to-end theorem.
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

pub mod host_memory;
pub mod host_units;
pub mod loader;
pub mod runner;
