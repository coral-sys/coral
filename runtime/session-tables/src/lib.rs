//! coral-runtime-session-tables: a part of the engine, the tables a session keeps: which record
//! wrote each cell, the step graph of each request, the rows it took in and the names of its inbox
//! blocks. `coral-runtime-execution` puts the parts together into the session and states the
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

pub mod aux_inputs;
pub mod cell_log;
pub mod cells;
pub mod ids;
pub mod lineage;
pub mod numbers;
pub mod origins;
pub mod origins_left;
pub mod refused;
pub mod request_slots;
