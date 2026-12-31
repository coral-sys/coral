//! coral-runtime-table-checks: a part of the engine, a record's batch and names, and the check that
//! its staged tables meet the facts its plan states. `coral-runtime-execution` puts the parts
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

pub mod batch;
pub mod cell_join;
pub mod frame_names;
pub mod names_carry;
pub mod pieces_beside;
pub mod same_word;
pub mod request_cells;
pub mod served_list;
pub mod served_shown;
pub mod session_library;
pub mod staged_facts;
pub mod state_served;
pub mod state_records;
pub mod store_driver;
pub mod told_shown;
pub mod store_served;
pub mod stores;
pub mod unit_restore;
