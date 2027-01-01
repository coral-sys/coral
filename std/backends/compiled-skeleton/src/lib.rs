//! The session over a device that runs compiled programs.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        dead_code,
        reason = "ghost structs that only proofs build, erased by plain cargo"
    )
)]

// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

pub mod claim;
pub mod copies;
pub mod host_work;
pub mod kernels;
pub mod lone;
pub mod made;
pub mod one_device;
pub mod own_values;
pub mod reads;
pub mod replayed;
pub mod rows;
pub mod sorted;
pub mod top;
pub mod uploads;
