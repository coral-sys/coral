//! coral-memory-pools: the part of the engine that says who holds each page of the cache (`pool`),
//! what pages a request slot has, as a list (`held`), and who holds each unit of a recurrent state
//! (`units`).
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

pub mod cached;
pub mod host_cache;
pub mod front;
pub mod held;
pub mod pass_positions;
pub mod pool;
pub mod request_slots;
pub mod units;
