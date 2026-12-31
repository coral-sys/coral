//! **Device memory in chunks that move between kinds of state** while the server runs. A model opts
//! in; without it every buffer is allocated once at the start.
//!
//! - [`backing`]: what a driver does with mapped memory, and the size of a chunk
//! - [`arena`]: whose each chunk is, leases of places, and when a chunk may go to somebody else
//! - [`store`]: one kind of state, for whoever writes a model; four kinds in one arena, as an
//!   example, are in `tests/witness/chunk-arena`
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

pub mod arena;
pub mod backing;
mod refused;
pub mod store;
