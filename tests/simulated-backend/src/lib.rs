//! Coral's CPU device backend: one handle per simulated device over host memory. It is the device
//! of the fast tests and of the planted runs. This crate holds the backend over the simulated
//! device of `coral-simulated-driver` ([`backend`]). The kernels that run on it are
//! `coral-cpu-kernels` (`tests/cpu-kernels`).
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

// A device length is a `u64`, and the simulated memory is indexed by `usize`. `alloc` refuses a
// length that does not fit, but no proof needs that check: without it, on a narrower host, an
// allocation would be shorter than the range it reports.
#[cfg(not(target_pointer_width = "64"))]
::core::compile_error!("coral-simulated-backend: the host must be 64-bit");

pub mod backend;
