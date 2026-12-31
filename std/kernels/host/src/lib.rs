//! coral-kernel-host: kernels whose device is the host, proved to meet their contracts (see
//! `README.md`).
//!
//! - [`slice`](mod@slice): one part of a row-major array (`coral/slice`'s words), cut into an owned
//!   buffer.
//! - [`fill`]: the host fill kernel, a copy whose unit is the plan's own contract.
//! - [`contract`]: the host slice kernel as plan data: its contract and its launch digest.
//! - [`kernel`]: the host kernels as the runner runs them (`HostKernel`).
//! - [`either`]: two host kernels as one (`HostKernels`), the one kernel the check at open takes.
//! - [`made`]: the host kernel that makes bytes: FP4 codes in tiles, and their scales in the card's
//!   order.
//! - [`scaled`]: a part of codes and scales: the cut of the scales that belongs to a cut of the
//!   codes.
//! - [`scaled_unit`]: the host kernel that cuts such a weight: a GPU's codes with their scales
//!   behind them.
//! - [`weights`]: the slices and the copy as the one kernel that cuts and copies a deployment's
//!   weights.
//! - [`meets`]: the contract as core states it, and the proof that a run meets it.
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

pub mod contract;
pub mod either;
pub mod fill;
pub mod kernel;
pub mod made;
pub mod meets;
pub mod scaled;
pub mod scaled_unit;
pub mod slice;
pub mod weights;
