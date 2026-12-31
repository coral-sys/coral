//! coral-kernel-h100-rows: the contracts of the H100's kernels for what works on each row of a step
//! by itself, and the joins of several GPUs. It is one of the crates that `coral-kernel-h100` is
//! made of and shows under its own paths. They build side by side, and none uses another.
//!
//! Plain Rust, no Verus. What the target's root says of its kernels rests on these texts, so they
//! are trusted.
#![forbid(unsafe_code)]

use coral_kernel_h100_builds::{binaries, picks};

pub mod contracts;
