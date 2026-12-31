//! coral-kernel-h100-experts-fp8: the contracts of the H100's kernels for the experts on 8-bit and
//! 4-bit weights. It is one of the crates that `coral-kernel-h100` is made of and shows under its
//! own paths. They build side by side, and none uses another.
//!
//! Plain Rust, no Verus. What the target's root says of its kernels rests on these texts, so they
//! are trusted.
#![forbid(unsafe_code)]

use coral_kernel_h100_builds::binaries;

pub mod contracts;
