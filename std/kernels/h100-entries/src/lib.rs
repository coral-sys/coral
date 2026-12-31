//! coral-kernel-h100-entries: the contracts of the H100's kernels for DeepSeek-V4's attention over
//! a window and over entries, and its drafter. It is one of the crates that `coral-kernel-h100` is
//! made of and shows under its own paths. They build side by side, and none uses another.
//!
//! Plain Rust, no Verus. What the target's root says of its kernels rests on these texts, so they
//! are trusted.
#![forbid(unsafe_code)]

use coral_kernel_h100_builds::{binaries, pools};

pub mod contracts;
