//! coral-kernel-h100-builds: what the contracts of the H100 name: each build with its parameters
//! ([`binaries`]), the library's builds by rows ([`picks`]) and the sizes of the pools ([`pools`]).
//! A crate below theirs, so that they build side by side. `coral-kernel-h100` shows all of it under
//! its own paths.
//!
//! Plain Rust, no Verus. What the target's root says of its kernels rests on all of it, so it is
//! trusted.
#![forbid(unsafe_code)]

pub mod binaries;
pub mod picks;
pub mod pools;
