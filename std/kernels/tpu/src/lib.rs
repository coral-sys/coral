//! coral-kernel-tpu: the kernels of a mesh of TPU chips, which is one device to a plan (see
//! `README.md`). A kernel is a program that the lowering (`std/lowerings/stablehlo`) has written
//! and XLA compiled; one launch runs it once on all chips. The arrays that it takes say
//! [`binaries`], what it does [`contracts`].
//!
//! Plain Rust, no Verus. What [`declared`] gives is what the target's root says that its kernels
//! are, so [`binaries`], [`contracts`], [`pools`] and [`launch_digests`] are trusted (assumption
//! `kernel-declarations`). The catalog is not: a startup asks [`declared::declared`] by itself and
//! compares.
#![forbid(unsafe_code)]

pub mod binaries;
pub mod catalog;
pub mod contracts;
pub mod declared;
pub mod launch_digests;
pub mod pools;
pub mod programs;
pub mod v6e;
