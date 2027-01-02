//! **Shared definitions for TPU programs**: element types and their widths, the number of elements
//! of a shape, a place in an array as one number and back, and a vocabulary for what a compiled
//! program takes and gives. This crate holds definitions alone: no function that runs and no proof.
//!
//! [`shapes`] has the element types and shapes, [`arrays`] the arrays of each chip.
#![forbid(unsafe_code)]

// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

pub use arrays::*;

pub mod arrays;
pub mod shapes;
