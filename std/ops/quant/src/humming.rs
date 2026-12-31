//! **The form in which Humming 0.1.19 reads FP4 weights on an H100.** The library's kernels stand
//! in `std/kernels/h100/kernels/sm90-humming`. Form 1 of [`crate::experts`] is this form;
//! everything else of this crate that knows it is in this module.
//!
//! [`tiles`] defines no operator: it says where the codes of an FP4 matrix are in the form that a
//! kernel reads. [`tiled_bytes`] makes that form from a checkpoint's bytes, and [`written`] proves
//! that it is what the operators of [`tiled`] and [`card_scales`] give.
pub mod card_scales;
pub mod tiled;
pub mod tiled_bytes;
pub mod tiles;
pub mod written;
