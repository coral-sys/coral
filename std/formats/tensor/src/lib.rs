//! Coral format plugin: checkpoint files and number formats of tensors (see `README.md`).
//!
//! - `finite`: whether every number in an array is finite, from the exponent bits.
//! - `within`: whether every number in an array is at most a power of two in magnitude, from the
//!   exponent bits.
//! - [`widened`]: a 16-bit brain floating-point number as the 32-bit number of the same value.
//! - [`numeric`]: the plain number formats, as codec plugins.
//! - `numeric_edges`: what each plain format decodes at its edge bit patterns (largest, infinities,
//!   NaNs, smallest, zeros, integer bounds).
//! - [`powers`]: a power of two in a byte (E8M0), alone.
//! - [`bounded`]: a whole number in a byte, between two bounds, and no number outside of them.
//! - [`bounded_words`]: the same for eight bytes, a signed number.
//! - [`place`]: where a library's list of formats holds one, by its type.
//! - [`quant`]: the scaled number formats (FP8, MXFP4, NVFP4): a code times a scale that a block of
//!   codes shares.
//! - [`lists`]: lists of these formats, for a deployment to link.
//! - [`safetensors`]: the safetensors header, read with proved code.
//! - `json`: the lexical pieces of canonical JSON the header reader is built from.
#![forbid(unsafe_code)]
#![allow(
    clippy::question_mark,
    reason = "verified exec code keeps the match form Verus has specifications for"
)]
#![allow(
    clippy::char_lit_as_u8,
    reason = "Verus has no byte literals; `'x' as u8` spells an ASCII byte of a format text as its character"
)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

// Planted negative controls only: plain cargo must never build a sabotaged crate (publish.py checks
// this guard).
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

pub mod bounded;
pub mod bounded_words;
mod finite;
mod json;
pub mod lists;
pub mod numeric;
mod numeric_edges;
pub mod place;
pub mod powers;
pub mod quant;
pub mod safetensors;
pub mod widened;
mod within;
