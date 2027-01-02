//! **How the buffers of one logical device are distributed over eight TPU chips.** A cell's number
//! in its buffer is written in digits: one digit selects the chips that have the cell, and each
//! other digit is a dimension of a chip's array.
//!
//! An execution plan is made for one device with one memory, while each chip has arrays of its own.
//! This crate says which chips have which cell of a buffer and where in their array, both ways, and
//! what the bytes of each chip's array are. It calls no library and no device. All of it is in
//! [`buffers`]: first the definitions, and in the modules below them the lemmas and the functions.
#![forbid(unsafe_code)]

// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

pub mod buffers;
