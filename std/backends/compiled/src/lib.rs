//! **A device that runs one compiled program at a time, over all its chips.**
//!
//! What such a device's own crate implements is `coral_backend_compiled_driver`: load a program,
//! bring an array to a chip, execute, wait, read back, close. [`own`] owns the arrays that a
//! session keeps there, and decides what may be sent. [`coral_backend_compiled_ranges`] says which
//! array each byte of the session's memory belongs to. [`seam`] is the device as a session sees it.
//! [`start_check`] is what a device asks of a program by itself as it opens. Whether a program is
//! the kernel of its launches asks `coral_backend_compiled_fit`, at the start.
//!
//! **Verus checks the whole crate**, but for the plain parts that `README.md` names. What it proves
//! rests on what the driver promises; `README.md` says what else is trusted.
#![forbid(unsafe_code)]
#![allow(
    clippy::redundant_field_names,
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a field pattern `x` out as `x: x`"
)]
#![allow(
    clippy::len_zero,
    clippy::manual_unwrap_or_default,
    clippy::manual_unwrap_or,
    reason = "a proof speaks of a list by its length, and of each arm of a match"
)]
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, when the device opens, and carries the words that an operator reads"
)]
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

pub mod own;
pub mod seam;
pub mod start_check;
