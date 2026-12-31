//! **Operators that compute**: what Coral requires of one, proved once for every operator that
//! states the length of each input and a formula for each number of its result ([`shaped`]), and
//! two such operators that belong to no model family.
//!
//! The formulas are over the real numbers. How close a kernel's result has to be is decided by the
//! kernel tests, and no proof uses it.
//!
//! | id | words | inputs |
//! |---|---|---|
//! | `coral/rms-scale` | rows, width, epsilon as numerator and denominator, format | rows |
//! | `coral/cut-gated-silu` | length, limit as numerator and denominator, format | gates; ups |
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

pub mod cut_gated_silu;
pub mod rms_scale;
pub mod shaped;
