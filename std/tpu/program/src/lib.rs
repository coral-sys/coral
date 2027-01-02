//! This crate models a compiled array program, in the style of StableHLO, as a list of lines, and
//! defines each line's value per element and chip. The same definitions are read over exact real
//! numbers and for any way of rounding. Moves, whole numbers, comparisons, maximum, minimum,
//! select, sort, and casts to a wider float are exact. Any other floating-point result depends only
//! on the line, the place, and the operands, so chips with equal operands agree, except where the
//! model leaves the result open, as for a take whose index is not a whole number. For each kind of
//! line, a proved lemma opens its definition at one place.
//!
//! The crate holds definitions and proofs only, with no `assume`, `admit`, or `external_body`.
//! Nothing in it runs or calls a compiler or a device, and no server uses it yet. That real chips
//! agree and compute as defined is a condition of the model, not a claim about hardware or
//! compilers.
#![forbid(unsafe_code)]
#![cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus adds undocumented accessors for the data of each variant"
    )
)]

// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

pub mod laws;
pub mod lines;
pub mod number;
pub mod steps;
pub mod sums;
pub mod value;
