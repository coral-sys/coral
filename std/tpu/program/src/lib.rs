//! This crate models a compiled array program, in the style of StableHLO, as a list of lines, and
//! defines each line's value per element and chip. The same definitions are read over exact real
//! numbers and for any way of rounding. Moves, whole numbers, comparisons, maximum, minimum,
//! select, sort, and casts to a wider float are exact. Any other floating-point result depends only
//! on the line, the place, and the operands, so chips with equal operands agree, except where the
//! model leaves the result open, as for a take whose index is not a whole number. For each kind of
//! line, a proved lemma opens its definition at one place. The crate also defines which exact bytes
//! a list of lines is written as, and its running printer is proved to write just those bytes. It
//! also writes single elements out as a table of operations at places that are linear forms of
//! digits, and its running code computes what each move does to such a place, finds an equal entry,
//! and is proved to answer right for every place at once. It walks over a program from an element
//! back to what it is made of, and is proved to write entries that have the value of the program's
//! elements in every run in which each word that the walk read, a number that the program takes
//! from an array, is a whole number, in the range that the caller gave for it if there is one. The
//! walk does not check those ranges. And it lists all that an entry of the table depends on.
//!
//! Verus checks the crate, with no `assume`, `admit`, or `external_body`. The printer and the code
//! on places, entries and walks run. They call no compiler and no device, and no server uses them
//! yet. That real chips agree and compute as defined, and that compilers read those bytes as
//! modeled, are conditions of the model, not claims about hardware or compilers.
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

pub mod kept;
pub mod known_numbers;
pub mod laws;
pub mod leaves;
pub mod lines;
mod met;
pub mod number;
pub mod number_laws;
pub mod order;
pub mod place_words;
pub mod places;
pub mod steps;
pub mod sums;
pub mod table;
pub mod text;
mod truths;
pub mod value;
pub mod walk;
pub mod written;
pub mod written_elements;
pub mod written_out;
