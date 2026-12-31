//! One small run whose prompt has a picture, written out as data (README). A picture of two rows is
//! computed by a step of its own, two rows of the prompt read it, and the token that the client
//! gets was computed from them. `together` proves that all ten assumptions of the claim hold of
//! this one run, with the conditions that they ask first, and that what the claim says of a
//! request's picture is true of it. Outside the claim: nothing that ships depends on this crate.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "every item is a specification or a proof, so a plain build uses none of the imports"
    )
)]
// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

pub mod data;
pub mod views;
pub mod events;
pub mod seal;
pub mod reach;
pub mod run;
pub mod order;
pub mod units;
pub mod rows;
pub mod session;
pub mod steps;
pub mod picture;
pub mod arrive;
pub mod fits;
pub mod together;
