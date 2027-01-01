//! **A compiled program's data against the contract of the launch that names it.** The plan is
//! proved from its contracts, so a program that takes or gives other bytes than its contract says
//! would make the record of a run false. A start asks this of every launch before it opens a chip.
//!
//! What stays believed is that the data are what the program does.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]

// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

mod apart;
pub mod bytes;
pub mod chips;
pub mod copies;
mod cover;
pub mod data;
pub mod dealt;
mod groups;
mod misfit;
pub mod formats;
pub mod named;
pub mod named_words;
pub mod one_array;
pub mod outlasts;
mod pieces;
pub mod operators;
mod places;
pub mod plans;
mod reads;
pub mod said;
pub mod sent_back;
mod sides;
mod slots;
mod steps;
pub mod taken;
pub mod two_plans;

pub use misfit::ProgramMisfit;
