//! **The driver of a device that runs compiled programs**: what it is asked, and what it promises.
//!
//! [`driver`] has the trait, [`arrays`] what arrays, arguments and results are, and [`refusal`] why
//! a call failed. Nothing here decides anything, and no vendor is named.
#![forbid(unsafe_code)]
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

// What Verus knows of a program's data.
use coral_plan_ir as _;

pub mod arrays;
pub mod driver;
pub mod refusal;
