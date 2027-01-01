//! **Results that somebody writes down for the kernels of a plan with a layer** (README): zeros
//! where an operator rounds, the exact value where it copies. The crate proves that such a result
//! meets the kernel's contract from any memory in which the kernel's facts hold. Outside the claim:
//! nothing that ships depends on this crate.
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

pub mod block_copy;
pub mod brought;
pub mod bytes;
pub mod check;
pub mod copied_out;
pub mod elements;
pub mod facts;
pub mod formats;
pub mod frame;
pub mod homes;
pub mod joined_rows;
pub mod last;
pub mod lengths;
pub mod met;
pub mod moved_facts;
pub mod named_items;
pub mod names;
pub mod never_empty;
pub mod operators;
pub mod others_there;
pub mod ports;
pub mod reads;
pub mod rows;
pub mod session;
pub mod starts;
pub mod steps;
pub mod tables;
pub mod told;
pub mod units;
pub mod values;
pub mod wished;
