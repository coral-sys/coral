//! The model of a device that runs compiled programs: its memory, one program run, and what a
//! history of calls is to the claim.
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

pub mod calls;
pub mod declared;
pub mod ends;
pub mod exact;
pub mod fits;
pub mod history;
pub mod keeps_events;
pub mod kinds;
pub mod known;
pub mod laid;
pub mod noted;
pub mod program;
pub mod ranges;
pub mod story;
pub mod told;
pub mod whole;
