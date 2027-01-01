//! The submission records: the functions that make a device log entry, a ticket's tokens,
//! completion evidence or a captured graph's read-back. One trust assumption per record function,
//! in `trust/assumptions/`.
//!
//! - [`registration`]: the session authority, the only maker of logs and capture records: one of
//!   each for every device id of a session.
//! - [`grants`]: which memory a device id was given and which communicators it joined, and the two
//!   functions that record it.
//! - [`in_flight`]: what a failed call may have left running, and the function that records it.
//! - [`mark`]: which handle a device id of a session has, for proofs alone.
//! - `number`: the number of a session, which no other session has.
//! - [`tokens`]: the log, the tokens, the captures and the functions that write them.
//! - `entry_facts`: what these functions are proved with; it can make none of their values.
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

mod entry_facts;
pub mod grants;
pub mod in_flight;
pub mod mark;
mod number;
pub mod registration;
pub mod tokens;
