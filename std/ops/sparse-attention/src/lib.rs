//! The operators of attention over the last tokens and over entries, where an entry stands for a
//! block of tokens.
//!
//! The formulas are over the real numbers. How close a kernel's result has to be is decided by the
//! kernel tests, and no proof uses it.
//!
//! | id | words | inputs |
//! |---|---|---|
//! | `coral/block-entry` | block, before, width, format | values and gates, one row a step |
//! | `coral/lookup-in-block` | block, width | a position; a table |
//! | `coral/lookup-back` | rows, width, back | a position; a table |
//! | `coral/hadamard` | rows, width, format | rows |
//! | `coral/attend-blocks` | heads, width, turned, group, window, block, chosen, format | queries; sinks; rows, one a step, in three parts; entries, one a closed block, in three; their choice |
//! | `coral/attend-taken-blocks` | heads, width, turned, group, window, block, words, format | those of `coral/attend-blocks`; a truth an entry in place of their choice |
//! | `coral/attend-block` | heads, width, turned, group, window, each, format | queries; sinks; rows, one a step, in three parts |
//! | `coral/unrotate-pairs` | heads, dim, format | rows; cosines; sines |
//! | `coral/grouped-matmul` | groups, out, in, format | a row; weight |
//!
//! Each is a [`Meaning`](coral_op_shaped::shaped::Meaning). What Coral requires of such an operator
//! is proved once, in `coral_op_shaped::shaped`. Which entries a token reads is defined in
//! `coral-op-dense` (`coral/block-choice`).
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

pub mod attend;
pub mod entry;
pub mod taken;
