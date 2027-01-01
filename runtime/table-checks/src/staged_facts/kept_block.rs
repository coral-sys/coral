//! **The block that stays**: one step's words, kept in the host's memory from step to step and
//! overwritten in place, table by table. `written/` states what it promises of each table, so no
//! step reads a word back. A table already has empty words after the end that the last record had,
//! so only the words between the new end and that one are written.
//!
//! [`rows`] is what the owner of the request slots gives: the numbers of a row by its place in the
//! record.
pub mod beside;
pub mod block;
pub mod aux_inputs;
pub mod cells;
pub mod entries;
pub mod feed;
pub mod groups;
pub mod kept;
pub mod leaf;
pub mod listed;
pub mod lists;
pub mod picks;
pub mod room;
pub mod rows;
pub mod step;
pub mod step_words;
pub mod tables;
pub mod tables_written;
pub mod units;
pub mod whole;
mod whole_written;
pub mod writer;
pub mod windows;

#[cfg(test)]
mod closed_tests;
#[cfg(test)]
mod entries_tests;
#[cfg(test)]
mod whole_tests;
