//! **What a kernel's result should be, and how far it may be off** (coral-oracle): the exact value
//! of each operator in 64-bit numbers, one table of tolerances for all operators, one rule for the
//! steps inside a kernel that no output holds, and the plain mistakes that a kernel's inputs have
//! to show.
//!
//! In go a unit's operators, the numbers of its inputs and what its outputs hold; out comes an
//! answer for each output ([`unit::judge`]). It knows no GPU and no launch: who runs a kernel reads
//! its bytes, by the views of its contract ([`views`]), and asks here.
//!
//! - [`unit`](mod@unit): the one call for who tests a kernel;
//! - [`fused`]: a unit's kernel on the host, right or with one listed mistake at one step, for who
//!   chooses its inputs;
//! - [`few`]: the same unit over the experts that its rows take, so that nobody decodes 256 of
//!   them;
//! - [`inputs`]: rows of numbers in which each operator's mistakes show, by the operator or by the
//!   ports of a unit; [`near_cut`]: the sampler's;
//! - [`oracle`]: an operator's words, its exact value with a bound of what the calculation itself
//!   may be off by, and a body's values node by node;
//! - [`policy`]: the table, an operator a row, and which mistakes are asked of each;
//! - [`judge`]: an output's bytes against the exact values by that table, copies bit for bit,
//!   choices by their operator's own words;
//! - [`mistakes`]: a wrong reference function for each plain mistake;
//! - `places`: an operator's formula, from which its mistakes and its rows of numbers come by
//!   program;
//! - [`questions`]: the names of what a tester asks and a step may leave open, for who prints them
//!   and who looks for them; [`longest`]: the longest request that a step can have, by numbers
//!   alone;
//! - [`views`]: which bytes of the buffers a contract's view names, for who reads and puts numbers.
//!
//! It is trusted to test and proves nothing: plain Rust, no part of a server.
#![forbid(unsafe_code)]

pub mod few;
pub mod fused;
pub mod inputs;
pub mod judge;
pub mod large;
pub mod longest;
pub mod mistakes;
pub mod near_cut;
pub mod oracle;
mod places;
pub mod policy;
pub mod pull;
pub mod questions;
pub mod threads;
pub mod unit;
pub mod views;
