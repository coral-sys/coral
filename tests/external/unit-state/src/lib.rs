//! **A store of recurrent states from outside Coral, that hands out its own units**: a request has
//! one unit from the time it enters until it has left and its last record has ended. The unit has
//! one cell, and each step is written over the one before.
//!
//! [`store`] is the store. [`kind`] says where the plans have it, by Coral's own kind of recurrent
//! states. [`given`] proves that each state a plan reads is the request's own.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

pub mod given;
pub mod kind;
pub mod store;
