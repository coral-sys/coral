//! **What becomes of a buffer's arrays** ([`BufferKind`]).
#![cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus adds undocumented accessors for the data of each variant"
    )
)]
use vstd::prelude::*;

verus! {

/// What becomes of a buffer's arrays. It is the same for all programs of a target.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BufferKind {
    /// Brought once, and only read.
    Weight,
    /// Each program that touches it takes it for good and gives it back: a store.
    InPlace {
        /// It stays in the large memory while a program runs. This changes times and no value; the
        /// compiler's options are made from it.
        stays: bool,
    },
    /// Nobody takes it for good, and each result is a new array: the tokens of a step, or a row
    /// that one program hands to another.
    MadeNew,
}

} // verus!
