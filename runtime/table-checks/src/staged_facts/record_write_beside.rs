//! **The lists that divide a step's requests between two kernels** ([`SplitListTable`]). In a step
//! that takes pieces of prompts together with requests that have proposed tokens, one kernel takes
//! the short requests and another the pieces. Each is told of all requests, by a list in which the
//! other kernel's requests have no unit and no batch token. The host makes the lists from the
//! step's own tables; no kernel does. Verified startup reads off the plan's facts which list a
//! table is and where it lies, so this file names no kernel. `written::beside` says what each word
//! is, and `kept_block::beside` writes it.
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

/// Which list a table is. A batched request is short if it has a state before it and a place for a
/// state after each of its steps. Any other is a piece, which leaves one state, in its last place.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SplitListRole {
    /// For each request, the unit of its last state.
    LastUnits,
    /// The units that a short request writes, one for each place, and none for a piece.
    WordTo,
    /// The unit that a piece writes, and none for a short request.
    RunUnits,
    /// Where each request's steps begin, if short requests had no steps.
    RunStarts,
    /// Where each request's steps begin, if pieces had no steps.
    WordStarts,
    /// The units that a short request writes and then the one that it reads, and none for a piece.
    WordPlaces,
}

/// One list. Its words follow one another in the block from byte `at` on.
#[derive(Clone, Copy)]
pub struct SplitListTable {
    /// The store of states whose requests it divides, by its place in the list of stores.
    pub store: usize,
    /// How many units each request has a place for in that store.
    pub keeps: u32,
    /// Which list it is.
    pub word: SplitListRole,
    /// Its first byte in the block.
    pub at: usize,
    /// The kind of its words.
    pub kind: WordKindData,
    /// How many words it has.
    pub n: u32,
}

} // verus!
