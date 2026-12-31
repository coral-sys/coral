//! The enums whose variants carry data. They are apart so that the lint exception below covers only
//! the accessors that Verus makes for them; plain cargo, which has none, still denies a missing
//! doc.
#![cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus adds undocumented accessors for the data of each variant"
    )
)]
use coral_spec::execution::memory::WordKind;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

/// What the plan's formats are.
pub enum CellFormat {
    /// `f32`, in 4 bytes.
    Float,
    /// `bf16`, in 2 bytes.
    Short,
    /// A whole number of this kind.
    Word(WordKind),
}

/// A format, as data.
#[derive(Clone, Copy)]
pub enum FormatTag {
    /// `f32`.
    Float,
    /// `bf16`.
    Short,
    /// A whole number.
    Word(WordKindData),
}

/// Where the numbers of an operator's written-down value come from.
#[derive(Clone, Copy)]
pub enum NumbersFrom {
    /// All are 0.
    Zeros,
    /// Each is 0 or stands in the first member of this port.
    Port(u64),
    /// Each is a word that a sampler gives, below this one.
    Words(u64),
}

/// What of a contract the crate does not know. It is no fault of the contract.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NotKnown {
    /// Its shape: an integer fact promised before its last event, an output that is not one whole
    /// cell an element, a value from the item before, or a copy into another format.
    Shape,
    /// Its events: of several, no one view of the last writes a whole output.
    Events,
    /// What this port reads: a length that is no plain number, or a count of members of which it is
    /// not shown that it is at least 1.
    Port(usize),
    /// The operator of this number, or the lengths that it is used with.
    Operator(usize),
    /// What this output stores, in its format.
    Output(usize),
    /// This integer fact that it promises at its end.
    Fact(usize),
}

/// Of which sessions a run is shown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shown {
    /// Of those that have told any tokens, or none.
    WithAnswers,
    /// Of those that have read nothing back yet. This host read, by its plan and its number there,
    /// is not known to be of a sampler's words by the three units before it.
    BeforeAnswers(usize, usize),
}

/// Why `session::check_session` shows nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NotShown {
    /// Something stopped the session.
    Stopped,
    /// The library does not read the plans' tables.
    Library,
    /// The plans' graph has no nodes and lengths.
    Graph,
    /// A unit, by its plan and its number there, of which this crate knows no result.
    Unit(usize, usize),
}

} // verus!
