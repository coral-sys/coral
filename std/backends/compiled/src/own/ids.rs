//! The names that the owner of a device gives out. Each is good for the owner that gave it alone.
use std::fmt;
use vstd::prelude::*;

verus! {

/// **A value**: one chip's array that a session keeps. Only its owner makes one, and the name of a
/// value that was freed names nothing for ever.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeviceValue {
    pub(super) at: u32,
    /// How many values had this place before.
    pub(super) turn: u32,
}

} // verus!
impl fmt::Display for DeviceValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "value {}.{}", self.at, self.turn)
    }
}

verus! {

/// **A loaded program.**
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LoadedProgram {
    pub(super) at: u32,
}

impl LoadedProgram {
    /// Its place among the owner's programs, for proofs.
    pub closed spec fn place(&self) -> int {
        self.at as int
    }

    /// Whether the two are one program of the owner.
    pub fn same(self, other: LoadedProgram) -> (r: bool)
        ensures
            r == (self == other),
    {
        self.at == other.at
    }

    /// The same, for the files of the owner.
    pub(super) proof fn lemma_place(&self)
        ensures
            self.place() == self.at,
    {
    }
}

} // verus!
impl fmt::Display for LoadedProgram {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "program {}", self.at)
    }
}

verus! {

/// **A step that was submitted, or a call that was noted.** It has no `Clone`: one call, one
/// ticket. Steps, read-backs and noted calls share one line of numbers.
#[must_use = "a step is over for its owner only once somebody asked for its end"]
#[derive(Debug, PartialEq, Eq)]
pub struct StepTicket {
    pub(super) number: u64,
}

impl StepTicket {
    /// Its number, for proofs.
    pub closed spec fn at(&self) -> nat {
        self.number as nat
    }

    /// The same, for the files of the owner.
    pub(super) proof fn lemma_at(&self)
        ensures
            self.at() == self.number,
    {
    }
}

} // verus!
verus! {

/// **A read-back that was begun.** It has no `Clone`: its bytes are given once.
#[must_use = "the bytes stay in host memory until somebody takes them"]
#[derive(Debug, PartialEq, Eq)]
pub struct ReadTicket {
    pub(super) number: u64,
}

impl ReadTicket {
    /// Its number, for proofs.
    pub closed spec fn at(&self) -> nat {
        self.number as nat
    }

    /// The same, for the files of the owner.
    pub(super) proof fn lemma_at(&self)
        ensures
            self.at() == self.number,
    {
    }
}

} // verus!
