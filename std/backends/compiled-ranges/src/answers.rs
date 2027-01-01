//! What a [`RangeMap`](super::RangeMap) is asked with and answers with. A module of its own: Verus
//! generates accessors for what an answer carries, without documentation, so this one allows that
//! and holds nothing else.
#![allow(
    missing_docs,
    reason = "Verus generates undocumented accessors for variants that carry data"
)]
use std::fmt;
use vstd::prelude::*;

verus! {

/// The caller's number of one array. Each new one is above every one before it.
// verus-lint: allow(newtypes-at-home): the number of an array of this backend, which no other crate names
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LaidId(pub u64);

/// An array as it was laid.
#[derive(Clone, Copy, Debug)]
pub struct Owned {
    /// Its number.
    pub id: LaidId,
    /// Its first address.
    pub at: u64,
    /// Its bytes.
    pub len: u64,
}

/// What lies over a range, for a program that takes the range as one argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaidOver {
    /// One array was laid over just this range, and every byte of it is still its own.
    One(LaidId),
    /// No byte of the range belongs to an array.
    Nothing,
    /// Some bytes of the range belong to an array, and some to none.
    Short,
    /// Every byte belongs to an array, but to several, or to one that was laid over another range.
    Mixed,
}

/// The array that a part of a range belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inside {
    /// The array.
    pub id: LaidId,
    /// Where in the array the part begins, in bytes.
    pub offset: u64,
}

/// Bytes of a range that belong to one array.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PieceOver {
    /// Their first address.
    pub at: u64,
    /// How many they are. At least one.
    pub len: u64,
    /// The array, and where in it they begin.
    pub over: Inside,
}

/// Why a [`RangeMap`](super::RangeMap) refuses a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeRefusal {
    /// No addresses are left for an allocation of this length.
    NoAddresses,
    /// An array of no bytes: no byte could ever be its own.
    Empty,
    /// The range does not lie in one allocation.
    Outside,
    /// The number is not above every number before it.
    UsedId,
}

} // verus!
impl fmt::Display for RangeRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NoAddresses => "no addresses are left for an allocation of this length",
            Self::Empty => "an array of no bytes cannot lie on a range",
            Self::Outside => "the range does not lie in one allocation",
            Self::UsedId => "the array's number is not above every number before it",
        })
    }
}

impl std::error::Error for RangeRefusal {}
