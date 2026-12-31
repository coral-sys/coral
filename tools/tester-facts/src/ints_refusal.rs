//! Why a unit's integer facts are refused on real memory (`int_facts::ints_ok`): the cause, and
//! which fact it is.
use vstd::prelude::*;

verus! {

/// Why a fact is refused.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum IntsCause {
    /// It is a `Stores` fact: a claim about values, not an integer fact.
    Stores,
    /// Its rank is not its number of bounds.
    Rank,
    /// A bound has no value without coordinates.
    Bound,
    /// It has more points than are listed (`box_points::MAX_POINTS`) or, where it lists none,
    /// walked (`box_points::MAX_WALKED`).
    TooManyPoints,
    /// A guard has no value at a point: an index word is not known, or a value leaves `i64`.
    GuardUndefined,
    /// The conclusion, or the value that must differ, has no value at a guarded point.
    ValueUndefined,
    /// The conclusion is negative at a guarded point.
    Negative,
    /// Two guarded points have one value.
    Duplicate,
    /// An `Apart` fact's right family has a value its left family has, at guarded points.
    Shared,
}

/// A refused fact.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct IntsRefusal {
    /// Its index in the list.
    pub fact: u64,
    /// Why.
    pub cause: IntsCause,
}

} // verus!
