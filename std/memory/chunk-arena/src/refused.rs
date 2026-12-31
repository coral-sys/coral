//! Why something was not done, by name. A module of their own: Verus generates accessors for what
//! an answer carries, without documentation, so this one allows that and holds nothing else.
#![allow(
    missing_docs,
    reason = "Verus generates undocumented accessors for variants that carry data"
)]
use vstd::prelude::*;

verus! {

/// Why a size of chunks is not taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkSizeRefused {
    /// The driver names no unit.
    NoUnit,
    /// The size is zero.
    Zero,
    /// The size is no multiple of the driver's smallest unit.
    NoMultiple {
        /// The unit.
        unit: u64,
    },
}

/// Why a lease got no further place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeaseRefused {
    /// No chunk is free. Some may be once the launches in flight are over.
    NoChunk,
    /// The region has as many chunks as it may.
    AtCap,
    /// What is left was promised to other regions, and this one has its own floor.
    Promised,
    /// The region has no such place.
    Outside,
    /// The lease already has a higher place.
    OutOfOrder,
    /// So many hold the place that one more cannot be counted.
    TooMany,
    /// The driver refused, with its own number.
    Driver(i32),
}

/// Why a region was not made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionRefused {
    /// It has no place.
    Empty,
    /// All regions together have more places than a number of 32 bits can say.
    TooLarge,
    /// It wants to be sure of more chunks than are left beside what others were promised.
    FloorTooHigh,
    /// The driver refused the addresses, with its own number.
    Driver(i32),
}

/// Why no item was given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreRefused {
    /// Every item is held, or a launch in flight may still touch it.
    NoItem,
    /// Its memory: [`LeaseRefused::NoChunk`] says that somebody has to give something back first.
    Memory(LeaseRefused),
}

/// What the next launch of a holder has to do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Readiness {
    /// It may go.
    Usable,
    /// A chunk came to one of its places: the launch has to fill what is bare.
    Bare,
    /// A launch of another queue fills one of its places for a neighbour: it has to be over first.
    Behind {
        /// That launch.
        launch_id: u64,
    },
}

/// What the next launch that uses an item has to do.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NextUse {
    /// It may go.
    Go,
    /// Its memory is new and holds what others left: the launch stores zeros in all of these
    /// addresses first, then its own bytes.
    Fill {
        /// From and to.
        ranges: Vec<(u64, u64)>,
    },
    /// A launch on another queue still fills memory that this item shares with a neighbour.
    Wait {
        /// It has to be over first.
        launch_id: u64,
    },
}

} // verus!
