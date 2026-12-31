//! Why a launch's arguments are refused: the cause, and which parameter, buffer or allocation it
//! is. (Why its integer facts are refused on real memory is coral-tester-facts' `ints_refusal`.)
use crate::ids::*;
use vstd::prelude::*;

verus! {

/// Why a frame has no sizes at some parameters, or arguments do not fit it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ArgsRefusal {
    /// Not one integer per parameter and one address per buffer.
    Lengths,
    /// The parameter is outside its range.
    ParamRange(ParamIx),
    /// Tile `tile` of allocation `alloc` has no size: it reads a coordinate or an unknown
    /// parameter, or leaves `i64`.
    TileValue {
        /// The allocation.
        alloc: u64,
        /// The tile.
        tile: u64,
    },
    /// Tile `tile` of allocation `alloc` has a negative size.
    TileNegative {
        /// The allocation.
        alloc: u64,
        /// The tile.
        tile: u64,
    },
    /// The tiles of the allocation up to `tile` leave `i64` together.
    TileSum {
        /// The allocation.
        alloc: u64,
        /// The tile.
        tile: u64,
    },
    /// The buffer names an allocation the frame does not have.
    BufferAlloc(BufferIx),
    /// The buffer's tiles run past its allocation's last tile.
    BufferTiles(BufferIx),
    /// The buffer's address is on another device than its allocation.
    Device(BufferIx),
    /// The buffer's address leaves `i64`, or its allocation would start below address 0.
    AddressRange(BufferIx),
    /// The buffer puts its allocation at another start than an earlier buffer of it does.
    StartDisagrees(BufferIx),
    /// The allocation's end leaves `i64`.
    AllocEnd(u64),
    /// The two allocations share a byte.
    AllocsOverlap(u64, u64),
}

} // verus!
