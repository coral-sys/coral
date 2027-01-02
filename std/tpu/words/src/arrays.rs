//! **Specification types for the arrays of a compiled TPU program**: an array on one chip, what a
//! program was compiled from, what it took and gave, and how its arrays are laid out on a chip.
//! They are ghost types for contracts. This crate makes no claim about any library or chip.
use vstd::prelude::*;

verus! {

/// What an array is: the format of its elements, as a number, and its lengths.
pub ghost struct ArrayKind {
    /// The format.
    pub element: nat,
    /// The bytes of one element of it.
    pub width: nat,
    /// The lengths, the slowest-running first.
    pub dims: Seq<nat>,
}

/// The bytes of an array of kind `k`.
#[verifier::opaque]
pub open spec fn size_of(k: ArrayKind) -> nat {
    k.dims.fold_left(k.width, |n: nat, d: nat| n * d)
}

/// What the array of one chip holds, or will hold once the call that makes it has succeeded.
pub ghost struct ChipBytes {
    /// The chip.
    pub chip: int,
    /// What it is.
    pub kind: ArrayKind,
    /// Its bytes, row-major, whatever their order on the chip is.
    pub bytes: Seq<u8>,
}

/// **An array of one chip that has specified contents.**
pub trait HoldsBytes {
    /// What it holds. **It has a meaning only once the call that makes the array has succeeded**:
    /// before that, no implementation promises these bytes.
    spec fn holds(&self) -> ChipBytes;
}

/// The arrays of one chip, in the program's order.
pub ghost struct ChipLists {
    /// The arrays.
    pub arrays: Seq<ChipBytes>,
}

/// What a program took and gave, chip by chip.
pub ghost struct RanLists {
    /// What it took.
    pub takes: Seq<ChipLists>,
    /// What it gave. It has a meaning only once the call has succeeded.
    pub gives: Seq<ChipLists>,
}

/// The arrays of each chip are of the kinds `kinds`, in this order.
#[verifier::opaque]
pub open spec fn are_of(lists: Seq<ChipLists>, kinds: Seq<ArrayKind>) -> bool {
    forall|c: int|
        0 <= c < lists.len() ==> (#[trigger] lists[c]).arrays.map_values(|a: ChipBytes| a.kind)
            == kinds
}

/// The kind of a chip.
pub ghost struct ChipKind {
    /// Its name, as the library gives it.
    pub name: Seq<char>,
}

/// How one array is laid out in a chip's memory.
pub ghost struct ArrayOrder {
    /// The library's own text for the order of its axes and its tiles.
    pub text: Seq<char>,
}

/// **What a program was compiled from, and by what.** A contract identifies a program by these
/// values. Two compilations of one text may give two programs, and both have the same `Made`.
pub ghost struct Made {
    /// The SHA-256 of the text.
    pub text: Seq<u8>,
    /// The SHA-256 of the bytes of the compile options.
    pub options: Seq<u8>,
    /// The SHA-256 of the library.
    pub library: Seq<u8>,
    /// The kind of each chip that the library's client has, in the client's order: so their number
    /// too.
    pub chips: Seq<ChipKind>,
}

/// How a program's arguments and results are laid out in a chip's memory.
pub ghost struct ArrayLayouts {
    /// The arguments, in the program's order.
    pub takes: Seq<ArrayOrder>,
    /// The results, in the program's order.
    pub gives: Seq<ArrayOrder>,
}

/// **Each argument and each result is laid out as an array of its kind that the host sends**, where
/// `host` gives that layout. Then an uploaded array fits every such program, and a result of one
/// program fits the next. An array in another layout can have the right size and still be read as
/// other numbers, so equal sizes are not enough.
#[verifier::opaque]
pub open spec fn layouts_match_host(
    of: ArrayLayouts,
    host: spec_fn(ArrayKind) -> ArrayOrder,
    takes: Seq<ArrayKind>,
    gives: Seq<ArrayKind>,
) -> bool {
    of.takes == takes.map_values(host) && of.gives == gives.map_values(host)
}

} // verus!
