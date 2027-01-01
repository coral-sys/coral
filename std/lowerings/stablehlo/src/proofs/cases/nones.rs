//! **What a look for no number says of bits, and of which** (`meaning::num::none_in`): of the bits
//! of a real number, in the integers of its size, that they are of one. Nothing is said where the
//! bits and the integers do not belong together, nor of minus infinity.
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::num::*;
use vstd::prelude::*;

verus! {

/// The bits of a number of either format, in the integers of its size.
proof fn a_number_is_told(r: real)
    ensures
        none_in(HloNum::Held(Element::F32, r), Element::U32) == HloNum::Int(0),
        none_in(HloNum::Held(Element::Bf16, r), Element::U16) == HloNum::Int(0),
{
    reveal(none_in);
}

/// **Of a pair that does not belong together nothing is said**: an f32's bits in u16, a bf16's in
/// u32. Nor of what is no real number.
proof fn nothing_is_said_of_other_bits(r: real)
    ensures
        none_in(HloNum::Held(Element::F32, r), Element::U16) is Unknown,
        none_in(HloNum::Held(Element::Bf16, r), Element::U32) is Unknown,
        none_in(HloNum::Low, Element::U32) is Unknown,
        none_in(HloNum::Unknown, Element::U32) is Unknown,
{
    reveal(none_in);
}

} // verus!
