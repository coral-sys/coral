//! **What a sum says of a number's bits, and what it does not** (`meaning::num::two`): 0 added
//! leaves them. Nothing is said of the bits of two numbers added, which is what a sum over the
//! chips gives where two chips give theirs, nor of any other integer, nor of another operation.
#[cfg(verus_keep_ghost)]
use crate::ir::{BinaryOperation, Element, Fold};
#[cfg(verus_keep_ghost)]
use crate::meaning::num::*;
use vstd::prelude::*;

verus! {

/// Zeros on either side leave the bits.
proof fn zeros_leave_the_bits(r: real)
    ensures
        ({
            let bits = HloNum::Held(Element::F32, r);
            &&& two(BinaryOperation::Add, Element::U32, bits, HloNum::Int(0)) == bits
            &&& two(BinaryOperation::Add, Element::U32, HloNum::Int(0), bits) == bits
        }),
{
    reveal(two);
}

/// **Two chips that both give their numbers give none**: the sum of two numbers' bits is no
/// number's that anybody knows, and is not said to be one, the same number on both or not.
proof fn two_chips_give_none(r: real, q: real)
    ensures
        ({
            let g = |p: int|
                HloNum::Held(
                    Element::F32,
                    if p == 0 {
                        r
                    } else {
                        q
                    },
                );
            folded(Fold::Add, Element::U32, g, 2) is Unknown
        }),
{
    reveal(two);
    reveal_with_fuel(folded, 3);
}

/// Another integer than 0, another operation, and a sum of floats say nothing of the bits.
proof fn nothing_else_is_said(r: real, n: int, op: BinaryOperation, e: Element)
    ensures
        ({
            let bits = HloNum::Held(Element::F32, r);
            &&& n != 0 ==> two(op, e, bits, HloNum::Int(n)) is Unknown && two(
                op,
                e,
                HloNum::Int(n),
                bits,
            ) is Unknown
            &&& !(op is Add) ==> two(op, e, bits, HloNum::Int(0)) is Unknown && two(
                op,
                e,
                HloNum::Int(0),
                bits,
            ) is Unknown
            &&& two(op, Element::F32, bits, HloNum::Int(0)) is Unknown
        }),
{
    reveal(two);
}

} // verus!
