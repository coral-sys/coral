//! **Element types, shapes and places in an array.**
use vstd::prelude::*;

verus! {

/// The type of an array's elements.
#[derive(Clone, Copy, PartialEq, Eq, Structural, Debug)]
pub enum Element {
    /// A truth value, in one byte.
    Bool,
    /// A signed whole number of 8 bits.
    I8,
    /// A signed whole number of 32 bits.
    I32,
    /// A signed whole number of 64 bits.
    I64,
    /// An unsigned whole number of 8 bits.
    U8,
    /// An unsigned whole number of 16 bits.
    U16,
    /// An unsigned whole number of 32 bits.
    U32,
    /// A floating-point number of 8 bits: 4 of exponent, 3 of mantissa, no infinities.
    F8E4M3Fn,
    /// A floating-point number of 16 bits: 8 of exponent, 7 of mantissa.
    Bf16,
    /// A floating-point number of 16 bits: 5 of exponent, 10 of mantissa.
    F16,
    /// A floating-point number of 32 bits: 8 of exponent, 23 of mantissa.
    F32,
}

/// The bytes of one element.
#[verifier::opaque]
pub open spec fn width(e: Element) -> nat {
    match e {
        Element::Bool | Element::I8 | Element::U8 | Element::F8E4M3Fn => 1,
        Element::U16 | Element::Bf16 | Element::F16 => 2,
        Element::I32 | Element::U32 | Element::F32 => 4,
        Element::I64 => 8,
    }
}

/// The number of elements of a shape. A shape without dimensions has one.
#[verifier::opaque]
pub open spec fn volume(s: Seq<u64>) -> int
    decreases s.len(),
{
    if s.len() == 0 {
        1
    } else {
        volume(s.drop_last()) * s.last()
    }
}

/// The place is inside the shape: one index for each dimension, each below its length.
#[verifier::opaque]
pub open spec fn inside(s: Seq<u64>, i: Seq<int>) -> bool {
    i.len() == s.len() && forall|d: int| 0 <= d < i.len() ==> 0 <= #[trigger] i[d] < s[d]
}

/// A place in flat order, the last dimension fastest.
#[verifier::opaque]
pub open spec fn flat(s: Seq<u64>, i: Seq<int>) -> int
    decreases s.len(),
{
    if s.len() == 0 {
        0
    } else {
        flat(s.drop_last(), i.drop_last()) * s.last() + i.last()
    }
}

/// The place with number `n` in flat order: the inverse of `flat`.
#[verifier::opaque]
pub open spec fn unflat(s: Seq<u64>, n: int) -> Seq<int>
    decreases s.len(),
{
    if s.len() == 0 {
        Seq::empty()
    } else {
        unflat(s.drop_last(), n / (s.last() as int)).push(n % (s.last() as int))
    }
}

} // verus!
