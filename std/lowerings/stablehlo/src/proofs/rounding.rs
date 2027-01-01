//! **The rounding of a row to 8 bits, group by group** (`coral/quant-mx`, `coral/mx-codes`,
//! `coral/mx-scales`): that the text of [`crate::emit::rounding`] gives the operators' own numbers.
//!
//! The operator doubles a group's scale by two until the group fits, and takes the nearest of 127
//! numbers. The text doubles by eight fixed powers of two, some or none of them, takes a whole part
//! and looks at what is left. In pieces:
//! - [`parts`]: some of the fixed powers get where doubling by two gets;
//! - [`scales`]: so a group's scale is the operator's;
//! - [`quarters`]: the whole part and four comparisons give the nearest half, of two equally near
//!   ones the one that is whole;
//! - [`codes`]: that is the operator's nearest number, for every size;
//! - [`groups`]: a row, cut into its groups and put together again.
use vstd::prelude::*;

pub mod codes;
pub mod groups;
pub mod parts;
pub mod quarters;
pub mod reals;
pub mod row;
pub mod scales;
pub mod text;

verus! {

/// `n` is the nearest whole number to `2 r`, and the even one of two equally near ones: `r` counted
/// in halves.
pub(crate) open spec fn is_nearest(r: real, n: nat) -> bool {
    let off = 2real * r - (n as real);
    &&& -0.5real <= off <= 0.5real
    &&& off == 0.5real || off == -0.5real ==> n % 2 == 0
}

} // verus!
