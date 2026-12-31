//! **The real functions that operator meanings name and that Verus's reals do not define**: the
//! exponential, sine, cosine and pi, as uninterpreted spec functions. Trust assumption `real-functions`
//! (`trust/assumptions/real-functions.md`) says they are the usual functions and that the reference which
//! kernels are tested against (`tools/coral-oracle`) computes them. The facts assumed are the three
//! the op meanings use: `exp(x) > 0`, `pi > 0`, and that a number that is not negative has a square
//! root. No error bound, rounding fact or identity is assumed.
//!
//! Roots are defined in `coral-math`'s `real::root`; only the existence of square roots is assumed
//! here.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

use vstd::prelude::*;

verus! {

/// The exponential function.
pub uninterp spec fn exp(x: real) -> real;

/// The sine.
pub uninterp spec fn sin(x: real) -> real;

/// The cosine.
pub uninterp spec fn cos(x: real) -> real;

/// The number pi.
pub uninterp spec fn pi() -> real;

/// The exponential is positive.
pub axiom fn axiom_exp_pos(x: real)
    ensures
        exp(x) > 0real,
;

/// Pi is positive.
pub axiom fn axiom_pi_pos()
    ensures
        pi() > 0real,
;

/// `r` is the square root of `x`.
// verus-lint: allow(no-new-open-spec): what the axiom below is stated with
pub open spec fn is_square_root(r: real, x: real) -> bool {
    r >= 0real && r * r == x
}

/// The definition at three numbers: 3 is the square root of 9; -3, whose square is also 9, and 2
/// are not.
proof fn the_square_root_of_nine()
    ensures
        is_square_root(3real, 9real),
        !is_square_root(-3real, 9real),
        !is_square_root(2real, 9real),
{
}

/// Every real number that is not negative has a square root. This is true of the real numbers, but
/// Verus's reals alone do not give it.
pub axiom fn axiom_square_root(x: real)
    requires
        x >= 0real,
    ensures
        exists|r: real| is_square_root(r, x),
;

} // verus!
#[cfg(test)]
mod tests;
