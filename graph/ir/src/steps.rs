//! Step counts of the checks. A check counts the plan items it visits, and its cost test shows that
//! the count grows in proportion to the plan.
use vstd::prelude::*;

verus! {

/// `a + b`, or `u64::MAX` when that does not fit.
pub fn add_steps(a: u64, b: u64) -> (r: u64) {
    a.saturating_add(b)
}

/// `a * b`, or `u64::MAX` when that does not fit.
#[allow(clippy::manual_saturating_arithmetic, reason = "u64::saturating_mul has no Verus specification")]
pub fn mul_steps(a: u64, b: u64) -> (r: u64) {
    a.checked_mul(b).unwrap_or(u64::MAX)
}

/// Adds `n` to a count of the work done.
pub fn count(steps: &mut u64, n: u64) {
    *steps = add_steps(*steps, n);
}

} // verus!
