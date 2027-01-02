//! **Linear maps between places.** A point of a value is the chip, then the place: one list of
//! whole numbers. Each line that moves elements reads its operand at a linear map of the point.
use vstd::prelude::*;

verus! {

/// `base + ks[0] * p[0] + ks[1] * p[1] + ..`
#[derive(Clone)]
pub struct PointMap {
    /// What is added.
    pub base: i64,
    /// A factor for each number of the point.
    pub ks: Vec<i64>,
}

pub(crate) open(crate) spec fn sum_to(ks: Seq<i64>, p: Seq<int>, n: nat) -> int
    decreases n,
{
    if n == 0 {
        0
    } else {
        sum_to(ks, p, (n - 1) as nat) + ks[n - 1] * p[n - 1]
    }
}

pub(crate) open(crate) spec fn lin(l: PointMap, p: Seq<int>) -> int {
    l.base + sum_to(l.ks@, p, l.ks@.len())
}

/// The place that a list of them names.
pub(crate) open(crate) spec fn place(m: Seq<PointMap>, p: Seq<int>) -> Seq<int> {
    Seq::new(m.len(), |d: int| lin(m[d], p))
}

/// Each of them is a map of points with `w` numbers.
pub(crate) open(crate) spec fn wide(m: Seq<PointMap>, w: int) -> bool {
    forall|d: int| 0 <= d < m.len() ==> (#[trigger] m[d]).ks@.len() == w
}

// ---------------------------------------------------------------- Inside a box
/// Each number of the point is below its length.
pub(crate) open(crate) spec fn boxed(sizes: Seq<u64>, p: Seq<int>) -> bool {
    p.len() == sizes.len() && forall|d: int| 0 <= d < p.len() ==> 0 <= #[trigger] p[d] < sizes[d]
}

} // verus!
