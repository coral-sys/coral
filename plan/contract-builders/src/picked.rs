//! The sizes that the caller picks: each is held against what the launch needs
//! ([`within`](crate::grid::within)), and stands in the grid of a launch.
use crate::contract::Builder;
use crate::ids::PickedSize;
use crate::num::WhyNot;
#[cfg(verus_keep_ghost)]
use crate::said::constant;
use coral_plan_ir::data::*;
use coral_spec::execution::kernel_contract::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// Some launch of `k` has `n` in its grid.
pub closed spec fn in_a_grid(k: KernelContract, n: int) -> bool {
    exists|e: int, l: int, d: int| #[trigger] in_grid_at(k, n, e, l, d)
}

/// Size `d` of the grid of launch `l` of event `e` is `n`.
pub closed spec fn in_grid_at(k: KernelContract, n: int, e: int, l: int, d: int) -> bool {
    &&& 0 <= e < k.events.len() && 0 <= l < k.events[e].launches.len()
    &&& 0 <= d < k.events[e].launches[l].grid.len() && k.events[e].launches[l].grid[d] == constant(
        n,
    )
}

/// Whether `a` is `n` and nothing else.
fn is_constant(a: &AffineData, n: usize) -> (r: bool)
    ensures
        r ==> a.den() == constant(n as int),
{
    let r = a.linear.constant >= 0 && a.linear.constant as u64 == n as u64 && a.linear.terms.len()
        == 0 && a.linear.stride_terms.len() == 0 && a.words.len() == 0;
    proof {
        if r {
            assert(a.den().linear.terms =~= Seq::empty());
            assert(a.den().linear.stride_terms =~= Seq::empty());
            assert(a.den().words =~= Seq::empty());
        }
    }
    r
}

/// Whether some launch of `k` has `n` in its grid.
fn find_in_grid(k: &ContractData, n: usize) -> (r: bool)
    ensures
        r ==> in_a_grid(k.den(), n as int),
{
    for e in 0..k.events.len() {
        let ls = &k.events[e].launches;
        for l in 0..ls.len()
            invariant
                e < k.events@.len(),
                *ls == k.events@[e as int].launches,
        {
            let grid = &ls[l].grid;
            for d in 0..grid.len()
                invariant
                    e < k.events@.len() && l < ls@.len(),
                    *ls == k.events@[e as int].launches,
                    *grid == ls@[l as int].grid,
            {
                if is_constant(&grid[d], n) {
                    proof {
                        reveal(ContractData::den);
                        reveal(EventData::den);
                        reveal(LaunchData::den);
                        assert(k.den().events[e as int] == k.events@[e as int].den());
                        assert(k.den().events[e as int].launches[l as int] == ls@[l as int].den());
                        assert(k.den().events[e as int].launches[l as int].grid[d as int]
                            == grid@[d as int].den());
                        assert(in_grid_at(k.den(), n as int, e as int, l as int, d as int));
                    }
                    return true;
                }
            }
        }
    }
    false
}

/// Every size of `picked` stands in the grid of some launch of `k`.
pub closed spec fn all_in_grids(k: KernelContract, picked: Seq<PickedSize>) -> bool {
    forall|i: int| 0 <= i < picked.len() ==> in_a_grid(k, (#[trigger] picked[i]).value())
}

impl Builder {
    /// The sizes that the caller of the text picks.
    // verus-lint: allow(no-new-open-spec): open to this crate alone, whose words build on it; a reader sees it closed
    pub open(crate) spec fn sizes_picked(self) -> Seq<PickedSize> {
        self.picked@
    }
}

/// Why the sizes that the caller picked are not those of a contract like `k`.
pub(crate) fn refuses_sizes(k: &ContractData, picked: &Vec<PickedSize>) -> (r: Option<WhyNot>)
    ensures
        r is None ==> all_in_grids(k.den(), picked@),
{
    for i in 0..picked.len()
        invariant
            forall|j: int| 0 <= j < i ==> in_a_grid(k.den(), (#[trigger] picked@[j]).value()),
    {
        if !find_in_grid(k, picked[i].n) {
            return Some(
                "a size that the caller picks stands in no grid of a launch: `within(SIZE, NEED, MORE)`",
            );
        }
    }
    None
}

} // verus!
