//! Read access to the lists that `SessionAllocations` keeps private, for inspection by
//! `execution_state::look`. No server calls it.
use super::*;

verus! {

impl SessionAllocations {
    /// The address range of every home, as it is now.
    pub(in crate::session) fn allocation_ranges_ref(&self) -> (r: &Vec<AllocationRange>)
        ensures
            r@ == self.homes(),
    {
        &self.list
    }

    /// The home of each allocation, plan by plan.
    pub(in crate::session) fn plans_ref(&self) -> (r: &Ragged<usize>)
        ensures
            *r == self.allocation_ranges_of_plans(),
            forall|p: int| #[trigger] r@[p] == self.of_plan(p),
    {
        &self.allocation_homes
    }
}

} // verus!
