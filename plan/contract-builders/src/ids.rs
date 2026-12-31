//! The numbers of a contract that is being made: that of a launch, which no plan names, for the
//! contract itself counts its events; and a size that its caller picks.
use vstd::prelude::*;

verus! {

/// One launch of the contract.
#[derive(Clone, Copy)]
pub struct LaunchRef {
    /// Its event.
    pub event: usize,
}

/// A size that the caller picks. It is no number of the text: only [`within`](crate::grid::within)
/// takes it, which holds it against a need.
#[derive(Clone, Copy)]
pub struct PickedSize {
    pub(crate) n: usize,
}

impl PickedSize {
    /// It, as a number.
    // verus-lint: allow(no-new-open-spec): open to this crate alone, whose words build on it; a reader sees it closed
    pub open(crate) spec fn value(self) -> int {
        self.n as int
    }
}

} // verus!
