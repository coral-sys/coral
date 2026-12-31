//! What one GPU launches by itself, held against its build.
//!
//! - A kernel is launched over a grid; a library is called, and has none.
//! - A collective is called by all GPUs of the contract in one event
//!   ([`Builder::call_on_all`](crate::contract::Builder::call_on_all)): one that a GPU calls by
//!   itself would wait for peers that never come.
//! - Such a call is one event only if each GPU waits in it for the others: a broadcast can end on
//!   one GPU before another began.
use crate::contract::{Builder, LaunchBuild};
use crate::num::WhyNot;
use vstd::prelude::*;

verus! {

/// One GPU launches `build` as it is: a kernel over a grid of `sizes` sizes, a library over none,
/// and a collective as its part of a call of `all` GPUs alone.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn launched_as_it_is(sizes: nat, build: LaunchBuild, all: bool) -> bool {
    &&& build.block is Some <==> sizes > 0
    &&& build.together ==> all && build.waits
}

impl Builder {
    /// It is in the midst of a call of all GPUs, which it says GPU by GPU.
    // verus-lint: allow(no-new-open-spec): open to this crate alone, whose words build on it; a reader sees it closed
    pub open(crate) spec fn calls_all(self) -> bool {
        self.ranks.calls_all
    }
}

/// Why one GPU may not launch `build` over a grid of `sizes` sizes, as its part of a call of `all`
/// GPUs or by itself.
pub(crate) fn refuses_launch(sizes: usize, build: &LaunchBuild, all: bool) -> (r: Option<WhyNot>)
    ensures
        r is None ==> launched_as_it_is(sizes as nat, *build, all),
{
    if build.together && !all {
        return Some(
            "a collective is called by all GPUs together, `call(build, each![q < N: { .. }])`: one alone would wait for peers that do not call",
        );
    }
    if build.together && !build.waits {
        return Some(
            "one GPU can end before another began: a call of all GPUs together is of a collective in which each waits for the others",
        );
    }
    match (build.block.is_some(), sizes > 0) {
        (true, false) => Some("a kernel is launched over a grid, `launch([..], build { .. })`"),
        (false, true) => Some("a library has no grid: `call(build { .. })`"),
        _ => None,
    }
}

} // verus!
#[cfg(test)]
#[path = "launches_tests.rs"]
mod tests;
