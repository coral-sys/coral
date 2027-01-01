//! **What a step asks of V4's attention** (`StepAsks`): its rows' windows alone
//! ([`super::block_told`]), or beside them entries of closed blocks ([`super::entries_told`]).
//!
//! What the rows of a step go through is the same for both: they are laid in groups, each group is
//! answered by itself, the results are joined and come back to their rows. So that is proved once,
//! of whatever a row is owed (`gives_each_row`), and each of the two statements follows from it.
#[cfg(verus_keep_ghost)]
use super::{attention::*, block_rounds::at2, block_told::*, entries_told::*};
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, HloMeaning, RunStart};
use crate::proofs::{block_told::WindowAsked, entries_told::BlocksAsked};
use vstd::prelude::*;

verus! {

/// What a step asks.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost enum StepAsks {
    /// Each row its window.
    Window(WindowAsked),
    /// Each row its window, and entries.
    Entries(BlocksAsked),
}

impl StepAsks {
    /// The window's part, with the queries, the sinks and the step's tables.
    pub(crate) open spec fn near(self) -> WindowAsked {
        match self {
            StepAsks::Window(a) => a,
            StepAsks::Entries(a) => a.near,
        }
    }

    /// The step's tables on a chip in a run.
    pub(crate) open spec fn call(self, at: (RunStart, int)) -> PagedCall {
        (self.near().calls)(at.0, at.1)
    }

    /// Numbers of a row's result.
    pub(crate) open spec fn count(self) -> int {
        self.near().heads * self.near().width
    }

    /// The tables of requests, pages and entries are as a contract asks them.
    pub(crate) open spec fn lists_right(self, at: (RunStart, int), live: int) -> bool {
        &&& self.call(at).tables_right(live)
        &&& self matches StepAsks::Entries(a) ==> (a.far)(at.0, at.1).right(self.call(at), live)
    }

    /// And those of the groups too.
    pub(crate) open spec fn tables_hold(self, at: (RunStart, int), live: int) -> bool {
        self.near().tables_hold(at, live) && self.lists_right(at, live)
    }

    /// Row `t` of request `r` has all that it is owed a number for.
    pub(crate) open spec fn known(self, at: (RunStart, int), (t, r): (int, int)) -> bool {
        &&& self.near().row_known(at, t) && self.near().request_known(at, r)
        &&& self matches StepAsks::Entries(a) ==> a.entries_known(at, r) && a.choice_known(at, r)
    }

    /// Number `i` of what it is owed, its heads one behind the other.
    pub(crate) open spec fn owed(self, at: (RunStart, int), (t, r): (int, int), i: int) -> real {
        let w = self.near().width;
        match self {
            StepAsks::Window(a) => a.answer(at, (t, r, i / w), i % w),
            StepAsks::Entries(a) => a.answer(at, (t, r, i / w), i % w),
        }
    }
}

/// **Each live row has the numbers that it is owed.**
#[verifier::opaque]
pub(crate) open spec fn gives_each_row(a: StepAsks, out: HloMeaning) -> bool {
    forall|at: (RunStart, int), live: int, t: int, r: int, i: int|
        #![trigger a.tables_hold(at, live), a.call(at).is_row_of(t, r), at2(out(at.0), at.1, t, i)]
        at.0.exact && a.tables_hold(at, live) && a.call(at).is_row_of(t, r) && a.known(at, (t, r))
            && 0 <= i < a.count() ==> at2(out(at.0), at.1, t, i) == HloNum::Real(
            a.owed(at, (t, r), i),
        )
}

/// **For windows alone that is the attention over them.**
pub(crate) proof fn lemma_gives_windows(a: WindowAsked, out: HloMeaning)
    requires
        gives_each_row(StepAsks::Window(a), out),
    ensures
        attends_window(a, out),
{
    let asks = StepAsks::Window(a);
    assert forall|at: (RunStart, int), live: int, t: int, r: int, i: int|
        #![trigger a.tables_hold(at, live), (a.calls)(at.0, at.1).is_row_of(t, r), at2(out(at.0), at.1, t, i)]
        at.0.exact && a.tables_hold(at, live) && (a.calls)(at.0, at.1).is_row_of(t, r)
            && a.row_known(at, t) && a.request_known(at, r) && 0 <= i < a.heads
            * a.width implies at2(out(at.0), at.1, t, i) == HloNum::Real(
        a.answer(at, (t, r, i / a.width), i % a.width),
    ) by {
        reveal(gives_each_row);
        assert(asks.tables_hold(at, live) && asks.call(at).is_row_of(t, r) && asks.known(
            at,
            (t, r),
        ));
    }
    reveal(attends_window);
}

/// **With entries it is the attention over both.**
pub(crate) proof fn lemma_gives_entries(a: BlocksAsked, out: HloMeaning)
    requires
        gives_each_row(StepAsks::Entries(a), out),
    ensures
        attends_entries(a, out),
{
    let (asks, n) = (StepAsks::Entries(a), a.near);
    assert forall|at: (RunStart, int), live: int, t: int, r: int, i: int|
        #![trigger a.tables_hold(at, live), (n.calls)(at.0, at.1).is_row_of(t, r), at2(out(at.0), at.1, t, i)]
        at.0.exact && a.tables_hold(at, live) && (n.calls)(at.0, at.1).is_row_of(t, r)
            && n.row_known(at, t) && n.request_known(at, r) && a.entries_known(at, r)
            && a.choice_known(at, r) && 0 <= i < n.heads * n.width implies at2(
        out(at.0),
        at.1,
        t,
        i,
    ) == HloNum::Real(a.answer(at, (t, r, i / n.width), i % n.width)) by {
        reveal(gives_each_row);
        assert(asks.tables_hold(at, live) && asks.call(at).is_row_of(t, r) && asks.known(
            at,
            (t, r),
        ));
    }
    reveal(attends_entries);
}

} // verus!
