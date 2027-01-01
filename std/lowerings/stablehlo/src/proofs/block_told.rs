//! **What is told of the attention over a request's last rows** (`emit/blocks/kept.rs`), by values
//! alone (`attends_window`): for each live row whose tables are right, and whose request has
//! numbers, each number of its result is the operator's, over the kept rows at the positions of its
//! window. It is what a note of the module says, and what a check holds a contract's node against.
//! Which arrays of a contract these values are is not said here.
//!
//! **Where a kept row's numbers come from is left open** ([`KeptLines`]): they may stand in the
//! pool as they are, or be made of codes and scales. Here they are the numbers of a line of the
//! pool.
//!
//! **All rows of the request count, and not this one alone** (`request_known`): the rows of a group
//! are multiplied with the same kept rows, and 0 times what is no number is no number. That a group
//! is of one request is asked where the step has groups (`groups_by_request`).
#[cfg(verus_keep_ghost)]
use crate::meaning::ops::HloValue;
use crate::meaning::{num::HloNum, HloMeaning, RunStart};
use crate::proofs::attention::PagedCall;
use crate::proofs::block_groups::{GroupSizes, SeatTables};
#[cfg(verus_keep_ghost)]
use crate::proofs::{block_groups::*, block_rounds::*, rows::real_of};
#[cfg(verus_keep_ghost)]
use coral_math::sum::sum_range;
#[cfg(verus_keep_ghost)]
use coral_real_axioms::exp;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// The kept rows of a pool: number `e` of line `l` on chip `c` in a run, as `(run, c, l, e)`.
pub ghost struct KeptLines {
    /// That number.
    pub number: spec_fn(RunStart, int, int, int) -> HloNum,
}

/// What the rows of a step ask, and of what.
pub ghost struct WindowAsked {
    /// Heads on this chip.
    pub heads: int,
    /// Numbers of a kept row, and of a head's query.
    pub width: int,
    /// So many positions a row reads, its own among them.
    pub window: int,
    /// `[rows, heads, width]`.
    pub query: HloMeaning,
    /// `[heads]`.
    pub sink: HloMeaning,
    /// The kept rows.
    pub kept: KeptLines,
    /// The step's tables in a run on a chip: the lists of pages, the lengths, the first rows.
    pub calls: spec_fn(RunStart, int) -> PagedCall,
    /// The host's tables of the groups, where the step has any.
    pub seats: Option<(GroupSizes, SeatTables)>,
}

/// The line of the pool at which position `j` of request `r` stands.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn line_at(x: PagedCall, r: int, j: int) -> int {
    x.listed(r, j / x.z.page) * x.z.page + j % x.z.page
}

/// The first position that a row at `own` reads.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn reads_from(own: int, window: int) -> int {
    if own - window + 1 <= 0 {
        0
    } else {
        own - window + 1
    }
}

impl WindowAsked {
    /// Number `e` of the kept row at position `j` of request `r`.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn number(self, at: (RunStart, int), r: int, j: int, e: int) -> HloNum {
        (self.kept.number)(at.0, at.1, line_at((self.calls)(at.0, at.1), r, j), e)
    }

    /// That kept row.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn row(self, at: (RunStart, int), r: int, j: int) -> Tensor {
        Seq::new(self.width as nat, |e: int| real_of(self.number(at, r, j, e)))
    }

    /// Head `h` of row `t`'s query.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn asks(self, at: (RunStart, int), t: int, h: int) -> Tensor {
        Seq::new(self.width as nat, |e: int| real_of(at3((self.query)(at.0), at.1, t, h, e)))
    }

    /// The exponential of the score of the kept row at position `j` for head `h` of row `t`.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn pull(self, at: (RunStart, int), (t, r, h): (int, int, int), j: int) -> real {
        exp(scores(self.asks(at, t, h), self.width as u64)(self.row(at, r, j)))
    }

    /// **Number `e` of what head `h` of row `t` is to get**: the mean of the kept rows of its
    /// window by these exponentials, with the sink's among those that it is a mean over.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn answer(self, at: (RunStart, int), (t, r, h): (int, int, int), e: int) -> real {
        let own = (self.calls)(at.0, at.1).position(t, r);
        let (from, to) = (reads_from(own, self.window), own + 1);
        sum_range(|j: int| self.pull(at, (t, r, h), j) * self.row(at, r, j)[e], from, to) / (
        sum_range(|j: int| self.pull(at, (t, r, h), j), from, to) + exp(
            real_of(sink_at((self.sink)(at.0), at.1, h)),
        ))
    }

    /// The sinks and row `t`'s query are numbers.
    #[verifier::opaque]
    pub open spec fn row_known(self, at: (RunStart, int), t: int) -> bool {
        &&& forall|h: int, e: int|
            0 <= h < self.heads && 0 <= e < self.width ==> (#[trigger] at3(
                (self.query)(at.0),
                at.1,
                t,
                h,
                e,
            )) is Real
        &&& forall|h: int|
            0 <= h < self.heads ==> (#[trigger] sink_at((self.sink)(at.0), at.1, h)) is Real
    }

    /// **What the rows of request `r` read in this step are numbers**: each of its rows, at each
    /// position of that row's window.
    #[verifier::opaque]
    pub open spec fn request_known(self, at: (RunStart, int), r: int) -> bool {
        let x = (self.calls)(at.0, at.1);
        forall|t: int, j: int, e: int|
            #![trigger x.is_row_of(t, r), self.number(at, r, j, e)]
            x.is_row_of(t, r) && reads_from(x.position(t, r), self.window) <= j <= x.position(t, r)
                && 0 <= e < self.width ==> self.number(at, r, j, e) is Real
    }

    /// The step's tables are as a contract asks them, `live` rows being the step's.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn tables_hold(self, at: (RunStart, int), live: int) -> bool {
        let calls = (self.calls)(at.0, at.1);
        &&& calls.tables_right(live)
        &&& self.seats matches Some((z, x)) ==> seats_right(z, x, at, live) && groups_by_request(
            (z, x),
            calls,
            at,
            live,
        )
    }
}

/// **A group is of one request**: its first row is none before the first row of the request that a
/// row of the group is of.
#[verifier::opaque]
pub open spec fn groups_by_request(
    (z, x): (GroupSizes, SeatTables),
    calls: PagedCall,
    at: (RunStart, int),
    live: int,
) -> bool {
    forall|t: int, r: int|
        0 <= t < live && #[trigger] calls.is_row_of(t, r) && entry(x.seat, at, t) < z.groups
            ==> calls.start(r) <= entry(x.start, at, entry(x.seat, at, t))
}

/// A head's sink.
// verus-lint: allow(no-new-open-spec): an index by its number
pub open spec fn sink_at(v: HloValue, c: int, h: int) -> HloNum {
    (v.at)(c, seq![h])
}

/// **The attention of each live row over its window**: `out` is `[rows, heads * width]`, a row's
/// heads one behind the other.
#[verifier::opaque]
pub open spec fn attends_window(a: WindowAsked, out: HloMeaning) -> bool {
    forall|at: (RunStart, int), live: int, t: int, r: int, i: int|
        #![trigger a.tables_hold(at, live), (a.calls)(at.0, at.1).is_row_of(t, r), at2(out(at.0), at.1, t, i)]
        at.0.exact && a.tables_hold(at, live) && (a.calls)(at.0, at.1).is_row_of(t, r)
            && a.row_known(at, t) && a.request_known(at, r) && 0 <= i < a.heads * a.width ==> at2(
            out(at.0),
            at.1,
            t,
            i,
        ) == HloNum::Real(a.answer(at, (t, r, i / a.width), i % a.width))
}

} // verus!
