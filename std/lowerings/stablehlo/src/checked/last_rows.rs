//! **The note of a read of a request's last rows** (`crate::emit::reads::last_rows`): which values
//! are the three tables of the step, which array is read, and which values say what stands at each
//! place and whether anything does. It is a note of values alone; which bytes of memory they are is
//! for whoever checks the module against a contract.
//!
//! **Where the tables are as a contract asks them, a true note reads the last rows**
//! (`lemma_note_reads`): of each row that the text reads for, its request's rows up to its own.
#[cfg(verus_keep_ghost)]
use super::note::ModuleValues;
use super::kept_lines::StepLines;
use crate::ir::Val;
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::HloNum, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{attention::*, last_rows::*, rows::typed_as, rows_stand::*};
use vstd::prelude::*;

verus! {

/// `seen` has for each row that is read for the last `places` rows of its request, the row itself
/// last, and `there` says at which places there is one. A position of the array has `wide` numbers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LastRowsNote {
    /// Rows of the step.
    pub rows: u64,
    /// Rows that are read for: all of them, or as many as `which` names.
    pub asked: u64,
    /// Requests that the tables have.
    pub requests: u64,
    /// Pages that a list has room for.
    pub listed: u64,
    /// Positions of a page.
    pub page: u64,
    /// Positions of the array.
    pub lines: u64,
    /// Numbers of a position.
    pub wide: u64,
    /// Places that each row sees.
    pub places: u64,
    /// The first row of each request, and behind the last one's how many rows there are.
    pub starts: Val,
    /// How many positions each request has on the pages that it lists.
    pub lens: Val,
    /// The pages of each request.
    pub lists: Val,
    /// The array that is read.
    pub array: Val,
    /// The rows that are read for, by their numbers; none where it is each row of the step.
    pub which: Option<Val>,
    /// The request of each row of the step.
    pub each_request: Val,
    /// And its own position there.
    pub each_own: Val,
    /// The request of each row that is read for.
    pub request: Val,
    /// And its own position.
    pub own: Val,
    /// The line of the array of each place.
    pub line: Val,
    /// Whether there is a row at a place.
    pub there: Val,
    /// The numbers of the rows.
    pub seen: Val,
}

/// Which row of the step a number names; -1, which is no row, for what is no number.
// verus-lint: allow(no-new-open-spec): the words of a note, which its users unfold
pub open spec fn named_row(x: HloNum) -> int {
    match x {
        HloNum::Int(t) => t,
        _ => -1,
    }
}

impl LastRowsNote {
    /// What is read.
    pub(crate) open spec fn read(self, b: ModuleValues) -> LastRows {
        LastRows {
            array: (b.m)(self.array),
            wide: self.wide as int,
            places: self.places as int,
            rows: self.asked as int,
            which: match self.which {
                None => |w: RunStart, c: int, u: int| u,
                Some(k) => |w: RunStart, c: int, u: int| named_row(index_at((b.m)(k)(w), c, u)),
            },
        }
    }

    /// How the lists of pages are laid out.
    pub(crate) open spec fn lists_laid(self) -> ListSizes {
        ListSizes {
            requests: self.requests as int,
            listed: self.listed as int,
            page: self.page as int,
        }
    }

    /// The array and the step's tables.
    pub(crate) open spec fn step_lines(self) -> StepLines {
        StepLines {
            rows: self.rows,
            requests: self.requests,
            listed: self.listed,
            page: self.page,
            lines: self.lines,
            wide: self.wide,
            places: self.places,
            starts: self.starts,
            lens: self.lens,
            lists: self.lists,
            array: self.array,
        }
    }

    /// `step_lines`, for running code.
    pub(crate) fn lines_of(&self) -> (r: StepLines)
        ensures
            r == self.step_lines(),
    {
        StepLines {
            rows: self.rows,
            requests: self.requests,
            listed: self.listed,
            page: self.page,
            lines: self.lines,
            wide: self.wide,
            places: self.places,
            starts: self.starts,
            lens: self.lens,
            lists: self.lists,
            array: self.array,
        }
    }

    /// The step's tables on a chip in a run, in the words that a contract's facts are said in.
    pub(crate) open spec fn calls(self, b: ModuleValues) -> spec_fn(RunStart, int) -> PagedCall {
        self.step_lines().calls(b)
    }

    /// The sizes are some, and an i32 counts what is made of them.
    pub(crate) open spec fn fits(self) -> bool {
        &&& 0 < self.places && 0 < self.wide && 0 < self.page && self.rows <= i32::MAX
        &&& self.listed * self.page <= i32::MAX && self.lines <= i32::MAX
        &&& self.lines as int % self.page as int == 0
    }

    /// The module has the values, and the tables have their types.
    pub(crate) open spec fn typed(self, b: ModuleValues) -> bool {
        &&& b.has(self.starts) && b.has(self.lens) && b.has(self.lists) && b.has(self.array)
        &&& b.has(self.there) && b.has(self.seen) && b.has(self.line)
        &&& b.has(self.each_request) && b.has(self.each_own) && b.has(self.request) && b.has(
            self.own,
        )
        &&& self.which matches Some(k) ==> b.has(k)
        &&& self.requests < u64::MAX && typed_as(
            (b.m)(self.starts),
            line_of_i32((self.requests + 1) as u64),
        )
        &&& typed_as((b.m)(self.lens), line_of_i32(self.requests))
        &&& typed_as((b.m)(self.lists), b.ty(self.lists)) && b.ty(self.lists).shape == seq![
            self.requests,
            self.listed,
        ]
        &&& typed_as((b.m)(self.each_request), line_of_i32(self.rows))
        &&& typed_as((b.m)(self.each_own), line_of_i32(self.rows))
    }

    /// The rows that are read for stand where they stand in the step.
    pub(crate) open spec fn picks(self, b: ModuleValues) -> bool {
        match self.which {
            None => self.request == self.each_request && self.own == self.each_own && self.asked
                == self.rows,
            Some(k) => {
                let row = line_of_i32(self.asked);
                &&& typed_as((b.m)(k), row)
                &&& (b.m)(self.request) == means::take_rows((b.m)(self.each_request), (b.m)(k), row)
                &&& (b.m)(self.own) == means::take_rows((b.m)(self.each_own), (b.m)(k), row)
            },
        }
    }

    /// The note is true of a module with these values.
    pub(crate) open spec fn holds(self, b: ModuleValues) -> bool {
        let size = (self.asked as int, self.places as int);
        let (request, own) = ((b.m)(self.request), (b.m)(self.own));
        &&& self.fits() && self.typed(b) && self.picks(b)
        &&& rows_stand(
            ((b.m)(self.starts), (b.m)(self.lens)),
            ((b.m)(self.each_request), (b.m)(self.each_own)),
            (self.rows as int, self.requests as int),
        )
        &&& finds_lines(
            size,
            self.lists_laid(),
            (request, own, (b.m)(self.lists)),
            ((b.m)(self.there), (b.m)(self.line)),
        )
        &&& takes_lines(
            size,
            ((b.m)(self.array), self.wide as int, self.lines as int),
            (b.m)(self.line),
            (b.m)(self.seen),
        )
    }

    /// Where a row of the step stands, by tables that are right.
    pub(crate) proof fn lemma_row_known(
        self,
        b: ModuleValues,
        w: RunStart,
        c: int,
        live: int,
        (t, r): (int, int),
    )
        requires
            self.holds(b) && (self.calls(b))(w, c).tables_right(live),
            (self.calls(b))(w, c).is_row_of(t, r),
        ensures
            0 <= t < self.rows,
            index_at((b.m)(self.each_request)(w), c, t) == HloNum::Int(r),
            index_at((b.m)(self.each_own)(w), c, t) == HloNum::Int(
                (self.calls(b))(w, c).position(t, r),
            ),
    {
        let x = (self.calls(b))(w, c);
        let (starts, lens) = ((b.m)(self.starts), (b.m)(self.lens));
        let n = self.requests as int;
        reveal(PagedCall::tables_right);
        assert(starts(w).ty == line_of_i32((n + 1) as u64) && lens(w).ty == line_of_i32(
            self.requests,
        )) by {
            reveal(typed_as);
        }
        assert forall|q: int| 0 <= q <= n implies (#[trigger] index_at(starts(w), c, q)) is Int by {
            reveal(PagedCall::tables_known);
            assert(inside(x.xs[4].ty.shape, seq![q])) by {
                reveal(inside);
            }
            assert((x.xs[4].at)(x.chip, seq![q]) is Int);
        }
        assert(index_at(lens(w), c, r) is Int) by {
            reveal(PagedCall::tables_known);
            assert(inside(x.xs[3].ty.shape, seq![r])) by {
                reveal(inside);
            }
            assert((x.xs[3].at)(x.chip, seq![r]) is Int);
        }
        assert forall|q: int| 0 <= q <= n implies x.start(q) == #[trigger] index_at(
            starts(w),
            c,
            q,
        )->Int_0 by {}
        assert(starts_rise(starts(w), c, n)) by {
            reveal(PagedCall::rows_by_request);
            assert forall|q: int| 0 <= q < n implies (#[trigger] index_at(starts(w), c, q))->Int_0
                <= index_at(starts(w), c, q + 1)->Int_0 by {
                assert(x.start(q) <= x.start(q + 1));
            }
            reveal(starts_rise);
        }
        assert(0 <= t < self.rows) by {
            reveal(PagedCall::rows_by_request);
            assert(0 <= x.start(r));
            lemma_starts_rise_to(starts(w), c, n, r + 1);
            assert(x.start(r + 1) <= x.start(n));
        }
        assert(stands_in_request((starts(w), lens(w)), c, (t, r))) by {
            reveal(PagedCall::lengths_right);
            assert(x.len(r) == index_at(lens(w), c, r)->Int_0);
        }
        reveal(rows_stand);
        let _ = index_at((b.m)(self.each_request)(w), c, t);
        let _ = index_at(starts(w), c, r);
    }

    /// **A true note reads the last rows**, by tables that are as a contract asks them.
    pub(crate) proof fn lemma_note_reads(self, b: ModuleValues)
        requires
            self.holds(b),
        ensures
            reads_last(self.read(b), self.calls(b), ((b.m)(self.seen), (b.m)(self.there))),
    {
        let (a, calls, z) = (self.read(b), self.calls(b), self.lists_laid());
        let at = ((b.m)(self.request), (b.m)(self.own));
        assert forall|w: RunStart, c: int, live: int, u: int, r: int|
            #![trigger calls(w, c).tables_right(live), calls(w, c).is_row_of((a.which)(w, c, u), r)]
            calls(w, c).tables_right(live) && 0 <= u < a.rows && calls(w, c).is_row_of(
                (a.which)(w, c, u),
                r,
            ) implies index_at((at.0)(w), c, u) == HloNum::Int(r) && index_at((at.1)(w), c, u)
            == HloNum::Int(calls(w, c).position((a.which)(w, c, u), r)) by {
            let t = (a.which)(w, c, u);
            self.lemma_row_known(b, w, c, live, (t, r));
            if let Some(k) = self.which {
                let which = (b.m)(k);
                assert(which(w).ty == line_of_i32(self.asked) && (b.m)(self.each_request)(w).ty
                    == line_of_i32(self.rows) && (b.m)(self.each_own)(w).ty == line_of_i32(
                    self.rows,
                )) by {
                    reveal(typed_as);
                }
                // What is no number names -1, and no request has such a row.
                assert(index_at(which(w), c, u) == HloNum::Int(t));
                lemma_picked_of(
                    (b.m)(self.each_request),
                    which,
                    (self.rows, self.asked),
                    (w, c, u),
                    t,
                );
                lemma_picked_of((b.m)(self.each_own), which, (self.rows, self.asked), (w, c, u), t);
            }
        }
        assert(rows_known(at, a, calls)) by {
            reveal(rows_known);
        }
        assert(calls_of(calls, (z, self.lines as int, a), (b.m)(self.lists))) by {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(
                self.lines as int,
                self.page as int,
            );
            vstd::arithmetic::mul::lemma_mul_is_commutative(
                self.lines as int / self.page as int,
                self.page as int,
            );
            assert forall|w: RunStart, c: int|
                (#[trigger] calls(w, c)).xs[2].ty == b.ty(self.lists) by {
                reveal(typed_as);
            }
            reveal(calls_of);
        }
        lemma_reads_last(
            (at.0, at.1, (b.m)(self.lists)),
            (z, self.lines as int, a),
            calls,
            ((b.m)(self.seen), (b.m)(self.there), (b.m)(self.line)),
        );
    }
}

/// No start is above the last.
proof fn lemma_starts_rise_to(starts: HloValue, c: int, n: int, q: int)
    requires
        starts_rise(starts, c, n) && 0 <= q <= n,
    ensures
        index_at(starts, c, q)->Int_0 <= index_at(starts, c, n)->Int_0,
    decreases n - q,
{
    if q < n {
        lemma_starts_rise_to(starts, c, n, q + 1);
        assert(index_at(starts, c, q)->Int_0 <= index_at(starts, c, q + 1)->Int_0) by {
            reveal(starts_rise);
        }
    }
}

/// What a row by its number has of a line of the step's rows.
proof fn lemma_picked_of(
    x: crate::meaning::HloMeaning,
    which: crate::meaning::HloMeaning,
    (rows, asked): (u64, u64),
    (w, c, u): (RunStart, int, int),
    t: int,
)
    requires
        x(w).ty == line_of_i32(rows) && which(w).ty == line_of_i32(asked),
        index_at(which(w), c, u) == HloNum::Int(t) && 0 <= t < rows,
    ensures
        index_at(means::take_rows(x, which, line_of_i32(asked))(w), c, u) == index_at(x(w), c, t),
{
    let none = Seq::<int>::empty();
    crate::proofs::picked::lemma_row_taken(w, x(w), which(w), line_of_i32(asked), c, u, none);
    assert(seq![u] + none =~= seq![u] && seq![t] + none =~= seq![t]);
}

} // verus!
