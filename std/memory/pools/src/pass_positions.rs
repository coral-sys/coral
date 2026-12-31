//! **Which cached positions of a page the passes of a proposing network made**
//! ([`PassPositionRun`]). Such a network keeps positions of its own in the pages of the requests,
//! and no fact of a plan says what they are. A page that was just given out, or that a copy brought
//! back, still has what lay there before: positions of another request, or of nobody. So each page
//! records the run `lo` to `hi` that passes made since then, and a pass reads no position outside
//! of it.
//!
//! **Only the positions of a pass's first stage count**, those of the record's own steps. A later
//! stage goes on from proposed tokens that only the GPU has, and writes after them. A position that
//! it overwrites no longer counts, so the run ends where the first stage ended (`run_after`). If
//! the run kept its old end, a rejected proposed token would leave it covering positions that a
//! later stage wrote.
use vstd::prelude::*;

verus! {

/// The cached positions of a page from `lo` up to, not including, `hi`. Empty: `lo == hi`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PassPositionRun {
    /// The first position.
    pub lo: u32,
    /// One past the last position.
    pub hi: u32,
}

impl PassPositionRun {
    /// Position `i` is one of them.
    // verus-lint: allow(no-new-open-spec): two bounds
    pub open spec fn has(self, i: int) -> bool {
        self.lo <= i < self.hi
    }
}

/// What is known of the cached positions of a page.
pub ghost struct PassedPositions {
    /// Those that a pass may read.
    pub run: PassPositionRun,
    /// For each position of the run, and maybe others: the pass whose first stage made what lies
    /// there, by its record's number as the pools count it. A position that a later stage may have
    /// overwritten since is not here.
    pub made_by_pass: IMap<int, nat>,
    /// The last record that was launched when the page was given out or came back.
    pub since: nat,
}

impl PassedPositions {
    /// **Each position that counts was made by a pass that went after the page was given out or
    /// came back.**
    // verus-lint: allow(no-new-open-spec): the invariant that a pass reads by
    #[verifier::opaque]
    pub open spec fn right(self) -> bool {
        forall|i: int| #[trigger]
            self.run.has(i) ==> self.made_by_pass.contains_key(i) && self.made_by_pass[i]
                > self.since
    }

    /// What is known after pass `record`, whose first stage made the positions `a` to `b`, and
    /// whose later stages may have overwritten those up to `e`.
    // verus-lint: allow(no-new-open-spec): the definition of what a pass changes
    pub open spec fn after(self, a: u32, b: u32, e: u32, record: nat) -> PassedPositions {
        PassedPositions {
            run: run_after(self.run, a, b, e),
            made_by_pass: writers_after_pass(self.made_by_pass, a, b, e, record),
            since: self.since,
        }
    }
}

/// Nothing is known of a page that was given out after record `since`.
// verus-lint: allow(no-new-open-spec): the beginning of every page
pub open spec fn none_noted(since: nat) -> PassedPositions {
    PassedPositions { run: PassPositionRun { lo: 0, hi: 0 }, made_by_pass: IMap::empty(), since }
}

/// Every position that counted still counts: the old run lies in the new one.
// verus-lint: allow(no-new-open-spec): what others that hold the page rely on
pub open spec fn run_not_shrunk(was: PassedPositions, now: PassedPositions) -> bool {
    was.run.lo >= was.run.hi || now.run.lo <= was.run.lo && was.run.hi <= now.run.hi
}

/// **The run of a page after a pass** whose first stage made the positions `a` to `b` of it, and
/// whose later stages may have overwritten `b` to `e`. The old run goes on if it reached `a`;
/// otherwise it begins anew there (`run_anew`).
// verus-lint: allow(no-new-open-spec): the definition of what a pass changes
pub open spec fn run_after(r: PassPositionRun, a: u32, b: u32, e: u32) -> PassPositionRun {
    if a >= e {
        r
    } else if r.lo < a && a <= r.hi {
        PassPositionRun { lo: r.lo, hi: b }
    } else {
        run_anew(r, a, b)
    }
}

/// The same where the old run did not reach `a`. After a pass whose first stage made nothing here,
/// a run that begins before `a` stays, and no other does.
// verus-lint: allow(no-new-open-spec): the definition of what a pass changes
pub open spec fn run_anew(r: PassPositionRun, a: u32, b: u32) -> PassPositionRun {
    if a < b {
        PassPositionRun { lo: a, hi: b }
    } else if r.lo < a {
        r
    } else {
        PassPositionRun { lo: 0, hi: 0 }
    }
}

/// Who made each position, after a pass of record `record`: its first stage made `a` to `b`, and
/// what its later stages may have overwritten, up to `e`, is nobody's.
// verus-lint: allow(no-new-open-spec): the definition of what a pass changes
pub open spec fn writers_after_pass(
    by: IMap<int, nat>,
    a: u32,
    b: u32,
    e: u32,
    record: nat,
) -> IMap<int, nat> {
    IMap::new(
        |i: int| a <= i < b || by.contains_key(i) && !(b <= i < e),
        |i: int|
            if a <= i < b {
                record
            } else {
                by[i]
            },
    )
}

/// `run_after`, as running code.
pub fn compute_run_after(r: PassPositionRun, a: u32, b: u32, e: u32) -> (n: PassPositionRun)
    ensures
        n == run_after(r, a, b, e),
{
    if a >= e {
        r
    } else if r.lo < a && a <= r.hi {
        PassPositionRun { lo: r.lo, hi: b }
    } else if a < b {
        PassPositionRun { lo: a, hi: b }
    } else if r.lo < a {
        r
    } else {
        PassPositionRun { lo: 0, hi: 0 }
    }
}

/// How far a request's pages were checked, so that no step checks them all again: each position of
/// the text from `first` on, up to the end of its first `page_end` pages of `cells` positions, lies
/// in the run of its page.
#[derive(Clone, Copy)]
pub struct PagesLooked {
    /// The positions of a page. 0: nothing was checked.
    pub cells: usize,
    /// The first position.
    pub first: usize,
    /// How many pages of the text.
    pub page_end: usize,
}

impl PagesLooked {
    /// Nothing was checked.
    pub fn none() -> (r: PagesLooked)
        ensures
            r == (PagesLooked { cells: 0, first: 0, page_end: 0 }),
    {
        PagesLooked { cells: 0, first: 0, page_end: 0 }
    }
}

} // verus!
