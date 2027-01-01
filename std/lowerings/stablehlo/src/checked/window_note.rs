//! **The note of the attention over the window** ([`WindowNote`], `crate::emit::blocks::kept`): a
//! value has, for each row of the step, the mean over its request's last kept rows, the kept rows
//! being codes, scales and turned numbers in two pools, and over a sink a head. Which bytes of
//! memory the values are is for whoever checks the module against a contract
//! ([`super::attend_window`]).
use super::kept_lines::StepLines;
#[cfg(verus_keep_ghost)]
use super::note::ModuleValues;
use crate::ir::Val;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::means;
#[cfg(verus_keep_ghost)]
use crate::proofs::{block_groups::*, block_lines::*, block_told::*};
use vstd::prelude::*;

verus! {

/// The tables of a step whose rows are computed in groups.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SeatsNote {
    /// The most rows of a group.
    pub many: u64,
    /// How many groups.
    pub groups: u64,
    /// How many single rows.
    pub singles: u64,
    /// The first row of each group.
    pub start: Val,
    /// The single rows.
    pub single: Val,
    /// The seat of each row.
    pub seat: Val,
}

/// What a value is that is such an attention.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct WindowNote {
    /// The operator's words.
    pub words: Vec<u64>,
    /// Rows of the step.
    pub rows: u64,
    /// Heads on a chip.
    pub heads: u64,
    /// Numbers of a kept row, and of a head's query.
    pub width: u64,
    /// How many of them are codes.
    pub codes: u64,
    /// How many codes share a scale.
    pub group: u64,
    /// So many positions a row reads, its own among them.
    pub window: u64,
    /// Requests that the tables have.
    pub requests: u64,
    /// Pages that the table lists of a request.
    pub listed: u64,
    /// Positions of a page.
    pub page: u64,
    /// Positions of each pool.
    pub lines: u64,
    /// The queries, a row's heads one behind the other.
    pub given: Val,
    /// The same by heads.
    pub query: Val,
    /// The sink of each head.
    pub sink: Val,
    /// Codes and scales.
    pub coded: Val,
    /// Turned numbers.
    pub turned: Val,
    /// The first row of each request, and behind the last one's how many rows there are.
    pub starts: Val,
    /// How many positions each request has on the pages that it lists.
    pub lens: Val,
    /// The pages of each request.
    pub lists: Val,
    /// None where each row is computed by itself.
    pub seats: Option<SeatsNote>,
    /// The value.
    pub value: Val,
}

impl WindowNote {
    /// The step's tables, with the pool of codes, or with that of turned numbers.
    pub(crate) open spec fn step_lines(self, coded: bool) -> StepLines {
        StepLines {
            rows: self.rows,
            requests: self.requests,
            listed: self.listed,
            page: self.page,
            lines: self.lines,
            wide: if coded {
                self.width
            } else {
                (self.width - self.codes) as u64
            },
            places: self.window,
            starts: self.starts,
            lens: self.lens,
            lists: self.lists,
            array: if coded {
                self.coded
            } else {
                self.turned
            },
        }
    }

    /// `step_lines`, for running code.
    pub(crate) fn lines_of(&self, coded: bool) -> (r: StepLines)
        requires
            self.codes <= self.width,
        ensures
            r == self.step_lines(coded),
    {
        let (wide, array) = if coded {
            (self.width, self.coded)
        } else {
            (self.width - self.codes, self.turned)
        };
        StepLines {
            rows: self.rows,
            requests: self.requests,
            listed: self.listed,
            page: self.page,
            lines: self.lines,
            wide,
            places: self.window,
            starts: self.starts,
            lens: self.lens,
            lists: self.lists,
            array,
        }
    }

    /// The groups, as the text's proof takes them.
    pub(crate) open spec fn seated(self, b: ModuleValues) -> Option<(GroupSizes, SeatTables)> {
        match self.seats {
            Some(s) => Some(
                (
                    GroupSizes {
                        rows: self.rows,
                        groups: s.groups,
                        many: s.many,
                        singles: s.singles,
                    },
                    SeatTables {
                        start: (b.m)(s.start),
                        alone: (b.m)(s.single),
                        seat: (b.m)(s.seat),
                    },
                ),
            ),
            None => None,
        }
    }

    /// What is asked, and of what.
    pub(crate) open spec fn told(self, b: ModuleValues) -> WindowAsked {
        WindowAsked {
            heads: self.heads as int,
            width: self.width as int,
            window: self.window as int,
            query: (b.m)(self.query),
            sink: (b.m)(self.sink),
            kept: lines_of_codes(
                ((b.m)(self.coded), (b.m)(self.turned)),
                (self.width, self.codes, self.group),
            ),
            calls: self.step_lines(true).calls(b),
            seats: self.seated(b),
        }
    }

    /// The words and the sizes go together.
    pub(crate) open spec fn sized(self) -> bool {
        let w = self.words@;
        &&& w.len() == 8 && w[0] == self.heads && w[1] == self.width && w[2] == self.width
            - self.codes && w[3] == self.group
        &&& w[4] == self.window && w[5] == 0 && w[6] == 0
        &&& 0 < self.heads && 0 < self.codes < self.width && 0 < self.window && self.heads
            * self.width <= u64::MAX
        &&& bytes_laid((self.width, self.codes, self.group)).right()
    }

    /// The module has the values, of these types.
    pub(crate) open spec fn typed(self, b: ModuleValues) -> bool {
        let (e, all) = (b.ty(self.value).element, (self.heads * self.width) as u64);
        &&& self.step_lines(true).there(b) && self.step_lines(false).there(b)
        &&& b.ty(self.coded).element is U8 && b.ty(self.turned).element is U16
        &&& b.has(self.given) && b.has(self.query) && b.has(self.sink) && b.has(self.value)
        &&& float_format(e) && b.ty(self.value) == (Ty { element: e, shape: seq![self.rows, all] })
            && b.ty(self.given) == b.ty(self.value)
        &&& b.ty(self.query) == (Ty { element: e, shape: seq![self.rows, self.heads, self.width] })
        &&& b.ty(self.sink) == (Ty { element: Element::F32, shape: seq![self.heads] })
        &&& self.seats matches Some(s) ==> {
            let list = |n: u64| Ty { element: Element::I32, shape: seq![n] };
            &&& b.has(s.start) && b.has(s.single) && b.has(s.seat)
            &&& b.ty(s.start) == list(s.groups) && b.ty(s.single) == list(s.singles) && b.ty(s.seat)
                == list(self.rows)
        }
    }

    /// All but what the value is: the sizes, the types, and that the queries by heads are those
    /// that are given. The attention over entries too has such a part.
    #[verifier::opaque]
    pub(crate) open spec fn is_laid(self, b: ModuleValues) -> bool {
        &&& self.sized() && self.typed(b)
        &&& (b.m)(self.query) == means::reshape((b.m)(self.given), b.ty(self.query))
    }

    /// The note is true of a module with these values.
    #[verifier::opaque]
    pub(crate) open spec fn holds(self, b: ModuleValues) -> bool {
        &&& self.sized() && self.typed(b)
        &&& (b.m)(self.query) == means::reshape((b.m)(self.given), b.ty(self.query))
        &&& attends_window(self.told(b), (b.m)(self.value))
    }

    /// It stays true while the module grows.
    pub(crate) proof fn lemma_kept(self, now: ModuleValues, was: ModuleValues)
        requires
            self.holds(was) && now.keep(was),
        ensures
            self.holds(now),
    {
        reveal(WindowNote::holds);
        reveal(ModuleValues::keep);
        assert(self.step_lines(true).calls(now) =~= self.step_lines(true).calls(was));
        assert(self.told(now) == self.told(was));
    }
}

} // verus!
