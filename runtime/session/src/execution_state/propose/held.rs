//! **The places of a pass, counted from the pages that are still held.** A caller names each place
//! of a pass from the start of its request. The kernels find a page by its place in the block
//! table's list, and old pages of a request may have left that list. So the session takes the pages
//! that had left (`held_from`) off each number that it writes into a pass's block.
use super::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_u32_product;

verus! {

/// The lists of `r`, one slice for each.
pub(super) fn slices_of(r: &Ragged<PassPositions>) -> (x: Vec<&[PassPositions]>)
    ensures
        x@.len() == r@.len() && forall|y: int| 0 <= y < x@.len() ==> (#[trigger] x@[y])@ == r@[y],
{
    let mut x: Vec<&[PassPositions]> = Vec::with_capacity(r.rows());
    let mut i: usize = 0;
    while i < r.rows()
        invariant
            i <= r@.len() && x@.len() == i && forall|y: int|
                0 <= y < i ==> (#[trigger] x@[y])@ == r@[y],
        decreases r@.len() - i,
    {
        x.push(r.row(i));
        i += 1;
    }
    x
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> ExecutionState<'a, P, L, R, F, B, K, W> {
    /// The engine's block table of the store that has the passes' positions (`pass_place`), as the
    /// last submitted update left it. `None` before the first one.
    pub closed spec fn lent(&self) -> Option<BlockTable> {
        let at = pass_place(self.handle.chain_stores());
        match self.path.table() {
            Some(t) => if 0 <= at < t.tables().len() && t.tables()[at].held() {
                Some(t.tables()[at])
            } else {
                None
            },
            None => None,
        }
    }

    /// **The first position of batched request `batch_index` that stands in the pages which the
    /// last submitted step lists for it**, with `c` positions a page: the pages before it had left
    /// the request when that step was made (`BlockTable::gone`). 0 in a store that keeps every
    /// page.
    ///
    /// The number is that of the step, whose table the kernels of the pass read. The request may
    /// have given back more pages since, when the step was waited for. Counted by those, a pass
    /// would name pages that stand elsewhere in the table.
    // verus-lint: allow(no-new-open-spec): what the call that sends a pass promises of each row
    pub open(in crate::execution_state) spec fn held_from(
        &self,
        c: Option<u32>,
        batch_index: int,
    ) -> int {
        match (c, self.lent()) {
            (Some(c), Some(t)) => if 0 <= batch_index < t.gone().len() {
                t.gone()[batch_index] * c
            } else {
                0
            },
            _ => 0,
        }
    }

    /// Place `at` of batched request `batch_index`, counted from the first page that the last
    /// submitted step lists for it; 0 if it lies before that page.
    // verus-lint: allow(no-new-open-spec): what the call that sends a pass promises of each row
    pub open(in crate::execution_state) spec fn held_place(
        &self,
        c: Option<u32>,
        batch_index: int,
        at: int,
    ) -> int {
        if at > self.held_from(c, batch_index) {
            at - self.held_from(c, batch_index)
        } else {
            0
        }
    }

    /// The positions `requests` of a stage, counted so.
    // verus-lint: allow(no-new-open-spec): `held_place` of each entry
    pub open(in crate::execution_state) spec fn held_requests(
        &self,
        c: Option<u32>,
        requests: Seq<PassPositions>,
    ) -> Seq<PassPositions> {
        Seq::new(
            requests.len(),
            |s: int|
                PassPositions {
                    old: self.held_place(c, s, requests[s].old as int) as u32,
                    count: requests[s].count,
                },
        )
    }

    /// The first positions `first`, counted so.
    // verus-lint: allow(no-new-open-spec): `held_place` of each entry
    pub open(in crate::execution_state) spec fn held_firsts(
        &self,
        c: Option<u32>,
        first: Seq<u32>,
    ) -> Seq<u32> {
        Seq::new(first.len(), |s: int| self.held_place(c, s, first[s] as int) as u32)
    }

    /// The batched requests of each stage, counted so: what the block of a pass is checked with.
    // verus-lint: allow(no-new-open-spec): `held_requests` of each stage
    pub open(in crate::execution_state) spec fn held_rows(
        &self,
        c: Option<u32>,
        stages: Seq<AskedStage>,
    ) -> Seq<RequestsOfPass> {
        Seq::new(
            stages.len(),
            |x: int| RequestsOfPass { requests: self.held_requests(c, stages[x].requests@) },
        )
    }

    /// The end of the places of batched request `batch_index` in the pages that the last submitted
    /// step lists for it, with `c` positions a page. After them stand pages of older steps, perhaps
    /// of another request.
    // verus-lint: allow(no-new-open-spec): what the call that sends a pass promises of each row
    pub open(in crate::execution_state) spec fn room(
        &self,
        c: Option<u32>,
        batch_index: int,
    ) -> int {
        match (c, self.lent()) {
            (Some(c), Some(t)) => if 0 <= batch_index < t.used().len() {
                self.held_from(Some(c), batch_index) + t.used()[batch_index] * c
            } else {
                0
            },
            _ => 0,
        }
    }

    /// The cached position of place `at` of batched request `batch_index`; `None` before and past
    /// the pages that the last submitted step lists for it.
    // verus-lint: allow(no-new-open-spec): what the call that sends a pass promises of a slot
    pub open(in crate::execution_state) spec fn cell_named(
        &self,
        c: Option<u32>,
        batch_index: int,
        at: int,
    ) -> Option<int> {
        let held = at - self.held_from(c, batch_index);
        match (c, self.lent()) {
            (Some(c), Some(t)) => if 0 <= held && at < self.room(Some(c), batch_index) {
                Some(t.words()[t.width() * batch_index + held / c as int] * c + held % c as int)
            } else {
                None
            },
            _ => None,
        }
    }

    /// `held_from`.
    pub(super) fn held_start(&self, c: Option<u32>, batch_index: usize) -> (n: u64)
        requires
            self.holds(),
        ensures
            n == self.held_from(c, batch_index as int),
    {
        proof {
            self.lemma_engine_inv();
            assert(self.path.inv()) by {
                reveal(ExecutionState::state_holds);
            }
        }
        match (c, self.path.sent_table(pass_store(self.handle.chain_stores_ref()))) {
            (Some(c), Some(t)) => {
                assert(self.lent() == Some(*t));
                let gone = t.gone_of(batch_index);
                proof {
                    lemma_mul_basics(c as int);
                    lemma_u32_product(gone, c);
                }
                gone as u64 * c as u64
            },
            _ => 0,
        }
    }

    /// `held_place`.
    pub(super) fn held(&self, c: Option<u32>, batch_index: usize, at: u32) -> (n: u32)
        requires
            self.holds(),
        ensures
            n == self.held_place(c, batch_index as int, at as int),
    {
        let from = self.held_start(c, batch_index);
        if at as u64 > from {
            (at as u64 - from) as u32
        } else {
            0
        }
    }

    /// `held_rows`, one list for each stage.
    pub(super) fn held_stages(&self, c: Option<u32>, stages: &[AskedStage]) -> (r: Ragged<
        PassPositions,
    >)
        requires
            self.holds(),
        ensures
            r@.len() == stages@.len() && forall|x: int|
                0 <= x < r@.len() ==> #[trigger] r@[x] == self.held_requests(
                    c,
                    stages@[x].requests@,
                ),
    {
        let mut all: Ragged<PassPositions> = Ragged::new();
        let mut x: usize = 0;
        while x < stages.len()
            invariant
                self.holds() && x <= stages@.len() && all@.len() == x,
                forall|y: int|
                    0 <= y < x ==> #[trigger] all@[y] == self.held_requests(
                        c,
                        stages@[y].requests@,
                    ),
            decreases stages@.len() - x,
        {
            let requests = stages[x].requests.as_slice();
            let mut row: Vec<PassPositions> = Vec::with_capacity(requests.len());
            while row.len() < requests.len()
                invariant
                    self.holds() && row@.len() <= requests@.len() && forall|s: int|
                        0 <= s < row@.len() ==> #[trigger] row@[s] == self.held_requests(
                            c,
                            requests@,
                        )[s],
                decreases requests@.len() - row@.len(),
            {
                let s = row.len();
                row.push(
                    PassPositions {
                        old: self.held(c, s, requests[s].old),
                        count: requests[s].count,
                    },
                );
            }
            assert(row@ =~= self.held_requests(c, requests@));
            all.append_row(row);
            x += 1;
        }
        all
    }

    /// `held_firsts`.
    pub(super) fn held_first(&self, c: Option<u32>, first: &[u32]) -> (r: Vec<u32>)
        requires
            self.holds(),
        ensures
            r@ == self.held_firsts(c, first@),
    {
        let mut r: Vec<u32> = Vec::with_capacity(first.len());
        while r.len() < first.len()
            invariant
                self.holds() && r@.len() <= first@.len() && forall|s: int|
                    0 <= s < r@.len() ==> #[trigger] r@[s] == self.held_firsts(c, first@)[s],
            decreases first@.len() - r@.len(),
        {
            let s = r.len();
            r.push(self.held(c, s, first[s]));
        }
        assert(r@ =~= self.held_firsts(c, first@));
        r
    }

    /// Where the pages of a batched request end is a sum of two products, also for one that the
    /// table does not count: 0 pages of `c` positions.
    proof fn lemma_room(&self, c: u32, t: BlockTable, batch_index: int)
        requires
            self.lent() == Some(t),
        ensures
            self.room(Some(c), batch_index) == if 0 <= batch_index < t.used().len() {
                self.held_from(Some(c), batch_index) + t.used()[batch_index] * (c as int)
            } else {
                0
            },
            0 <= self.held_from(Some(c), batch_index),
            0 <= batch_index < t.used().len() ==> 0 <= t.used()[batch_index] * (c as int),
    {
        lemma_mul_basics(c as int);
        if 0 <= batch_index < t.used().len() {
            lemma_mul_nonnegative(t.used()[batch_index] as int, c as int);
        }
        if 0 <= batch_index < t.gone().len() {
            lemma_mul_nonnegative(t.gone()[batch_index] as int, c as int);
        }
    }

    /// The cached position of a place, off the engine's block table. Refused: a plan without a
    /// cache, and a place before or past the pages that the last submitted step lists.
    pub(super) fn cell_of(&self, c: Option<u32>, batch_index: u32, at: u32) -> (n: Result<
        i64,
        CallRefusal,
    >)
        requires
            self.holds(),
        ensures
            n matches Ok(n) ==> self.cell_named(c, batch_index as int, at as int) == Some(n as int),
    {
        proof {
            self.lemma_engine_inv();
            assert(self.path.inv()) by {
                reveal(ExecutionState::state_holds);
            }
        }
        let (c, t) = match (c, self.path.sent_table(pass_store(self.handle.chain_stores_ref()))) {
            (Some(c), Some(t)) => (c, t),
            _ => return Err(CallRefusal::BadBinding),
        };
        proof {
            assert(self.lent() == Some(*t));
            self.lemma_room(c, *t, batch_index as int);
            assert(c as usize == c);
        }
        let room = match t.used_of(batch_index as usize).checked_mul(c as usize) {
            Some(n) => n,
            None => return Err(CallRefusal::OutOfRange),
        };
        let from = self.held_start(Some(c), batch_index as usize);
        if c == 0 || (at as u64) < from || at as u64 - from >= room as u64 {
            return Err(CallRefusal::OutOfRange);
        }
        let held = (at as u64 - from) as u32;
        assert(held + from < self.room(Some(c), batch_index as int));
        let u = match t.entry(batch_index as usize, (held / c) as usize) {
            Some(u) => u,
            None => return Err(CallRefusal::OutOfRange),
        };
        let first = match (u as u64).checked_mul(c as u64) {
            Some(n) => n,
            None => return Err(CallRefusal::OutOfRange),
        };
        let n = match first.checked_add((held % c) as u64) {
            Some(n) if n <= i64::MAX as u64 => n,
            _ => return Err(CallRefusal::OutOfRange),
        };
        proof {
            let (s, x, w) = (batch_index as int, held as int, c as int);
            assert((held / c) as int == x / w && (held % c) as int == x % w);
            assert(u == t.words()[t.width() * s + x / w]);
            assert(n == u * w + x % w);
        }
        Ok(n as i64)
    }

    /// The end of the places of batched request `batch_index` (`room`), or 0 where the number does
    /// not fit in a `u64`.
    pub(super) fn room_of_row(&self, c: Option<u32>, batch_index: usize) -> (n: u64)
        requires
            self.holds(),
        ensures
            n <= self.room(c, batch_index as int),
    {
        proof {
            self.lemma_engine_inv();
            assert(self.path.inv()) by {
                reveal(ExecutionState::state_holds);
            }
            // Where no table was sent yet, or the product does not fit, the answer is 0, which is
            // no more than the room.
            if let (Some(c), Some(t)) = (c, self.lent()) {
                self.lemma_room(c, t, batch_index as int);
            }
        }
        match (c, self.path.sent_table(pass_store(self.handle.chain_stores_ref()))) {
            (Some(c), Some(t)) => {
                assert(self.lent() == Some(*t));
                let used = t.used_of(batch_index);
                assert(used as u64 == used && c as u64 == c);
                if used == 0 {
                    return 0;
                }
                match (used as u64).checked_mul(c as u64) {
                    Some(n) => self.held_start(Some(c), batch_index).checked_add(n).unwrap_or(0),
                    None => 0,
                }
            },
            _ => 0,
        }
    }
}

} // verus!
