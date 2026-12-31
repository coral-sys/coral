//! **The driver of the rings** ([`RingStore`]): a unit has four cells, and the step at place `t` of
//! a request goes into cell `t mod 4`. It reads the steps at places `t - 1` and `t - 3`.
//!
//! So a cell is read again while its neighbours are written, and then it is written over. A row
//! names by number each step that it reads ([`RingRow`]). The store compares the number with what
//! the cell holds, and says by name why it does not take a row ([`RingRefusal`]).
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::{
    forgets_and_links, lemma_forgets, lemma_forgets_nothing, links, own_cell, untouched,
};
use coral_runtime_table_checks::store_driver::StoreDriver;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::{
    cells::{
        cleared_by, exit::steps_new, lemma_one_run, linked, one_run, reads_are_held,
        cell_overwritten, overwritten_cells_empty, InvocationCellAccess, CellStep, OverwriteRule,
    },
    origins::{no_steps_added, StoreCell, CellContents},
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
use vstd::prelude::*;

verus! {

/// What one step of a request does in its ring.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RingRow {
    /// The request's unit.
    pub unit: usize,
    /// The step's place in its request: how many steps came before it. A step at place 0 starts a
    /// new ring, and what the unit held is forgotten.
    pub at: usize,
    /// The number of the step one place before, whose value it reads. A step at place 0 has none.
    pub near: Option<u64>,
    /// The number of the step three places before. The first three steps have none.
    pub far: Option<u64>,
    /// The number of the step itself, whose value it writes. The store refuses a row that writes
    /// none.
    pub write: Option<u64>,
}

/// Why the store does not take a row.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RingRefusal {
    /// The store has no such unit.
    NoUnit,
    /// The row starts a new ring in a unit whose last record has not ended
    /// (`StoreDriver::complete_records_below`), so the request that was there may still run.
    StillRunning,
    /// The row reads a step that its place does not have, or leaves one out.
    WrongAges,
    /// **The step writes no value.** The next steps would find an old one in its cell.
    MissingWrite,
    /// The number of the step is not above those of all steps before it, or it is `u64::MAX`.
    StepNotNew,
    /// The row reads a step from a cell that holds nothing.
    Empty {
        /// The cell in the unit.
        cell: usize,
        /// The step that the row reads.
        wanted: u64,
    },
    /// **A stale read**: the cell holds the value of another step than the one that the row reads.
    Stale {
        /// The cell in the unit.
        cell: usize,
        /// The step that the row reads.
        wanted: u64,
        /// The step whose value is there.
        held: u64,
    },
}

/// The cell of the step at place `at` of the request in unit `unit`.
pub open spec fn cell_of(unit: usize, at: int) -> StoreCell {
    StoreCell { store: 0, unit: unit as int, cell: at % 4 }
}

/// That cell, with step `step`.
pub open spec fn pair_of(unit: usize, at: int, step: u64) -> CellStep {
    (cell_of(unit, at), StepId(step as nat))
}

/// The row reads pair `p`: the step one place before, or the one three places before.
pub open spec fn row_reads(row: RingRow, p: CellStep) -> bool {
    ||| (row.near is Some && p == pair_of(row.unit, row.at - 1, row.near->0))
    ||| (row.far is Some && p == pair_of(row.unit, row.at - 3, row.far->0))
}

/// The row leaves pair `p`: its own step, in the cell of its place.
pub open spec fn row_leaves(row: RingRow, p: CellStep) -> bool {
    row.write is Some && p == pair_of(row.unit, row.at as int, row.write->0)
}

/// What a record with this row reads and leaves, as Coral's histories have it: the store's `lists`.
/// It names all three, the two steps that are read and the one that is written.
pub open spec fn row_record(row: RingRow) -> InvocationCellAccess {
    one_run(ISet::new(|p: CellStep| row_reads(row, p)), ISet::new(|p: CellStep| row_leaves(row, p)))
}

/// It is just what the row says.
pub proof fn lemma_row_record(row: RingRow)
    ensures
        forall|p: CellStep| #[trigger] row_record(row).reads(p) == row_reads(row, p),
        forall|p: CellStep| #[trigger] row_record(row).leaves(p) == row_leaves(row, p),
{
    lemma_one_run(
        ISet::new(|p: CellStep| row_reads(row, p)),
        ISet::new(|p: CellStep| row_leaves(row, p)),
    );
}

/// **The store**: the number of the step in each cell. The values are in memory, not here.
pub struct RingStore {
    /// Four a unit, unit by unit.
    held: Vec<Option<u64>>,
    /// The last record that used each unit. 0: none did, since a store's records are numbered from
    /// 1 on.
    used: Vec<u64>,
    /// Every step in the store is below it.
    top: u64,
    /// Every record below it has ended.
    ended: u64,
}

impl RingStore {
    /// The step in cell `cell` of unit `unit`.
    spec fn step_in(self, unit: int, cell: int) -> Option<u64> {
        self.held@[unit * 4 + cell]
    }

    /// Each unit has its cells, and every step is below `top`.
    spec fn laid(self) -> bool {
        &&& self.held@.len() == self.used@.len() * 4
        &&& forall|i: int|
            0 <= i < self.held@.len() && (#[trigger] self.held@[i]) is Some ==> self.held@[i]->0
                < self.top
    }

    /// Why step `wanted` cannot be read from the cell of place `at`.
    spec fn read_refusal(self, unit: usize, at: int, wanted: u64) -> Option<RingRefusal> {
        let cell = at % 4;
        match self.step_in(unit as int, cell) {
            None => Some(RingRefusal::Empty { cell: cell as usize, wanted }),
            Some(held) => if held == wanted {
                None
            } else {
                Some(RingRefusal::Stale { cell: cell as usize, wanted, held })
            },
        }
    }

    /// Why the store does not take the row. `None`: it takes it.
    pub closed spec fn refusal(self, row: RingRow) -> Option<RingRefusal> {
        if row.unit >= self.used@.len() {
            Some(RingRefusal::NoUnit)
        } else if row.at == 0 && self.used@[row.unit as int] > 0 && self.used@[row.unit as int]
            >= self.ended {
            Some(RingRefusal::StillRunning)
        } else if (row.near is Some) != (row.at >= 1) || (row.far is Some) != (row.at >= 3) {
            Some(RingRefusal::WrongAges)
        } else if row.write is None {
            Some(RingRefusal::MissingWrite)
        } else if row.write->0 < self.top || row.write->0 == u64::MAX {
            Some(RingRefusal::StepNotNew)
        } else if row.near is Some && self.read_refusal(row.unit, row.at - 1, row.near->0) is Some {
            self.read_refusal(row.unit, row.at - 1, row.near->0)
        } else if row.far is Some {
            self.read_refusal(row.unit, row.at - 3, row.far->0)
        } else {
            None
        }
    }

    /// Each step that the row reads is the one in its cell.
    spec fn reads_held(self, row: RingRow) -> bool {
        &&& row.near is Some ==> row.at >= 1 && self.step_in(row.unit as int, (row.at - 1) % 4)
            == row.near
        &&& row.far is Some ==> row.at >= 3 && self.step_in(row.unit as int, (row.at - 3) % 4)
            == row.far
    }

    /// **What two of the refusals mean**: the row writes nothing; and the cell that it reads holds
    /// another step than the one it names.
    pub proof fn lemma_refusal(self, row: RingRow)
        requires
            self.ready(),
        ensures
            self.refusal(row) == Some(RingRefusal::MissingWrite) ==> row.write is None,
            self.refusal(row) matches Some(RingRefusal::Stale { cell, wanted, held }) ==> held
                != wanted && (self.holds())(
                StoreCell { store: 0, unit: row.unit as int, cell: cell as int },
            ) == Some(held),
    {
    }

    /// **A store of `units` rings with nothing in them.**
    pub fn new(units: usize) -> (r: RingStore)
        ensures
            r.ready() && r.units() == units && r.frontier() == 0,
            forall|c: StoreCell| (#[trigger] (r.holds())(c)) is None,
    {
        let (mut held, mut used): (Vec<Option<u64>>, Vec<u64>) = (Vec::new(), Vec::new());
        while used.len() < units
            invariant
                used@.len() <= units && held@.len() == used@.len() * 4,
                forall|i: int| 0 <= i < held@.len() ==> (#[trigger] held@[i]) is None,
            decreases units - used@.len(),
        {
            held.push(None);
            held.push(None);
            held.push(None);
            held.push(None);
            used.push(0);
        }
        RingStore { held, used, top: 0, ended: 0 }
    }

    /// `read_refusal`, computed.
    fn read_refused(&self, unit: usize, at: usize, wanted: u64) -> (r: Option<RingRefusal>)
        requires
            self.laid() && unit < self.used@.len(),
        ensures
            r == self.read_refusal(unit, at as int, wanted),
    {
        let _n = self.held.len();
        let cell = at % 4;
        match self.held[unit * 4 + cell] {
            None => Some(RingRefusal::Empty { cell, wanted }),
            Some(held) => if held == wanted {
                None
            } else {
                Some(RingRefusal::Stale { cell, wanted, held })
            },
        }
    }

    /// **Why the store does not take the row**, by name. `None` is just what `StoreDriver::takes`
    /// calls yes.
    pub fn why(&self, row: &RingRow) -> (r: Option<RingRefusal>)
        requires
            self.ready(),
        ensures
            r == self.refusal(*row),
            (r is None) == self.takes(Some(*row)),
            r is None ==> row.unit < self.units(),
    {
        if row.unit >= self.used.len() {
            return Some(RingRefusal::NoUnit);
        }
        if row.at == 0 && self.used[row.unit] > 0 && self.used[row.unit] >= self.ended {
            return Some(RingRefusal::StillRunning);
        }
        if row.near.is_some() != (row.at >= 1) || row.far.is_some() != (row.at >= 3) {
            return Some(RingRefusal::WrongAges);
        }
        match row.write {
            None => return Some(RingRefusal::MissingWrite),
            Some(step) => if step < self.top || step == u64::MAX {
                return Some(RingRefusal::StepNotNew);
            },
        }
        if let Some(wanted) = row.near {
            let no = self.read_refused(row.unit, row.at - 1, wanted);
            if no.is_some() {
                return no;
            }
        }
        match row.far {
            Some(wanted) => self.read_refused(row.unit, row.at - 3, wanted),
            None => None,
        }
    }

    /// `self` is `was` with the row's step in its cell; at place 0 the others of the ring are
    /// empty.
    spec fn written(self, was: RingStore, row: RingRow) -> bool {
        &&& self.held@.len() == was.held@.len() && self.used@.len() == was.used@.len()
        &&& row.write is Some && self.top == row.write->0 + 1
        &&& forall|i: int|
            0 <= i < was.held@.len() ==> #[trigger] self.held@[i] == if i == row.unit * 4 + row.at
                % 4 {
                row.write
            } else if row.at == 0 && row.unit * 4 <= i < row.unit * 4 + 4 {
                None
            } else {
                was.held@[i]
            }
    }
}

/// Every step is below the new top.
proof fn lemma_still_laid(was: RingStore, now: RingStore, row: RingRow)
    requires
        was.laid() && now.written(was, row) && was.top <= row.write->0,
    ensures
        now.laid(),
{
    assert forall|i: int|
        0 <= i < now.held@.len() && (#[trigger] now.held@[i]) is Some implies now.held@[i]->0
        < now.top by {
        assert(was.held@[i] is Some ==> was.held@[i]->0 < was.top);
    }
}

/// **Why the row may go in.** The store first forgets the step that the row writes over. The row
/// does not read that one, and what it reads is still there.
proof fn lemma_row_goes_in(was: RingStore, now: RingStore, row: RingRow)
    requires
        was.laid() && now.written(was, row),
        row.unit < was.used@.len() && was.reads_held(row),
    ensures
        forgets_and_links(was.holds(), now.holds(), row_record(row), own_cell()),
{
    let (before, then, rec) = (was.holds(), now.holds(), row_record(row));
    let to = cell_of(row.unit, row.at as int);
    let step = row.write->0;
    let mid: CellContents = |c: StoreCell|
        if c == to || (row.at == 0 && c.store == 0 && c.unit == row.unit) {
            None
        } else {
            before(c)
        };
    lemma_row_record(row);
    assert(no_steps_added(before, mid)) by {
        reveal(no_steps_added);
    }
    assert forall|p: CellStep| #[trigger] rec.reads(p) implies p.0 != to && mid(p.0) is Some && p.1
        == StepId(mid(p.0)->0 as nat) by {
        assert(row_reads(row, p));
        assert(before(p.0) == was.step_in(p.0.unit, p.0.cell));
    }
    assert(row_leaves(row, (to, StepId(step as nat))));
    assert(rec.leaves((to, StepId(step as nat))));
    assert forall|c: StoreCell| #[trigger]
        then(c) == (if c == to {
            Some(step)
        } else {
            mid(c)
        }) by {
        if c.store == 0 && 0 <= c.unit < was.used@.len() && 0 <= c.cell < 4 {
            let i = c.unit * 4 + c.cell;
            assert(0 <= i < was.held@.len());
            assert(now.held@[i] == now.step_in(c.unit, c.cell) && was.held@[i] == was.step_in(
                c.unit,
                c.cell,
            ));
        }
    }
    let cleared = cleared_by(mid, rec, own_cell());
    assert forall|c: StoreCell| #[trigger] cell_overwritten(rec, own_cell(), c) implies c == to by {
        reveal(cell_overwritten);
    }
    assert(links(mid, then, rec, own_cell())) by {
        assert(reads_are_held(mid, rec)) by {
            reveal(reads_are_held);
        }
        assert(steps_new(rec)) by {
            reveal(steps_new);
        }
        assert(overwritten_cells_empty(cleared, rec, own_cell())) by {
            reveal(overwritten_cells_empty);
        }
        assert(linked(cleared, then, rec)) by {
            reveal(linked);
        }
        reveal(links);
    }
    lemma_forgets(before, mid, then, rec, own_cell());
}

/// A record that has no row leaves the store as it is.
proof fn lemma_no_row(held: CellContents)
    ensures
        forgets_and_links(held, held, untouched(), own_cell()),
{
    lemma_one_run(ISet::empty(), ISet::empty());
    assert(links(held, held, untouched(), own_cell())) by {
        reveal(links);
        reveal(reads_are_held);
        reveal(steps_new);
        reveal(overwritten_cells_empty);
        reveal(cell_overwritten);
        reveal(linked);
    }
    lemma_forgets_nothing(held, held, untouched(), own_cell());
}

impl StoreDriver for RingStore {
    /// One step of one request, or none: the record does not touch the store.
    type Actions = Option<RingRow>;

    closed spec fn ready(&self) -> bool {
        self.laid()
    }

    closed spec fn holds(&self) -> CellContents {
        |c: StoreCell|
            if c.store == 0 && 0 <= c.unit < self.used@.len() && 0 <= c.cell < 4 {
                self.step_in(c.unit, c.cell)
            } else {
                None
            }
    }

    /// A write destroys its own cell and leaves the rest of the ring.
    open spec fn destroys() -> OverwriteRule {
        own_cell()
    }

    closed spec fn units(&self) -> nat {
        self.used@.len()
    }

    closed spec fn frontier(&self) -> u64 {
        self.ended
    }

    open spec fn lists(rows: Option<RingRow>) -> InvocationCellAccess {
        match rows {
            Some(row) => row_record(row),
            None => untouched(),
        }
    }

    /// An end only lets in more: a unit whose last record has ended takes a new ring.
    closed spec fn takes(&self, rows: Option<RingRow>) -> bool {
        match rows {
            Some(row) => self.refusal(row) is None,
            None => true,
        }
    }

    /// Its rows name the units themselves. Coral's request slots have no part in it.
    closed spec fn follows(&self, cells: CellContents) -> bool {
        false
    }

    closed spec fn made_from_request_slots(
        &self,
        rows: Option<RingRow>,
        held: CellContents,
        after: CellContents,
    ) -> bool {
        false
    }

    fn submit(&mut self, rows: &Option<RingRow>, record: u64) {
        let row = match rows {
            Some(row) => *row,
            None => {
                proof {
                    lemma_no_row(self.holds());
                }
                return;
            },
        };
        let step = match row.write {
            Some(step) => step,
            // `takes` says that there is one.
            None => return,
        };
        let _n = self.held.len();
        let first = row.unit * 4;
        if row.at == 0 {
            self.held.set(first, None);
            self.held.set(first + 1, None);
            self.held.set(first + 2, None);
            self.held.set(first + 3, None);
        }
        self.held.set(first + row.at % 4, Some(step));
        self.used.set(row.unit, record);
        self.top = step + 1;
        proof {
            lemma_still_laid(*old(self), *self, row);
            // The trait asks for `forgets_and_links` of every row that `takes` lets in.
            if old(self).reads_held(row) {
                lemma_row_goes_in(*old(self), *self, row);
            }
        }
    }

    fn complete_records_below(&mut self, n: u64) {
        self.ended = n;
        proof {
            reveal(no_steps_added);
        }
    }
}

} // verus!
