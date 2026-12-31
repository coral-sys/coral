//! **The store** ([`UnitStore`]). It finds the unit of each request itself, and compares the step
//! that a record goes on from with the one that the unit holds.
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    staged_facts::{
        owned_rows::{no_ways, store_owned, units_owned},
        record_states::SpecUnitWords,
    },
    state_records::{
        lemma_one_place, request_leaves, request_reads, says_batch, starts_in_own, word_said,
        written_word,
    },
    state_served::says_states,
    store_driver::{
        cell_written, cells_after_record, entry_of, entry_words_allowed, forgets_and_links,
        has_words_match_batch, is_step_before_run, last_steps_match, leaves_in, left_in,
        lemma_entry, lemma_entry_links, lemma_forgets, lemma_forgets_nothing, links, own_cell,
        unit_of, units_listed, units_named, untouched, words_inside,
    },
};
use coral_runtime_table_checks::{
    batch::Batch,
    frame_names::BatchedRequest,
    staged_facts::record_states::RequestStateRead,
    store_driver::{
        RequestStateTransition, RequestAndLastStep, RequestStateWords, RequestStore, RestoreRole,
        StoreDriver,
    },
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::{
    cells::{
        cell_overwritten, exit::steps_new, lemma_one_run, linked, overwritten_cells_empty,
        reads_are_held, CellStep, InvocationCellAccess, OverwriteRule,
    },
    origins::{no_steps_added, StoreCell},
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
use coral_runtime_session_tables::origins::CellContents;
use vstd::prelude::*;

verus! {

/// What one batched request does: the state in its unit goes from step `old` to step `step`.
#[derive(Clone, Copy)]
pub struct UnitRow {
    /// The request's unit.
    pub unit: usize,
    /// The step that it goes on from. `None`: it has had none.
    pub old: Option<u64>,
    /// The last step that it runs.
    pub step: u64,
}

/// What a record does in the store, one row for each batched request.
pub struct UnitActions {
    rows: Vec<UnitRow>,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only the proofs read it"))]
    batch: Ghost<Seq<BatchedRequest>>,
}

/// Who has a unit.
#[derive(Clone, Copy)]
struct User {
    request: Option<u64>,
    /// The request has left. The unit is free when the records that used it have ended.
    left: bool,
    /// A number above every record that used the unit.
    used: u64,
}

/// **The store.** Unit 0 belongs to nobody.
pub struct UnitStore {
    /// The step whose state each unit holds.
    held: Vec<Option<u64>>,
    users: Vec<User>,
    /// A number above every step in the store.
    next: u64,
    ended: u64,
}

/// What the kernels are told: each batched request reads its unit and writes over it.
spec fn said(rows: Seq<UnitRow>) -> SpecUnitWords {
    SpecUnitWords {
        reads: rows.map_values(
            |x: UnitRow| RequestStateRead { from: x.unit, cell: 0, has: x.old is Some },
        ),
        writes: rows.map_values(|x: UnitRow| x.unit),
        cuts: Seq::empty(),
    }
}

/// The row is the batched request's: it goes on from the step before its own ones, and leaves the
/// last of these.
spec fn row_of(x: UnitRow, r: BatchedRequest) -> bool {
    &&& 0 < x.unit && 0 < r.count <= r.chain.len() && r.way is None
    &&& is_step_before_run(r, x.old) && r.chain.last() == StepId(x.step as nat)
}

#[verifier::opaque]
spec fn rows_of(rows: Seq<UnitRow>, batch: Seq<BatchedRequest>) -> bool {
    rows.len() == batch.len() && forall|b: int|
        0 <= b < rows.len() ==> row_of(#[trigger] rows[b], batch[b])
}

/// Each row goes on from the step that its unit holds, or begins the unit anew, and leaves a new
/// one. No two rows have one unit.
#[verifier::opaque]
spec fn rows_go(s: UnitStore, rows: Seq<UnitRow>) -> bool {
    &&& forall|b: int| 0 <= b < rows.len() ==> row_goes(s, #[trigger] rows[b])
    &&& units_apart(rows)
}

spec fn row_goes(s: UnitStore, x: UnitRow) -> bool {
    x.unit < s.held@.len() && (x.old is Some ==> s.held@[x.unit as int] == x.old) && s.next
        <= x.step < u64::MAX
}

spec fn units_apart(rows: Seq<UnitRow>) -> bool {
    forall|a: int, b: int|
        0 <= a < b < rows.len() ==> (#[trigger] rows[a]).unit != (#[trigger] rows[b]).unit
}

/// The rows' record in the form that Coral's proofs about states read.
proof fn lemma_says(actions: UnitActions, batch: Seq<BatchedRequest>, keeps: nat)
    requires
        UnitStore::names(actions, batch, keeps),
    ensures
        says_batch(UnitStore::lists(actions), UnitStore::words_of(actions), batch, keeps as int),
{
    let (rows, words) = (actions.rows@, said(actions.rows@));
    reveal(rows_of);
    reveal(says_batch);
    if batch.len() == 0 {
        lemma_one_run(ISet::<CellStep>::empty(), ISet::<CellStep>::empty());
        assert(batch.len() * keeps == 0) by (nonlinear_arith)
            requires
                batch.len() == 0,
        ;
    } else {
        lemma_entry(words, batch, 1);
        assert forall|b: int| 0 <= b < batch.len() implies 0 < (#[trigger] batch[b]).count
            <= batch[b].chain.len() && words.reads[b].has == (batch[b].chain.len()
            > batch[b].count) by {
            assert(row_of(rows[b], batch[b]));
        }
        assert forall|b: int, j: int|
            0 <= b < batch.len() && 0 <= j < 1 implies #[trigger] word_said(
            words,
            batch,
            1,
            b,
            j,
        ) by {
            assert(row_of(rows[b], batch[b]));
            lemma_one_place(batch, b);
        }
        assert forall|b: int| 0 <= b < batch.len() implies #[trigger] starts_in_own(
            words,
            batch,
            1,
            b,
        ) by {
            reveal(starts_in_own);
            assert(written_word(words, 1, b, 0) == words.reads[b].from);
        }
        assert forall|b: int| 0 <= b < batch.len() implies (#[trigger] batch[b]).way is None by {
            assert(row_of(rows[b], batch[b]));
        }
    }
}

/// A record without rows leaves the store as it is.
proof fn lemma_no_rows(held: CellContents, rows: Seq<UnitRow>, batch: Seq<BatchedRequest>)
    requires
        rows.len() == 0 && rows_of(rows, batch),
    ensures
        batch.len() == 0 && forgets_and_links(held, held, untouched(), own_cell()),
{
    reveal(rows_of);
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

/// Some row begins unit `u` anew.
spec fn begins(rows: Seq<UnitRow>, u: int) -> bool {
    exists|b: int| 0 <= b < rows.len() && (#[trigger] rows[b]).unit == u && rows[b].old is None
}

/// What the store holds once it has forgotten the units that the rows begin anew. A request that
/// was taken out in its prompt comes back so.
spec fn begun(s: UnitStore, rows: Seq<UnitRow>) -> CellContents {
    |at: StoreCell|
        if begins(rows, at.unit) {
            None
        } else {
            s.cells()(at)
        }
}

/// Rows that go may go, by Coral's rule for a record's words.
proof fn lemma_rows_allowed(s: UnitStore, rows: Seq<UnitRow>, batch: Seq<BatchedRequest>)
    requires
        s.wf() && rows_go(s, rows) && rows_of(rows, batch),
    ensures
        entry_words_allowed(begun(s, rows), said(rows), batch, 1),
{
    reveal(rows_go);
    reveal(rows_of);
    let (held, words) = (begun(s, rows), said(rows));
    assert forall|b: int, p: CellStep| #[trigger] request_reads(words, batch, b, p) implies held(
        p.0,
    ) is Some && p.1 == StepId(held(p.0)->0 as nat) by {
        assert(row_of(rows[b], batch[b]) && row_goes(s, rows[b]));
        assert(!begins(rows, rows[b].unit as int));
    }
    assert forall|x: (int, int), p: CellStep| #[trigger]
        request_leaves(words, batch, 1, x, p) && held(p.0) is Some implies exists|b: int|
     #[trigger]
        request_reads(words, batch, b, (p.0, StepId(held(p.0)->0 as nat))) by {
        assert(row_of(rows[x.0], batch[x.0]) && row_goes(s, rows[x.0]));
        assert(request_reads(words, batch, x.0, (p.0, StepId(held(p.0)->0 as nat))));
    }
    assert forall|b: int, x: (int, int), p: CellStep| #[trigger]
        request_reads(words, batch, b, p) implies !#[trigger] request_leaves(
        words,
        batch,
        1,
        x,
        p,
    ) by {
        assert(row_of(rows[b], batch[b]) && row_goes(s, rows[b]));
        if request_leaves(words, batch, 1, x, p) {
            assert(row_of(rows[x.0], batch[x.0]) && row_goes(s, rows[x.0]));
            lemma_one_place(batch, x.0);
        }
    }
    reveal(entry_words_allowed);
}

/// Row `b` leaves its step in its unit, as Coral reads a record's words.
proof fn lemma_row_leaves(rows: Seq<UnitRow>, batch: Seq<BatchedRequest>, b: int)
    requires
        rows_of(rows, batch) && 0 <= b < rows.len(),
    ensures
        request_leaves(
            said(rows),
            batch,
            1,
            (b, 0),
            (unit_of(rows[b].unit as int), StepId(rows[b].step as nat)),
        ),
{
    reveal(rows_of);
    assert(row_of(rows[b], batch[b]));
    lemma_one_place(batch, b);
}

/// What is left is left by a row: its step, in its unit.
proof fn lemma_left_by_row(
    rows: Seq<UnitRow>,
    batch: Seq<BatchedRequest>,
    x: (int, int),
    p: CellStep,
)
    requires
        rows_of(rows, batch) && request_leaves(said(rows), batch, 1, x, p),
    ensures
        0 <= x.0 < rows.len() && p == (
            unit_of(rows[x.0].unit as int),
            StepId(rows[x.0].step as nat),
        ),
{
    reveal(rows_of);
    assert(row_of(rows[x.0], batch[x.0]));
    lemma_one_place(batch, x.0);
}

/// Coral's rule has the step of row `b` in its unit after the record. No other row has the unit.
proof fn lemma_unit_after(
    held: CellContents,
    rows: Seq<UnitRow>,
    batch: Seq<BatchedRequest>,
    b: int,
)
    requires
        rows_of(rows, batch) && units_apart(rows) && 0 <= b < rows.len(),
    ensures
        cells_after_record(held, said(rows), batch, 1)(unit_of(rows[b].unit as int)) == Some(
            rows[b].step,
        ),
{
    let (words, at) = (said(rows), unit_of(rows[b].unit as int));
    lemma_row_leaves(rows, batch, b);
    assert(cell_written(words, batch, 1, at)) by {
        reveal(cell_written);
    }
    assert(left_in(words, batch, 1, at) == Some(rows[b].step)) by {
        reveal(left_in);
        let (y, u) = choose|x: (int, int), u: u64| #[trigger]
            request_leaves(words, batch, 1, x, (at, StepId(u as nat)));
        assert(request_leaves(words, batch, 1, y, (at, StepId(u as nat))));
        lemma_left_by_row(rows, batch, y, (at, StepId(u as nat)));
        assert(rows[y.0].unit == rows[b].unit);
        assert(!(y.0 < b) && !(b < y.0));
    }
}

/// Coral's rule leaves a cell alone that is of no row's unit.
proof fn lemma_cell_stays(
    held: CellContents,
    rows: Seq<UnitRow>,
    batch: Seq<BatchedRequest>,
    at: StoreCell,
)
    requires
        rows_of(rows, batch),
        forall|b: int| 0 <= b < rows.len() ==> at != unit_of((#[trigger] rows[b]).unit as int),
    ensures
        cells_after_record(held, said(rows), batch, 1)(at) == held(at),
{
    let words = said(rows);
    if cell_written(words, batch, 1, at) {
        reveal(cell_written);
        let (x, t) = choose|x: (int, int), t: StepId| #[trigger]
            request_leaves(words, batch, 1, x, (at, t));
        lemma_left_by_row(rows, batch, x, (at, t));
        assert(at != unit_of(rows[x.0].unit as int));
    }
}

/// What the store holds after the rows is what Coral's rule says.
proof fn lemma_rows_after(
    s: UnitStore,
    now: UnitStore,
    rows: Seq<UnitRow>,
    batch: Seq<BatchedRequest>,
)
    requires
        rows_go(s, rows) && rows_of(rows, batch) && now.written(s, rows, rows.len() as int),
    ensures
        now.cells() == cells_after_record(begun(s, rows), said(rows), batch, 1),
{
    let held = begun(s, rows);
    let after = cells_after_record(held, said(rows), batch, 1);
    assert(units_apart(rows)) by {
        reveal(rows_go);
    }
    assert forall|at: StoreCell| #[trigger] now.cells()(at) == after(at) by {
        if exists|b: int| 0 <= b < rows.len() && at == unit_of((#[trigger] rows[b]).unit as int) {
            let b = choose|b: int|
                0 <= b < rows.len() && at == unit_of((#[trigger] rows[b]).unit as int);
            lemma_unit_after(held, rows, batch, b);
            assert(row_goes(s, rows[b])) by {
                reveal(rows_go);
            }
        } else {
            lemma_cell_stays(held, rows, batch, at);
            if at.store == 0 && at.cell == 0 && 0 <= at.unit < s.held@.len() {
                assert forall|b: int| 0 <= b < rows.len() implies (#[trigger] rows[b]).unit
                    != at.unit by {
                    assert(at != unit_of(rows[b].unit as int));
                }
                assert(!begins(rows, at.unit));
                assert(now.held@[at.unit] == s.held@[at.unit]);
            }
        }
    }
    assert(now.cells() =~= after);
}

/// **The rows are in the store**, and what it did is what its record lists (`forgets_and_links`).
proof fn lemma_rows_gone(
    s: UnitStore,
    now: UnitStore,
    rows: Seq<UnitRow>,
    batch: Seq<BatchedRequest>,
)
    requires
        s.wf() && rows.len() > 0 && rows_go(s, rows) && rows_of(rows, batch),
        now.written(s, rows, rows.len() as int),
    ensures
        now.wf() && batch.len() > 0,
        forgets_and_links(s.cells(), now.cells(), entry_of(said(rows), batch, 1), own_cell()),
{
    assert(batch.len() > 0) by {
        reveal(rows_of);
    }
    assert forall|u: int|
        0 <= u < now.held@.len() && (#[trigger] now.held@[u]) is Some implies now.held@[u]->0
        < now.next by {
        if forall|a: int| 0 <= a < rows.len() ==> (#[trigger] rows[a]).unit != u {
            assert(now.held@[u] == s.held@[u]);
        }
    }
    let mid = begun(s, rows);
    assert(no_steps_added(s.cells(), mid)) by {
        reveal(no_steps_added);
    }
    lemma_rows_allowed(s, rows, batch);
    lemma_entry_links(mid, said(rows), batch, 1);
    lemma_rows_after(s, now, rows, batch);
    lemma_forgets(s.cells(), mid, now.cells(), entry_of(said(rows), batch, 1), own_cell());
}

/// **No two batched requests have one unit**, and each unit is one of the store's (`store_owned`).
/// The session writes the kernels' tables on this promise, and looks at no two rows for it.
proof fn lemma_rows_owned(rows: Seq<UnitRow>, batch: Batch, units: int)
    requires
        units_apart(rows) && rows.len() == batch.requests@.len(),
        forall|b: int| 0 <= b < rows.len() ==> 0 < (#[trigger] rows[b]).unit < units,
        forall|b: int| 0 <= b < rows.len() ==> (#[trigger] batch.requests@[b]).way is None,
    ensures
        store_owned(said(rows), batch, units),
{
    reveal(units_owned);
    reveal(no_ways);
}

/// Request `b` of the batch, which runs a step and leaves no state on the way, has a row: it goes
/// on from `last`, and its last step has a number.
proof fn lemma_row_made(batch: Batch, b: int, unit: usize, last: Option<u64>)
    requires
        batch.wf() && 0 <= b < batch.requests@.len() && 0 < unit,
        batch.requests@[b].count > 0 && batch.requests@[b].way is None && is_step_before_run(
            batch.den()[b],
            last,
        ),
    ensures
        batch.requests@[b].first + batch.requests@[b].count <= usize::MAX,
        row_of(
            UnitRow {
                unit,
                old: last,
                step: (batch.requests@[b].first + (batch.requests@[b].count - 1)) as u64,
            },
            batch.den()[b],
        ),
{
    batch.lemma_batch();
    reveal(Batch::wf);
    reveal(coral_runtime_table_checks::batch::BatchEntry::wf);
    reveal(BatchedRequest::wf);
    assert(batch.requests@[b].wf());
    let d = batch.den()[b];
    assert(d.wf());
    assert(d.chain[d.chain.len() - d.count + (d.count - 1)] == StepId(
        (d.first + (d.count - 1)) as nat,
    ));
}

/// Only who has the units may differ: each unit holds the step that it held.
spec fn same_steps(was: UnitStore, now: UnitStore) -> bool {
    now.held == was.held && now.users@.len() == was.users@.len() && now.next == was.next
        && now.ended == was.ended
}

impl UnitStore {
    spec fn wf(self) -> bool {
        &&& self.users@.len() == self.held@.len()
        &&& forall|u: int|
            0 <= u < self.held@.len() && (#[trigger] self.held@[u]) is Some ==> self.held@[u]->0
                < self.next
    }

    spec fn cells(self) -> CellContents {
        |at: StoreCell|
            if at.store == 0 && at.cell == 0 && 0 <= at.unit < self.held@.len() {
                self.held@[at.unit]
            } else {
                None
            }
    }

    /// The first `n` rows are in the store, and nothing else has changed.
    spec fn written(self, was: UnitStore, rows: Seq<UnitRow>, n: int) -> bool {
        &&& self.held@.len() == was.held@.len() == self.users@.len() && was.next <= self.next
        &&& forall|a: int|
            0 <= a < n ==> self.held@[(#[trigger] rows[a]).unit as int] == Some(rows[a].step)
                && rows[a].step < self.next
        &&& forall|u: int|
            0 <= u < was.held@.len() && (forall|a: int|
                0 <= a < n ==> (#[trigger] rows[a]).unit != u) ==> #[trigger] self.held@[u]
                == was.held@[u]
    }

    /// **A store of `units` units with nothing in them.**
    pub fn new(units: usize) -> (r: UnitStore)
        ensures
            r.ready() && r.units() == units && r.frontier() == 0,
            forall|c: StoreCell| (#[trigger] (r.holds())(c)) is None,
    {
        let (mut held, mut users): (Vec<Option<u64>>, Vec<User>) = (Vec::new(), Vec::new());
        while held.len() < units
            invariant
                held@.len() == users@.len() <= units,
                forall|u: int| 0 <= u < held@.len() ==> (#[trigger] held@[u]) is None,
            decreases units - held@.len(),
        {
            held.push(None);
            users.push(User { request: None, left: false, used: 0 });
        }
        UnitStore { held, users, next: 0, ended: 0 }
    }

    /// Nobody has unit `u`.
    spec fn is_free(self, u: int) -> bool {
        0 < u < self.users@.len() && self.users@[u].request is None
    }

    /// A unit that nobody has.
    fn free_unit(&self) -> (r: Option<usize>)
        ensures
            r is Some == self.room(),
            r matches Some(u) ==> self.is_free(u as int),
    {
        let mut u: usize = 1;
        while u < self.users.len()
            invariant
                1 <= u,
                forall|v: int| 1 <= v < u ==> !self.is_free(v),
            decreases self.users@.len() - u,
        {
            if self.users[u].request.is_none() {
                assert(self.is_free(u as int));
                return Some(u);
            }
            u += 1;
        }
        None
    }

    /// The unit of a request that has not left.
    fn unit_of_request(&self, request: u64) -> (r: Option<usize>)
        ensures
            r matches Some(u) ==> 0 < u < self.users@.len(),
    {
        let mut u: usize = 1;
        while u < self.users.len()
            invariant
                1 <= u,
            decreases self.users@.len() - u,
        {
            let s = self.users[u];
            if let Some(q) = s.request {
                if q == request && !s.left {
                    return Some(u);
                }
            }
            u += 1;
        }
        None
    }

    /// Nobody has unit `u` any more. The step that it holds stays: the next owner has no step, so
    /// its first row begins the unit anew (`begun`).
    fn give_back(&mut self, u: usize)
        requires
            u < old(self).users@.len(),
        ensures
            same_steps(*old(self), *final(self)),
    {
        self.users.set(u, User { request: None, left: false, used: 0 });
    }
}

/// Whether some row has unit `u`.
fn has_row(rows: &Vec<UnitRow>, u: usize) -> (r: bool)
    ensures
        !r ==> forall|b: int| 0 <= b < rows@.len() ==> (#[trigger] rows@[b]).unit != u,
{
    let mut b: usize = 0;
    while b < rows.len()
        invariant
            b <= rows@.len(),
            forall|c: int| 0 <= c < b ==> (#[trigger] rows@[c]).unit != u,
        decreases rows@.len() - b,
    {
        if rows[b].unit == u {
            return true;
        }
        b += 1;
    }
    false
}

fn same_step(a: Option<u64>, b: Option<u64>) -> (r: bool)
    ensures
        r == (a == b),
{
    match (a, b) {
        (Some(x), Some(y)) => x == y,
        (None, None) => true,
        _ => false,
    }
}

impl StoreDriver for UnitStore {
    type Actions = UnitActions;

    closed spec fn ready(&self) -> bool {
        self.wf()
    }

    closed spec fn holds(&self) -> CellContents {
        self.cells()
    }

    open spec fn destroys() -> OverwriteRule {
        own_cell()
    }

    closed spec fn units(&self) -> nat {
        self.held@.len()
    }

    closed spec fn frontier(&self) -> u64 {
        self.ended
    }

    closed spec fn lists(actions: UnitActions) -> InvocationCellAccess {
        if actions.batch@.len() == 0 {
            untouched()
        } else {
            entry_of(said(actions.rows@), actions.batch@, 1)
        }
    }

    /// The rows are those of the batch that the actions were made for, and they go. That needs no
    /// word about who has a unit, so an end changes nothing of it.
    closed spec fn takes(&self, actions: UnitActions) -> bool {
        rows_of(actions.rows@, actions.batch@) && rows_go(*self, actions.rows@)
    }

    /// Never: the store finds its units itself.
    closed spec fn follows(&self, cells: CellContents) -> bool {
        false
    }

    closed spec fn made_from_request_slots(
        &self,
        actions: UnitActions,
        held: CellContents,
        after: CellContents,
    ) -> bool {
        false
    }

    fn submit(&mut self, actions: &UnitActions, record: u64) {
        let rows = &actions.rows;
        if rows.is_empty() {
            proof {
                lemma_no_rows(self.cells(), rows@, actions.batch@);
            }
            return;
        }
        let mut i: usize = 0;
        while i < rows.len()
            invariant
                i <= rows@.len() && record < u64::MAX && old(self).wf(),
                rows_go(*old(self), rows@),
                self.written(*old(self), rows@, i as int),
                self.ended == old(self).ended,
            decreases rows@.len() - i,
        {
            proof {
                reveal(rows_go);
                assert(row_goes(*old(self), rows@[i as int]));
            }
            let x = rows[i];
            let s = self.users[x.unit];
            self.held.set(x.unit, Some(x.step));
            self.users.set(x.unit, User { request: s.request, left: s.left, used: record + 1 });
            if self.next <= x.step {
                self.next = x.step + 1;
            }
            i += 1;
        }
        proof {
            lemma_rows_gone(*old(self), *self, rows@, actions.batch@);
        }
    }

    /// Gives back the units of those who have left and whose records have all ended.
    fn complete_records_below(&mut self, n: u64) {
        self.ended = n;
        let ghost was = *self;
        let mut u: usize = 0;
        while u < self.users.len()
            invariant
                same_steps(was, *self),
            decreases self.users@.len() - u,
        {
            let s = self.users[u];
            if s.left && s.used <= n {
                self.give_back(u);
            }
            u += 1;
        }
        proof {
            reveal(no_steps_added);
            assert forall|r: UnitActions| #[trigger] old(self).takes(r) implies self.takes(r) by {
                reveal(rows_go);
            }
        }
    }
}

impl RequestStore for UnitStore {
    closed spec fn names(actions: UnitActions, batch: Seq<BatchedRequest>, keeps: nat) -> bool {
        actions.batch@ == batch && rows_of(actions.rows@, batch) && (batch.len() > 0 ==> keeps == 1)
    }

    closed spec fn words_of(actions: UnitActions) -> SpecUnitWords {
        said(actions.rows@)
    }

    proof fn lemma_has(actions: UnitActions, batch: Seq<BatchedRequest>, keeps: nat) {
        lemma_says(actions, batch, keeps);
        reveal(says_batch);
        reveal(has_words_match_batch);
    }

    proof fn lemma_units_named(actions: UnitActions, batch: Seq<BatchedRequest>, keeps: nat) {
        lemma_says(actions, batch, keeps);
        reveal(says_batch);
        reveal(units_named);
        reveal(rows_of);
        let (rec, words, rows) = (Self::lists(actions), Self::words_of(actions), actions.rows@);
        assert forall|p: CellStep| #[trigger] rec.leaves(p) implies 0 < p.0.unit && exists|i: int|
            0 <= i < words.writes.len() && #[trigger] words.writes[i] == p.0.unit by {
            let x = choose|x: (int, int)| #[trigger]
                request_leaves(words, batch, keeps as int, x, p);
            assert(row_of(rows[x.0], batch[x.0]));
            assert(words.writes[x.0] == p.0.unit);
        }
        assert forall|p: CellStep| #[trigger] rec.reads(p) implies exists|b: int|
            0 <= b < words.reads.len() && (#[trigger] words.reads[b]).has && words.reads[b].from
                == p.0.unit by {
            let b = choose|b: int| #[trigger] request_reads(words, batch, b, p);
            assert(words.reads[b].has && words.reads[b].from == p.0.unit);
        }
    }

    proof fn lemma_units_listed(actions: UnitActions, batch: Seq<BatchedRequest>, keeps: nat) {
        lemma_says(actions, batch, keeps);
        reveal(says_batch);
        reveal(units_listed);
        reveal(leaves_in);
        reveal(rows_of);
        let (rec, words, rows) = (Self::lists(actions), Self::words_of(actions), actions.rows@);
        assert forall|i: int|
            0 <= i < words.writes.len() && #[trigger] words.writes[i] > 0 implies leaves_in(
            rec,
            words.writes[i] as int,
        ) by {
            assert(row_of(rows[i], batch[i]));
            lemma_one_place(batch, i);
            let p = (unit_of(words.writes[i] as int), batch[i].chain.last());
            assert(keeps == 1);
            assert(request_leaves(words, batch, 1, (i, 0), p));
            assert(rec.leaves(p));
        }
    }

    closed spec fn room(&self) -> bool {
        exists|u: int| self.is_free(u)
    }

    fn has_room(&self) -> (ok: bool) {
        self.free_unit().is_some()
    }

    fn enter(&mut self, request: u64) {
        proof {
            reveal(no_steps_added);
        }
        if let Some(u) = self.free_unit() {
            self.users.set(u, User { request: Some(request), left: false, used: 0 });
        }
    }

    /// The unit is given back at once, or when the last record that used it has ended
    /// (`complete_records_below`).
    fn leave(&mut self, request: u64) {
        proof {
            reveal(no_steps_added);
        }
        if let Some(u) = self.unit_of_request(request) {
            let s = self.users[u];
            if s.used <= self.ended {
                self.give_back(u);
            } else {
                self.users.set(u, User { request: s.request, left: true, used: s.used });
            }
        }
    }

    fn actions(&self, batch: &Batch, whose: &[RequestAndLastStep], keeps: u32) -> (r: Option<
        UnitActions,
    >) {
        if keeps != 1 {
            return None;
        }
        let ghost asked = batch.den();
        proof {
            batch.lemma_batch();
            reveal(last_steps_match);
        }
        let mut rows: Vec<UnitRow> = Vec::new();
        while rows.len() < batch.requests.len()
            invariant
                self.wf() && batch.wf() && asked == batch.den(),
                rows@.len() <= batch.requests@.len() == whose@.len() == asked.len(),
                forall|s: int|
                    0 <= s < asked.len() && (#[trigger] asked[s]).count > 0 ==> is_step_before_run(
                        asked[s],
                        whose@[s].last,
                    ),
                forall|b: int|
                    0 <= b < rows@.len() ==> row_of(#[trigger] rows@[b], asked[b]) && rows@[b].unit
                        < self.held@.len(),
                forall|b: int| 0 <= b < rows@.len() ==> (#[trigger] batch.requests@[b]).way is None,
                units_apart(rows@),
                forall|b: int| 0 <= b < rows@.len() ==> row_goes(*self, #[trigger] rows@[b]),
            decreases batch.requests@.len() - rows@.len(),
        {
            let b = rows.len();
            let r = &batch.requests[b];
            if r.count == 0 || r.way.is_some() {
                return None;
            }
            let unit = self.unit_of_request(whose[b].request)?;
            if has_row(&rows, unit) {
                return None;
            }
            proof {
                batch.lemma_batch();
                lemma_row_made(*batch, b as int, unit, whose@[b as int].last);
            }
            let row = UnitRow { unit, old: whose[b].last, step: (r.first + (r.count - 1)) as u64 };
            if row.old.is_some() && !same_step(self.held[unit], row.old) || row.step < self.next
                || row.step == u64::MAX {
                return None;
            }
            rows.push(row);
        }
        proof {
            reveal(rows_of);
            reveal(rows_go);
            reveal(words_inside);
            lemma_rows_owned(rows@, *batch, self.held@.len() as int);
        }
        Some(UnitActions { rows, batch: Ghost(asked) })
    }

    proof fn lemma_follows(&self, a: CellContents, b: CellContents) {
    }

    open spec fn supports_request_slots(&self) -> bool {
        false
    }

    fn can_use_request_slots(&self) -> (ok: bool) {
        false
    }

    fn does_offer_units(&self) -> (ok: bool) {
        self.can_use_request_slots()
    }

    /// Never called: the store does not support it.
    fn use_request_slots(&mut self) {
    }

    fn actions_for_request_slots(
        &self,
        said: Option<RequestStateWords>,
        keeps: Option<u32>,
        Ghost(a): Ghost<RequestStateTransition>,
    ) -> (r: Option<UnitActions>) {
        None
    }

    fn no_actions() -> (r: UnitActions) {
        proof {
            reveal(rows_of);
            reveal(rows_go);
        }
        UnitActions { rows: Vec::new(), batch: Ghost(Seq::empty()) }
    }

    fn words(actions: &UnitActions) -> (w: (Vec<RequestStateRead>, Vec<usize>, Vec<usize>)) {
        let (mut reads, mut writes): (Vec<RequestStateRead>, Vec<usize>) = (Vec::new(), Vec::new());
        let ghost all = said(actions.rows@);
        while reads.len() < actions.rows.len()
            invariant
                reads@.len() == writes@.len() <= actions.rows@.len() && all == said(actions.rows@),
                forall|b: int| 0 <= b < reads@.len() ==> #[trigger] reads@[b] == all.reads[b],
                forall|b: int| 0 <= b < writes@.len() ==> #[trigger] writes@[b] == all.writes[b],
            decreases actions.rows@.len() - reads@.len(),
        {
            let x = actions.rows[reads.len()];
            reads.push(RequestStateRead { from: x.unit, cell: 0, has: x.old.is_some() });
            writes.push(x.unit);
        }
        let cuts: Vec<usize> = Vec::new();
        assert(reads@ =~= all.reads && writes@ =~= all.writes && cuts@ =~= all.cuts);
        (reads, writes, cuts)
    }

    fn unit_total(&self) -> (n: usize) {
        self.held.len()
    }

    fn places(&self) -> Option<u64> {
        Some(self.users.len().saturating_sub(1) as u64)
    }

    open spec fn restore_role(&self) -> RestoreRole {
        RestoreRole::Never
    }

    fn restore_role_and_units(&self) -> (h: (RestoreRole, usize)) {
        (RestoreRole::Never, 0)
    }

    /// Never called: the store takes no state that is brought back.
    fn restore_actions(
        &self,
        b: Option<(u32, u64)>,
        Ghost(held): Ghost<CellContents>,
        Ghost(after): Ghost<CellContents>,
    ) -> (r: UnitActions) {
        Self::no_actions()
    }
}

/// **The store's history has of each record what its words say of the batch.** It is all that
/// Coral's proof about states asks of a store.
pub proof fn lemma_unit_store_says()
    ensures
        says_states::<UnitStore>(),
{
    assert forall|x: UnitActions, batch: Seq<BatchedRequest>, keeps: nat| #[trigger]
        UnitStore::names(x, batch, keeps) implies says_batch(
        UnitStore::lists(x),
        UnitStore::words_of(x),
        batch,
        keeps as int,
    ) by {
        lemma_says(x, batch, keeps);
    }
    reveal(says_states);
}

} // verus!
