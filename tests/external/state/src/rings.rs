//! **Requests that run on the rings** ([`Rings`]): Coral's list of stores, Coral's history of what
//! each record did in them, and one memory of plain numbers. It is no session of Coral's: it gives
//! one step a record, and ends each record before the next. The memory and the sum that a step
//! computes are made up.
//!
//! [`Rings::step`] says what a user of the state wants to know: the two values that a step reads
//! are those that this request's own earlier steps wrote. The proof has it from what Coral says of
//! any store that keeps the trait's promises (`StoreDrivers::lemma_found`), and from nothing that
//! only this store knows.
use crate::store::{RingRefusal, RingRow, RingStore};
#[cfg(verus_keep_ghost)]
use crate::store::{lemma_row_record, pair_of, row_leaves, row_reads, row_record};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::{
    lemma_opened, no_records, none_touched, pushed, stands, untouched, StoreDriver,
};
use coral_runtime_table_checks::store_driver::{StoreCons, StoreDrivers};
use coral_runtime_session_tables::cells::CellHistory;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::cells::{
    all_found, lemma_one_run, lemma_own_cell_overwritten, reads_found, cell_overwritten,
    wrote_last, CellStep,
};
use vstd::prelude::*;

verus! {

/// The stores of the runner, as a session of Coral's lists them: the rings alone.
pub type Stores = StoreCons<RingStore, ()>;

/// One request: its place among the rings, and the number of each step that it has run.
/// [`Rings::enter`] makes it with no steps and [`Rings::step`] alone adds one, so the steps are its
/// own. It belongs to the [`Rings`] that made it.
pub struct Request {
    place: usize,
    steps: Vec<u64>,
}

impl Request {
    /// **A second copy of the request, as it stands now.** The two go on apart and share one ring,
    /// so the one that falls behind is refused: the ring no longer has the steps that it names.
    pub fn copy_that_may_fall_behind(&self) -> (r: Request)
        ensures
            r.steps() == self.steps(),
    {
        let mut steps: Vec<u64> = Vec::with_capacity(self.steps.len());
        while steps.len() < self.steps.len()
            invariant
                steps@.len() <= self.steps@.len() && forall|i: int|
                    0 <= i < steps@.len() ==> #[trigger] steps@[i] == self.steps@[i],
            decreases self.steps@.len() - steps@.len(),
        {
            let x = self.steps[steps.len()];
            steps.push(x);
        }
        assert(steps@ =~= self.steps@);
        Request { place: self.place, steps }
    }

    /// The numbers of its steps, in order.
    pub closed spec fn steps(self) -> Seq<u64> {
        self.steps@
    }

    /// Its place, and `steps`.
    pub fn written_down(&self) -> (r: (usize, &[u64]))
        ensures
            r.1@ == self.steps(),
    {
        (self.place, self.steps.as_slice())
    }
}

/// What a step read and what it wrote.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StepValues {
    /// The value of the step before.
    pub near: Option<u32>,
    /// The value of the step three before.
    pub far: Option<u32>,
    /// The step's own value.
    pub out: u32,
}

/// The value, or 0 where there is none.
pub open spec fn or_zero(x: Option<u32>) -> int {
    match x {
        Some(x) => x as int,
        None => 0,
    }
}

/// What a step computes of its input and of the two values that it reads.
pub open spec fn next_value(input: u32, near: Option<u32>, far: Option<u32>) -> int {
    (input + 3 * or_zero(near) + 5 * or_zero(far)) % 65521
}

/// `next_value`, computed.
#[allow(clippy::manual_unwrap_or, clippy::manual_unwrap_or_default, reason = "a proof reads a match")]
fn computed(input: u32, near: Option<u32>, far: Option<u32>) -> (r: u32)
    ensures
        r == next_value(input, near, far),
{
    let a: u32 = match near {
        Some(x) => x,
        None => 0,
    };
    let b: u32 = match far {
        Some(x) => x,
        None => 0,
    };
    ((input as u64 + 3 * (a as u64) + 5 * (b as u64)) % 65521) as u32
}

/// **`got` is the value that step `steps[len - age]` wrote**, or none where the request has not so
/// many steps.
pub open spec fn is_value_of(
    got: Option<u32>,
    step_values: Map<nat, u32>,
    steps: Seq<u64>,
    age: int,
) -> bool {
    if age <= steps.len() {
        step_values.contains_key(steps[steps.len() - age] as nat) && got == Some(
            step_values[steps[steps.len() - age] as nat],
        )
    } else {
        got is None
    }
}

/// The memory has the value that step `p.1` wrote in cell `p.0`.
spec fn value_there(values: Seq<u32>, step_values: Map<nat, u32>, p: CellStep) -> bool {
    let i = p.0.unit * 4 + p.0.cell;
    p.0.store == 0 && 0 <= p.0.unit && 0 <= p.0.cell < 4 && i < values.len()
        && step_values.contains_key(p.1.0) && values[i] == step_values[p.1.0]
}

/// **The memory is right**: whatever pair was written last in its cell, by Coral's history, its
/// value is there.
#[verifier::opaque]
spec fn values_right(h: CellHistory, values: Seq<u32>, step_values: Map<nat, u32>) -> bool {
    forall|p: CellStep, j: int| #[trigger]
        wrote_last(h, h.records.len() as int, p, j) ==> value_there(values, step_values, p)
}

/// No step has a number from `next` on.
#[verifier::opaque]
spec fn steps_below(h: CellHistory, step_values: Map<nat, u32>, next: int) -> bool {
    &&& forall|j: int, p: CellStep|
        0 <= j < h.records.len() && #[trigger] h.records[j].leaves(p) ==> p.1.0 < next
    &&& forall|s: nat| #[trigger] step_values.contains_key(s) ==> s < next
}

/// The history of the load, which touches no store.
proof fn lemma_first(h: CellHistory, values: Seq<u32>)
    requires
        h.records.len() == 1 && h.records[0] == untouched(),
    ensures
        values_right(h, values, Map::empty()) && steps_below(h, Map::empty(), 1),
{
    lemma_one_run(ISet::empty(), ISet::empty());
    assert forall|p: CellStep| !#[trigger] h.records[0].leaves(p) by {
        assert(!untouched().leaves(p));
    }
    reveal(values_right);
    reveal(steps_below);
    reveal(wrote_last);
}

/// The history of the rings with the record that goes in: Coral's list of histories has one, with
/// the row's record behind the others.
proof fn lemma_one_more(was: Seq<CellHistory>, row: RingRow, rows: StoreCons<Option<RingRow>, ()>)
    requires
        was.len() == 1 && rows.first == Some(row),
    ensures
        pushed(was, Stores::lists(rows)).len() == 1 && pushed(was, Stores::lists(rows))[0]
            == was[0].push(row_record(row)),
{
    assert(Stores::lists(rows)[0] == row_record(row));
}

/// **What a record reads was written last by a record before it**, record `j`: Coral's
/// `lemma_found`, of the record that went in just now.
proof fn lemma_read(
    stores: Stores,
    was: Seq<CellHistory>,
    row: RingRow,
    rows: StoreCons<Option<RingRow>, ()>,
    p: CellStep,
) -> (j: int)
    requires
        was.len() == 1 && rows.first == Some(row),
        stores.stand(pushed(was, Stores::lists(rows))),
        row_reads(row, p),
    ensures
        wrote_last(was[0], was[0].records.len() as int, p, j),
{
    let all = pushed(was, Stores::lists(rows));
    let (h, n) = (all[0], was[0].records.len() as int);
    lemma_one_more(was, row, rows);
    assert(h.records[n] == row_record(row));
    stores.lemma_found(all);
    assert(all_found(h) && !h.gone.contains(n));
    assert(reads_found(h, n)) by {
        reveal(all_found);
    }
    lemma_row_record(row);
    assert(h.records[n].reads(p));
    reveal(reads_found);
    let j = choose|j: int| #[trigger] wrote_last(h, n, p, j);
    assert(wrote_last(h, n, p, j));
    assert(wrote_last(was[0], n, p, j)) by {
        reveal(wrote_last);
        assert(h.records[j] == was[0].records[j]);
        assert forall|m: int| j < m < n implies !cell_overwritten(
            #[trigger] was[0].records[m],
            was[0].overwrite_rule,
            p.0,
        ) by {
            assert(h.records[m] == was[0].records[m]);
        }
    }
    j
}

/// **So the memory has the values of both steps that the row reads.**
proof fn lemma_both_read(
    stores: Stores,
    was: Seq<CellHistory>,
    row: RingRow,
    rows: StoreCons<Option<RingRow>, ()>,
    values: Seq<u32>,
    step_values: Map<nat, u32>,
)
    requires
        was.len() == 1 && rows.first == Some(row),
        stores.stand(pushed(was, Stores::lists(rows))),
        values_right(was[0], values, step_values),
    ensures
        row.near is Some ==> value_there(
            values,
            step_values,
            pair_of(row.unit, row.at - 1, row.near->0),
        ),
        row.far is Some ==> value_there(
            values,
            step_values,
            pair_of(row.unit, row.at - 3, row.far->0),
        ),
{
    reveal(values_right);
    let n = was[0].records.len() as int;
    if row.near is Some {
        let p = pair_of(row.unit, row.at - 1, row.near->0);
        let j = lemma_read(stores, was, row, rows, p);
        assert(wrote_last(was[0], n, p, j));
    }
    if row.far is Some {
        let p = pair_of(row.unit, row.at - 3, row.far->0);
        let j = lemma_read(stores, was, row, rows, p);
        assert(wrote_last(was[0], n, p, j));
    }
}

/// The next number is no step's yet.
proof fn lemma_new_number(h: CellHistory, step_values: Map<nat, u32>, next: nat)
    requires
        steps_below(h, step_values, next as int),
    ensures
        !step_values.contains_key(next),
{
    reveal(steps_below);
}

/// **The memory stays right** when a step writes its value into its cell.
proof fn lemma_written(
    h: CellHistory,
    row: RingRow,
    v: u32,
    values: Seq<u32>,
    step_values: Map<nat, u32>,
)
    requires
        values_right(h, values, step_values) && row.write is Some && steps_below(
            h,
            step_values,
            row.write->0 as int,
        ),
        row.unit * 4 + row.at % 4 < values.len(),
    ensures
        values_right(
            h.push(row_record(row)),
            values.update(row.unit * 4 + row.at % 4, v),
            step_values.insert(row.write->0 as nat, v),
        ),
        steps_below(
            h.push(row_record(row)),
            step_values.insert(row.write->0 as nat, v),
            row.write->0 + 1,
        ),
{
    let (rec, n, step) = (row_record(row), h.records.len() as int, row.write->0);
    let (a, now, told) = (
        h.push(rec),
        values.update(row.unit * 4 + row.at % 4, v),
        step_values.insert(step as nat, v),
    );
    let own = pair_of(row.unit, row.at as int, step);
    lemma_row_record(row);
    assert(a.records[n] == rec && a.records.len() == n + 1);
    assert(rec.leaves(own)) by {
        assert(row_leaves(row, own));
    }
    reveal(steps_below);
    assert(values_right(a, now, told)) by {
        reveal(values_right);
        assert forall|p: CellStep, j: int| #[trigger]
            wrote_last(a, a.records.len() as int, p, j) implies value_there(now, told, p) by {
            reveal(wrote_last);
            if j == n {
                assert(rec.leaves(p));
                assert(row_leaves(row, p));
                assert(p == own);
            } else {
                assert(a.records[j] == h.records[j]);
                assert(wrote_last(h, n, p, j)) by {
                    assert forall|m: int| j < m < n implies !cell_overwritten(
                        #[trigger] h.records[m],
                        h.overwrite_rule,
                        p.0,
                    ) by {
                        assert(a.records[m] == h.records[m]);
                    }
                }
                assert(value_there(values, step_values, p));
                assert(!cell_overwritten(a.records[n], a.overwrite_rule, p.0));
                lemma_own_cell_overwritten(rec, a.overwrite_rule, own);
                assert(p.0 != own.0);
                assert(p.0.unit * 4 + p.0.cell != row.unit * 4 + row.at % 4);
            }
        }
    }
    assert forall|j: int, p: CellStep|
        0 <= j < a.records.len() && #[trigger] a.records[j].leaves(p) implies p.1.0 < step + 1 by {
        if j < n {
            assert(a.records[j] == h.records[j]);
        } else {
            assert(row_leaves(row, p));
        }
    }
}

/// **The runner.** Record `n` runs step `n` of the numbering that all requests share. Record 0 is
/// the load, which touches no ring.
pub struct Rings {
    stores: Stores,
    /// The memory: one number a cell, four a unit.
    values: Vec<u32>,
    /// The places that no request has.
    free: Vec<usize>,
    /// The number of the next record and of the step that it runs.
    next: u64,
    /// What Coral's histories say of the records so far.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only the proofs read it"))]
    records: Ghost<Seq<CellHistory>>,
    /// The value that each step wrote.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only the proofs read it"))]
    step_values: Ghost<Map<nat, u32>>,
}

impl Rings {
    /// The store stands at the end of its history, and the memory has what that history says.
    pub closed spec fn ready(self) -> bool {
        &&& self.stores.stand(self.records@) && self.records@.len() == 1
        &&& self.next >= 1 && self.stores.frontiers_at_most(self.next)
        &&& self.values@.len() == self.stores.first.units() * 4
        &&& values_right(self.records@[0], self.values@, self.step_values@)
        &&& steps_below(self.records@[0], self.step_values@, self.next as int)
    }

    /// The value that each step wrote, by its number.
    pub closed spec fn step_values(self) -> Map<nat, u32> {
        self.step_values@
    }

    /// Room for `places` requests at once.
    pub fn new(places: usize) -> (r: Rings)
        ensures
            r.ready() && r.step_values() == Map::<nat, u32>::empty(),
    {
        let stores: Stores = StoreCons { first: RingStore::new(places), rest: () };
        let (mut values, mut free): (Vec<u32>, Vec<usize>) = (Vec::new(), Vec::new());
        while free.len() < places
            invariant
                free@.len() <= places && values@.len() == free@.len() * 4,
            decreases places - free@.len(),
        {
            values.push(0);
            values.push(0);
            values.push(0);
            values.push(0);
            // The first place is handed out first.
            free.push(places - 1 - free.len());
        }
        let ghost none = seq![no_records(RingStore::destroys())];
        let ghost records = pushed(none, none_touched(none.len()));
        proof {
            lemma_opened(stores.first);
            assert(none.drop_first() =~= Seq::<CellHistory>::empty());
            stores.lemma_skipped(none);
            assert(records[0].records[0] == untouched() && records[0].records.len() == 1);
            lemma_first(records[0], values@);
        }
        Rings {
            stores,
            values,
            free,
            next: 1,
            records: Ghost(records),
            step_values: Ghost(Map::empty()),
        }
    }

    /// A new request, at a free place if there is one. It has no steps, so it reads nothing of who
    /// was there before.
    pub fn enter(&mut self) -> (r: Option<Request>)
        requires
            old(self).ready(),
        ensures
            final(self).ready() && final(self).step_values() == old(self).step_values(),
            r matches Some(q) ==> q.steps().len() == 0,
    {
        #[allow(clippy::manual_map, reason = "a proof reads a match; a closure would need its own specification")]
        match self.free.pop() {
            Some(place) => Some(Request { place, steps: Vec::new() }),
            None => None,
        }
    }

    /// The request ends, and its place is free.
    pub fn leave(&mut self, q: Request)
        requires
            old(self).ready(),
        ensures
            final(self).ready() && final(self).step_values() == old(self).step_values(),
    {
        self.free.push(q.place);
    }

    /// **One more step of request `q`. The two values that it reads are those that the request's
    /// own steps wrote, the last one and the one three back**, and the step is new. A step that
    /// would read anything else is refused by name, and then nothing has changed.
    pub fn step(&mut self, q: &mut Request, input: u32) -> (r: Result<StepValues, RingRefusal>)
        requires
            old(self).ready(),
        ensures
            final(self).ready(),
            r matches Ok(x) ==> is_value_of(x.near, old(self).step_values(), old(q).steps(), 1),
            r matches Ok(x) ==> is_value_of(x.far, old(self).step_values(), old(q).steps(), 3),
            r matches Ok(x) ==> x.out == next_value(input, x.near, x.far),
            r matches Ok(x) ==> {
                let s = final(q).steps().last();
                &&& final(q).steps() == old(q).steps().push(s) && !old(
                    self,
                ).step_values().contains_key(s as nat)
                &&& final(self).step_values() == old(self).step_values().insert(s as nat, x.out)
            },
            r is Err ==> *final(self) == *old(self) && *final(q) == *old(q),
    {
        let (n, place, step) = (q.steps.len(), q.place, self.next);
        if step >= u64::MAX - 1 {
            return Err(RingRefusal::StepNotNew);
        }
        let near: Option<u64> = if n >= 1 {
            Some(q.steps[n - 1])
        } else {
            None
        };
        let far: Option<u64> = if n >= 3 {
            Some(q.steps[n - 3])
        } else {
            None
        };
        let row = RingRow { unit: place, at: n, near, far, write: Some(step) };
        proof {
            reveal(stands);
        }
        if let Some(no) = self.stores.first.why(&row) {
            return Err(no);
        }
        let rows = StoreCons { first: Some(row), rest: () };
        let ghost (was, values, step_values) = (self.records@, self.values@, self.step_values@);
        assert(self.stores.units()[0] == self.stores.first.units());
        self.stores.submit(&rows, step, Ghost(was));
        assert(self.stores.units()[0] == self.stores.first.units());
        proof {
            lemma_one_more(was, row, rows);
            lemma_both_read(self.stores, was, row, rows, values, step_values);
        }
        // The memory is read and written at the row's own unit and cells, the ones that the store
        // lists.
        let _n = self.values.len();
        #[allow(clippy::manual_map, reason = "a proof stands in the match")]
        let near_value: Option<u32> = match near {
            Some(s) => {
                assert(value_there(values, step_values, pair_of(row.unit, row.at - 1, s)));
                Some(self.values[row.unit * 4 + (row.at - 1) % 4])
            },
            None => None,
        };
        #[allow(clippy::manual_map, reason = "a proof stands in the match")]
        let far_value: Option<u32> = match far {
            Some(s) => {
                assert(value_there(values, step_values, pair_of(row.unit, row.at - 3, s)));
                Some(self.values[row.unit * 4 + (row.at - 3) % 4])
            },
            None => None,
        };
        let out = computed(input, near_value, far_value);
        self.values.set(row.unit * 4 + row.at % 4, out);
        q.steps.push(step);
        self.next = step + 1;
        proof {
            lemma_new_number(was[0], step_values, step as nat);
            lemma_written(was[0], row, out, values, step_values);
            self.records@ = pushed(was, Stores::lists(rows));
            self.step_values@ = step_values.insert(step as nat, out);
        }
        self.stores.complete_records_below(step + 1, Ghost(self.records@));
        assert(self.stores.units()[0] == self.stores.first.units());
        Ok(StepValues { near: near_value, far: far_value, out })
    }
}

} // verus!
