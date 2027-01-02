//! **What both stores share**: a batched request (`Grow`: a request slot and how many positions
//! the launch adds to it), and what a unit holds after a record, built from the plan's exit fact
//! (`unit_after`), so that the store writes what the plan says and chooses nothing.
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::device_state::{events_store, unit_left, CellSteps, StoreRecord};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::ItemKey;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
use vstd::prelude::*;

verus! {

/// A batched request: the request slot, and how many positions the launch adds to it (a prompt
/// piece, a token with proposed tokens).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grow {
    /// The request slot.
    pub slot: usize,
    /// How many positions the launch adds.
    pub new: usize,
}

/// No two batched requests name one request slot.
pub open spec fn slots_apart(batch: Seq<Grow>) -> bool {
    forall|x: int, y: int|
        0 <= x < batch.len() && 0 <= y < batch.len() && x != y ==> #[trigger] batch[x].slot
            != #[trigger] batch[y].slot
}

/// No other batched request names the request slot of request `x`.
pub proof fn lemma_slot_apart(batch: Seq<Grow>, x: int)
    requires
        slots_apart(batch) && 0 <= x < batch.len(),
    ensures
        forall|r: int| 0 <= r < batch.len() && r != x ==> #[trigger] batch[r].slot != batch[x].slot,
{
    assert forall|r: int| 0 <= r < batch.len() && r != x implies #[trigger] batch[r].slot
        != batch[x].slot by {}
}

/// Some batched request names request slot `q`.
pub open spec fn in_batch(batch: Seq<Grow>, q: int) -> bool {
    exists|x: int| 0 <= x < batch.len() && #[trigger] batch[x].slot == q
}

/// The plan's exit fact speaks of cell number `v`.
pub open spec fn exit_speaks_of(r: StoreRecord, v: int) -> bool {
    exists|q: (int, ItemKey)| #[trigger]
        (r.store.kind.leaves)(r.plan)(r.tables, r.args).contains(q) && q.0 == v
}

/// A pair of the exit fact in cell number `v`.
pub open spec fn exit_pair(r: StoreRecord, v: int) -> (int, ItemKey) {
    choose|q: (int, ItemKey)| #[trigger]
        (r.store.kind.leaves)(r.plan)(r.tables, r.args).contains(q) && q.0 == v
}

/// A step that the exit fact names in cell number `v`.
pub open spec fn exit_step(r: StoreRecord, v: int) -> StepId {
    r.names[exit_pair(r, v).1]
}

/// Where the exit fact speaks of cell `v`, `exit_pair` is one of its pairs there.
pub proof fn lemma_exit_pair(r: StoreRecord, v: int)
    requires
        exit_speaks_of(r, v),
    ensures
        (r.store.kind.leaves)(r.plan)(r.tables, r.args).contains(exit_pair(r, v)) && exit_pair(
            r,
            v,
        ).0 == v,
{
}

/// Unit `u` after record `r`, cells `0..c` set by the plan's events and exit fact, every other cell
/// as `held` has it.
pub open spec fn fill(r: StoreRecord, u: int, held: CellSteps, c: int) -> CellSteps
    decreases c,
{
    if c <= 0 {
        held
    } else {
        let m = fill(r, u, held, c - 1);
        let v = r.store.kind.cells.rows_per_page * u + (c - 1);
        if events_store(r, v) {
            if exit_speaks_of(r, v) {
                m.insert(c - 1, exit_step(r, v))
            } else {
                m.remove(c - 1)
            }
        } else {
            m
        }
    }
}

/// **What unit `u` holds after record `r`**, from what it held as lent.
pub open spec fn unit_after(r: StoreRecord, u: int, held: CellSteps) -> CellSteps {
    fill(r, u, held, r.store.kind.cells.rows_per_page)
}

/// `fill` at cell `i`.
pub proof fn lemma_fill_at(r: StoreRecord, u: int, held: CellSteps, c: int, i: int)
    requires
        0 <= c <= r.store.kind.cells.rows_per_page,
    ensures
        ({
            let (pr, m) = (r.store.kind.cells.rows_per_page, fill(r, u, held, c));
            &&& m.contains_key(i) == if 0 <= i < c && events_store(r, pr * u + i) {
                exit_speaks_of(r, pr * u + i)
            } else {
                held.contains_key(i)
            }
            &&& m.contains_key(i) ==> m[i] == if 0 <= i < c && events_store(r, pr * u + i) {
                exit_step(r, pr * u + i)
            } else {
                held[i]
            }
        }),
    decreases c,
{
    if c > 0 {
        lemma_fill_at(r, u, held, c - 1, i);
        let pr = r.store.kind.cells.rows_per_page;
        let m0 = fill(r, u, held, c - 1);
        let v = pr * u + (c - 1);
        if i == c - 1 {
            assert(pr * u + i == v);
        } else if events_store(r, v) {
            if exit_speaks_of(r, v) {
                vstd::map::axiom_map_insert_different(m0, c - 1, i, exit_step(r, v));
                vstd::map::lemma_map_insert_domain(m0, c - 1, exit_step(r, v));
            } else {
                vstd::map::axiom_map_remove_different(m0, c - 1, i);
                vstd::map::lemma_map_remove_domain(m0, c - 1);
            }
        }
    }
}

/// `fill` cell by cell.
pub proof fn lemma_fill(r: StoreRecord, u: int, held: CellSteps, c: int)
    requires
        0 <= c <= r.store.kind.cells.rows_per_page,
    ensures
        ({
            let (pr, m) = (r.store.kind.cells.rows_per_page, fill(r, u, held, c));
            &&& forall|i: int| #[trigger]
                m.contains_key(i) == if 0 <= i < c && events_store(r, pr * u + i) {
                    exit_speaks_of(r, pr * u + i)
                } else {
                    held.contains_key(i)
                }
            &&& forall|i: int| #[trigger]
                m.contains_key(i) ==> m[i] == if 0 <= i < c && events_store(r, pr * u + i) {
                    exit_step(r, pr * u + i)
                } else {
                    held[i]
                }
        }),
{
    let (pr, m) = (r.store.kind.cells.rows_per_page, fill(r, u, held, c));
    assert forall|i: int| #[trigger]
        m.contains_key(i) == if 0 <= i < c && events_store(r, pr * u + i) {
            exit_speaks_of(r, pr * u + i)
        } else {
            held.contains_key(i)
        } by {
        lemma_fill_at(r, u, held, c, i);
    }
    assert forall|i: int| #[trigger] m.contains_key(i) implies m[i] == if 0 <= i < c
        && events_store(r, pr * u + i) {
        exit_step(r, pr * u + i)
    } else {
        held[i]
    } by {
        lemma_fill_at(r, u, held, c, i);
    }
}

/// The step the exit fact names in cell `v`, when every pair it has there names `s`.
pub proof fn lemma_exit_step(r: StoreRecord, v: int, s: StepId)
    requires
        exit_speaks_of(r, v),
        forall|q: (int, ItemKey)| #[trigger]
            (r.store.kind.leaves)(r.plan)(r.tables, r.args).contains(q) && q.0 == v ==> r.names[q.1]
                == s,
    ensures
        exit_step(r, v) == s,
{
    lemma_exit_pair(r, v);
}

/// **The unit after the record is what the plan's `unit_left` says.**
pub proof fn lemma_unit_after(r: StoreRecord, u: int, held: CellSteps)
    requires
        0 < r.store.kind.cells.rows_per_page,
    ensures
        unit_left(r, u, held, unit_after(r, u, held)),
{
    reveal(unit_left);
    let (pr, l) = (
        r.store.kind.cells.rows_per_page,
        (r.store.kind.leaves)(r.plan)(r.tables, r.args),
    );
    let now = unit_after(r, u, held);
    assert forall|i: int| #[trigger]
        now.contains_key(i) == if 0 <= i < pr && events_store(r, pr * u + i) {
            exists|q: (int, ItemKey)| #[trigger] l.contains(q) && q.0 == pr * u + i
        } else {
            held.contains_key(i)
        } by {
        lemma_fill_at(r, u, held, pr, i);
    }
    assert forall|i: int| #[trigger] now.contains_key(i) implies if 0 <= i < pr && events_store(
        r,
        pr * u + i,
    ) {
        exists|q: (int, ItemKey)| #[trigger]
            l.contains(q) && q.0 == pr * u + i && now[i] == r.names[q.1]
    } else {
        now[i] == held[i]
    } by {
        lemma_fill_at(r, u, held, pr, i);
        if 0 <= i < pr && events_store(r, pr * u + i) {
            let q = exit_pair(r, pr * u + i);
            lemma_exit_pair(r, pr * u + i);
            assert(l.contains(q) && q.0 == pr * u + i && now[i] == r.names[q.1]);
        }
    }
}

} // verus!
