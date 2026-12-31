//! **The one store of cells**: what every record says of the session's memory, and why a value that
//! it reads is there.
//!
//! The memory maps a cell (store, unit, cell) to the step whose value it holds (`CellContents`). A
//! record names, for all its stores at once, the pairs (cell, step) that it reads and those that it
//! leaves (`InvocationCellAccess`). Pages, a sliding window and a recurrent state differ only in
//! the pairs that they list.
//!
//! The rule for a record has three parts:
//! 1. each pair that it reads is in the memory (`reads_are_held`);
//! 2. each cell that it spoils holds nothing, or an old value that it reads itself
//!    (`overwritten_cells_empty` over `cleared_by`);
//! 3. no two of its runs spoil one cell (`runs_apart`). A run is what one batched request does in
//!    one unit.
//!
//! Parts 1 and 2 give each pair that a record reads its last writer (`lemma_linked_in_place`,
//! `all_found`), and so the bytes: no record since stored into them (`lemma_pair_kept`). Part 3 is
//! for the kernels of one record: none stores into the value of another run.
//!
//! **The order inside one record is no rule of the store**: that a record which writes over an old
//! value has read it by then. The check of the plans decides it: each unit finds the values that
//! its contract takes in when it starts (`reaching_values_ok` in
//! `core/spec/src/execution/plan_verifier.rs`, by `lemma_values_sound` in `coral-plan-dataflow`).
//! No check of a plan sees two batched requests of one unit that meet in one buffer: the kernel's
//! own contract has to rule that out.
//!
//! What this cannot say: that `run_reads` lists all that the record's plan reads. The plan's side
//! says it (`coral-plan-dataflow`).
#[cfg(verus_keep_ghost)]
use {
    crate::origins::{no_steps_added, CellContents},
    coral_spec::execution::run::{protected, Run},
};
use crate::origins::StoreCell;
use coral_spec::model::graph::StepId;
use coral_spec::execution::memory::Addr;
use vstd::prelude::*;

pub mod exit;
pub mod pages;

verus! {

/// A cell and the step whose value it holds.
pub type CellStep = (StoreCell, StepId);

/// What one invocation says of its stores, run by run. **A run is what one batched request does in
/// one unit.**
pub ghost struct InvocationCellAccess {
    /// The pairs that each run reads.
    pub run_reads: Seq<ISet<CellStep>>,
    /// The pairs that each run leaves.
    pub runs: Seq<ISet<CellStep>>,
}

impl InvocationCellAccess {
    /// Some run reads pair `p`.
    #[verifier::opaque]
    pub open spec fn reads(self, p: CellStep) -> bool {
        exists|a: int| 0 <= a < self.run_reads.len() && #[trigger] self.run_reads[a].contains(p)
    }

    /// Some run leaves pair `p`.
    #[verifier::opaque]
    pub open spec fn leaves(self, p: CellStep) -> bool {
        exists|a: int| 0 <= a < self.runs.len() && #[trigger] self.runs[a].contains(p)
    }

    /// Run `a` reads `p`, so the record does.
    pub proof fn lemma_reads(self, a: int, p: CellStep)
        requires
            0 <= a < self.run_reads.len() && self.run_reads[a].contains(p),
        ensures
            self.reads(p),
    {
        reveal(InvocationCellAccess::reads);
    }

    /// The record reads `p`, so some run does.
    pub proof fn lemma_read_by(self, p: CellStep) -> (a: int)
        requires
            self.reads(p),
        ensures
            0 <= a < self.run_reads.len() && self.run_reads[a].contains(p),
    {
        reveal(InvocationCellAccess::reads);
        choose|a: int| 0 <= a < self.run_reads.len() && #[trigger] self.run_reads[a].contains(p)
    }

    /// Run `a` leaves `p`, so the record does.
    pub proof fn lemma_leaves(self, a: int, p: CellStep)
        requires
            0 <= a < self.runs.len() && self.runs[a].contains(p),
        ensures
            self.leaves(p),
    {
        reveal(InvocationCellAccess::leaves);
    }

    /// The record leaves `p`, so some run does.
    pub proof fn lemma_left_by(self, p: CellStep) -> (a: int)
        requires
            self.leaves(p),
        ensures
            0 <= a < self.runs.len() && self.runs[a].contains(p),
    {
        reveal(InvocationCellAccess::leaves);
        choose|a: int| 0 <= a < self.runs.len() && #[trigger] self.runs[a].contains(p)
    }
}

/// A record of one run.
// verus-lint: allow(no-new-open-spec): the record's two lists
pub open spec fn one_run(reads: ISet<CellStep>, leaves: ISet<CellStep>) -> InvocationCellAccess {
    InvocationCellAccess { run_reads: seq![reads], runs: seq![leaves] }
}

/// The record of one run reads and leaves what that run does.
pub proof fn lemma_one_run(reads: ISet<CellStep>, leaves: ISet<CellStep>)
    ensures
        forall|p: CellStep| #[trigger] one_run(reads, leaves).reads(p) == reads.contains(p),
        forall|p: CellStep| #[trigger] one_run(reads, leaves).leaves(p) == leaves.contains(p),
{
    let r = one_run(reads, leaves);
    reveal(InvocationCellAccess::reads);
    reveal(InvocationCellAccess::leaves);
    assert forall|p: CellStep| #[trigger] r.reads(p) == reads.contains(p) by {
        if reads.contains(p) {
            assert(r.run_reads[0].contains(p));
        }
    }
    assert forall|p: CellStep| #[trigger] r.leaves(p) == leaves.contains(p) by {
        if leaves.contains(p) {
            assert(r.runs[0].contains(p));
        }
    }
}

/// Whether writing the first cell destroys what the second one holds, for two different cells. In
/// any store a write destroys what its own cell held (`write_destroys_cell`).
pub type OverwriteRule = spec_fn(StoreCell, StoreCell) -> bool;

/// A write into cell `w` destroys what cell `d` holds. **For its own cell this is always so**: no
/// choice of `overwrite_rule` can take it away.
// verus-lint: allow(no-new-open-spec): one comparison, which every rule here computes with
pub open spec fn write_destroys_cell(spoils: OverwriteRule, w: StoreCell, d: StoreCell) -> bool {
    w == d || spoils(w, d)
}

/// A write spoils its own cell and, in the stores that `whole` names, every cell of its unit
/// (`cells`: how many a unit has).
// verus-lint: allow(no-new-open-spec): one comparison, which the uses of the store compute with
pub open spec fn unit_overwrite_rule(
    whole: spec_fn(int) -> bool,
    cells: spec_fn(int) -> int,
) -> OverwriteRule {
    |c: StoreCell, d: StoreCell|
        c == d || whole(c.store) && c.store == d.store && c.unit == d.unit && 0 <= d.cell < cells(
            d.store,
        )
}

/// Record `rec` spoils cell `at`.
#[verifier::opaque]
pub open spec fn cell_overwritten(
    rec: InvocationCellAccess,
    spoils: OverwriteRule,
    at: StoreCell,
) -> bool {
    exists|w: CellStep| #[trigger] rec.leaves(w) && write_destroys_cell(spoils, w.0, at)
}

/// **A record spoils every cell in which it leaves a value**, in every store.
pub proof fn lemma_own_cell_overwritten(
    rec: InvocationCellAccess,
    spoils: OverwriteRule,
    p: CellStep,
)
    requires
        rec.leaves(p),
    ensures
        cell_overwritten(rec, spoils, p.0),
{
    reveal(cell_overwritten);
    assert(write_destroys_cell(spoils, p.0, p.0));
}

/// The records of a session, by number, and those that were given up after they were submitted.
pub ghost struct CellHistory {
    /// The records.
    pub records: Seq<InvocationCellAccess>,
    /// The numbers of those that were given up. Their kernels may have stored, so they still spoil,
    /// but what they left counts for nothing.
    pub gone: ISet<int>,
    /// What a write destroys.
    pub overwrite_rule: OverwriteRule,
}

impl CellHistory {
    /// The history with one more record.
    // verus-lint: allow(no-new-open-spec): one push
    pub open spec fn push(self, rec: InvocationCellAccess) -> CellHistory {
        CellHistory { records: self.records.push(rec), ..self }
    }

    /// The history after record `n` was given up.
    // verus-lint: allow(no-new-open-spec): one insertion
    pub open spec fn without(self, n: int) -> CellHistory {
        CellHistory { gone: self.gone.insert(n), ..self }
    }
}

// ---------------------------------------------------------------- The rule for a record
/// Part 1: each pair that the record reads is in the memory.
#[verifier::opaque]
pub open spec fn reads_are_held(held: CellContents, rec: InvocationCellAccess) -> bool {
    forall|p: CellStep| #[trigger]
        rec.reads(p) ==> held(p.0) is Some && p.1 == StepId(held(p.0)->0 as nat)
}

/// Part 2: each cell that the record spoils holds nothing, in the memory that its values go into.
#[verifier::opaque]
pub open spec fn overwritten_cells_empty(
    held: CellContents,
    rec: InvocationCellAccess,
    spoils: OverwriteRule,
) -> bool {
    forall|at: StoreCell| #[trigger] cell_overwritten(rec, spoils, at) ==> held(at) is None
}

/// **The memory with the record's own old cells cleared**: those that it both reads and writes
/// over. A cell that it writes over and does not read stays held, and then part 2 refuses the
/// record: a value that the record does not know of is never cleared.
// verus-lint: allow(no-new-open-spec): one comparison, which the uses of the store compute with
pub open spec fn cleared_by(
    held: CellContents,
    rec: InvocationCellAccess,
    spoils: OverwriteRule,
) -> CellContents {
    |at: StoreCell|
        if held(at) is Some && cell_overwritten(rec, spoils, at) && rec.reads(
            (at, StepId(held(at)->0 as nat)),
        ) {
            None
        } else {
            held(at)
        }
}

/// Part 3: no run spoils a cell that another run leaves a value in, and a run leaves one step in a
/// cell.
#[verifier::opaque]
pub open spec fn runs_apart(rec: InvocationCellAccess, spoils: OverwriteRule) -> bool {
    &&& forall|a: int, b: int, v: CellStep, w: CellStep|
        0 <= a < rec.runs.len() && 0 <= b < rec.runs.len() && a != b
            && #[trigger] rec.runs[a].contains(v) && #[trigger] rec.runs[b].contains(w)
            ==> !write_destroys_cell(spoils, v.0, w.0)
    &&& forall|a: int, v: CellStep, w: CellStep|
        0 <= a < rec.runs.len() && #[trigger] rec.runs[a].contains(v)
            && #[trigger] rec.runs[a].contains(w) && v.0 == w.0 ==> v.1 == w.1
}

// ---------------------------------------------------------------- Who wrote it last
/// Among the first `n` records, record `j` left pair `p` and was not given up, and no record after
/// it spoiled the cell.
#[verifier::opaque]
pub open spec fn wrote_last(h: CellHistory, n: int, p: CellStep, j: int) -> bool {
    &&& 0 <= j < n <= h.records.len() && !h.gone.contains(j) && h.records[j].leaves(p)
    &&& forall|m: int|
        j < m < n ==> !cell_overwritten(#[trigger] h.records[m], h.overwrite_rule, p.0)
}

/// Each pair of the memory has its last writer.
#[verifier::opaque]
pub open spec fn held_ok(h: CellHistory, held: CellContents) -> bool {
    forall|at: StoreCell|
        #![trigger held(at)]
        held(at) is Some ==> exists|j: int| #[trigger]
            wrote_last(h, h.records.len() as int, (at, StepId(held(at)->0 as nat)), j)
}

/// Each pair that record `k` reads had its last writer among the records before it.
#[verifier::opaque]
pub open spec fn reads_found(h: CellHistory, k: int) -> bool {
    forall|p: CellStep| #[trigger]
        h.records[k].reads(p) ==> exists|j: int| #[trigger] wrote_last(h, k, p, j)
}

/// **Every record that was not given up read what the records before it had left.**
#[verifier::opaque]
pub open spec fn all_found(h: CellHistory) -> bool {
    forall|k: int| 0 <= k < h.records.len() && !h.gone.contains(k) ==> #[trigger] reads_found(h, k)
}

// ---------------------------------------------------------------- What a session does to its
// memory
/// `rec` was linked: each cell holds a step that `rec` left in it, or what it held before, or
/// nothing.
#[verifier::opaque]
pub open spec fn linked(
    before: CellContents,
    after: CellContents,
    rec: InvocationCellAccess,
) -> bool {
    forall|at: StoreCell|
        #![trigger after(at)]
        after(at) is Some ==> after(at) == before(at) || rec.leaves(
            (at, StepId(after(at)->0 as nat)),
        )
}

/// `rec` was given up: no cell has a new step, and none holds a step that `rec` left in it.
#[verifier::opaque]
pub open spec fn record_steps_abandoned(
    before: CellContents,
    after: CellContents,
    rec: InvocationCellAccess,
) -> bool {
    forall|at: StoreCell|
        #![trigger after(at)]
        after(at) is Some ==> after(at) == before(at) && !rec.leaves(
            (at, StepId(after(at)->0 as nat)),
        )
}

/// A new session, with no record and nothing held.
pub proof fn lemma_start(spoils: OverwriteRule, held: CellContents)
    requires
        forall|at: StoreCell| (#[trigger] held(at)) is None,
    ensures
        ({
            let h = CellHistory {
                records: Seq::empty(),
                gone: ISet::empty(),
                overwrite_rule: spoils,
            };
            held_ok(h, held) && all_found(h)
        }),
{
    reveal(held_ok);
    reveal(all_found);
}

/// **Cells were given back, cleared or taken anew**: one lemma for all three, since no cell gets a
/// new step.
pub proof fn lemma_less(h: CellHistory, before: CellContents, after: CellContents)
    requires
        held_ok(h, before),
        no_steps_added(before, after),
    ensures
        held_ok(h, after),
{
    reveal(held_ok);
    reveal(no_steps_added);
    assert forall|at: StoreCell| #![trigger after(at)] after(at) is Some implies exists|j: int|
     #[trigger]
        wrote_last(h, h.records.len() as int, (at, StepId(after(at)->0 as nat)), j) by {
        assert(after(at) == before(at));
    }
}

/// One more record does not change who wrote what among those before it.
proof fn lemma_push_kept(h: CellHistory, rec: InvocationCellAccess, n: int, p: CellStep, j: int)
    requires
        wrote_last(h, n, p, j),
    ensures
        wrote_last(h.push(rec), n, p, j),
{
    reveal(wrote_last);
    let a = h.push(rec);
    assert(a.records[j] == h.records[j]);
    assert forall|m: int| j < m < n implies !cell_overwritten(
        #[trigger] a.records[m],
        a.overwrite_rule,
        p.0,
    ) by {
        assert(a.records[m] == h.records[m]);
    }
}

/// **One more record, by parts 1 and 2 of the rule; it may change cells in place.** It is compared
/// with the memory as it is (`before`), then its own old cells are cleared (`cleared`), then it is
/// linked (`after`). The session uses `cleared_by` for `cleared`: clearing more would cause no
/// stale read, but would lose another request's value (`lemma_cleared_less`).
pub proof fn lemma_linked_in_place(
    h: CellHistory,
    rec: InvocationCellAccess,
    before: CellContents,
    cleared: CellContents,
    after: CellContents,
)
    requires
        held_ok(h, before) && all_found(h),
        reads_are_held(before, rec),
        no_steps_added(before, cleared),
        overwritten_cells_empty(cleared, rec, h.overwrite_rule),
        linked(cleared, after, rec),
        !h.gone.contains(h.records.len() as int),
    ensures
        held_ok(h.push(rec), after) && all_found(h.push(rec)),
{
    let (a, n) = (h.push(rec), h.records.len() as int);
    assert(a.records[n] == rec && a.records.len() == n + 1);
    assert(held_ok(a, after)) by {
        reveal(held_ok);
        reveal(linked);
        assert forall|at: StoreCell| #![trigger after(at)] after(at) is Some implies exists|j: int|
         #[trigger]
            wrote_last(a, n + 1, (at, StepId(after(at)->0 as nat)), j) by {
            let p = (at, StepId(after(at)->0 as nat));
            if rec.leaves(p) {
                assert(wrote_last(a, n + 1, p, n)) by {
                    reveal(wrote_last);
                }
            } else {
                assert(cleared(at) == after(at));
                assert(before(at) == after(at)) by {
                    reveal(no_steps_added);
                }
                let j = choose|j: int| #[trigger] wrote_last(h, n, p, j);
                lemma_push_kept(h, rec, n, p, j);
                assert(!cell_overwritten(rec, h.overwrite_rule, at)) by {
                    reveal(overwritten_cells_empty);
                }
                assert(wrote_last(a, n + 1, p, j)) by {
                    reveal(wrote_last);
                }
            }
        }
    }
    assert forall|k: int| 0 <= k < n + 1 && !a.gone.contains(k) implies #[trigger] reads_found(
        a,
        k,
    ) by {
        reveal(reads_found);
        assert forall|p: CellStep| #[trigger] a.records[k].reads(p) implies exists|j: int|
         #[trigger]
            wrote_last(a, k, p, j) by {
            if k < n {
                assert(a.records[k] == h.records[k]);
                assert(reads_found(h, k)) by {
                    reveal(all_found);
                }
            } else {
                reveal(reads_are_held);
                reveal(held_ok);
                assert(before(p.0) is Some);
            }
            let j = choose|j: int| #[trigger] wrote_last(h, k, p, j);
            lemma_push_kept(h, rec, k, p, j);
        }
    }
    reveal(all_found);
}

/// A record that changes nothing in place: nothing is cleared.
pub proof fn lemma_linked(
    h: CellHistory,
    rec: InvocationCellAccess,
    before: CellContents,
    after: CellContents,
)
    requires
        held_ok(h, before) && all_found(h),
        reads_are_held(before, rec),
        overwritten_cells_empty(before, rec, h.overwrite_rule),
        linked(before, after, rec),
        !h.gone.contains(h.records.len() as int),
    ensures
        held_ok(h.push(rec), after) && all_found(h.push(rec)),
{
    assert(no_steps_added(before, before)) by {
        reveal(no_steps_added);
    }
    lemma_linked_in_place(h, rec, before, before, after);
}

/// **Clearing the record's own old cells brings nothing new and clears no other cell.**
pub proof fn lemma_cleared_less(
    held: CellContents,
    rec: InvocationCellAccess,
    spoils: OverwriteRule,
)
    ensures
        no_steps_added(held, cleared_by(held, rec, spoils)),
        forall|at: StoreCell|
            #![trigger cleared_by(held, rec, spoils)(at)]
            held(at) is Some && !(cell_overwritten(rec, spoils, at) && rec.reads(
                (at, StepId(held(at)->0 as nat)),
            )) ==> cleared_by(held, rec, spoils)(at) == held(at),
{
    reveal(no_steps_added);
}

/// **A write over a value that the record does not read is refused**, whoever holds it.
proof fn lemma_occupied_unit_refused(
    held: CellContents,
    rec: InvocationCellAccess,
    spoils: OverwriteRule,
    w: CellStep,
    occ: StoreCell,
)
    requires
        rec.leaves(w) && write_destroys_cell(spoils, w.0, occ),
        held(occ) is Some && !rec.reads((occ, StepId(held(occ)->0 as nat))),
    ensures
        !overwritten_cells_empty(cleared_by(held, rec, spoils), rec, spoils),
{
    reveal(overwritten_cells_empty);
    reveal(cell_overwritten);
    assert(cell_overwritten(rec, spoils, occ));
    assert(cleared_by(held, rec, spoils)(occ) == held(occ));
}

/// **Record `n` is given up**, in all its stores at once. A record that read from it must be given
/// up first: in a store that is changed in place, that is every later record of the request, from
/// the last one back.
///
/// No session uses this: after any error of a submission the path has ended (`submit` in the
/// engine's `session/path/submit.rs`), so no record goes on from one that failed. A session that
/// gives up one of several overlapping records would have to show the last premise.
pub proof fn lemma_given_up(h: CellHistory, n: int, before: CellContents, after: CellContents)
    requires
        held_ok(h, before) && all_found(h),
        0 <= n < h.records.len(),
        record_steps_abandoned(before, after, h.records[n]),
        forall|k: int, p: CellStep|
            n < k < h.records.len() && !h.gone.contains(k) && #[trigger] h.records[k].reads(p)
                ==> !h.records[n].leaves(p),
    ensures
        held_ok(h.without(n), after) && all_found(h.without(n)),
{
    let a = h.without(n);
    assert(held_ok(a, after)) by {
        reveal(held_ok);
        reveal(record_steps_abandoned);
        assert forall|at: StoreCell| #![trigger after(at)] after(at) is Some implies exists|j: int|
         #[trigger]
            wrote_last(a, a.records.len() as int, (at, StepId(after(at)->0 as nat)), j) by {
            let p = (at, StepId(after(at)->0 as nat));
            assert(after(at) == before(at));
            let j = choose|j: int| #[trigger] wrote_last(h, h.records.len() as int, p, j);
            assert(wrote_last(a, a.records.len() as int, p, j)) by {
                reveal(wrote_last);
            }
        }
    }
    assert forall|k: int|
        0 <= k < a.records.len() && !a.gone.contains(k) implies #[trigger] reads_found(a, k) by {
        assert(reads_found(h, k)) by {
            reveal(all_found);
        }
        reveal(reads_found);
        assert forall|p: CellStep| #[trigger] a.records[k].reads(p) implies exists|j: int|
         #[trigger]
            wrote_last(a, k, p, j) by {
            let j = choose|j: int| #[trigger] wrote_last(h, k, p, j);
            assert(wrote_last(a, k, p, j)) by {
                reveal(wrote_last);
            }
        }
    }
    reveal(all_found);
}

/// **A cell that a given-up record once wrote can be used and read again**: the rule compares the
/// pair, not the cell. Record 0 leaves step 5 in `c`, which is then cleared; record 1 leaves step 6
/// there and record 2 reads it. Only then is record 0 given up, and record 3 still reads step 6.
proof fn witness_cell_used_again(c: StoreCell)
    ensures
        ({
            let (p, q) = ((c, StepId(5)), (c, StepId(6)));
            let leave = |x: CellStep|
                InvocationCellAccess { run_reads: seq![ISet::empty()], runs: seq![iset![x]] };
            let read = InvocationCellAccess {
                run_reads: seq![iset![q]],
                runs: seq![ISet::empty()],
            };
            let h = CellHistory {
                records: seq![leave(p), leave(q), read, read],
                gone: iset![0int],
                overwrite_rule: unit_overwrite_rule(|g: int| false, |g: int| 0),
            };
            all_found(h) && h.records[3].reads(q)
        }),
{
    let (p, q) = ((c, StepId(5)), (c, StepId(6)));
    let spoils = unit_overwrite_rule(|g: int| false, |g: int| 0);
    let leave = |x: CellStep|
        InvocationCellAccess { run_reads: seq![ISet::empty()], runs: seq![iset![x]] };
    let read = InvocationCellAccess { run_reads: seq![iset![q]], runs: seq![ISet::empty()] };
    let none: CellContents = |d: StoreCell| None;
    let five: CellContents = |d: StoreCell|
        if d == c {
            Some(5u64)
        } else {
            None
        };
    let six: CellContents = |d: StoreCell|
        if d == c {
            Some(6u64)
        } else {
            None
        };
    let h0 = CellHistory { records: Seq::empty(), gone: ISet::empty(), overwrite_rule: spoils };
    lemma_start(spoils, none);
    assert forall|x: CellStep| #[trigger] leave(x).leaves(x) by {
        leave(x).lemma_leaves(0, x);
    }
    reveal(InvocationCellAccess::reads);
    reveal(reads_are_held);
    reveal(overwritten_cells_empty);
    reveal(linked);
    assert(leave(p).leaves(p) && leave(q).leaves(q));
    lemma_linked(h0, leave(p), none, five);
    let h1 = h0.push(leave(p));
    assert(no_steps_added(five, none)) by {
        reveal(no_steps_added);
    }
    lemma_less(h1, five, none);
    lemma_linked(h1, leave(q), none, six);
    let h2 = h1.push(leave(q));
    assert(overwritten_cells_empty(six, read, spoils)) by {
        reveal(cell_overwritten);
        reveal(InvocationCellAccess::leaves);
    }
    lemma_linked(h2, read, six, six);
    let h3 = h2.push(read);
    assert(!leave(p).leaves(q)) by {
        reveal(InvocationCellAccess::leaves);
    }
    assert(record_steps_abandoned(six, six, h3.records[0])) by {
        reveal(record_steps_abandoned);
        assert(h3.records[0] == leave(p));
    }
    assert(h3.records =~= seq![leave(p), leave(q), read]);
    lemma_given_up(h3, 0, six, six);
    lemma_linked(h3.without(0), read, six, six);
    read.lemma_reads(0, q);
    let h = h3.without(0).push(read);
    assert(h.records =~= seq![leave(p), leave(q), read, read]);
    assert(h.gone =~= iset![0int]);
}

// ---------------------------------------------------------------- The bytes
/// Where the cells of one buffer lie. Cells may share bytes; `overwrite_rule` says which of them a
/// write destroys.
pub ghost struct CellPlaces {
    /// The buffer has this cell.
    pub has: spec_fn(StoreCell) -> bool,
    /// The bytes that the cell's value is read from.
    pub bytes: spec_fn(StoreCell) -> ISet<Addr>,
}

/// The bytes `stored` meet only those cells that run `a` spoils.
#[verifier::opaque]
pub open spec fn stores_only_overwritten_cells(
    rec: InvocationCellAccess,
    a: int,
    spoils: OverwriteRule,
    at: CellPlaces,
    stored: ISet<Addr>,
) -> bool {
    forall|c: StoreCell| #[trigger]
        (at.has)(c) && !stored.disjoint((at.bytes)(c)) ==> exists|v: CellStep| #[trigger]
            rec.runs[a].contains(v) && write_destroys_cell(spoils, v.0, c)
}

/// **What part 3 is for**: another run of the same record stores into no byte that this run's value
/// is read from. So the value that a kernel leaves for one batched request is there when the record
/// ends, and the record's exit fact is true.
pub proof fn lemma_other_runs_miss(
    rec: InvocationCellAccess,
    spoils: OverwriteRule,
    at: CellPlaces,
    ab: (int, int),
    stored: ISet<Addr>,
    w: CellStep,
)
    requires
        runs_apart(rec, spoils),
        0 <= ab.0 < rec.runs.len() && 0 <= ab.1 < rec.runs.len() && ab.0 != ab.1,
        stores_only_overwritten_cells(rec, ab.0, spoils, at, stored),
        rec.runs[ab.1].contains(w) && (at.has)(w.0),
    ensures
        stored.disjoint((at.bytes)(w.0)),
{
    reveal(runs_apart);
    reveal(stores_only_overwritten_cells);
}

/// Record `m` of the run stores into no byte of a cell that it does not spoil.
#[verifier::opaque]
pub open spec fn record_spares_other_cells(
    r: Run,
    m: int,
    rec: InvocationCellAccess,
    spoils: OverwriteRule,
    at: CellPlaces,
) -> bool {
    forall|c: StoreCell| #[trigger]
        (at.has)(c) && !cell_overwritten(rec, spoils, c) ==> protected(
            r,
            m - 1,
            m + 1,
            (at.bytes)(c),
        )
}

/// **The main lemma: a pair that a record reads has its source**, in any store. Record `j` left it
/// and was not given up, and no record since stored into its bytes. So what record `j`'s exit fact
/// says of those bytes is what record `k` finds.
pub proof fn lemma_pair_kept(r: Run, h: CellHistory, k: int, at: CellPlaces, p: CellStep) -> (j:
    int)
    requires
        reads_found(h, k),
        0 <= k < h.records.len(),
        h.records[k].reads(p) && (at.has)(p.0),
        forall|m: int|
            0 <= m < k ==> record_spares_other_cells(
                r,
                m,
                #[trigger] h.records[m],
                h.overwrite_rule,
                at,
            ),
    ensures
        0 <= j < k && !h.gone.contains(j) && h.records[j].leaves(p),
        protected(r, j, k, (at.bytes)(p.0)),
{
    let bytes = (at.bytes)(p.0);
    let j = choose|j: int| #[trigger] wrote_last(h, k, p, j);
    assert(wrote_last(h, k, p, j)) by {
        reveal(reads_found);
    }
    reveal(wrote_last);
    assert forall|m: int, u: int, e: int|
        #![trigger r.invocations[m].units[u].events[e]]
        j < m < k && 0 <= u < r.invocations[m].units.len() && 0 <= e
            < r.invocations[m].units[u].events.len() implies r.invocations[m].units[u].events[e].stores.disjoint(
    bytes) by {
        assert(record_spares_other_cells(r, m, h.records[m], h.overwrite_rule, at));
        reveal(record_spares_other_cells);
        assert(!cell_overwritten(h.records[m], h.overwrite_rule, p.0));
        assert(protected(r, m - 1, m + 1, bytes));
    }
    j
}

} // verus!
