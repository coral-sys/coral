//! **What a step does to the block tables, known before its block is finished** ([`TablesAhead`]).
//! It depends only on where the plan's stores have their cells and on the pages of the step's
//! batched requests, and on no word that a client or the last step gives. So a record that is made
//! ahead has it before the wait for the last step, and it is joined with the block when that is
//! finished.
#[cfg(verus_keep_ghost)]
use super::{
    counts_made, judged_for, part_matches_changes, made_of, patched, plan_reads_block_table,
    step_checked, table_checked,
};
use super::{
    CheckedBlock, CheckedStepInvocations, StepInvocationsFault, CheckedStep, StepTableUpdate,
    MovedList, ListVoucher, Ragged, BatchPages, TableChanges, TableRun, TableState,
};
#[cfg(verus_keep_ghost)]
use super::{block_checked, InvocationCheckInputs, TableUpdate};
use super::super::record_check::StoreCells;
use vstd::prelude::*;

verus! {

/// The changes of a step's tables, and the runs that bring them to the GPUs.
pub struct TablesAhead {
    changes: Vec<TableChanges>,
    sent: Ragged<TableRun>,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: what the updates do to the tables"))]
    parts: Ghost<Seq<Option<StepTableUpdate>>>,
}

/// A step of which only the stores' cells and the pages are known.
spec fn with_pages_only(cells: Seq<StoreCells>, pages: Seq<BatchPages>) -> InvocationCheckInputs {
    InvocationCheckInputs { cells, pages, ..arbitrary() }
}

impl TablesAhead {
    /// The changes and the runs are those of the step `m`.
    spec fn fits(self, m: InvocationCheckInputs) -> bool {
        counts_made(self.changes@, m) && forall|i: int|
            0 <= i < self.parts@.len() ==> table_checked(
                m,
                i,
                #[trigger] self.sent@[i],
                self.parts@[i],
            )
    }

    /// **The changes and the runs are what a step with these cells and pages does to the tables
    /// `s`.**
    pub closed spec fn ahead_on(
        self,
        cells: Seq<StoreCells>,
        pages: Seq<BatchPages>,
        s: TableState,
    ) -> bool {
        &&& cells.len() <= self.parts@.len() && self.sent@.len() == self.parts@.len()
        &&& made_of(self.changes@, self.parts@, s.tables()) && self.fits(
            with_pages_only(cells, pages),
        )
    }

    /// Two steps with the same cells and pages do the same to the tables.
    proof fn lemma_fits(self, a: InvocationCheckInputs, b: InvocationCheckInputs)
        requires
            self.fits(a) && a.cells == b.cells && a.pages == b.pages,
        ensures
            self.fits(b),
    {
        assert(counts_made(self.changes@, b)) by {
            reveal(counts_made);
            assert forall|i: int| 0 <= i < self.changes@.len() implies ((
            #[trigger] self.changes@[i]).words is Some <==> plan_reads_block_table(b, i)) by {
                assert(plan_reads_block_table(a, i) == plan_reads_block_table(b, i));
            }
        }
        assert forall|i: int| 0 <= i < self.parts@.len() implies table_checked(
            b,
            i,
            #[trigger] self.sent@[i],
            self.parts@[i],
        ) by {
            assert(table_checked(a, i, self.sent@[i], self.parts@[i]));
            reveal(table_checked);
        }
    }

    /// **The changes of a step whose plan has its stores at `cells`, and whose batched requests
    /// have `pages`**, compared with the tables as submitted. The tables are only read. `Err`: more
    /// stores than tables or lists of pages, or pages that a table does not take.
    pub fn of(cells: &[StoreCells], pages: &[BatchPages<'_>], table_state: &TableState) -> (r:
        Result<TablesAhead, StepInvocationsFault>)
        requires
            table_state.wf() && table_state.agrees(pages@),
        ensures
            r matches Ok(t) ==> t.ahead_on(cells@, pages@, *table_state),
    {
        if cells.len() > table_state.tables.len() || cells.len() > pages.len() {
            return Err(StepInvocationsFault::NoTable);
        }
        let ghost m = with_pages_only(cells@, pages@);
        let mut changes: Vec<TableChanges> = Vec::new();
        let mut sent: Ragged<TableRun> = Ragged::new();
        let ghost mut parts: Seq<Option<StepTableUpdate>> = Seq::empty();
        let mut i: usize = 0;
        proof {
            reveal(counts_made);
        }
        while i < table_state.tables.len()
            invariant
                i <= table_state.tables@.len() && table_state.wf() && table_state.agrees(pages@)
                    && cells@.len() <= table_state.tables@.len(),
                m == with_pages_only(cells@, pages@) && cells@.len() <= pages@.len(),
                changes@.len() == i && sent@.len() == i && parts.len() == i,
                forall|j: int| 0 <= j < i ==> table_checked(m, j, #[trigger] sent@[j], parts[j]),
                forall|j: int|
                    0 <= j < i ==> part_matches_changes(
                        changes@[j],
                        #[trigger] parts[j],
                        table_state.tables@[j],
                    ),
                counts_made(changes@, m),
            decreases table_state.tables@.len() - i,
        {
            let ghost before = changes@;
            let t = &table_state.tables[i];
            let mut part_changes: Option<Vec<(usize, u32)>> = None;
            let mut part_sent: Vec<TableRun> = Vec::new();
            let mut part_used: Vec<usize> = Vec::new();
            let mut part_marks: Vec<MovedList> = Vec::new();
            let mut part_own: Vec<usize> = Vec::new();
            let mut part_gone: Vec<u32> = Vec::new();
            let mut part_voucher: Tracked<Option<ListVoucher>> = Tracked(None);
            let ghost mut part_pages: BatchPages<'static> = arbitrary();
            let ghost mut part: Option<StepTableUpdate> = None;
            if i < cells.len() {
                proof {
                    table_state.lemma_goes(pages@, i as int);
                }
                let next = match t.plan_change(i, &pages[i]) {
                    Ok(n) => n,
                    Err(s) => return Err(StepInvocationsFault::Pages(s)),
                };
                proof {
                    let after = patched(t.words(), next.changes@);
                    let update = TableUpdate {
                        before: t.words(),
                        after,
                        width: t.width(),
                        held: t.held(),
                        sent: next.runs_to_send@,
                    };
                    part = Some(StepTableUpdate { update, rows: t.rows() });
                    part_pages = pages@[i as int];
                }
                part_changes = Some(next.changes);
                part_sent = next.runs_to_send;
                part_used = next.used;
                part_marks = next.marks;
                part_own = next.own;
                part_gone = next.gone;
                part_voucher = next.voucher;
            }
            proof {
                assert(table_checked(m, i as int, part_sent@, part)) by {
                    reveal(table_checked);
                }
                parts = parts.push(part);
            }
            changes.push(
                TableChanges {
                    words: part_changes,
                    used: part_used,
                    marks: part_marks,
                    voucher: part_voucher,
                    own: part_own,
                    gone: part_gone,
                    pages: Ghost(part_pages),
                },
            );
            sent.append_row(part_sent);
            proof {
                reveal(counts_made);
                assert(forall|j: int| 0 <= j < i ==> #[trigger] changes@[j] == before[j]);
            }
            i += 1;
        }
        proof {
            assert(made_of(changes@, parts, table_state.tables@)) by {
                reveal(made_of);
            }
        }
        Ok(TablesAhead { changes, sent, parts: Ghost(parts) })
    }

    /// **The step's records, checked**: the finished block `record` with these changes. `g` is the
    /// step that the block is judged for, and `s` the tables that the changes were made on.
    pub(in super::super) fn with(
        self,
        record: CheckedBlock,
        Ghost(g): Ghost<CheckedStep>,
        Ghost(s): Ghost<TableState>,
    ) -> (c: CheckedStepInvocations)
        requires
            judged_for(record, g) && block_checked(record.block(), record.made()) && self.ahead_on(
                g.places.cells@,
                g.pages@,
                s,
            ),
        ensures
            c.record() == record && step_checked(c.record(), c.updates(), c.tables())
                && c.checked_against_tables(s),
    {
        proof {
            let m = record.made();
            assert(m.cells == g.places.cells@ && m.pages == g.pages@) by {
                reveal(judged_for);
            }
            self.lemma_fits(with_pages_only(g.places.cells@, g.pages@), m);
            assert(self.changes@.len() == self.parts@.len()) by {
                reveal(made_of);
            }
            assert(step_checked(record, self.sent, self.parts@)) by {
                reveal(step_checked);
            }
        }
        CheckedStepInvocations {
            changes: self.changes,
            sent: self.sent,
            record,
            tables: self.parts,
        }
    }
}

} // verus!
