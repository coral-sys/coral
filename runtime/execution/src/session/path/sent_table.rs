//! **Lends the engine's own copy of a block table** (`PathParts::sent_table`), for a pass. A record
//! that updates no table finds on the GPUs what the last noted update left there. This module ties
//! the copy to that note. That the GPUs hold the same is proved in the session crate: the table's
//! channel up to the pass's copy (`lemma_pass_channel`).
use super::*;
#[cfg(verus_keep_ghost)]
use super::groups::table_kept;
use coral_runtime_table_checks::staged_facts::block_table::BlockTable;

verus! {

/// If a block table is kept and table `i` was sent, the copy of table `i` equals its last noted
/// update.
proof fn lemma_kept_words<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    table: PathTables,
    i: int,
)
    requires
        table_kept(table, p.sides.live(), p.tables),
        table matches Some(s) && 0 <= i < s.tables().len(),
    ensures
        table->Some_0.wf() && table->Some_0.tables().len() == p.tables.len(),
        table->Some_0.shapes()[i] == p.tables[i].shape && table->Some_0.pools()[i]
            == p.tables[i].page_count,
        table->Some_0.submitted()[i] matches Some(w) ==> p.tables[i].notes.0.len() > 0 && w
            == p.tables[i].notes.0.last().update.after,
{
    reveal(table_kept);
    assert(table->Some_0.shapes()[i] == p.tables[i].shape);
}

impl<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> PathParts<'a, L, R, F, B, K> {
    /// **Block table `i`, if it was sent**: it equals what its last noted update left. `None`:
    /// there is no such table, no update of it was sent, or the path has ended.
    pub fn sent_table(&self, i: usize) -> (r: Option<&BlockTable>)
        requires
            self.inv(),
        ensures
            r matches Some(t) ==> {
                &&& i < self.view().tables.len() && t.wf() && t.stands() && t.held()
                &&& self.table() matches Some(s) && i < s.tables().len() && *t
                    == s.tables()[i as int]
                &&& (t.rows(), t.width()) == self.view().tables[i as int].shape && t.pool()
                    == self.view().tables[i as int].page_count
                &&& self.view().tables[i as int].notes.0.len() > 0 && t.words()
                    == self.view().tables[i as int].notes.0.last().update.after
            },
            r is None ==> (self.table() matches Some(s) ==> i >= s.tables().len()
                || !s.tables()[i as int].held()),
    {
        proof {
            self.lemma_inv_view();
        }
        let s = match &self.table {
            Some(s) => s,
            None => return None,
        };
        proof {
            assert(table_kept(self.table(), self.view().sides.live(), self.view().tables));
            assert(s.wf()) by {
                reveal(table_kept);
            }
        }
        let t = s.sent_table(i)?;
        proof {
            lemma_kept_words(self.view(), self.table(), i as int);
        }
        Some(t)
    }
}

} // verus!
