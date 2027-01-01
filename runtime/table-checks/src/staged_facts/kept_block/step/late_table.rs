//! **The tables of a block whose late tokens were written** (`BlockBuilder::lemma_closed`): the
//! late table says what the tokens are, and every other table still says what it said.
#[cfg(verus_keep_ghost)]
use super::super::{
    block::{
        batches_alike, input_alike, lemma_input_says, lemma_others_stay, lemma_says_alike, room_in,
        says, BlockColumn, ColumnContent,
    },
    kept::{of_input, BlockColumns},
    listed::ListedBatch,
    tables_written::{all_room, tables_match_batch},
};
#[cfg(verus_keep_ghost)]
use super::super::super::record_writer::PlanBlockWriter;
use super::BlockBuilder;
use coral_plan_dataflow::block_table::BlockTable;
use coral_plan_dataflow::table_writer::TableWriter;
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::only;
use vstd::prelude::*;

verus! {

impl<W: TableWriter, T: BlockTable> BlockBuilder<W, T> {
    /// With the late tokens written, every table says what the batched requests with their tokens
    /// say.
    // verus-lint: allow(bytes): the block's bytes, which a writer fills
    pub(super) proof fn lemma_closed(
        &self,
        w: PlanBlockWriter,
        b: (Seq<u8>, Seq<u8>),
        listed: (&ListedBatch, &ListedBatch, &ListedBatch),
        at: (usize, usize),
    )
        requires
            self.columns.wf() && self.columns.late == Some(at) && self.columns.len == b.0.len(),
            tables_match_batch(b.0, self.columns.tables@, listed.0, at.1 as int) && all_room(
                self.columns.tables@,
                listed.0,
                at.1 as int,
            ),
            only(b.0, b.1, self.columns.tables@[at.1 as int].at),
            says(
                b.1,
                BlockColumn {
                    at: self.columns.tables@[at.1 as int].at,
                    what: ColumnContent::Leaf(0, false, 0),
                },
                listed.2,
            ),
            room_in(
                BlockColumn {
                    at: self.columns.tables@[at.1 as int].at,
                    what: ColumnContent::Leaf(0, false, 0),
                },
                listed.2,
            ),
            batches_alike(listed.0, listed.1, at.0 as int) && input_alike(
                listed.2,
                listed.1,
                (0, at.0 as int),
            ),
        ensures
            tables_match_batch(
                b.1,
                self.columns.tables@,
                listed.1,
                self.columns.tables@.len() as int,
            ) && all_room(self.columns.tables@, listed.1, self.columns.tables@.len() as int),
    {
        let (ts, k) = (self.columns.tables@, at.1 as int);
        reveal(BlockColumns::wf);
        reveal(tables_match_batch);
        reveal(all_room);
        assert forall|i: int| 0 <= i < ts.len() implies says(b.1, #[trigger] ts[i], listed.1)
            && room_in(ts[i], listed.1) by {
            if i == k {
                lemma_input_says(b.1, ts[k].at, (listed.2, listed.1), (0, at.0), (false, 0));
            } else {
                assert(!of_input(ts[i], at.0));
                lemma_others_stay(b.0, b.1, ts, listed.0, k, i);
                lemma_says_alike(b.1, ts[i], listed.0, listed.1, at.0 as int);
            }
        }
    }
}

} // verus!
