//! **The words of the pick table** that a plan writes in the block (`pick_words`). What they mean
//! is `record_picks::picks_match`; the writer gives it of these words.
#[cfg(verus_keep_ghost)]
use super::super::record_writer::PicksWritePlan;
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::{column_at, words_of};
use vstd::prelude::*;

verus! {

/// **The words of the pick table that `w` writes in the block `b`**: its words lie side by side
/// from its first byte.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
// verus-lint: allow(no-new-open-spec): one column, which the writer's and the readers' proofs unfold
pub open spec fn pick_words(b: Seq<u8>, w: PicksWritePlan) -> Seq<int> {
    words_of(b, column_at(w.at, w.kind, w.entries as int))
}

} // verus!
