//! **The words of the feed table** that a plan writes in the block (`feed_words`): `has`, then
//! `src`. What they mean is `record_feed::feed_say`; the writer gives it of these words.
#[cfg(verus_keep_ghost)]
use super::super::record_writer::FeedWritePlan;
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::{column_at, words_of};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

/// **The words of the two parts of the feed table that `w` writes in the block `b`**, one for each
/// batch token that the plan has room for: `has`, then `src`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
// verus-lint: allow(no-new-open-spec): two columns, which the writer's and the readers' proofs unfold
pub open spec fn feed_words(b: Seq<u8>, w: FeedWritePlan) -> (Seq<int>, Seq<int>) {
    (
        words_of(b, column_at(w.has_at, WordKindData::I32, w.tokens as int)),
        words_of(b, column_at(w.src_at, WordKindData::I32, w.tokens as int)),
    )
}

} // verus!
