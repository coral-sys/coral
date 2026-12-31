//! **Which items run on the copy stream**: the copies between a page and its place in the host's
//! memory, and no others.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        reason = "a statement and its proof: plain cargo strips what reads them"
    )
)]
use super::*;
#[cfg(verus_keep_ghost)]
use crate::runner::order::two_queues::off_step_stream;

verus! {

/// **An entry on the queue of its item's kind is on the copy stream only if the item copies into a
/// host cache slot or out of one**, and an item that does is there where the copies have a queue of
/// their own (`Sides::uses_copy_stream`).
pub proof fn lemma_off_step_stream_item(uses_copy_stream: bool, w: Doing, s: Submission)
    requires
        entry_stream(s) == Some(queue_of(uses_copy_stream, w)),
    ensures
        off_step_stream(s) == ((w is Keep || w is RestoreCopy) && uses_copy_stream),
{
}

} // verus!
