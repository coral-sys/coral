//! **The pick table, right as it is written** (`picks_written`): each entry is the token index of
//! an output, by the block's bytes. The entries after the last output are 0. The statement about
//! the table (`picks_match`) does not ask that.
#[cfg(verus_keep_ghost)]
use super::super::record_check::InboxPart;
#[cfg(verus_keep_ghost)]
use super::super::record_picks::PicksAt;
#[cfg(verus_keep_ghost)]
use super::super::record_writer::PicksWritePlan;
#[cfg(verus_keep_ghost)]
use super::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
#[cfg(verus_keep_ghost)]
use super::super::record_picks::{
    output_count_before, lemma_emitting, output_token, pick_entry, picks_match, picks_of_request,
};

verus! {

/// The entries for batched request `s` are the token indexes of the steps that give its outputs.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn picks_of(b: Seq<u8>, w: PicksWritePlan, batch: Batch, s: int) -> bool {
    forall|j: int|
        0 <= j < batch.requests@[s].emit_count() ==> word_at(
            b,
            w.at as int,
            w.kind,
            output_count_before(batch, s) + j,
        ) == #[trigger] output_token(batch, s, j)
}

/// **Every entry of the table is the batch's**, and those after its last output are 0.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn picks_written(b: Seq<u8>, w: PicksWritePlan, batch: Batch) -> bool {
    let n = batch.requests@.len() as int;
    &&& forall|s: int| 0 <= s < n ==> #[trigger] picks_of(b, w, batch, s)
    &&& forall|k: int|
        output_count_before(batch, n) <= k < w.entries ==> #[trigger] word_at(
            b,
            w.at as int,
            w.kind,
            k,
        ) == 0
}

/// **A block in which the picks are written has the picks**, in every memory that holds it.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(in crate::staged_facts) proof fn lemma_picks_written(
    m: Mem,
    args: Args,
    parts: Seq<InboxPart>,
    b: Seq<u8>,
    w: PicksWritePlan,
    t: PicksAt,
    batch: Batch,
)
    requires
        block_in(m, args, parts, b) && parts_inside(parts, b.len() as int),
        w.kind == t.kind && w.entries == t.entries && placed(
            parts,
            t.at,
            t.kind,
            t.entries as int,
            w.at as int,
        ),
        output_count_before(batch, batch.requests@.len() as int) <= t.entries,
        picks_written(b, w, batch),
    ensures
        picks_match(m, args, batch, t),
{
    reveal(picks_match);
    reveal(picks_written);
    let n = batch.requests@.len() as int;
    assert forall|s: int| 0 <= s < n implies #[trigger] picks_of_request(m, args, batch, t, s) by {
        reveal(picks_of_request);
        assert(picks_of(b, w, batch, s));
        reveal(picks_of);
        lemma_emitting(batch, s, n);
        assert forall|j: int|
            0 <= j < batch.requests@[s].emit_count() implies #[trigger] pick_entry(
            m,
            args,
            batch,
            t,
            s,
            j,
        ) by {
            lemma_placed_word(
                m,
                args,
                parts,
                b,
                (t.at, t.kind, t.entries as int),
                w.at as int,
                output_count_before(batch, s) + j,
            );
            assert(word_at(b, w.at as int, w.kind, output_count_before(batch, s) + j)
                == output_token(batch, s, j));
        }
    }
}

} // verus!
