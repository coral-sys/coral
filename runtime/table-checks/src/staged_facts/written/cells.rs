//! **The words of a store's tables in the block** (`cells_of`): the starts, the lengths, the cells,
//! and in a store whose old pages leave the first page that each batched request lists. What they
//! say is `words_say`, of the writer's room (`write_room`); a batch that fits the tables makes it
//! `cells_say` (`lemma_fit_said`). Every memory that holds the block has those words at the tables'
//! places (`placed_words::lemma_cells_placed`).
#[cfg(verus_keep_ghost)]
use super::super::record_cells::{CellTables, CellWords, BatchPages};
#[cfg(verus_keep_ghost)]
use super::super::record_writer::CellsWritePlan;
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::{column_at, lemma_words_of, word_of, words_of};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
#[cfg(verus_keep_ghost)]
use super::super::{
    record_cells::{cells_say, request_fits, room_of, tokens_before, lens_say, words_say},
    record_states::starts_say,
};

verus! {

/// **The batch fits the tables, and each batched request fits its pages.** Where no page leaves,
/// every list begins at page 0, and so does every list after the last batched request. Whoever
/// makes the batch gives it; no word is looked at for it.
#[verifier::opaque]
pub open spec fn cells_fit(t: CellTables, u: BatchPages, batch: Batch) -> bool {
    &&& batch.requests@.len() <= t.requests <= u.units@.len() && t.cells > 0 && tokens_before(
        batch,
        batch.requests@.len() as int,
    ) <= t.tokens
    &&& forall|s: int|
        0 <= s < batch.requests@.len() ==> request_fits(u, s, #[trigger] batch.requests@[s], t)
    &&& forall|s: int|
        0 <= s < t.requests && (t.window is None || s >= batch.requests@.len())
            ==> #[trigger] u.first_of(s) == 0
}

/// A later start is not lower.
pub(in crate::staged_facts) proof fn lemma_starts_rise(batch: Batch, a: int, b: int)
    requires
        0 <= a <= b <= batch.requests@.len(),
    ensures
        tokens_before(batch, 0) == 0,
        tokens_before(batch, a) <= tokens_before(batch, b),
    decreases b - a,
{
    if a < b {
        super::super::record_cells::lemma_next_tokens(batch, b - 1);
        lemma_starts_rise(batch, a, b - 1);
    }
}

/// **The words of the tables that `w` writes in the block `b`.**
// verus-lint: allow(bytes): the block's bytes, which a writer fills
// verus-lint: allow(no-new-open-spec): four columns, which the writer's and the readers' proofs unfold
pub open spec fn cells_of(b: Seq<u8>, w: CellsWritePlan) -> CellWords {
    CellWords {
        starts: words_of(b, column_at(w.starts_at, w.kind, w.requests + 1)),
        lens: words_of(b, column_at(w.lens_at, w.kind, w.requests as int)),
        slots: words_of(b, column_at(w.slots_at, w.slot_kind, w.tokens as int)),
        first: match w.first_at {
            Some(at) => Some(words_of(b, column_at(at, w.kind, w.requests as int))),
            None => None,
        },
    }
}

/// The room of the tables that `w` writes: batched requests, batch tokens, cells a page.
// verus-lint: allow(no-new-open-spec): three fields, which the writer's laws unfold
pub open spec fn write_room(w: CellsWritePlan) -> (int, int, int) {
    (w.requests as int, w.tokens as int, w.cells as int)
}

/// **The start of batched request `s`, the next start and its length, as the block's words**,
/// where the words that `w` writes there say what `words_say` asks.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(in crate::staged_facts) proof fn lemma_store_counts(
    b: Seq<u8>,
    w: CellsWritePlan,
    u: BatchPages,
    batch: Batch,
    s: int,
)
    requires
        words_say(cells_of(b, w), u, batch, write_room(w)),
        0 <= s < batch.requests@.len() <= w.requests < usize::MAX,
    ensures
        word_of(b, column_at(w.starts_at, w.kind, w.requests + 1), s) == tokens_before(batch, s),
        word_of(b, column_at(w.starts_at, w.kind, w.requests + 1), s + 1) == tokens_before(
            batch,
            s + 1,
        ),
        word_of(b, column_at(w.lens_at, w.kind, w.requests as int), s) == batch.requests@[s].old
            + batch.requests@[s].count,
{
    let (cs, cl) = (
        column_at(w.starts_at, w.kind, w.requests + 1),
        column_at(w.lens_at, w.kind, w.requests as int),
    );
    reveal(words_say);
    reveal(lens_say);
    reveal(starts_say);
    batch.lemma_batch();
    let x = cells_of(b, w);
    assert(x.starts[s] == tokens_before(batch, s) && x.starts[s + 1] == tokens_before(
        batch,
        s + 1,
    ));
    assert(x.lens[s] == batch.requests@[s].old + batch.requests@[s].count);
    lemma_words_of(b, cs);
    lemma_words_of(b, cl);
}

/// **Tables whose words say what `words_say` asks, of a batch that fits them, say what
/// `cells_say` asks.**
pub(in crate::staged_facts) proof fn lemma_fit_said(
    x: CellWords,
    u: BatchPages,
    batch: Batch,
    t: CellTables,
)
    requires
        cells_fit(t, u, batch),
        x.first is Some <==> t.window is Some,
        words_say(x, u, batch, room_of(t)),
    ensures
        cells_say(Some(x), u, batch, t),
{
    reveal(cells_say);
    reveal(cells_fit);
}

} // verus!
