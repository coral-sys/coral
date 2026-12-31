//! **The starts, the lengths and the cells of a store, right as they are written**
//! (`cells_written`): the words that `cells_match` asks for, by the block's bytes.
//! `lemma_cells_written` gives `cells_match` from them. A store whose old pages leave has one more
//! table: the first page that each batched request lists.
#[cfg(verus_keep_ghost)]
use super::super::record_cells::{CellTables, BatchPages};
#[cfg(verus_keep_ghost)]
use super::super::record_check::InboxPart;
#[cfg(verus_keep_ghost)]
use super::super::record_writer::CellsWritePlan;
#[cfg(verus_keep_ghost)]
use super::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
#[cfg(verus_keep_ghost)]
use super::super::{
    record_cells::{
        cached_position_of_step, cells_match, first_matches, request_fits, slots_match,
        tokens_before,
    },
    record_writer::cells_for,
};

verus! {

/// **Every word of the three tables is the session's**, also where nothing is live: a start after
/// the last batched request is the number of batch tokens, a length there is 0, and a batch token
/// without a step has the cell -1.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn cells_written(b: Seq<u8>, w: CellsWritePlan, u: BatchPages, batch: Batch) -> bool {
    let n = batch.requests@.len() as int;
    &&& forall|s: int|
        0 <= s <= w.requests ==> #[trigger] word_at(b, w.starts_at as int, w.kind, s)
            == tokens_before(batch, s)
    &&& forall|s: int|
        0 <= s < w.requests ==> #[trigger] word_at(b, w.lens_at as int, w.kind, s) == if s < n {
            batch.requests@[s].old + batch.requests@[s].count
        } else {
            0
        }
    &&& w.first_at matches Some(at) ==> forall|s: int|
        0 <= s < w.requests ==> #[trigger] word_at(b, at as int, w.kind, s) == u.first_of(s)
    &&& forall|s: int| 0 <= s < n ==> #[trigger] slots_written(b, w, u, batch, s)
    &&& forall|k: int|
        tokens_before(batch, n) <= k < w.tokens ==> #[trigger] word_at(
            b,
            w.slots_at as int,
            w.slot_kind,
            k,
        ) == -1
}

/// The cells of the steps of batched request `s`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn slots_written(
    b: Seq<u8>,
    w: CellsWritePlan,
    u: BatchPages,
    batch: Batch,
    s: int,
) -> bool {
    forall|i: int|
        0 <= i < batch.requests@[s].count ==> word_at(
            b,
            w.slots_at as int,
            w.slot_kind,
            tokens_before(batch, s) + i,
        ) == #[trigger] cached_position_of_step(u, s, batch.requests@[s], w.cells as int, i)
}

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

/// Step `i` of batched request `s` has a token index below the number of all batch tokens.
proof fn lemma_steps_inside(batch: Batch, s: int, i: int)
    requires
        0 <= s < batch.requests@.len(),
        0 <= i < batch.requests@[s].count,
    ensures
        0 <= tokens_before(batch, s) + i < tokens_before(batch, batch.requests@.len() as int),
{
    super::super::record_cells::lemma_next_tokens(batch, s);
    lemma_starts_rise(batch, 0, s);
    lemma_starts_rise(batch, s + 1, batch.requests@.len() as int);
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

/// **A block in which the cells are written has them**, in every memory that holds it.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(in crate::staged_facts) proof fn lemma_cells_written(
    ma: (Mem, Args),
    parts: Seq<InboxPart>,
    b: Seq<u8>,
    w: CellsWritePlan,
    t: CellTables,
    u: BatchPages,
    batch: Batch,
)
    requires
        block_in(ma.0, ma.1, parts, b) && parts_inside(parts, b.len() as int),
        cells_for(w, t, parts),
        cells_fit(t, u, batch),
        cells_written(b, w, u, batch),
    ensures
        cells_match(ma.0, ma.1, u, batch, t),
{
    let (m, args) = ma;
    reveal(cells_match);
    reveal(cells_written);
    reveal(cells_fit);
    let n = batch.requests@.len() as int;
    assert forall|s: int| 0 <= s <= t.requests implies #[trigger] table_word(
        m,
        args,
        t.starts,
        t.kind,
        s,
    ) == Some(tokens_before(batch, s)) by {
        lemma_placed_word(
            m,
            args,
            parts,
            b,
            (t.starts, t.kind, t.requests + 1),
            w.starts_at as int,
            s,
        );
        assert(word_at(b, w.starts_at as int, w.kind, s) == tokens_before(batch, s));
    }
    assert forall|s: int| 0 <= s < t.requests implies #[trigger] table_word(
        m,
        args,
        t.lens,
        t.kind,
        s,
    ) == Some(
        if s < n {
            batch.requests@[s].old + batch.requests@[s].count
        } else {
            0
        },
    ) by {
        lemma_placed_word(
            m,
            args,
            parts,
            b,
            (t.lens, t.kind, t.requests as int),
            w.lens_at as int,
            s,
        );
        assert(word_at(b, w.lens_at as int, w.kind, s) == if s < n {
            batch.requests@[s].old + batch.requests@[s].count
        } else {
            0
        });
    }
    assert forall|s: int| 0 <= s < t.requests implies #[trigger] first_matches(
        m,
        args,
        u,
        t,
        s,
    ) by {
        reveal(first_matches);
        if let Some(x) = t.window {
            let at = w.first_at.unwrap();
            lemma_placed_word(
                m,
                args,
                parts,
                b,
                (x.first, t.kind, t.requests as int),
                at as int,
                s,
            );
            assert(word_at(b, at as int, w.kind, s) == u.first_of(s));
        }
    }
    assert forall|s: int| 0 <= s < n implies slots_match(
        m,
        args,
        u,
        batch,
        t,
        s,
        (#[trigger] batch.requests@[s]).count as int,
    ) by {
        assert(slots_written(b, w, u, batch, s));
        reveal(slots_written);
        reveal(slots_match);
        assert forall|i: int| 0 <= i < batch.requests@[s].count implies table_word(
            m,
            args,
            t.slots,
            t.slot_kind,
            tokens_before(batch, s) + i,
        ) == Some(
            #[trigger] cached_position_of_step(u, s, batch.requests@[s], t.cells as int, i),
        ) by {
            lemma_steps_inside(batch, s, i);
            lemma_placed_word(
                m,
                args,
                parts,
                b,
                (t.slots, t.slot_kind, t.tokens as int),
                w.slots_at as int,
                tokens_before(batch, s) + i,
            );
            assert(cached_position_of_step(u, s, batch.requests@[s], w.cells as int, i)
                == cached_position_of_step(u, s, batch.requests@[s], t.cells as int, i));
        }
    }
    lemma_starts_rise(batch, 0, n);
    assert forall|k: int| tokens_before(batch, n) <= k < t.tokens implies #[trigger] table_word(
        m,
        args,
        t.slots,
        t.slot_kind,
        k,
    ) == Some(-1int) by {
        lemma_placed_word(
            m,
            args,
            parts,
            b,
            (t.slots, t.slot_kind, t.tokens as int),
            w.slots_at as int,
            k,
        );
        assert(word_at(b, w.slots_at as int, w.slot_kind, k) == -1);
    }
}

} // verus!
