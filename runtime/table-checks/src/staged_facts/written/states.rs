//! **The words that the writer wrote for one store**, read from the block's bytes
//! (`store_words_of`): which unit each batched request reads and whether that unit holds a state,
//! the units that the batched requests write, where they leave a state on the way and where their
//! steps start. What they say is `units_say`, the one statement of the store's tables; a memory
//! that holds the block has the same words at the tables' places
//! (`placed_words::lemma_units_placed`).
#[cfg(verus_keep_ghost)]
use super::super::{
    record_states::{
        cuts_say, intermediate_states_match_table, part_says, reads_say, state_read_at, unit_at,
        units_say, units_listed, writes_say, SpecUnitWords, UnitTableWords,
    },
    record_write_states::StateWritePlan,
};
#[cfg(verus_keep_ghost)]
use crate::frame_names::BatchedRequest;
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::{column_at, lemma_words_of, word_of, words_of};
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_table_entry;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

/// **The words of the tables that `w` writes in the block `b`.**
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn store_words_of(b: Seq<u8>, w: StateWritePlan) -> UnitTableWords {
    let n = w.requests as int;
    UnitTableWords {
        from: words_of(b, column_at(w.from_at, w.kind, n)),
        cell: match w.cell_at {
            Some(at) => Some(words_of(b, column_at(at, w.kind, n))),
            None => None,
        },
        has: words_of(b, column_at(w.has_at, w.has_kind, n)),
        to: words_of(b, column_at(w.to_at, w.kind, n * w.keeps)),
        cut: match w.cut_at {
            Some(s) => Some(words_of(b, column_at(s.0, s.1, n + 1))),
            None => None,
        },
        starts: match w.starts_at {
            Some(s) => Some(words_of(b, column_at(s.0, s.1, n + 1))),
            None => None,
        },
    }
}

/// The room of the tables that `w` writes: rows, and units that each row writes.
// verus-lint: allow(no-new-open-spec): two fields, which the writer's laws unfold
pub open spec fn units_room(w: StateWritePlan) -> (int, int) {
    (w.requests as int, w.keeps as int)
}

/// **The block's words say what the store gave each row to read and to write**, and where the rows
/// leave a state on the way (the parts of `units_say` that ask nothing of the batch), for all of
/// the words of the class.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub closed spec fn rows_said(b: Seq<u8>, w: StateWritePlan, said: SpecUnitWords) -> bool {
    let x = store_words_of(b, w);
    &&& reads_say(x, said.reads, w.requests as int) && writes_say(x, said.writes, units_room(w))
        && cuts_say(x.cut, said.cuts, w.requests as int)
    &&& x.to.len() == w.requests * w.keeps && (x.cut matches Some(c) ==> c.len() == w.requests + 1)
}

/// A block whose words say what `units_say` asks has `rows_said`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(in crate::staged_facts) proof fn lemma_rows_said(
    b: Seq<u8>,
    w: StateWritePlan,
    said: SpecUnitWords,
    batch: Seq<BatchedRequest>,
)
    requires
        units_say(Some(store_words_of(b, w)), said, batch, units_room(w)),
    ensures
        rows_said(b, w, said),
{
    reveal(store_words_of);
    reveal(units_say);
}

/// What row `r` is told that it reads, in the block's bytes.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(in crate::staged_facts) proof fn lemma_reads_at(
    b: Seq<u8>,
    w: StateWritePlan,
    said: SpecUnitWords,
    r: int,
)
    requires
        rows_said(b, w, said),
        0 <= r < w.requests,
    ensures
        word_of(b, column_at(w.from_at, w.kind, w.requests as int), r) == state_read_at(
            said.reads,
            r,
        ).0,
        word_of(b, column_at(w.has_at, w.has_kind, w.requests as int), r) == state_read_at(
            said.reads,
            r,
        ).2,
        match w.cell_at {
            Some(at) => word_of(b, column_at(at, w.kind, w.requests as int), r) == state_read_at(
                said.reads,
                r,
            ).1,
            None => state_read_at(said.reads, r).1 == 0,
        },
{
    reveal(store_words_of);
    reveal(reads_say);
    let n = w.requests as int;
    lemma_words_of(b, column_at(w.from_at, w.kind, n));
    lemma_words_of(b, column_at(w.has_at, w.has_kind, n));
    if let Some(at) = w.cell_at {
        lemma_words_of(b, column_at(at, w.kind, n));
    }
    assert(state_read_at(said.reads, r) == state_read_at(said.reads, r));
}

/// Word `i` of the units that are written, in the block's bytes, in a table of one part.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(in crate::staged_facts) proof fn lemma_writes_at(
    b: Seq<u8>,
    w: StateWritePlan,
    said: SpecUnitWords,
    i: int,
)
    requires
        rows_said(b, w, said) && w.cut_at is None,
        0 <= i < w.requests * w.keeps,
    ensures
        word_of(b, column_at(w.to_at, w.kind, w.requests * w.keeps), i) == unit_at(said.writes, i),
{
    reveal(store_words_of);
    reveal(writes_say);
    reveal(units_listed);
    lemma_words_of(b, column_at(w.to_at, w.kind, w.requests * w.keeps));
    assert(store_words_of(b, w).to[i] == unit_at(said.writes, i));
}

/// Word `j` of row `r` of the units that are written, in the block's bytes, in a table of two
/// parts.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(in crate::staged_facts) proof fn lemma_part_at(
    b: Seq<u8>,
    w: StateWritePlan,
    said: SpecUnitWords,
    r: int,
    j: int,
)
    requires
        rows_said(b, w, said) && w.cut_at is Some,
        0 <= r < w.requests && 0 <= j < w.keeps,
    ensures
        word_of(b, column_at(w.to_at, w.kind, w.requests * w.keeps), r + j * w.requests) == unit_at(
            said.writes,
            r * w.keeps + j,
        ),
{
    reveal(store_words_of);
    reveal(writes_say);
    reveal(units_listed);
    let n = w.requests as int;
    lemma_words_of(b, column_at(w.to_at, w.kind, n * w.keeps));
    assert(part_says(store_words_of(b, w), said.writes, units_room(w), r, j));
    lemma_table_entry(n, j, r, w.keeps as int);
    vstd::arithmetic::mul::lemma_mul_is_commutative(n, j);
    vstd::arithmetic::mul::lemma_mul_is_commutative(n, w.keeps as int);
}

/// Word `r` of the table of cuts, in the block's bytes.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(in crate::staged_facts) proof fn lemma_cut_at(
    b: Seq<u8>,
    w: StateWritePlan,
    said: SpecUnitWords,
    r: int,
)
    requires
        rows_said(b, w, said) && w.cut_at is Some,
        0 <= r <= w.requests,
    ensures
        said.cuts.len() == w.requests + 1,
        word_of(b, column_at((w.cut_at->0).0, (w.cut_at->0).1, w.requests + 1), r) == said.cuts[r],
{
    reveal(store_words_of);
    reveal(cuts_say);
    lemma_words_of(b, column_at((w.cut_at->0).0, (w.cut_at->0).1, w.requests + 1));
    assert((store_words_of(b, w).cut->0)[r] == said.cuts[r] as int);
}

/// **The store said something of each batched request, and the class has room for all of them**,
/// and each leaves a state on the way exactly if the plan has the table for it. The owner of the
/// units shows it.
#[verifier::opaque]
pub open spec fn state_fits(
    w: StateWritePlan,
    said: SpecUnitWords,
    batch: Seq<BatchedRequest>,
) -> bool {
    said.reads.len() == batch.len() && intermediate_states_match_table(w.cut_at is Some, batch)
}

/// The words of store `w.store` fit the batch, and the block's words say them (`units_say`).
// verus-lint: allow(bytes, no-new-open-spec): two parts at a store's own words, the term that `states_written` is matched on
pub open spec fn own_state_written(
    b: Seq<u8>,
    w: StateWritePlan,
    words: Seq<SpecUnitWords>,
    batch: Seq<BatchedRequest>,
) -> bool {
    w.store < words.len() && state_fits(w, words[w.store as int], batch) && units_say(
        Some(store_words_of(b, w)),
        words[w.store as int],
        batch,
        units_room(w),
    )
}

/// **The words of every store that the plan has are written.**
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn states_written(
    b: Seq<u8>,
    ws: Seq<StateWritePlan>,
    words: Seq<SpecUnitWords>,
    batch: Seq<BatchedRequest>,
) -> bool {
    forall|i: int| 0 <= i < ws.len() ==> #[trigger] own_state_written(b, ws[i], words, batch)
}

} // verus!
