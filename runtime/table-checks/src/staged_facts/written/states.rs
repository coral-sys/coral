//! **What the writer wrote for one store is what the store said** (`state_written`), read from the
//! block's bytes: which unit each batched request reads and whether that unit holds a state, the
//! units that the batched requests write, and where the steps of each of them start. From it
//! `lemma_states_written` gives `each_store_in_tables`.
#[cfg(verus_keep_ghost)]
use super::super::{
    record_check::{block_in, parts_inside, InboxPart},
    record_states::{
        cuts_there, part_word_in_memory, starts_there, state_read_written, store_there,
        each_store_in_tables, unit_at, units_there, state_read_at, intermediate_states_match_table,
        words_there, RequestStateRead, SpecUnitWords, StoreTables,
    },
    record_write_states::{has_state_plan_for, state_for, states_for, StateWritePlan},
};
#[cfg(verus_keep_ghost)]
use super::{lemma_placed_word, word_at};
#[cfg(verus_keep_ghost)]
use crate::frame_names::{first_token_index, BatchedRequest};
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_table_entry;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Args, Mem};
use vstd::prelude::*;

verus! {

/// The tables tell batched request `r` the words `x`: the unit that it reads, the cell in that unit
/// (0 if the plan has no cells), and whether there is anything to read.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn read_written(b: Seq<u8>, w: StateWritePlan, x: (int, int, int), r: int) -> bool {
    &&& word_at(b, w.from_at as int, w.kind, r) == x.0
    &&& x.1 == match w.cell_at {
        Some(at) => word_at(b, at as int, w.kind, r),
        None => 0,
    }
    &&& word_at(b, w.has_at as int, w.has_kind, r) == x.2
}

/// Each place of the tables says what its batched request reads. A place after the live batched
/// requests says that there is nothing to read.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn reads_written(
    b: Seq<u8>,
    w: StateWritePlan,
    reads: Seq<RequestStateRead>,
) -> bool {
    forall|r: int| 0 <= r < w.requests ==> #[trigger] read_written(b, w, state_read_at(reads, r), r)
}

/// The table of written units has the store's words, and 0 after the last of them.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn units_written(b: Seq<u8>, w: StateWritePlan, writes: Seq<usize>) -> bool {
    if w.cut_at is Some {
        forall|r: int, j: int|
            0 <= r < w.requests && 0 <= j < w.keeps ==> #[trigger] part_written(b, w, writes, r, j)
    } else {
        forall|i: int|
            0 <= i < w.requests * w.keeps ==> #[trigger] word_at(b, w.to_at as int, w.kind, i)
                == unit_at(writes, i)
    }
}

/// Word `j` of batched request `r`, in a table of two parts.
// verus-lint: allow(bytes, no-new-open-spec): the block's bytes, which a writer fills; one word, by a name to find it with
pub open spec fn part_written(
    b: Seq<u8>,
    w: StateWritePlan,
    writes: Seq<usize>,
    r: int,
    j: int,
) -> bool {
    word_at(b, w.to_at as int, w.kind, r + j * w.requests) == unit_at(writes, r * w.keeps + j)
}

/// The table of cuts has the store's words: for each batched request the token index before which
/// it leaves a mid-prompt state. It has one word more than the class has batched requests.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn cuts_written(b: Seq<u8>, w: StateWritePlan, cuts: Seq<usize>) -> bool {
    w.cut_at matches Some(s) ==> cuts.len() == w.requests + 1 && forall|r: int|
        0 <= r <= w.requests ==> #[trigger] word_at(b, s.0 as int, s.1, r) == cuts[r]
}

/// The table of starts says where the steps of each batched request start. It has one word more
/// than the class has batched requests, and each word after the live ones is the number of all
/// steps.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn starts_written(b: Seq<u8>, w: StateWritePlan, batch: Seq<BatchedRequest>) -> bool {
    w.starts_at matches Some(s) ==> forall|r: int|
        0 <= r <= w.requests ==> #[trigger] word_at(b, s.0 as int, s.1, r) == first_token_index(
            batch,
            if r < batch.len() {
                r
            } else {
                batch.len() as int
            },
        )
}

/// **The words of one store are written**, in all of its tables.
// verus-lint: allow(bytes, no-new-open-spec): four opaque parts, named
pub open spec fn state_written(
    b: Seq<u8>,
    w: StateWritePlan,
    said: SpecUnitWords,
    batch: Seq<BatchedRequest>,
) -> bool {
    reads_written(b, w, said.reads) && units_written(b, w, said.writes) && cuts_written(
        b,
        w,
        said.cuts,
    ) && starts_written(b, w, batch)
}

/// **The store said something of each batched request, and the class has room for all of them.**
/// The owner of the units shows it. If the plan has no table of starts, every batched request runs
/// one step.
#[verifier::opaque]
pub open spec fn state_fits(
    w: StateWritePlan,
    said: SpecUnitWords,
    batch: Seq<BatchedRequest>,
) -> bool {
    &&& said.reads.len() == batch.len() <= w.requests && said.writes.len() == said.reads.len()
        * w.keeps && intermediate_states_match_table(w.cut_at is Some, batch)
    &&& w.starts_at is None ==> forall|r: int|
        0 <= r < batch.len() ==> (#[trigger] batch[r]).count == 1
}

/// The words of store `w.store` fit the plan and are written.
// verus-lint: allow(bytes, no-new-open-spec): two parts at a store's own words, the term that `states_written` is matched on
pub open spec fn own_state_written(
    b: Seq<u8>,
    w: StateWritePlan,
    words: Seq<SpecUnitWords>,
    batch: Seq<BatchedRequest>,
) -> bool {
    w.store < words.len() && state_fits(w, words[w.store as int], batch) && state_written(
        b,
        w,
        words[w.store as int],
        batch,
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

/// The words that the batched requests read and write are in every memory that holds the block.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_words_written(
    ma: (Mem, Args),
    parts: Seq<InboxPart>,
    b: Seq<u8>,
    w: StateWritePlan,
    t: StoreTables,
    said: SpecUnitWords,
)
    requires
        block_in(ma.0, ma.1, parts, b) && parts_inside(parts, b.len() as int),
        state_for(w, t, parts),
        said.reads.len() <= w.requests && said.writes.len() == said.reads.len() * w.keeps,
        reads_written(b, w, said.reads) && units_written(b, w, said.writes) && cuts_written(
            b,
            w,
            said.cuts,
        ),
    ensures
        words_there(ma.0, ma.1, t.inbox, said),
{
    reveal(state_for);
    reveal(words_there);
    let (x, n) = (t.inbox, t.inbox.requests as int);
    assert forall|r: int| 0 <= r < x.requests implies #[trigger] state_read_written(
        ma.0,
        ma.1,
        x,
        state_read_at(said.reads, r),
        r,
    ) by {
        reveal(reads_written);
        assert(read_written(b, w, state_read_at(said.reads, r), r));
        reveal(read_written);
        reveal(state_read_written);
        lemma_placed_word(ma.0, ma.1, parts, b, (x.from, x.kind, n), w.from_at as int, r);
        lemma_placed_word(ma.0, ma.1, parts, b, (x.has, x.has_kind, n), w.has_at as int, r);
        if let Some(c) = x.cell {
            lemma_placed_word(ma.0, ma.1, parts, b, (c, x.kind, n), w.cell_at.unwrap() as int, r);
        }
    }
    assert(units_there(ma.0, ma.1, x, said.writes)) by {
        reveal(units_written);
        reveal(units_there);
        if x.cut is Some {
            assert forall|r: int, j: int|
                0 <= r < x.requests && 0 <= j < x.keeps implies #[trigger] part_word_in_memory(
                ma.0,
                ma.1,
                x,
                said.writes,
                r,
                j,
            ) by {
                assert(part_written(b, w, said.writes, r, j));
                lemma_table_entry(n, j, r, x.keeps as int);
                vstd::arithmetic::mul::lemma_mul_is_commutative(n, j);
                lemma_placed_word(
                    ma.0,
                    ma.1,
                    parts,
                    b,
                    (x.to, x.kind, n * x.keeps),
                    w.to_at as int,
                    r + j * n,
                );
            }
        } else {
            assert forall|i: int|
                0 <= i < x.requests
                    * x.keeps implies #[trigger] super::super::page_words::table_word(
                ma.0,
                ma.1,
                x.to,
                x.kind,
                i,
            ) == Some(unit_at(said.writes, i)) by {
                lemma_placed_word(
                    ma.0,
                    ma.1,
                    parts,
                    b,
                    (x.to, x.kind, n * x.keeps),
                    w.to_at as int,
                    i,
                );
                assert(word_at(b, w.to_at as int, w.kind, i) == unit_at(said.writes, i));
            }
        }
    }
    assert(cuts_there(ma.0, ma.1, x, said.cuts)) by {
        reveal(cuts_written);
        reveal(cuts_there);
        if let Some(s) = x.cut {
            let at = (w.cut_at->0).0 as int;
            assert forall|r: int|
                0 <= r <= x.requests implies #[trigger] super::super::page_words::table_word(
                ma.0,
                ma.1,
                s.0,
                s.1,
                r,
            ) == Some(said.cuts[r] as int) by {
                lemma_placed_word(ma.0, ma.1, parts, b, (s.0, s.1, n + 1), at, r);
                assert(word_at(b, at, s.1, r) == said.cuts[r]);
            }
        }
    }
}

/// Where the steps of the batched requests start is in every memory that holds the block.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_starts_written(
    ma: (Mem, Args),
    parts: Seq<InboxPart>,
    b: Seq<u8>,
    w: StateWritePlan,
    t: StoreTables,
    batch: Seq<BatchedRequest>,
)
    requires
        block_in(ma.0, ma.1, parts, b) && parts_inside(parts, b.len() as int),
        state_for(w, t, parts),
        batch.len() <= w.requests,
        w.starts_at is None ==> forall|r: int|
            0 <= r < batch.len() ==> (#[trigger] batch[r]).count == 1,
        starts_written(b, w, batch),
    ensures
        starts_there(ma.0, ma.1, t.starts, t.inbox.requests, batch),
{
    reveal(state_for);
    reveal(starts_there);
    reveal(starts_written);
    if let Some(s) = t.starts {
        let (at, requests) = (w.starts_at.unwrap().0 as int, t.inbox.requests as int);
        assert forall|r: int|
            0 <= r <= t.inbox.requests implies #[trigger] super::super::page_words::table_word(
            ma.0,
            ma.1,
            s.0,
            s.1,
            r,
        ) == Some(
            first_token_index(
                batch,
                if r < batch.len() {
                    r
                } else {
                    batch.len() as int
                },
            ),
        ) by {
            lemma_placed_word(ma.0, ma.1, parts, b, (s.0, s.1, requests + 1), at, r);
            assert(word_at(b, at, s.1, r) == first_token_index(
                batch,
                if r < batch.len() {
                    r
                } else {
                    batch.len() as int
                },
            ));
        }
    }
}

/// **If the words of all stores are written in a block, every memory that holds the block has them,
/// store by store.** `at`: the tables of each store in the plan.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(in crate::staged_facts) proof fn lemma_states_written(
    ma: (Mem, Args),
    parts: Seq<InboxPart>,
    b: Seq<u8>,
    ws: Seq<StateWritePlan>,
    at: Seq<Option<StoreTables>>,
    given: (Seq<SpecUnitWords>, Seq<BatchedRequest>),
)
    requires
        block_in(ma.0, ma.1, parts, b) && parts_inside(parts, b.len() as int),
        states_for(ws, at, parts, at.len() as int),
        states_written(b, ws, given.0, given.1),
    ensures
        each_store_in_tables(ma.0, ma.1, at, given.0, given.1),
{
    reveal(each_store_in_tables);
    let (words, batch) = given;
    assert forall|g: int| 0 <= g < at.len() && #[trigger] at[g] is Some implies g < words.len()
        && store_there(ma.0, ma.1, at[g]->Some_0, words[g], batch) by {
        reveal(states_for);
        reveal(has_state_plan_for);
        reveal(states_written);
        assert(has_state_plan_for(ws, g));
        let i = choose|i: int| 0 <= i < ws.len() && (#[trigger] ws[i]).store == g;
        let (w, t) = (ws[i], at[g]->Some_0);
        assert(own_state_written(b, w, words, batch));
        assert(state_for(w, t, parts));
        assert(w.requests == t.inbox.requests && w.cut_at is Some == t.inbox.cut is Some) by {
            reveal(state_for);
        }
        reveal(state_fits);
        lemma_words_written(ma, parts, b, w, t, words[g]);
        lemma_starts_written(ma, parts, b, w, t, batch);
    }
}

} // verus!
