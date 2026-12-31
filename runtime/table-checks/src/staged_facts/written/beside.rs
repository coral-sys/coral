//! **The words of the lists that split a step's requests between two kernels** (`beside_word`), by
//! the batch and by what the store of states said of it. A request is short if it has a state
//! before it and a place for each of its steps. Any other is a piece.
#[cfg(verus_keep_ghost)]
use super::super::{
    record_cells::tokens_before,
    record_states::{unit_at, state_read_at, SpecUnitWords},
    record_write_beside::{SplitListTable, SplitListRole},
};
#[cfg(verus_keep_ghost)]
use super::word_at;
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
#[cfg(verus_keep_ghost)]
use vstd::math::{max, min};
use vstd::prelude::*;

verus! {

/// Batched request `r` has a state before it and a place for each of its steps.
// verus-lint: allow(no-new-open-spec): one comparison
pub open spec fn short_request(said: SpecUnitWords, batch: Batch, keeps: int, r: int) -> bool {
    0 <= r < batch.requests@.len() && r < said.reads.len() && said.reads[r].has
        && batch.requests@[r].count <= keeps
}

/// The first batched request from `i` on that is not short.
// verus-lint: allow(no-new-open-spec): a count, row by row
pub open spec fn front(said: SpecUnitWords, batch: Batch, keeps: int, i: int) -> int
    decreases batch.requests@.len() - i,
{
    if short_request(said, batch, keeps, i) {
        front(said, batch, keeps, i + 1)
    } else {
        i
    }
}

/// The token index at which the first piece begins, or the number of all steps if there is no
/// piece.
// verus-lint: allow(no-new-open-spec): one count
pub open spec fn pieces_from(said: SpecUnitWords, batch: Batch, keeps: int) -> int {
    tokens_before(batch, front(said, batch, keeps, 0))
}

/// The unit of the last state of request `k`: for a short one the unit after its last step, for a
/// piece the one in the last place.
// verus-lint: allow(no-new-open-spec): one of three words
pub open spec fn last_unit(keeps: int, said: SpecUnitWords, batch: Batch, k: int) -> int {
    // Every batched request of such a step runs something.
    if k >= batch.requests@.len() || batch.requests@[k].count < 1 {
        0
    } else {
        unit_at(
            said.writes,
            k * keeps + if short_request(said, batch, keeps, k) {
                batch.requests@[k].count - 1
            } else {
                keeps - 1
            },
        )
    }
}

/// Place `j` of request `r` in the list that has one more place for each request: the units that a
/// short one writes, and after them the unit that it reads. 0 for a piece.
// verus-lint: allow(no-new-open-spec): one of three words
pub open spec fn place_word(keeps: int, said: SpecUnitWords, batch: Batch, r: int, j: int) -> int {
    if !short_request(said, batch, keeps, r) {
        0
    } else if j < keeps {
        unit_at(said.writes, r * keeps + j)
    } else {
        state_read_at(said.reads, r).0
    }
}

/// **Word `k` of the list `w`.** After the last batched request a list of units holds 0, and a list
/// of starts holds the token index at which its kernel's steps end.
// verus-lint: allow(no-new-open-spec): the definition of what each list holds, one case a list
pub open spec fn beside_word(
    w: SplitListRole,
    keeps: int,
    said: SpecUnitWords,
    batch: Batch,
    k: int,
) -> int {
    match w {
        SplitListRole::LastUnits => last_unit(keeps, said, batch, k),
        SplitListRole::WordTo => if short_request(said, batch, keeps, k / keeps) {
            unit_at(said.writes, k)
        } else {
            0
        },
        SplitListRole::RunUnits => if k >= batch.requests@.len() || short_request(
            said,
            batch,
            keeps,
            k,
        ) {
            0
        } else {
            unit_at(said.writes, k * keeps + keeps - 1)
        },
        SplitListRole::RunStarts => max(tokens_before(batch, k), pieces_from(said, batch, keeps)),
        SplitListRole::WordStarts => min(tokens_before(batch, k), pieces_from(said, batch, keeps)),
        SplitListRole::WordPlaces => place_word(
            keeps,
            said,
            batch,
            k / (keeps + 1),
            k % (keeps + 1),
        ),
    }
}

/// **Every word of the list `t` is there, and is what the batch and the store say.**
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn beside_written(
    b: Seq<u8>,
    t: SplitListTable,
    said: SpecUnitWords,
    batch: Batch,
) -> bool {
    forall|k: int|
        0 <= k < t.n ==> #[trigger] word_at(b, t.at as int, t.kind, k) == beside_word(
            t.word,
            t.keeps as int,
            said,
            batch,
            k,
        )
}

/// Every request before `front` is short, and the one at `front` is a piece, if there is one.
pub proof fn lemma_front(said: SpecUnitWords, batch: Batch, keeps: int, i: int)
    requires
        0 <= i <= batch.requests@.len(),
    ensures
        i <= front(said, batch, keeps, i) <= batch.requests@.len(),
        !short_request(said, batch, keeps, front(said, batch, keeps, i)),
        forall|r: int|
            i <= r < front(said, batch, keeps, i) ==> #[trigger] short_request(
                said,
                batch,
                keeps,
                r,
            ),
    decreases batch.requests@.len() - i,
{
    if short_request(said, batch, keeps, i) {
        lemma_front(said, batch, keeps, i + 1);
    }
}

} // verus!
