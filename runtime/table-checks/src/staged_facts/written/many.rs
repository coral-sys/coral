//! **A store whose rows keep a unit after each of their steps** (`many_given`): word `j` of a
//! batched request's `keeps` words is the unit of its step `j`, and the empty one, 0, after its
//! last step.
//!
//! Its owner takes the units from the stock and leaves the one that a row starts from alone, so no
//! unit is written twice, and none that a row reads, its own reader's included.
use super::list_laws::StartsAt;
use super::state_laws::StatePlan;
#[cfg(verus_keep_ghost)]
use super::super::record_states::SpecUnitWords;
#[cfg(verus_keep_ghost)]
use super::{
    list_laws::starts_are,
    state_laws::{bounds_given, state_words_known},
    states::{reads_written, units_written},
};
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_basics;
use vstd::prelude::*;

verus! {

/// What verified startup knows of such a store.
#[derive(Clone, Copy)]
pub struct ManyPlan {
    /// Its tables of units.
    pub of: StatePlan,
    /// Its own table of starts.
    pub starts: StartsAt,
    /// The plan takes pieces of prompts beside rows with proposed tokens: a row with a state before
    /// it and `keeps` steps at most has a unit for each step, any other, a piece, one, in its last
    /// place.
    pub pieces: bool,
}

/// Batched request `r` has a state before it and a place for each of its steps.
// verus-lint: allow(no-new-open-spec): one comparison
pub open spec fn is_short(k: ManyPlan, said: SpecUnitWords, batch: Batch, r: int) -> bool {
    said.reads[r].has && batch.requests@[r].count <= k.of.w.keeps
}

/// Word `j` of batched request `r` is to name a unit: where the row has a step `j`, and of a piece
/// the last one alone.
// verus-lint: allow(no-new-open-spec): one case split
pub open spec fn word_named(
    k: ManyPlan,
    said: SpecUnitWords,
    batch: Batch,
    r: int,
    j: int,
) -> bool {
    if k.pieces && !is_short(k, said, batch, r) {
        j == k.of.w.keeps - 1
    } else {
        j < batch.requests@[r].count
    }
}

/// Word `j` of batched request `r` is a unit exactly where it is to name one.
// verus-lint: allow(no-new-open-spec): one word against one count
pub open spec fn word_kept(k: ManyPlan, said: SpecUnitWords, batch: Batch, r: int, j: int) -> bool {
    (1 <= said.writes[r * k.of.w.keeps + j]) == word_named(k, said, batch, r, j)
}

/// Whether batched request `r` runs something and has a state before it, as the plan asks: one with
/// no pieces has both of each row, and no more steps than places.
// verus-lint: allow(no-new-open-spec): three comparisons of one row
pub open spec fn request_asked(k: ManyPlan, said: SpecUnitWords, batch: Batch, r: int) -> bool {
    1 <= batch.requests@[r].count && 1 <= said.reads[r].from <= k.of.most && (k.of.had || !k.pieces
        ==> said.reads[r].has) && (!k.pieces ==> batch.requests@[r].count <= k.of.w.keeps)
}

/// No short row stands behind a piece.
// verus-lint: allow(no-new-open-spec): two rows
pub open spec fn short_first(k: ManyPlan, said: SpecUnitWords, batch: Batch, r: int) -> bool {
    k.pieces && is_short(k, said, batch, r) ==> is_short(k, said, batch, r - 1)
}

/// **What the owner of the units gives for the rows of `batch`**, each of which goes on from a
/// state, but for the pieces of a plan that takes them.
#[verifier::opaque]
pub open spec fn many_given(
    k: ManyPlan,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
) -> bool {
    let (n, keeps) = (batch.requests@.len() as int, k.of.w.keeps as int);
    &&& params.len() == k.of.params && k.of.live < k.of.params && params[k.of.live as int] == n
    &&& said.reads.len() == n <= k.of.w.requests && said.writes.len() == n * keeps && 1 <= keeps
        && k.starts.requests == k.of.w.requests && !k.of.still && k.of.w.cut_at is None
    &&& forall|r: int| 0 <= r < n ==> #[trigger] request_asked(k, said, batch, r)
    &&& forall|r: int| 0 < r < n ==> #[trigger] short_first(k, said, batch, r)
    &&& forall|i: int| 0 <= i < n * keeps ==> #[trigger] said.writes[i] <= k.of.most
    &&& forall|r: int, j: int|
        0 <= r < n && 0 <= j < keeps ==> #[trigger] word_kept(k, said, batch, r, j)
    &&& forall|i: int, x: int|
        0 <= i < n * keeps && 0 <= x < n * keeps && i != x && said.writes[i] >= 1
            ==> #[trigger] said.writes[i] != #[trigger] said.writes[x]
    &&& forall|i: int, r: int|
        0 <= i < n * keeps && 0 <= r < n && said.writes[i] >= 1 ==> #[trigger] said.writes[i] != (
        #[trigger] said.reads[r]).from
}

/// **What a record wrote for the store and into its starts, and what its owner gave.**
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn many_known(
    k: ManyPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
) -> bool {
    reads_written(b, k.of.w, said.reads) && units_written(b, k.of.w, said.writes) && starts_are(
        b,
        k.starts,
        batch,
    ) && many_given(k, params, said, batch)
}

/// Its words are in their bounds, so the laws of one word (`state_laws`) are of it too. With one
/// unit a row the unit is not the empty one, for each row runs a step.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(super) proof fn lemma_many_words(
    k: ManyPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
)
    requires
        many_known(k, b, params, said, batch),
    ensures
        state_words_known(k.of, b, params, said, batch.requests@.len() as int),
{
    reveal(many_known);
    reveal(many_given);
    reveal(state_words_known);
    assert(bounds_given(k.of, params, said, batch.requests@.len() as int)) by {
        reveal(bounds_given);
        assert forall|i: int| 0 <= i < said.writes.len() implies (if k.of.w.keeps == 1 {
            1int
        } else {
            0
        }) <= #[trigger] said.writes[i] <= k.of.most by {
            if k.of.w.keeps == 1 {
                lemma_mul_basics(i);
                lemma_mul_basics(batch.requests@.len() as int);
                assert(word_kept(k, said, batch, i, 0));
                assert(request_asked(k, said, batch, i));
            }
        }
        assert forall|d: int| 0 <= d < batch.requests@.len() implies 1 <= (
        #[trigger] said.reads[d]).from <= k.of.most && (k.of.had ==> said.reads[d].has) by {
            assert(request_asked(k, said, batch, d));
        }
    }
}

} // verus!
