//! **A store whose batched requests leave a mid-prompt state beside their last one** (`way_given`).
//! Each batched request has two units. One is for the mid-prompt state, and is 0 if it leaves none.
//! The other is for its last state.
//!
//! The owner of the units takes the first one from the stock, so nobody starts from it and nobody
//! else writes it. The second one is the batched request's own unit, or a new one.
use super::list_laws::StartsAt;
use super::state_laws::StatePlan;
#[cfg(verus_keep_ghost)]
use super::super::{
    record_cells::tokens_before,
    record_states::{unit_at, SpecUnitWords},
};
#[cfg(verus_keep_ghost)]
use super::{
    list_laws::starts_are,
    states::{cuts_written, reads_written, units_written},
};
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

/// What verified startup knows of such a store.
#[derive(Clone, Copy)]
pub struct IntermediateStatePlan {
    /// Its tables of units.
    pub of: StatePlan,
    /// Its own table of starts.
    pub starts: StartsAt,
    /// The table that says where the mid-prompt states are: its first byte, and the kind of its
    /// words.
    pub cut: (usize, WordKindData),
    /// The parameter that counts the record's steps.
    pub steps: u64,
}

/// The numbers of the plan fit one another, and are so small that no sum of them overflows.
// verus-lint: allow(no-new-open-spec): comparisons of the plan's numbers
pub open spec fn way_ok(k: IntermediateStatePlan) -> bool {
    &&& k.of.w.keeps == 2 && k.of.w.cut_at == Some(k.cut) && !k.of.still && k.of.live < k.of.params
        && k.steps < k.of.params
    &&& k.starts.requests == k.of.w.requests <= i32::MAX && k.of.most < u32::MAX
}

/// How many steps of batched request `r` come before its mid-prompt state, or 0 if it leaves none.
// verus-lint: allow(no-new-open-spec): a lookup that ends where the rows do
pub open spec fn steps_before_intermediate_state(batch: Batch, r: int) -> int {
    if 0 <= r < batch.requests@.len() {
        match batch.requests@[r].way {
            Some(w) => w as int,
            None => 0,
        }
    } else {
        0
    }
}

/// The unit for the mid-prompt state of batched request `r`, or 0 if it leaves none.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn kept_of(said: SpecUnitWords, r: int) -> int {
    unit_at(said.writes, r * 2)
}

/// The unit for the last state of batched request `r`.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn last_state_unit(said: SpecUnitWords, r: int) -> int {
    unit_at(said.writes, r * 2 + 1)
}

/// Batched request `r` runs at least one step after its mid-prompt state. That state has a unit
/// exactly if the batched request leaves one. The unit that it is told to read is not 0, whether
/// that unit holds a state or not.
// verus-lint: allow(no-new-open-spec): the term that `way_given` is matched on
pub open spec fn way_request(
    k: IntermediateStatePlan,
    said: SpecUnitWords,
    batch: Batch,
    r: int,
) -> bool {
    let w = steps_before_intermediate_state(batch, r);
    &&& batch.requests@[r].way is Some && 0 <= w < batch.requests@[r].count && (1 <= kept_of(
        said,
        r,
    )) == (0 < w)
    &&& 0 <= kept_of(said, r) <= k.of.most && 1 <= last_state_unit(said, r) <= k.of.most && 1
        <= said.reads[r].from <= k.of.most
}

/// Word `r + 1` of the table of cuts: the token index of batched request `r`'s mid-prompt state, or
/// of its first step if it leaves none. After the last batched request the word is the number of
/// the record's steps.
// verus-lint: allow(no-new-open-spec): the term that `way_given` is matched on
pub open spec fn way_cut(said: SpecUnitWords, batch: Batch, r: int) -> bool {
    said.cuts[r + 1] == tokens_before(batch, r) + steps_before_intermediate_state(batch, r)
}

/// **What the owner of the units promises of the batched requests of `batch`.**
#[verifier::opaque]
pub open spec fn way_given(
    k: IntermediateStatePlan,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
) -> bool {
    let (n, requests) = (batch.requests@.len() as int, k.of.w.requests as int);
    &&& way_ok(k) && params.len() == k.of.params && params[k.of.live as int] == n
        && params[k.steps as int] == tokens_before(batch, n)
    &&& said.reads.len() == n <= requests && said.writes.len() == n * 2 && said.cuts.len()
        == requests + 1
    &&& forall|r: int| 0 <= r < n ==> #[trigger] way_request(k, said, batch, r)
    &&& said.cuts[0] == 0 && forall|r: int|
        0 <= r < requests ==> #[trigger] way_cut(
            said,
            batch,
            r,
        )
    // All the written units differ.
    &&& forall|r: int, x: int|
        0 <= r < n && 0 <= x < n && r != x && kept_of(said, r) >= 1 ==> #[trigger] kept_of(said, r)
            != #[trigger] kept_of(said, x)
    &&& forall|r: int, x: int|
        0 <= r < n && 0 <= x < n && r != x ==> #[trigger] last_state_unit(said, r)
            != #[trigger] last_state_unit(said, x)
    &&& forall|r: int, x: int|
        0 <= r < n && 0 <= x < n ==> #[trigger] kept_of(said, r) != #[trigger] last_state_unit(
            said,
            x,
        )
    // Nobody writes a unit that a batched request starts from, except that the batched request
    // itself may write its last state there.
    &&& forall|r: int, x: int|
        0 <= r < n && 0 <= x < n && kept_of(said, r) >= 1 ==> #[trigger] kept_of(said, r) != (
        #[trigger] said.reads[x]).from
    &&& forall|r: int, x: int|
        0 <= r < n && 0 <= x < n && last_state_unit(said, x) != said.reads[x].from
            ==> #[trigger] last_state_unit(said, r) != (#[trigger] said.reads[x]).from
}

/// **What a record wrote for the store, in its table of starts and in the store's own tables, and
/// what the owner of the units promised.**
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn way_known(
    k: IntermediateStatePlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
) -> bool {
    &&& reads_written(b, k.of.w, said.reads) && units_written(b, k.of.w, said.writes)
        && cuts_written(b, k.of.w, said.cuts) && starts_are(b, k.starts, batch)
    &&& way_given(k, params, said, batch)
}

} // verus!
