//! **What the request slots' units say of a record is what the step's writer is promised of them**
//! (`owned_rows::units_owned`), for batched requests that leave one state each: each reads a unit
//! of the store and writes one of its own, which no other batched request reads or writes. This is
//! a proof, so no batched request's words need to be checked at run time.
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    batch::Batch,
    frame_names::{told::same_rows, BatchedRequest},
    staged_facts::{owned_rows::units_owned, record_states::SpecUnitWords},
};
#[cfg(verus_keep_ghost)]
use super::states::{
    state_write_asked, single_state_writes_asked, request_words_said, written_unit_at,
    SingleStateWrites, RecurrentStatePool,
};
use vstd::prelude::*;

verus! {

/// Each batched request has a request slot of its own.
#[verifier::opaque]
pub open spec fn requests_in_distinct_request_slots(requests: Seq<(usize, u64)>) -> bool {
    forall|b: int, x: int|
        0 <= b < x < requests.len() ==> (#[trigger] requests[b]).0 != (#[trigger] requests[x]).0
}

/// The words of batched request `b` are those of its request slot.
proof fn lemma_request_slot_words(
    said: SpecUnitWords,
    batch: Batch,
    asked: Seq<BatchedRequest>,
    u: RecurrentStatePool,
    g: SingleStateWrites,
    from: nat,
    b: int,
)
    requires
        same_rows(asked, batch.den()) && single_state_writes_asked(u, g, asked, from)
            && request_words_said(said, g) && g.keeps == 1 && 0 <= b < batch.requests@.len(),
    ensures
        batch.requests@.len() == g.requests.len() && u.inv() && u.is_allocated(
            g.requests[b].0 as int,
        ),
        said.reads[b].from == u.next_unit_words(g.requests[b].0 as int).read_unit && said.writes[b]
            == u.next_unit_words(g.requests[b].0 as int).write_unit && said.reads[b].cell == 0,
        1 <= said.reads[b].from < u.units() && 1 <= said.writes[b] < u.units(),
{
    reveal(same_rows);
    reveal(single_state_writes_asked);
    reveal(request_words_said);
    batch.lemma_batch();
    assert(state_write_asked(u, g, asked[b], b, from));
    u.lemma_words(g.requests[b].0 as int);
    assert(written_unit_at(said, 1, b, 0) == said.writes[b]);
}

/// The units of two batched requests are apart.
proof fn lemma_two_units(
    said: SpecUnitWords,
    batch: Batch,
    asked: Seq<BatchedRequest>,
    u: RecurrentStatePool,
    g: SingleStateWrites,
    from: nat,
    two: (int, int),
)
    requires
        same_rows(asked, batch.den()) && single_state_writes_asked(u, g, asked, from)
            && request_words_said(said, g) && g.keeps == 1 && requests_in_distinct_request_slots(
            g.requests,
        ) && 0 <= two.0 < batch.requests@.len() && 0 <= two.1 < batch.requests@.len() && two.0
            != two.1,
    ensures
        said.writes[two.0] != said.writes[two.1] && said.writes[two.0] != said.reads[two.1].from,
{
    let (b, x) = two;
    lemma_request_slot_words(said, batch, asked, u, g, from, b);
    lemma_request_slot_words(said, batch, asked, u, g, from, x);
    let (q, t) = (g.requests[b].0 as int, g.requests[x].0 as int);
    assert(q != t) by {
        reveal(requests_in_distinct_request_slots);
        if b < x {
            assert(g.requests[b].0 != g.requests[x].0);
        } else {
            assert(g.requests[x].0 != g.requests[b].0);
        }
    }
    u.lemma_apart(q, t);
}

/// **The promise for a store of units in which each batched request writes one.**
pub proof fn lemma_units_owned(
    said: SpecUnitWords,
    batch: Batch,
    asked: Seq<BatchedRequest>,
    u: RecurrentStatePool,
    g: SingleStateWrites,
    from: nat,
)
    requires
        same_rows(asked, batch.den()) && single_state_writes_asked(u, g, asked, from)
            && request_words_said(said, g) && g.keeps == 1 && requests_in_distinct_request_slots(
            g.requests,
        ),
    ensures
        units_owned(said, batch, u.units() as int),
{
    reveal(same_rows);
    let n = batch.requests@.len() as int;
    assert(said.reads.len() == n && said.writes.len() == n) by {
        reveal(single_state_writes_asked);
        reveal(request_words_said);
        batch.lemma_batch();
    }
    assert forall|b: int| 0 <= b < n implies 1 <= (#[trigger] said.reads[b]).from < u.units()
        && said.reads[b].cell == 0 by {
        lemma_request_slot_words(said, batch, asked, u, g, from, b);
    }
    assert forall|b: int| 0 <= b < n implies 1 <= #[trigger] said.writes[b] < u.units() by {
        lemma_request_slot_words(said, batch, asked, u, g, from, b);
    }
    assert forall|b: int, x: int|
        0 <= b < n && 0 <= x < n && b != x implies #[trigger] said.writes[b]
        != #[trigger] said.writes[x] by {
        lemma_two_units(said, batch, asked, u, g, from, (b, x));
    }
    assert forall|b: int, x: int|
        0 <= b < n && 0 <= x < n && b != x implies #[trigger] said.writes[b] != (
    #[trigger] said.reads[x]).from by {
        lemma_two_units(said, batch, asked, u, g, from, (b, x));
    }
    reveal(units_owned);
}

} // verus!
