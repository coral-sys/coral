//! **What a record in flight says of the request slots** (`flight_matches_record`): entry `i` of
//! its list ran the steps of the request that has that request slot, and the record's tokens from
//! `out` on are the outputs of those steps. So a token is given to the request that the record ran
//! for, whatever became of the batch since: a request that ended meanwhile gave up its batch index,
//! and the last one moved there.
//!
//! The list is written at the launch (`CheckedExecution::go`). A batched request that sat out has
//! no entry.
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::SubmittedAs;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::emit::output_place;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::batch::{Batch, BatchEntry};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_picks::{output_count_before, gives, output_step};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::request_slots::flights::LaunchedBatchedRequest;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::request_slots::flights::{in_turn, outputs_of_first};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
use vstd::prelude::*;

verus! {

/// **The entry `w` ran steps of the request whose steps are `chain`**, as the record's batch `b`
/// has them.
#[verifier::opaque]
pub(super) open spec fn entry_matches_batch(
    b: Batch,
    w: LaunchedBatchedRequest,
    chain: Seq<StepId>,
) -> bool {
    let e = b.requests@[w.batch_index as int];
    &&& w.batch_index < b.requests@.len() && 1 <= w.steps
    &&& e.old == w.old && e.count == w.steps && e.emit_count() == w.gives && output_count_before(
        b,
        w.batch_index as int,
    ) == w.out
    &&& w.old + w.steps <= chain.len() && e.chain@ == chain.take(w.old + w.steps)
}

/// A batched request that is in no entry of `requests` ran nothing and gives nothing.
#[verifier::opaque]
pub(super) open spec fn others_idle(b: Batch, requests: Seq<LaunchedBatchedRequest>) -> bool {
    forall|s: int|
        0 <= s < b.requests@.len() ==> (#[trigger] b.requests@[s]).count == 0
            && b.requests@[s].emit_count() == 0 || has_entry_for_index(requests, s)
}

/// An entry of `requests` is of the record's batch index `s`.
pub(super) open spec fn has_entry_for_index(requests: Seq<LaunchedBatchedRequest>, s: int) -> bool {
    exists|i: int| 0 <= i < requests.len() && (#[trigger] requests[i]).batch_index == s
}

/// **A record that was submitted as `kind` ran exactly the entries `requests`**, each for the
/// request whose steps `chain` names for its request slot.
pub(super) open spec fn flight_matches_record(
    kind: SubmittedAs,
    requests: Seq<LaunchedBatchedRequest>,
    chain: spec_fn(int) -> Seq<StepId>,
) -> bool {
    kind matches SubmittedAs::Tokens(b) && others_idle(b, requests) && forall|i: int|
        0 <= i < requests.len() ==> entry_matches_batch(
            b,
            #[trigger] requests[i],
            chain(requests[i].request_slot as int),
        )
}

/// **What the request slots do later keeps it true**: a request's steps only grow.
pub(super) proof fn lemma_flight_later(
    kind: SubmittedAs,
    requests: Seq<LaunchedBatchedRequest>,
    a: spec_fn(int) -> Seq<StepId>,
    b: spec_fn(int) -> Seq<StepId>,
)
    requires
        flight_matches_record(kind, requests, a),
        forall|i: int|
            0 <= i < requests.len() ==> a(
                (#[trigger] requests[i]).request_slot as int,
            ).is_prefix_of(b(requests[i].request_slot as int)),
    ensures
        flight_matches_record(kind, requests, b),
{
    reveal(entry_matches_batch);
    assert forall|i: int| 0 <= i < requests.len() implies entry_matches_batch(
        kind->Tokens_0,
        #[trigger] requests[i],
        b(requests[i].request_slot as int),
    ) by {
        let (w, x, y) = (
            requests[i],
            a(requests[i].request_slot as int),
            b(requests[i].request_slot as int),
        );
        assert(entry_matches_batch(kind->Tokens_0, w, x));
        assert(x.take(w.old + w.steps) =~= y.take(w.old + w.steps));
    }
}

/// **Whose token it is.** Token `j` of the entry `w` is output `w.out + j` of the record, and it is
/// the output of one of the request's own steps.
pub(super) proof fn lemma_token_of(b: Batch, w: LaunchedBatchedRequest, chain: Seq<StepId>, j: int)
    requires
        b.wf() && entry_matches_batch(b, w, chain) && 0 <= j < w.gives,
    ensures
        output_place(SubmittedAs::Tokens(b), w.out + j, output_step(b, w.batch_index as int, j)),
        chain.contains(output_step(b, w.batch_index as int, j)),
{
    reveal(entry_matches_batch);
    let (s, e) = (w.batch_index as int, b.requests@[w.batch_index as int]);
    assert(gives(b, s, j) && output_count_before(b, s) + j == w.out + j);
    let (kind, i, step) = (SubmittedAs::Tokens(b), w.out + j, output_step(b, s, j));
    assert(gives(kind->Tokens_0, s, j) && output_count_before(b, s) + j == i && step == output_step(
        b,
        s,
        j,
    ));
    assert(output_place(kind, i, step));
    b.lemma_given(s);
    b.lemma_batch();
    assert(e.outputs_inside()) by {
        reveal(Batch::wf);
        reveal(BatchEntry::wf);
    }
    let k = e.old + e.emit_first() + j;
    assert(b.given(s)[j] == output_step(b, s, j));
    assert(chain[k] == e.chain@[k]);
}

/// The tokens before an entry do not change when one more is written, and the new entry's come
/// after them.
pub(in crate::execution_state) proof fn lemma_one_more(
    a: Seq<LaunchedBatchedRequest>,
    w: LaunchedBatchedRequest,
)
    ensures
        outputs_of_first(a.push(w), a.len() as int + 1) == outputs_of_first(a, a.len() as int)
            + w.gives,
        in_turn(a, 0) && w.out == outputs_of_first(a, a.len() as int) ==> in_turn(a.push(w), 0),
{
    reveal(in_turn);
    assert forall|n: int| 0 <= n <= a.len() implies #[trigger] outputs_of_first(a.push(w), n)
        == outputs_of_first(a, n) by {
        lemma_front_same(a, w, n);
    }
    let (b, m) = (a.push(w), a.len() as int);
    assert(b[m] == w && outputs_of_first(b, m) == outputs_of_first(a, m));
    assert(outputs_of_first(b, m + 1) == outputs_of_first(b, m) + b[m].gives);
}

proof fn lemma_front_same(a: Seq<LaunchedBatchedRequest>, w: LaunchedBatchedRequest, n: int)
    requires
        0 <= n <= a.len(),
    ensures
        outputs_of_first(a.push(w), n) == outputs_of_first(a, n),
    decreases n,
{
    if n > 0 {
        lemma_front_same(a, w, n - 1);
    }
}

} // verus!
