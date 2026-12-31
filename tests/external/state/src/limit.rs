//! **Why the ring has a runner of its own**: what a store is told of a request when a session of
//! Coral's asks it for rows (`RequestStore::actions`).
//!
//! It is told the last step that the request has had (`RequestAndLastStep::last`), and
//! `last_steps_match` ties that one step to the batched request's chain. This store reads a step
//! from three places back too. The lemma here says that both facts which `rows` is given of the row
//! hold whatever that older step is. It is about that one call. Whether a store could learn of
//! older steps in another way is not said here.
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::BatchedRequest;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::{last_steps_match, RequestAndLastStep};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
use vstd::prelude::*;

verus! {

/// The same batched request with step `other` three places before the first step that the record
/// runs.
pub open spec fn with_older(request: BatchedRequest, other: StepId) -> BatchedRequest {
    BatchedRequest {
        chain: request.chain.update(request.chain.len() - request.count - 3, other),
        ..request
    }
}

/// **`RequestStore::actions` is told a request's last step alone.** Take any batched request with
/// three steps before its own, and put any other step in the place three back: the row is as well
/// formed as before, and the same `whose` is right for it. So a store cannot conclude from the two
/// which step stands there.
pub proof fn lemma_last_says_nothing_of_older(
    request: BatchedRequest,
    whose: RequestAndLastStep,
    other: StepId,
)
    requires
        request.wf() && request.count > 0 && request.chain.len() >= request.count + 3,
        last_steps_match(seq![request], seq![whose]),
    ensures
        with_older(request, other).wf() && last_steps_match(
            seq![with_older(request, other)],
            seq![whose],
        ),
        with_older(request, other).chain[request.chain.len() - request.count - 3] == other,
{
    reveal(BatchedRequest::wf);
    reveal(last_steps_match);
    let (now, old) = (with_older(request, other), request.chain.len() - request.count);
    assert(seq![request][0] == request && seq![now][0] == now);
    assert(now.chain[old - 1] == request.chain[old - 1]);
    assert forall|i: int| 0 <= i < now.count implies #[trigger] now.chain[now.chain.len()
        - now.count + i] == StepId((now.first + i) as nat) by {
        assert(now.chain[old + i] == request.chain[request.chain.len() - request.count + i]);
    }
}

} // verus!
