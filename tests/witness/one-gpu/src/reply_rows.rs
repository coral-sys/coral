//! **The outputs of a record, row by row, say all that one list of them says** (`lemma_one_list`).
//! `submit_plan` gives each row's outputs with the row. A caller that wants them in one list puts
//! the rows' lists one after the other (`outputs_to`, on the wire `AcceptedInvocation::reads`).
//! That list is at most as long as the record has rows, and its entry `i` is the record's output
//! `i`.
#[cfg(verus_keep_ghost)]
use super::linked::{OneLinked, OneRule};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::PageReusePolicy;
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::{
    names::{
        gives_right, reads_before, reads_in_turn, AddedSteps, NamedBatchedRequest, InputSource,
        PendingOutputName, SentInvocation,
    },
    ExecutionState,
};
#[cfg(verus_keep_ghost)]
use coral_kernel_host::fill::FillKernel;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::{backend::Backend, checkpoint::CheckpointFormat};
use vstd::prelude::*;

verus! {

/// The outputs of the first `n` rows, one after the other.
pub open spec fn outputs_to(added_steps: Seq<AddedSteps>, n: int) -> Seq<PendingOutputName>
    decreases n,
{
    if n <= 0 {
        Seq::empty()
    } else {
        outputs_to(added_steps, n - 1) + added_steps[n - 1].reads@
    }
}

/// `l` is the outputs of invocation `invocation`, at most `most` of them, each under its place in
/// the list.
pub open spec fn one_list(l: Seq<PendingOutputName>, most: int, session: u64, record: u64) -> bool {
    l.len() <= most && forall|i: int|
        0 <= i < l.len() ==> (#[trigger] l[i]) == (PendingOutputName {
            session,
            record,
            index: i as u64,
        })
}

/// The outputs of the first `n` rows are so, where no row gives more than one.
proof fn lemma_list_to(added_steps: Seq<AddedSteps>, n: int, session: u64, record: u64)
    requires
        0 <= n <= added_steps.len(),
        reads_in_turn(added_steps, session, record),
        forall|i: int| 0 <= i < added_steps.len() ==> (#[trigger] added_steps[i]).reads@.len() <= 1,
    ensures
        outputs_to(added_steps, n).len() == reads_before(added_steps, n),
        one_list(outputs_to(added_steps, n), n, session, record),
    decreases n,
{
    reveal_with_fuel(reads_before, 2);
    if n > 0 {
        lemma_list_to(added_steps, n - 1, session, record);
        let (a, r) = (outputs_to(added_steps, n - 1), added_steps[n - 1].reads@);
        assert(outputs_to(added_steps, n) == a + r);
        assert forall|i: int| 0 <= i < (a + r).len() implies (#[trigger] (a + r)[i]) == (
        PendingOutputName { session, record, index: i as u64 }) by {
            if i < a.len() {
                assert((a + r)[i] == a[i]);
            } else {
                reveal(reads_in_turn);
                assert((a + r)[i] == added_steps[n - 1].reads@[i - a.len()]);
            }
        }
    }
}

/// **What `submit_plan` promises of the rows gives the promise of one list**, where each fed row
/// takes in one token and no draft token: at most one output for each row, and output `i` under the
/// number `i`.
pub proof fn lemma_one_list<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend, W>(
    old: ExecutionState<'a, P, OneLinked, OneRule, F, B, FillKernel, W>,
    new: ExecutionState<'a, P, OneLinked, OneRule, F, B, FillKernel, W>,
    plan: u32,
    requests: Seq<NamedBatchedRequest>,
    x: SentInvocation,
)
    requires
        new.submit_plan_right(&old, plan, requests, Ok(x)),
        forall|i: int|
            0 <= i < requests.len() ==> ((#[trigger] requests[i]).take matches InputSource::Fed {
                lo,
                hi,
                ..
            } ==> hi - lo == 1 && requests[i].proposed_tokens@.len() == 0),
    ensures
        one_list(
            outputs_to(x.steps@, x.steps@.len() as int),
            requests.len() as int,
            new.number(),
            x.invocation.0,
        ),
{
    reveal(ExecutionState::submit_plan_right);
    assert forall|i: int| 0 <= i < x.steps@.len() implies (#[trigger] x.steps@[i]).reads@.len()
        <= 1 by {
        assert(gives_right(requests[i], x.steps@[i].reads@.len() as int));
    }
    lemma_list_to(x.steps@, x.steps@.len() as int, new.number(), x.invocation.0);
}

} // verus!
