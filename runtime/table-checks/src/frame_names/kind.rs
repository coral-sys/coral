//! Which of the two names maps a plan's records need: the plan verifier's reading of the plan's own
//! keys (`request_plans`), and the batched requests that a record of such a plan has
//! (`record_batch_of`).
#[cfg(verus_keep_ghost)]
use super::last_step::{OneRequestInvocation, InvocationBatch};
#[cfg(verus_keep_ghost)]
use super::BatchedRequest;
use coral_plan_ir::data::{AssertData, PlanData};
pub use coral_plan_dataflow::request_plans::{does_compute, runs_last_step};
#[cfg(verus_keep_ghost)]
pub use coral_plan_dataflow::request_plans::{
    by_request, computes, plan_keeps_state_by_request, has_group, has_slot, in_group, index_item,
    index_zero, is_target, is_state_kept_by_request, lemma_back_group, of_one_step, one_group,
    only_steps, slot_back, stored,
};
use vstd::prelude::*;

verus! {

/// What the invocations of a plan do.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum InvocationKind {
    /// Record 0, which runs the load step.
    Load,
    /// It writes a table and runs no step.
    Update,
    /// It runs kernels and no step: no value of the graph is said of what they leave
    /// (`coral_plan_dataflow::proposals`).
    Proposes,
    /// It copies values that older steps of one request left, and runs no step. It names that
    /// request's steps, like a record with one batched request that runs none (`naming_kind`).
    Copies,
    /// It runs steps that each compute the value of an auxiliary input of requests
    /// (`links::aux_inputs`), and no step of a request. It has no pages, hands nothing to a client,
    /// and leaves each value in a unit of the store of kept values. Each of its steps is a batch
    /// token of its own.
    TakesValue,
    /// It runs steps of several requests, one step a batch token.
    Tokens,
    /// It takes in all of one request's input.
    TakesInput,
    /// It runs one step of one request, after its input.
    RunsStep,
}

/// The fact is about a value of a batched request: the group of its key is not a constant, but
/// follows the batch index.
// verus-lint: allow(no-new-open-spec): one case of an enum and the form of a key
pub open spec fn of_batched_request(a: AssertData) -> bool {
    a matches AssertData::Stores { target, .. } && !one_group(target)
}

/// **The plan's records name values of their batched requests**, at their start or end. A plan that
/// computes nothing and has such a fact copies values that older steps left. The update of a table
/// has no such fact.
#[verifier::opaque]
pub open spec fn names_batched_requests(p: PlanData) -> bool {
    ||| exists|x: int| 0 <= x < p.entry@.len() && of_batched_request(#[trigger] p.entry@[x])
    ||| exists|x: int| 0 <= x < p.exit@.len() && of_batched_request(#[trigger] p.exit@[x])
}

/// Some fact of the list is `of_batched_request`.
fn some_of_batched_request(facts: &[AssertData]) -> (r: bool)
    ensures
        r == exists|x: int| 0 <= x < facts@.len() && of_batched_request(#[trigger] facts@[x]),
{
    let mut x: usize = 0;
    while x < facts.len()
        invariant
            x <= facts@.len(),
            forall|y: int| 0 <= y < x ==> !of_batched_request(#[trigger] facts@[y]),
        decreases facts@.len() - x,
    {
        if let AssertData::Stores { target, .. } = &facts[x] {
            if !(target.group.linear.terms.is_empty() && target.group.linear.stride_terms.is_empty()
                && target.group.words.is_empty()) {
                assert(of_batched_request(facts@[x as int]));
                return true;
            }
        }
        x += 1;
    }
    false
}

/// `names_batched_requests`, decided.
pub fn names_batched_requests_x(p: &PlanData) -> (r: bool)
    ensures
        r == names_batched_requests(*p),
{
    proof {
        reveal(names_batched_requests);
    }
    some_of_batched_request(p.entry.as_slice()) || some_of_batched_request(p.exit.as_slice())
}

/// The records of such a plan run no step of a request.
// verus-lint: allow(no-new-open-spec): four cases of the kind, which verified startup and the session read as stated
pub open spec fn kind_stepless(k: InvocationKind) -> bool {
    k is Load || k is Update || k is Proposes || k is Copies
}

/// `kind_stepless`, decided.
pub fn stepless(k: InvocationKind) -> (r: bool)
    ensures
        r == kind_stepless(k),
{
    matches!(k, InvocationKind::Load | InvocationKind::Update | InvocationKind::Proposes | InvocationKind::Copies)
}

/// What a kind of record does with batched requests: all that a submission reads of a plan's kind.
pub ghost struct KindBehavior {
    /// Its batched requests are of clients' requests: a caller sends them.
    pub asked: bool,
}

/// The behavior of each kind, by one match over all kinds.
// verus-lint: allow(no-new-open-spec): the one table of the kinds, which a submission reads as stated
pub open spec fn kind_behavior(k: InvocationKind) -> KindBehavior {
    KindBehavior {
        asked: match k {
            InvocationKind::Tokens | InvocationKind::TakesInput | InvocationKind::RunsStep => true,
            InvocationKind::Load
            | InvocationKind::Update
            | InvocationKind::Proposes
            | InvocationKind::Copies
            | InvocationKind::TakesValue => false,
        },
    }
}

/// **No record of such a plan has a batched request of a client's request.** So no batch that a
/// caller sends goes out by it.
// verus-lint: allow(no-new-open-spec): one field of the kind's behavior, which a submission reads as stated
pub open spec fn kind_has_no_batched_request(k: InvocationKind) -> bool {
    !kind_behavior(k).asked
}

/// `kind_has_no_batched_request`, decided.
pub fn has_no_batched_request(k: InvocationKind) -> (r: bool)
    ensures
        r == kind_has_no_batched_request(k),
{
    stepless(k) || matches!(k, InvocationKind::TakesValue)
}

/// **The kind whose keys a record of kind `k` names**: its own, except that a copy names steps as a
/// record of batch tokens does, with one batched request that runs none.
// verus-lint: allow(no-new-open-spec): one case of the kind, which the names of a record read
pub open spec fn naming_kind(k: InvocationKind) -> InvocationKind {
    if k is Copies {
        InvocationKind::Tokens
    } else {
        k
    }
}

/// `naming_kind`, computed.
pub fn naming_kind_x(k: InvocationKind) -> (r: InvocationKind)
    ensures
        r == naming_kind(k),
{
    match k {
        InvocationKind::Copies => InvocationKind::Tokens,
        _ => k,
    }
}

/// The batched requests that a record of plan `p` has: `b` if the plan runs batch tokens, `r` if it
/// takes in one request's input or runs one step of it. The names of the record are those of these
/// batched requests, whatever the plan is for.
// verus-lint: allow(no-new-open-spec): the submission takes the record's names and steps from it
pub open spec fn record_batch_of(
    p: PlanData,
    b: Seq<BatchedRequest>,
    r: OneRequestInvocation,
) -> InvocationBatch {
    if by_request(p) {
        InvocationBatch::Last(r)
    } else {
        InvocationBatch::Tokens(b)
    }
}

} // verus!
