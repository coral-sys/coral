//! **What a pass brought back** ([`PassLeft`]). A pass is a record of a plan that only proposes
//! (`coral_plan_dataflow::proposals`). No fact says what its outbox holds, so the only thing said
//! of these bytes here is which record they are of: the session keeps them for such records alone
//! (`clauses::passes_right`).
//!
//! They have a type of their own, and no call that delivers takes one. They can enter the session
//! again only as proposed tokens of a request: there the submission checks the range of each, and
//! the decode rule judges it by the token that the model's own plan gives. So a token that a pass
//! proposed is in no answer unless the rule kept it, and then it is an output of the model's own
//! plan.
use super::names::InvocationId;
use super::*;
#[cfg(verus_keep_ghost)]
use super::clauses::passes_right;
use coral_runtime_plugin::plugin::host::HostReadBytes;

verus! {

/// What a pass left for the host.
pub struct PassLeft {
    record: u64,
    bytes: Vec<u8>,
}

impl PassLeft {
    /// Its record.
    pub closed spec fn of(&self) -> u64 {
        self.record
    }

    /// A copy of the bytes that the host read of invocation `invocation`.
    pub(super) fn read(record: u64, bytes: &HostReadBytes) -> (p: Self)
        requires
            bytes.of().at.step == record,
        ensures
            p.of() == record,
    {
        PassLeft { record, bytes: vstd::slice::slice_to_vec(bytes.as_slice()) }
    }

    /// The bytes, as they lay in the plan's outbox. The plan's builder says which tokens they are
    /// and how wide; no fact of the plan does. They reveal no token of an answer early: a pass is
    /// made from the prompt's tokens, from delivered tokens and from proposed tokens.
    pub fn bytes(&self) -> (b: &[u8]) {
        self.bytes.as_slice()
    }
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> ExecutionState<'a, P, L, R, F, B, K, W> {
    /// `CheckedExecution::proposals`.
    pub(super) fn proposals(&self, invocation: InvocationId) -> (p: Option<&PassLeft>)
        requires
            self.holds(),
        ensures
            self.proposals_right(invocation, p),
    {
        if !self.is_complete(invocation) {
            return None;
        }
        let mut i: usize = 0;
        while i < self.passes.len()
            invariant
                self.holds() && i <= self.passes@.len() && invocation.0 < self.collected(),
            decreases self.passes@.len() - i,
        {
            if self.passes[i].record == invocation.0 {
                proof {
                    reveal(ExecutionState::state_holds);
                    reveal(passes_right);
                    assert(self.passes@[i as int].of() == invocation.0);
                }
                return Some(&self.passes[i]);
            }
            i += 1;
        }
        None
    }
}

} // verus!
