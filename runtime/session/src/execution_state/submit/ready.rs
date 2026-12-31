//! **What a submission has in hand between its steps**: what was looked up of its rows before
//! anything changed ([`Looked`]), with what the session says of it, and the checked record that may
//! go out ([`ReadyInvocation`]).
use super::super::*;
use super::block::Judged;
use super::checks::BufferPartEntry;
use super::parts::*;
use coral_runtime_execution::session::control::rows::InvocationPart;
use coral_runtime_execution::session::control::writes::ResolvedBatchedRequests;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::writes::links_of;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{table_order, writes::ready};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::early::feed_checked;
use coral_runtime_table_checks::staged_facts::record_group::CheckedStepInvocations;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::keeps_none;
use vstd::prelude::*;

verus! {

/// **What was looked up of a submission's batched requests before anything changes.** Every check
/// of them that can refuse has passed.
pub(in crate::execution_state) struct Looked {
    /// The rows' numbers and cells.
    pub(in crate::execution_state) x: ResolvedBatchedRequests,
    /// How each row ends.
    pub(in crate::execution_state) ends: Vec<BatchedRequestEnds>,
    /// The request slot of a record of one request.
    pub(in crate::execution_state) one: Option<BufferPartEntry>,
}

/// **An invocation that may go out**, as `send` gets it. Everything that can refuse has passed.
pub(in crate::execution_state) struct ReadyInvocation<'s, 't> {
    /// Its plan.
    pub(in crate::execution_state) plan: usize,
    /// Its rows.
    pub(in crate::execution_state) parts: &'s [InvocationPart<'t>],
    /// Their numbers and cells.
    pub(in crate::execution_state) x: &'s ResolvedBatchedRequests,
    /// How each row ends.
    pub(in crate::execution_state) ends: &'s [BatchedRequestEnds],
    /// The checked block.
    pub(in crate::execution_state) c: CheckedStepInvocations,
    /// The steps whose outputs it leaves on the GPU for the next record, if its plan writes them.
    pub(in crate::execution_state) left: Option<Vec<usize>>,
    /// The request slot of a record of one request.
    pub(in crate::execution_state) one: Option<BufferPartEntry>,
    /// What the block was made for.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only proofs read it"))]
    pub(in crate::execution_state) judged: Ghost<Judged>,
}

/// **The batched requests of a record on its way**, as its links and its notes read them. The
/// checked block was handed over at the launch.
#[derive(Clone, Copy)]
pub(in crate::execution_state) struct SentBatchedRequests<'s, 't> {
    /// Its rows.
    pub(in crate::execution_state) parts: &'s [InvocationPart<'t>],
    /// Their numbers and cells.
    pub(in crate::execution_state) x: &'s ResolvedBatchedRequests,
    /// How each row ends.
    pub(in crate::execution_state) ends: &'s [BatchedRequestEnds],
}

/// The request slot, lent.
pub(in crate::execution_state) open spec fn as_lent(one: Option<BufferPartEntry>) -> Option<
    &'static BufferPartEntry,
> {
    match one {
        Some(s) => Some(&s),
        None => None,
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
    /// **`v` is what the session says of the rows `parts` for plan `plan`**, one clause a check.
    #[verifier::opaque]
    pub(in crate::execution_state) open(in crate::execution_state) spec fn looked_right(
        &self,
        plan: usize,
        parts: Seq<InvocationPart<'_>>,
        v: Looked,
    ) -> bool {
        let (h, p) = (self.handle, self.path.view());
        let po = p.opened.0.spec_plans()[plan as int];
        &&& self.fault is None && plan < p.opened.0.spec_plans().len() && parts.len() > 0 && ready(
            h,
            parts,
            v.x,
        ) && table_order(parts) && v.ends@.len() == parts.len()
        &&& forall|i: int|
            0 <= i < parts.len() ==> feed_checked(h, (#[trigger] parts[i]).link, self.reads.ready())
        &&& forall|i: int|
            0 <= i < parts.len() ==> super::parts::stages_match_link(
                h.steps(),
                (#[trigger] parts[i]).link,
                self.links(),
                v.ends@[i],
            )
        &&& super::later::newest_batched_requests(self.resumptions(), parts, v.x.requests@)
            && Self::buffer_part_matches_kind(po.spec_plan_invocation_kind(), as_lent(v.one))
        &&& v.one matches Some(s) ==> parts.len() == 1 && self.buffer_part_right(
            parts[0].link,
            v.x.requests@[0].steps.req,
            s.entry.takes_input,
            s,
        )
        &&& po.spec_plan_invocation_kind() is Tokens ==> super::parts::stages_in_plan(
            p.opened.1.keys.plans@[plan as int].stages@,
            h.steps(),
            links_of(parts),
        )
        // A record without a state touches no store, and its plan has none.
        &&& v.x.request_slots.without_state ==> keeps_none(self.own.keeps(plan as int))
        &&& po.spec_plan_host_reads().len() == 0 ==> forall|i: int|
            0 <= i < v.ends@.len() ==> (#[trigger] v.ends@[i]).gives.count == 0
    }
}

} // verus!
