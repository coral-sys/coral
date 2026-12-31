//! **Which outbox the record that a session just submitted has**, for an example that looked at the
//! free ones: from what `submit_plan` promises (`lemma_went_out`), its event's outbox is a whole
//! home and apart from every free one (`lemma_last_outbox`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::*;
use crate::execution_state::names::{NamedBatchedRequest, SentInvocation};
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_execution::session::path::groups::lemma_state,
    coral_runtime_execution::session::path::outbox_held::{
        apart_from_free, lemma_outbox_held, whole_allocation_range,
    },
};

verus! {

/// **A session that submitted a record goes on, and the record is on its way.**
pub proof fn lemma_went_out<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    new: ExecutionState<'a, P, L, R, F, B, K, W>,
    old: ExecutionState<'a, P, L, R, F, B, K, W>,
    plan: u32,
    requests: Seq<NamedBatchedRequest>,
    x: SentInvocation,
)
    requires
        new.submit_plan_right(&old, plan, requests, Ok(x)),
    ensures
        new.holds() && !parts_of(new).stopped && parts_of(new).path.in_flight.len() > 0,
{
    reveal(ExecutionState::submit_plan_right);
}

impl<O: OpList, R: StepRule<O>, P: PageReusePolicy, B: Backend, K: HostKernel<B>, W> ExecutionParts<
    O,
    R,
    P,
    B,
    K,
    W,
> {
    /// Every record on the list was submitted whole.
    pub proof fn lemma_next_all(self)
        requires
            self.holds() && !self.stopped,
        ensures
            self.path.next == self.path.lists.0.len(),
    {
        self.lemma_state_seen();
        lemma_state(self.path, self.startup.d);
    }
}

/// **The outbox that event `i` of the last record writes**, while the record is on its way.
pub proof fn lemma_last_outbox<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, i: int) -> (e: int)
    requires
        s.holds() && !parts_of(s).stopped && parts_of(s).path.in_flight.len() > 0,
        ({
            let p = parts_of(s).path;
            0 < p.next && 0 <= i < p.lists.0[p.next - 1].ws.len() && p.lists.0[p.next
                - 1].ws[i].work is Read
        }),
    ensures
        ({
            let (x, p) = (parts_of(s), parts_of(s).path);
            let r = p.lists.0[p.next - 1].ws[i].work->Read_dst;
            whole_allocation_range(p, x.startup.d, r, e) && apart_from_free(p, r)
        }),
{
    let x = parts_of(s);
    lemma_parts_of(s);
    x.lemma_state_seen();
    s.path.lemma_busy_view();
    lemma_state(x.path, x.startup.d);
    lemma_outbox_held(x.path, x.startup.d, i)
}

} // verus!
