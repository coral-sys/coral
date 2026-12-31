//! **A request that is served has not ended**: no entry of the history ended it.
use super::Emitter;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{ended, StepRule};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::ReqId;
use vstd::prelude::*;

verus! {

impl<S, W> Emitter<S, W> {
    /// A live request's history has no end of it.
    pub proof fn lemma_goes_on<O: OpList, R: StepRule<O, ReqState = S>>(&self, rule: &R, q: ReqId)
        requires
            self.inv(rule),
            self.request_is_served(q),
        ensures
            !ended(self.history(), q),
    {
        reveal(Emitter::inv);
        assert(self.delivery_state_ok(rule, ReqId(q.0), self.live_requests@[q.0]));
    }
}

} // verus!
