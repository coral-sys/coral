//! **What a live request has kept is one chain of its steps** (`Delivery::lemma_kept`), by the
//! rule's own log of the run.
#[cfg(verus_keep_ghost)]
use super::super::outputs::Outputs;
use super::Delivery;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::StepSchema;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{outputs_kept, steps_kept, StepRule};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::chain_ok;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ReqId, Served};
use vstd::prelude::*;

verus! {

impl<S, W> Delivery<S, W> {
    /// The steps that live request `q` kept, with their outputs, are one chain in `w`, which is not
    /// empty once the request has an entry. This is for a rule whose steps are fed their tokens.
    pub proof fn lemma_kept<O: OpList, R: StepRule<O, ReqState = S>>(
        &self,
        open: &Outputs,
        rule: &R,
        g: StepSchema,
        w: Served,
        q: ReqId,
    )
        requires
            self.inv(open, rule, g, w),
            self.emitter().request_is_served(q),
            R::links(rule.words()).fed,
        ensures
            chain_ok(
                w,
                R::links(rule.words()),
                rule.valid_set(),
                q,
                steps_kept(self.history(), q),
                outputs_kept(self.history(), q),
            ),
            forall|i: int|
                0 <= i < self.history().len() && (#[trigger] self.history()[i]).req == q
                    ==> w.m.contains_key(q) && steps_kept(self.history(), q).len() > 0,
    {
        self.emitter().lemma_goes_on(rule, q);
        rule.lemma_kept_chain(w, self.history(), q);
    }
}

} // verus!
