//! **The structure of a run of a session's parts** (`ExecutionParts::lemma_session_runs`,
//! `lemma_reads_waited`): its logs, steps, records and opened plans are the session's, and each
//! host read waited for its plan's readback. This follows from the path's invariant, the engine's
//! clause about its steps (`engine_right`), and what verified startup fixed. Nothing is said of
//! what the run took in or computed.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, dead_code, reason = "proofs: plain cargo strips them")
)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    log_order_facts::log_order_facts,
    path::groups::{lemma_path, lemma_state, path_state},
    producer::lemma_holds_run_intro,
    session_run::{lemma_opened_here_of, lemma_session_runs_intro, session_runs},
    step_records::steps_in_turn,
};
#[cfg(verus_keep_ghost)]
use crate::{
    execution_state::proved::path::lemma_path_of_run,
    execution_state::proved::replays::lemma_path_reads,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::between::lemma_runs_on;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::copies_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::verified;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{lemma_step_graph_links, lemma_link_kinds};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::steps_lone;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;

verus! {

impl<O: OpList, R: StepRule<O>, P: PageReusePolicy, B: Backend, K: HostKernel<B>, W> ExecutionParts<
    O,
    R,
    P,
    B,
    K,
    W,
> {
    /// The run has as many steps as its records run.
    pub proof fn lemma_steps_there(self, w: Served)
        requires
            self.engine_right() && self.is_run(w),
        ensures
            w.r.step_graph.steps.len() == steps_count(self.path.lists.2),
    {
        reveal(clauses::engine_right);
        lemma_steps_count(self.path.lists.2);
    }

    /// **Under a rule with no kind of auxiliary input each step of the run is computed alone.**
    pub proof fn lemma_steps_lone(self, w: Served)
        requires
            self.engine_right() && self.is_run(w),
            R::links(self.startup.rule.words()).aux_input_kinds.len() == 0,
        ensures
            steps_lone(w.r.step_graph),
    {
        let (h, d) = (self.handle.steps(), w.r.step_graph);
        reveal(clauses::engine_right);
        self.handle.lemma_steps();
        lemma_step_graph_links(R::links(self.startup.rule.words()));
        lemma_link_kinds(h.schema());
        h.lemma_steps_alone();
        reveal(steps_lone);
        assert forall|i: int| 0 <= i < d.steps.len() implies (#[trigger] d.steps[i]).last == StepId(
            i as nat,
        ) by {
            assert(d.steps[i] == h.step_graph().steps[i]);
        }
    }

    /// **A run of these parts has the session's structure.**
    pub proof fn lemma_session_runs(self, w: Served)
        requires
            path_state(self.path, w.d) && self.engine_right() && self.is_run(w),
            // The plans were opened with this session's meaning, and with the rule's links and the
            // shape of its input rows.
            self.path.opened.1.policy_env == self.startup.pe && self.path.opened.1.leaves.0
                == R::links(self.startup.rule.words()),
            (self.path.opened.1.leaves.1)(R::links(self.startup.rule.words()).input_node)
                == self.startup.row_shape,
            // The first record is the load, and the records run the steps in turn.
            w.r.invocations.len() > 0 ==> w.r.invocations[0].plan == self.startup.plan,
            steps_in_turn(w.r),
        ensures
            session_runs(self.producer_session_parts(), self.startup.pe, w.d, w.r),
    {
        let (p, d, r, h) = (self.path, w.d, w.r, self.producer_session_parts());
        lemma_path_of_run(p, d, r);
        lemma_path(p, d, r);
        lemma_state(p, d);
        lemma_runs_on(p.sides, d);
        reveal(clauses::engine_right);
        self.handle.lemma_steps();
        assert(r.step_graph.steps.is_prefix_of(self.handle.steps().step_graph().steps)
            && r.step_graph.steps.len() == self.ran() && r.step_graph.group
            == self.handle.steps().step_graph().group);
        lemma_holds_run_intro(&p.sides, &self.handle.steps(), d, r);
        lemma_opened_here_of(h, self.startup.pe, d);
        lemma_session_runs_intro(h, self.startup.pe, d, r);
    }

    /// **Each host read of a run of these parts waited for its plan's readback.**
    pub proof fn lemma_reads_waited(self, w: Served)
        requires
            path_state(self.path, w.d),
            session_runs(self.producer_session_parts(), self.startup.pe, w.d, w.r),
            input_bounds_ok(self.path.opened.1.raw) && copies_ok(self.path.opened.1.raw)
                && verified(w.d, self.startup.pe),
        ensures
            log_order_facts(self.producer_session_parts(), w.r),
    {
        lemma_path_reads(self.path, self.producer_session_parts(), self.startup.pe, w.d, w.r);
    }
}

} // verus!
