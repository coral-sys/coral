//! **A chain of the run is a request that a record may name** (`lemma_request_named`): a copy out
//! and a copy back say this of the one request that they name (`copies_fit::copied_request_there`,
//! `steps::propose::copy_named`). The request's last step has to be a step of the rule. Every step
//! is one, except the load step, which is step 0, and a step that holds an auxiliary input of a
//! request. A session whose requests have auxiliary inputs copies no request.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::super::clauses::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::kind::lemma_schema_linked;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    control::apart_rows::chain_true,
    names::{
        lemma_batched_requests_lines, batched_requests_in_step_graph, runs_none,
        staged::ends_staged,
    },
};
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{batch::BatchEntry, frame_names::BatchedRequest};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    step_graph_links, schema_links, lemma_step_graph_links, lemma_link_kinds, steps_follow,
};
#[cfg(verus_keep_ghost)]
use coral_plan_units::window_stages::rule_stage;
use coral_spec::model::graph::StepId;
use vstd::prelude::*;

verus! {

/// **The request of the chain `chain`, as a record names it that runs none of its steps**
/// (`Batch::for_copied_request`): its steps are a chain of the run that ends at a step of the rule.
/// `0 < last`: that step is not the load step.
pub(in crate::execution_state) proof fn lemma_request_named<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, chain: Seq<StepId>, batch: Batch)
    requires
        s.state_holds(),
        chain_true(s.handle.steps().step_graph(), s.handle.steps().schema(), chain) && 0
            < chain.last().0 && s.handle.steps().schema().values@.len() == 0,
        batch.wf() && batch.den() == seq![BatchedRequest { chain, first: 0, count: 0, way: None }]
            && batch.held@ == Map::<(nat, nat), StepId>::empty(),
    ensures
        runs_none(batch),
        batched_requests_in_step_graph(
            s.handle.steps().step_graph(),
            s.handle.steps().schema(),
            SubmittedAs::Copies(batch),
        ),
        ends_staged(s.handle.steps().step_graph(), s.links(), SubmittedAs::Copies(batch)),
{
    let (h, lk, d) = (s.handle, s.links(), s.path.startup().served().d());
    let (a, x) = (h.steps(), chain.last());
    batch.lemma_batch();
    assert(batch.requests@.len() == 1 && batch.requests@[0].count == 0) by {
        assert(batch.den()[0].count == 0);
    }
    reveal(runs_none);
    lemma_batched_requests_lines(a.step_graph(), a.schema(), SubmittedAs::Copies(batch));
    assert(h.inv() && schema_links(a.schema()) == step_graph_links(lk) && leaf_ground(d, lk)) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
    }
    h.lemma_schema();
    lemma_schema_linked(a.schema(), d, lk);
    h.lemma_steps();
    a.lemma_steps_follow(lk);
    a.lemma_load(x);
    lemma_step_graph_links(lk);
    // Without a kind of value no stage is one's.
    lemma_link_kinds(a.schema());
    assert(lk.aux_input_kinds.len() == 0);
    assert(batch.requests@[0].emit_count() == 0) by {
        reveal(Batch::wf);
        reveal(BatchEntry::wf);
        assert(batch.requests@[0].wf());
    }
    assert(x.0 < a.step_graph().steps.len() && rule_stage(
        lk,
        a.step_graph().steps[x.0 as int].stage,
    )) by {
        reveal(steps_follow);
        reveal(schema_links);
    }
    reveal(ends_staged);
}

} // verus!
