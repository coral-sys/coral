//! **What the names ask of the run's step graph for groups** (`groups_ground`): it is well formed
//! and its groups follow the input edge, as the lineage has them. Where the rule has no kind of
//! value, every step is computed alone, and verified startup took no plan that is told of groups
//! (`every_plan::plan_serves`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
use super::super::clauses::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::lines::lemma_run_held;
#[cfg(verus_keep_ghost)]
use super::names_sent::lemma_plan_known;
#[cfg(verus_keep_ghost)]
use super::serving_names::{lemma_session_ground, serving_at};
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    names::{edges::session_edges, every_plan::plan_serves, groups_there::groups_ground},
    producer::lemma_holds_run,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_check::InvocationCheckInputs;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    step_graph_links, edge, schema_links, input_edge, lemma_step_graph_links, lemma_link_kinds,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::steps_lone;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{step_graph_wf, StepId};
use vstd::prelude::*;

verus! {

/// **`groups_ground` of record `n`**, whose steps are `of.0`, all of them steps of the run, and
/// whose block was checked, for `of.1`, at the tables of its own plan.
pub(super) proof fn lemma_groups_ground<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    w: Served,
    k: nat,
    ck: Checkpoint<F>,
    n: int,
    of: (Seq<StepId>, InvocationCheckInputs),
)
    requires
        serving_at(s, w, k, ck),
        0 <= n < s.written().lists.2.len(),
        s.written().lists.2[n].plan < s.written().opened.len(),
        of.1.aux_inputs
            == s.written().opened[s.written().lists.2[n].plan as int].spec_table_places().aux_inputs,
        forall|t: int| 0 <= t < of.0.len() ==> (#[trigger] of.0[t]).0 < w.r.step_graph.steps.len(),
    ensures
        groups_ground(w.r.step_graph, s.handle.steps().schema(), of.0, of.1),
{
    let (steps, l, g, d) = (s.handle.steps(), s.links(), s.handle.steps().schema(), w.r.step_graph);
    lemma_session_ground(s, w, k, ck);
    assert(s.state_holds() && s.run_holds(w));
    s.lemma_engine_inv();
    s.handle.lemma_steps();
    assert(steps.inv() && schema_links(g) == step_graph_links(l)) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
    }
    assert(d.steps == steps.step_graph().steps.take(s.ran() as int) && d.group
        == steps.step_graph().group && s.ran() <= steps.step_graph().steps.len()) by {
        reveal(ExecutionState::is_run);
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
    }
    assert(step_graph_wf(d)) by {
        lemma_run_held(s, w);
        lemma_holds_run(&s.session().sides, &s.session().steps, w.d, w.r);
    }
    steps.lemma_group_edge(l);
    steps.lemma_input_edge_at();
    lemma_step_graph_links(l);
    assert(input_edge(g) == Some(schema_links(g).input_edge) && schema_links(g).input_edge == edge(
        g,
        g.input as int,
    )) by {
        reveal(schema_links);
    }
    assert(d.group == session_edges(g).input);
    lemma_link_kinds(g);
    if g.values@.len() == 0 {
        assert(l.aux_input_kinds.len() == 0);
        steps.lemma_steps_alone();
        assert(steps_lone(d)) by {
            reveal(steps_lone);
            assert forall|i: int| 0 <= i < d.steps.len() implies (#[trigger] d.steps[i]).last
                == StepId(i as nat) by {
                assert(d.steps[i] == steps.step_graph().steps[i]);
            }
        }
        // Verified startup took no plan with the tables of groups.
        let (p, q) = (s.path.view(), s.written().lists.2[n].plan as int);
        s.path.lemma_view_opened();
        lemma_plan_known::<B, K>(p.opened.0, p.opened.1, p.host.0, q);
        assert(plan_serves(p.opened.0.spec_plans(), p.opened.1.keys, p.opened.1.leaves.0, q));
    }
    reveal(groups_ground);
}

} // verus!
