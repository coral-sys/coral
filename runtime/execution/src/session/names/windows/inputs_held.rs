//! **Every input of an instantiated value of the record is instantiated** (`lemma_inputs_held`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
use super::*;
use vstd::prelude::*;

verus! {

// --------------------------------------------------------------- The inputs of instantiated values
/// The `k`-th step before `s`, on an edge other than the load edge, has a stage that the rule
/// allows there.
proof fn lemma_stage_back(step_graph: StepGraph, l: LinksV, s: StepId, e: EdgeId, k: nat)
    requires
        steps_follow(step_graph, l),
        s.0 < step_graph.steps.len(),
        e != l.load_edge,
    ensures
        ancestor(step_graph, s, e, k) matches Some(p) ==> p.0 < step_graph.steps.len()
            && stages_back(l, step_graph.steps[s.0 as int].stage, e, k).contains(
            step_graph.steps[p.0 as int].stage,
        ),
    decreases k,
{
    reveal_with_fuel(stages_back, 2);
    if k > 0 {
        lemma_stage_back(step_graph, l, s, e, (k - 1) as nat);
        reveal(steps_follow);
        if let Some(t) = ancestor(step_graph, s, e, (k - 1) as nat) {
            assert(parent(step_graph, t, e) == ancestor(step_graph, s, e, k));
        }
    }
}

/// What a value reads at a step before `from` is in the stage of that step, and the graph has that
/// stage. `from` is the value's own step or, if the window includes its group, the last step of the
/// group, which has the same stage.
proof fn lemma_earlier_read_held(
    g: OperatorGraph,
    step_graph: StepGraph,
    l: LinksV,
    id: ValueId,
    i: int,
    from: StepId,
    at: (StepId, nat),
)
    requires
        links_ok(g, l) && windows_held(g, l),
        steps_follow(step_graph, l),
        instantiated(g, step_graph, id),
        0 <= i < g.nodes[id.node].inputs.len(),
        reaches_back(g.nodes[id.node].inputs[i].window, at.1),
        from.0 < step_graph.steps.len() && step_graph.steps[from.0 as int].stage
            == step_graph.steps[id.step.0 as int].stage,
        ancestor(step_graph, from, g.nodes[id.node].inputs[i].window.edge, at.1) == Some(at.0),
    ensures
        at.0.0 < step_graph.steps.len(),
        holds(g, step_graph.steps[at.0.0 as int].stage, g.nodes[id.node].inputs[i].source),
{
    let gi = g.nodes[id.node].inputs[i];
    let e = gi.window.edge;
    let here = step_graph.steps[id.step.0 as int].stage;
    assert(load_input_ok(
        gi,
        l,
        g.stages[l.load_stage].contains(id.node),
        g.stages[l.load_stage].contains(gi.source),
    ) && g.stages.contains_key(l.load_stage)) by {
        reveal(links_ok);
        reveal(weights_loaded);
        reveal(load_stage_ok);
    }
    assert(here != l.load_stage);
    if e == l.load_edge {
        assert(at.1 == 1);
        reveal_with_fuel(ancestor, 2);
        reveal(steps_follow);
        assert(parent(step_graph, from, e) == Some(at.0));
    } else {
        lemma_stage_back(step_graph, l, from, e, at.1);
        assert(rule_stage(l, here)) by {
            reveal(steps_follow);
            // A step that computes a value reads only the load step.
            if value_stage(l, here) {
                value_ports_proof::lemma_value_reads_load(g, l, here, id.node, i, at.1);
            }
        }
        reveal(windows_held);
        assert(g.stages[here].contains(id.node));
        assert(window_held(g, l, here, g.nodes[id.node].inputs[i]));
        reveal(window_held);
    }
}

/// **One member of one input**: what an instantiated value reads is instantiated, if its step is
/// not padding.
proof fn lemma_input_held(
    g: OperatorGraph,
    step_graph: StepGraph,
    l: LinksV,
    id: ValueId,
    i: int,
    j: int,
)
    requires
        links_ok(g, l) && operator_graph_shape_ok(g) && windows_held(g, l),
        steps_follow(step_graph, l),
        instantiated(g, step_graph, id) && !is_pad(g, step_graph, id.step),
        0 <= i < input_ids(g, step_graph, id).len(),
        0 <= j < input_ids(g, step_graph, id)[i].len(),
    ensures
        instantiated(g, step_graph, input_ids(g, step_graph, id)[i][j]),
{
    let gi = g.nodes[id.node].inputs[i];
    let ws = window_steps(step_graph, id.step, gi.window);
    assert(input_ids(g, step_graph, id)[i][j] == ValueId { step: ws[j], node: gi.source });
    let k = lemma_member(step_graph, id.step, gi.window, j);
    let from = if holds_group(step_graph, gi.window) {
        group_end(step_graph, id.step)
    } else {
        id.step
    };
    let here = step_graph.steps[id.step.0 as int].stage;
    assert(from.0 < step_graph.steps.len() && step_graph.steps[from.0 as int].stage == here) by {
        reveal(group_whole);
        reveal(steps_follow);
        assert(step_graph.steps[id.step.0 as int].stage == here);
    }
    if k == 0 {
        reveal_with_fuel(ancestor, 1);
        assert(ws[j] == from);
        assert(gi.window.lo == 0) by {
            assert(window_wf(gi.window));
        }
        assert(g.stages[here].contains(id.node));
        assert(g.stages[here].contains(gi.source));
    } else {
        lemma_earlier_read_held(g, step_graph, l, id, i, from, (ws[j], k));
    }
    assert(g.nodes.contains_key(gi.source));
}

/// **For a record**: every input of a value instantiated at one of the record's steps is itself
/// instantiated. That no step of the record is padding is a premise, which `join` proves: the graph
/// has no padding stage (`padding.pad` is `None`, `verified`), so no step of the run is padding.
pub(crate) proof fn lemma_inputs_held(w: EvaluationContext, l: LinksV, st: PlanInvocation)
    requires
        links_ok(w.operator_graph, l) && operator_graph_shape_ok(w.operator_graph) && windows_held(
            w.operator_graph,
            l,
        ),
        steps_follow(w.step_graph, l),
        forall|s: StepId| #[trigger]
            st.steps.contains(s) ==> !is_pad(w.operator_graph, w.step_graph, s),
    ensures
        forall|id: ValueId, i: int, j: int|
            #![trigger instantiated(w.operator_graph, w.step_graph, id), input_ids(w.operator_graph, w.step_graph, id)[i][j]]
            instantiated(w.operator_graph, w.step_graph, id) && st.steps.contains(id.step) && 0 <= i
                < input_ids(w.operator_graph, w.step_graph, id).len() && 0 <= j < input_ids(
                w.operator_graph,
                w.step_graph,
                id,
            )[i].len() ==> instantiated(
                w.operator_graph,
                w.step_graph,
                input_ids(w.operator_graph, w.step_graph, id)[i][j],
            ),
{
    assert forall|id: ValueId, i: int, j: int|
        #![trigger instantiated(w.operator_graph, w.step_graph, id), input_ids(w.operator_graph, w.step_graph, id)[i][j]]
        instantiated(w.operator_graph, w.step_graph, id) && st.steps.contains(id.step) && 0 <= i
            < input_ids(w.operator_graph, w.step_graph, id).len() && 0 <= j < input_ids(
            w.operator_graph,
            w.step_graph,
            id,
        )[i].len() implies instantiated(
        w.operator_graph,
        w.step_graph,
        input_ids(w.operator_graph, w.step_graph, id)[i][j],
    ) by {
        lemma_input_held(w.operator_graph, w.step_graph, l, id, i, j);
    }
}

} // verus!
