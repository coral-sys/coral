//! **What the settled run holds of the auxiliary inputs' values** ([`lemma_values_there`]): the
//! older steps hold what they held, each new step whose line holds a value has its bytes at the
//! leaf of its kind, and no step that holds a value or a client's row is padding.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::super::leaves_given::value_due;
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::requests::{chain_stage_ok, step_graph_row_stage};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{leaves_covered, links_ok, stages_ok};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::{aux_input_kinds_ok, aux_input_node};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::admissible_data;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::pad_stage_ok;
use vstd::prelude::*;

verus! {

/// A stage that takes in a row is not the padding stage: it contains the input node, and padding
/// has no leaf that takes a value from outside.
proof fn lemma_row_no_pad(d: Deployment, l: LinksV, g: StepGraph, s: StepId)
    requires
        leaf_ground(d, l) && chain_stage_ok(g, step_graph_links(l), s),
    ensures
        !is_pad(optimized_graph(d), g, s),
{
    let st = g.steps[s.0 as int].stage;
    lemma_step_graph_links(l);
    reveal(leaf_ground);
    reveal(links_ok);
    reveal(stages_ok);
    reveal(leaves_covered);
    assert(d.reference_graph.stages[st].contains(l.input_node));
    assert(pad_stage_ok(d.reference_graph, st));
    assert(optimized_graph(d).padding == d.reference_graph.padding);
}

/// **The values that new steps hold are at leaves of their own**: at the steps from `n0` up to `n`,
/// exactly the leaves that the lines name (`value_due`), none of them the input node or a leaf of
/// the rule.
pub(super) proof fn lemma_values_apart(
    w2: Served,
    l: LinksV,
    v: LeafValueRules,
    t: LineageLog,
    cx: CodecEnv,
    n0: nat,
    n: nat,
)
    requires
        leaf_ground(w2.d, l) && n <= t.steps.len(),
    ensures
        forall|id: ValueId| #[trigger]
            values_from(t, l, cx, n0, n).contains_key(id) ==> id.node != l.input_node && n0
                <= id.step.0 < n && !leaf_due(w2, l, id) && value_due(l, first_lines(t, n), id),
        forall|id: ValueId|
            n0 <= id.step.0 && #[trigger] value_due(l, first_lines(t, n), id) ==> values_from(
                t,
                l,
                cx,
                n0,
                n,
            ).contains_key(id) && id.node != l.input_node,
{
    reveal(values_from);
    let x = first_lines(t, n);
    assert forall|k: int| 0 <= k < l.aux_input_kinds.len() implies (
    #[trigger] l.aux_input_kinds[k]).leaf != l.input_node by {
        reveal(leaf_ground);
        reveal(links_ok);
        reveal(aux_input_kinds_ok);
    }
    assert forall|s: StepId| s.0 < n implies #[trigger] line(x.steps, s) == line(t.steps, s) by {}
    assert forall|id: ValueId| #[trigger]
        values_from(t, l, cx, n0, n).contains_key(id) implies id.node != l.input_node && n0
        <= id.step.0 < n && !leaf_due(w2, l, id) && value_due(l, x, id) by {
        let y = line(t.steps, id.step).value->0;
        assert(line(x.steps, id.step) == line(t.steps, id.step));
        assert(l.aux_input_kinds[y.kind as int].leaf == id.node);
        assert(aux_input_node(l, id.node));
    }
    assert forall|id: ValueId|
        n0 <= id.step.0 && #[trigger] value_due(l, x, id) implies values_from(
        t,
        l,
        cx,
        n0,
        n,
    ).contains_key(id) && id.node != l.input_node by {
        assert(line(x.steps, id.step) == line(t.steps, id.step));
        assert(l.aux_input_kinds[line(t.steps, id.step).value->0.kind as int].leaf == id.node);
    }
}

/// **The run settled at step `n` holds the values of its first `n` lines**
/// (`lemma_values_settled`).
pub(super) proof fn lemma_values_there(
    s: Lineage,
    w: Served,
    w2: Served,
    l: LinksV,
    v: LeafValueRules,
    n: nat,
)
    requires
        s.inv() && steps_ground(s.schema(), w.d, l),
        values_held(w, l, record_below(s.requests(), w.r.step_graph.steps.len())),
        w.r.step_graph.steps.is_prefix_of(s.step_graph().steps) && w.r.step_graph.steps.len() <= n
            <= s.step_graph().steps.len(),
        settled(s, w, w2, l, v, n),
        values_meant(s, w, l, n),
    ensures
        values_held(w2, l, record_below(s.requests(), n)),
{
    let (t, n0, cx) = (s.requests(), w.r.step_graph.steps.len(), w.sem.codecs);
    let (x0, x2) = (record_below(t, n0), record_below(t, n));
    s.lemma_lines();
    reveal(settled);
    reveal(steps_ground);
    reveal(values_meant);
    reveal(values_held);
    assert forall|x: StepId| x.0 < n implies #[trigger] line(x2.steps, x) == line(t.steps, x)
        && w2.r.step_graph.steps[x.0 as int] == s.step_graph().steps[x.0 as int] by {}
    assert forall|x: StepId| x.0 < n0 implies #[trigger] line(x0.steps, x) == line(t.steps, x)
        && is_pad(optimized_graph(w2.d), w2.r.step_graph, x) == is_pad(
        optimized_graph(w.d),
        w.r.step_graph,
        x,
    ) by {
        assert(w.r.step_graph.steps[x.0 as int] == s.step_graph().steps.subrange(
            0,
            n0 as int,
        )[x.0 as int]);
    }
    assert forall|x: StepId| x.0 < n && n0 <= x.0 implies is_pad(
        optimized_graph(w2.d),
        w2.r.step_graph,
        x,
    ) == #[trigger] is_pad(optimized_graph(w.d), s.step_graph(), x) by {}
    assert forall|id: ValueId|
        id.step.0 < n0 && #[trigger] w.r.ingress.contains_key(id) implies w2.r.ingress.contains_key(
        id,
    ) && w2.r.ingress[id] == w.r.ingress[id] by {
        reveal(rows_from);
        reveal(values_from);
        reveal(leaves_from);
    }
    assert forall|x: StepId| x.0 < x2.steps.len() implies ((#[trigger] line(
        x2.steps,
        x,
    )).value matches Some(y) ==> y.kind < l.aux_input_kinds.len() && y.data.shape
        == l.aux_input_kinds[y.kind as int].shape && ({
        let id = ValueId { step: x, node: l.aux_input_kinds[y.kind as int].leaf };
        w2.r.ingress.contains_key(id) && y.data.meaning(w2.sem.codecs) == Some(w2.r.ingress[id])
            && !is_pad(optimized_graph(w2.d), w2.r.step_graph, x)
    })) by {
        if let Some(y) = line(t.steps, x).value {
            assert(line(x2.steps, x) == line(t.steps, x));
            if x.0 < n0 {
                assert(line(x0.steps, x) == line(t.steps, x));
            } else {
                let id = ValueId { step: x, node: l.aux_input_kinds[y.kind as int].leaf };
                assert(!is_pad(optimized_graph(w.d), s.step_graph(), x));
                assert(values_from(t, l, cx, n0, n).contains_key(id) && values_from(
                    t,
                    l,
                    cx,
                    n0,
                    n,
                )[id] == y.data.meaning(cx)->0) by {
                    reveal(values_from);
                }
            }
        }
    }
    if l.aux_input_kinds.len() > 0 {
        assert forall|x: StepId|
            x.0 < x2.steps.len() && (#[trigger] line(x2.steps, x)).token is Some && !line(
                x2.steps,
                x,
            ).fed implies !is_pad(optimized_graph(w2.d), w2.r.step_graph, x) by {
            assert(line(x2.steps, x) == line(t.steps, x));
            s.lemma_row_stage(x);
            assert(w2.r.step_graph.steps[x.0 as int] == s.step_graph().steps[x.0 as int]);
            lemma_row_no_pad(w.d, l, w2.r.step_graph, x);
        }
    }
}

} // verus!
