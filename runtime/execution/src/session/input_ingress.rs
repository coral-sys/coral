//! **What the input leaves hold when they arrive, for records `0..=k`**: the client's values and
//! the tokens that the engine fed back (`lemma_input_ingress_upto`, called once for each). An input
//! leaf is any client leaf of the graph: the rule's input node, and the leaves beside it (a
//! position, a sampling setting, a seed).
//!
//! Two facts give it. First, a value has its leaf's length. At the rule's input node the run holds
//! the meaning of the token on the step's line (`run_matches_log_inputs`), that token has the
//! dimensions of the row form, and the leaf's length is the row form's element count
//! (`rows_fit_leaf`, checked when the session opens). At another leaf it is the rule's value
//! (`lemma_other_leaves_fit`). Second, a value is where the plan says when it arrives. The record
//! check compares every value that a record stages, whoever wrote it, so every input-leaf entry
//! fact of a record that arrives holds for every value that it names (`arrivals_hold`).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::fed_ingress::arrivals_hold;
#[cfg(verus_keep_ghost)]
use super::leaves_fit::lemma_leaf_value_fits;
#[cfg(verus_keep_ghost)]
use super::leaves_given::{
    askers_admitted, asker, leaf_value_rules, leaf_due, leaf_ground, leaf_held, lemma_due_named,
    lemma_due_stage, run_leaves, value_due,
};
#[cfg(verus_keep_ghost)]
use super::opened::{leaf_shapes, leaves_fit, rows_fit_leaf, value_fits, LeafShapes};
#[cfg(verus_keep_ghost)]
use super::row_lines::rows_shaped;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    step_graph_links,
    keys::value_links,
    lemma_agrees_at, line,
    requests::{map::values_held, values::held_step_input},
    run_matches_log_inputs, steps_asked,
};
use coral_runtime_session_tables::lineage::LineageLog;
use coral_spec::serving::links::LinksV;
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::{numel, TensorDataV};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{Served, input_value};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::StepRule;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{optimized_graph, invocation_entry, Deployment};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{ok_value, CodecEnv};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{is_pad, GraphNodeId, StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::leaf_ingress_ok_through;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{
    Run, arrives, assert_node, entry_of, holds_for, input_node, is_ingress_assert, leaf_env,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::lemma_holds_widen;
use vstd::prelude::*;

verus! {

/// The input tokens the steps of a session took in at the rule's input node.
pub ghost struct SessionStepInputs {
    /// The step rule's links: they name the input node.
    pub links: LinksV,
    /// One line for each step.
    pub lines: LineageLog,
    /// The dimensions of one input token.
    pub shape: Seq<nat>,
}

/// Every value that the run took in at an input leaf other than the rule's input node (a position,
/// a sampling setting, a seed) has that leaf's length.
#[verifier::opaque]
pub closed spec fn other_leaves_fit(d: Deployment, r: Run, l: LinksV) -> bool {
    let fit = forall|id: ValueId| #[trigger]
        r.ingress.contains_key(id) && input_node(d, id.node) && id.node != l.input_node
            ==> r.ingress[id].len() == (optimized_graph(d).lens)(id);
    fit
}

/// `other_leaves_fit` from its clause. For the witness that all premises hold together
/// (`tests/witness/two-gpus`); a proof about a session uses `lemma_other_leaves_fit`.
pub proof fn lemma_other_leaves_fit_intro(d: Deployment, r: Run, l: LinksV)
    requires
        forall|id: ValueId| #[trigger]
            r.ingress.contains_key(id) && input_node(d, id.node) && id.node != l.input_node
                ==> r.ingress[id].len() == (optimized_graph(d).lens)(id),
    ensures
        other_leaves_fit(d, r, l),
{
    reveal(other_leaves_fit);
}

/// The value that a step holds is as long as the leaf at which it was taken in.
proof fn lemma_value_length(w: Served, l: LinksV, shape: LeafShapes, t: LineageLog, id: ValueId)
    requires
        values_held(w, l, t) && leaves_fit(w.d, l, shape) && value_due(l, t, id),
    ensures
        w.r.ingress.contains_key(id) && w.r.ingress[id].len() == (optimized_graph(w.d).lens)(id),
{
    reveal(values_held);
    reveal(leaves_fit);
    reveal(TensorDataV::table_meaning);
    let v = line(t.steps, id.step).value->0;
    assert(id == ValueId { step: id.step, node: l.aux_input_kinds[v.kind as int].leaf });
    assert(value_fits(w.d, l, v.kind as int));
    assert(v.data.meaning(w.sem.codecs)->0.len() == numel(v.data.shape));
}

/// **Every such value has its leaf's length.** It is the rule's value for its step (`run_leaves`),
/// and verified startup compared the rule's shapes with the graph (`leaves_fit`). Or it is an
/// auxiliary input of a request, with the dimensions of its kind, which verified startup compared
/// too. `t`: the session's lines for the run's steps. `token_shape`: the form of a request's input
/// tokens.
pub proof fn lemma_other_leaves_fit<O: OpList, R: StepRule<O>>(
    w: Served,
    rule: R,
    t: LineageLog,
    token_shape: Seq<nat>,
)
    requires
        run_leaves(w, R::links(rule.words()), leaf_value_rules::<O, R>(rule), t),
        leaf_ground(w.d, R::links(rule.words())),
        leaves_fit(w.d, R::links(rule.words()), leaf_shapes::<O, R>(rule, token_shape)),
        steps_asked(t, w.r.step_graph, step_graph_links(R::links(rule.words()))),
        askers_admitted::<O, R>(rule, t) && values_held(w, R::links(rule.words()), t),
    ensures
        other_leaves_fit(w.d, w.r, R::links(rule.words())),
{
    let l = R::links(rule.words());
    let v = leaf_value_rules::<O, R>(rule);
    reveal(other_leaves_fit);
    reveal(run_leaves);
    reveal(leaf_ground);
    assert forall|id: ValueId| #[trigger]
        w.r.ingress.contains_key(id) && input_node(w.d, id.node) && id.node
            != l.input_node implies w.r.ingress[id].len() == (optimized_graph(w.d).lens)(id) by {
        if value_due(l, t, id) {
            lemma_value_length(w, l, leaf_shapes::<O, R>(rule, token_shape), t, id);
        } else {
            assert(leaf_due(w, l, id));
            assert(leaf_held(w, l, v, t, id));
            lemma_due_named(w, l, id);
            lemma_due_stage(w, l, id);
            let q = asker(t, id.step);
            assert(rule.admits_ok(q.input)) by {
                reveal(steps_asked);
                reveal(askers_admitted);
                assert(t.reqs.contains_key(line(t.steps, id.step).req->0));
            }
            lemma_leaf_value_fits::<O, R>(w, rule, token_shape, q, id);
        }
    }
}

/// **What the input leaves hold when they arrive, for records `0..=k`**, for the input-leaf values
/// that `of` picks: the client's, or those that the engine fed back. Every step of the run has a
/// line.
pub proof fn lemma_input_ingress_upto(
    cx: CodecEnv,
    d: Deployment,
    r: Run,
    step_inputs: SessionStepInputs,
    of: spec_fn(ValueId) -> bool,
    k: nat,
)
    requires
        run_matches_log_inputs(r, step_inputs.links, cx, step_inputs.lines),
        r.step_graph.steps.len() <= step_inputs.lines.steps.len(),
        rows_fit_leaf(d, step_inputs.links, step_inputs.shape),
        rows_shaped(step_inputs.lines, step_inputs.shape),
        other_leaves_fit(d, r, step_inputs.links),
        arrivals_hold(cx, d, r, k),
        forall|id: ValueId| #[trigger] of(id) ==> input_node(d, id.node),
    ensures
        leaf_ingress_ok_through(cx, d, r, |n: GraphNodeId| input_node(d, n), of, k),
{
    let (l, t, shape) = (step_inputs.links, step_inputs.lines, step_inputs.shape);
    reveal(leaf_ingress_ok_through);
    assert forall|id: ValueId| #[trigger]
        leaf_env(d, r).contains_key(id) && of(id) implies ok_value(leaf_env(d, r)[id]).len() == (
    optimized_graph(d).lens)(id) by {
        let s = id.step;
        if !is_pad(optimized_graph(d), r.step_graph, s) {
            assert(r.ingress.contains_key(id));
            if id.node == l.input_node {
                reveal(rows_shaped);
                reveal(rows_fit_leaf);
                assert(id == input_value(l, s));
                assert((optimized_graph(d).lens)(input_value(l, s)) == numel(shape));
                lemma_agrees_at(r, l, cx, t, s);
                // The run holds the token that the line's key stands for, which has the same form.
                let (x, y) = (
                    line(t.steps, s).token->0,
                    held_step_input(value_links(l), line(t.steps, s)),
                );
                assert(y.meaning(cx) == Some(r.ingress[id]) && y.shape == x.shape);
                reveal(coral_spec::model::value::TensorDataV::table_meaning);
                assert(r.ingress[id].len() == y.count());
            } else {
                reveal(other_leaves_fit);
            }
        }
    }
    assert forall|k2: int, x: int|
        0 <= k2 <= k && k2 < r.invocations.len() && 0 <= x < entry_of(d, r, k2).len()
            && is_ingress_assert(d, #[trigger] entry_of(d, r, k2)[x]) && input_node(
            d,
            assert_node(entry_of(d, r, k2)[x]),
        ) && arrives(d, r, k2, entry_of(d, r, k2)[x]) implies holds_for(
        cx,
        invocation_entry(r.invocations[k2]),
        r.invocations[k2].args,
        r.invocations[k2].names,
        entry_of(d, r, k2)[x],
        leaf_env(d, r),
        of,
    ) by {
        reveal(arrivals_hold);
        lemma_holds_widen(
            cx,
            invocation_entry(r.invocations[k2]),
            r.invocations[k2].args,
            r.invocations[k2].names,
            entry_of(d, r, k2)[x],
            leaf_env(d, r),
            |id: ValueId| true,
            of,
        );
    }
}

} // verus!
