//! Which leaf values the steps of a batched request need, and that a record's list has each of
//! them.
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::leaves::{LeafValue, lemma_optimized_graph_client_input};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{LineageLog, lemma_agrees_at, line, run_matches_log_inputs};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::keys::value_links;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::requests::values::held_step_input;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::reference_node_id;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::derived_links::lemma_client_leaf_kept;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{is_client_leaf, leaves_covered, links_ok, stages_ok};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::StepRule;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::expand_lemmas::lemmas::lemma_derive_fields;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::{aux_input_kinds_ok, value_leaf_ok};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{Deployment, optimized_graph};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::admissible_data;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{
    EdgeId, GraphNodeId, OperatorGraph, StepGraph, StepId, ValueId, base_id, instantiated, is_pad,
    parent,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ReqInput, Served, input_value, steps_before};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{input_node, leaf_env};
#[cfg(verus_keep_ghost)]
use super::{
    BatchedRequestAddedSteps, RuleLeaf, RuleLeaves, StepStage, RunLeafValues, batched_request_due,
    batched_request_in_run, batched_request_places, batched_request_staged, due_value,
    leaf_value_rules, leaf_due, leaf_held, leaves_listed, rule_value, run_leaves, step_listed,
    value_listed, run_has_value,
};
#[cfg(verus_keep_ghost)]
use super::run::lemma_due_named;
use vstd::prelude::*;

verus! {

/// The run holds the token on a step's line at the input node, as the check reads it.
pub(super) proof fn lemma_batched_request_wanted(w: Served, l: LinksV, t: LineageLog, s: StepId)
    requires
        run_matches_log_inputs(w.r, l, w.sem.codecs, t),
        s.0 < t.steps.len(),
        line(t.steps, s).token is Some,
        instantiated(optimized_graph(w.d), w.r.step_graph, input_value(l, s)),
        links_ok(w.d.reference_graph, l),
        admissible_data(w.d.reference_graph, w.d.cert),
        optimized_graph(w.d).padding.pad is None,
    ensures
        run_has_value(
            RunLeafValues { cx: w.sem.codecs, env: leaf_env(w.d, w.r) },
            input_value(l, s),
            held_step_input(value_links(l), line(t.steps, s)),
        ),
{
    lemma_agrees_at(w.r, l, w.sem.codecs, t, s);
    assert(is_client_leaf(w.d.reference_graph, l.input_node)) by {
        reveal(links_ok);
        reveal(leaves_covered);
    }
    lemma_client_leaf_kept(w.d.reference_graph, w.d.cert, l.input_node);
    assert(!is_pad(optimized_graph(w.d), w.r.step_graph, s));
    assert(leaf_env(w.d, w.r).contains_key(input_value(l, s)));
}

/// **What the run that includes the record holds is what `push_leaves` requires**: its leaf values,
/// as the check's own environment (`leaf_env`), at the steps of the batched request.
pub proof fn lemma_batched_request_due<O: OpList, R: StepRule<O>>(
    w: Served,
    rule: R,
    t: LineageLog,
    open: RuleLeaves,
    request: BatchedRequestAddedSteps,
    asked: (ReqInput, u64),
)
    requires
        request.fits() && request.first + request.count <= t.steps.len(),
        run_matches_log_inputs(w.r, R::links(rule.words()), w.sem.codecs, t),
        run_leaves(w, R::links(rule.words()), leaf_value_rules::<O, R>(rule), t),
        open.wf(R::links(rule.words())) && open.graph() == w.d.reference_graph,
        batched_request_in_run(w, R::links(rule.words()), t, request, asked),
        links_ok(w.d.reference_graph, R::links(rule.words())),
        admissible_data(w.d.reference_graph, w.d.cert),
        optimized_graph(w.d).padding.pad is None,
    ensures
        batched_request_due::<O, R>(
            rule,
            open,
            asked,
            request,
            RunLeafValues { cx: w.sem.codecs, env: leaf_env(w.d, w.r) },
            batched_request_places(w, request),
        ),
{
    let l = R::links(rule.words());
    let v = leaf_value_rules::<O, R>(rule);
    let want = RunLeafValues { cx: w.sem.codecs, env: leaf_env(w.d, w.r) };
    let at = batched_request_places(w, request);
    reveal(batched_request_due);
    reveal(batched_request_in_run);
    reveal(batched_request_staged);
    assert forall|k: int| 0 <= k < request.count implies #[trigger] at(k)(l.input_edge)
        == request.chain_steps_before + k by {
        assert(request.step(k) == request.step(k));
    }
    assert forall|k: int| 0 <= k < request.step_inputs@.len() implies run_has_value(
        want,
        request.at(k, open.input()),
        #[trigger] request.step_inputs@[k],
    ) by {
        lemma_batched_request_wanted(w, l, t, request.step(k));
        reveal(RuleLeaves::wf);
        assert(request.at(k, open.input()) == input_value(l, request.step(k)));
    }
    assert forall|k: int, j: int|
        0 <= k < request.count && 0 <= j < open.all().len() && (#[trigger] open.all()[j]).has(
            #[trigger] request.stage(k),
        ) implies run_has_value(
        want,
        request.at(k, open.all()[j].node),
        rule_value::<O, R>(rule, asked, at(k), open.all()[j]),
    ) by {
        reveal(RuleLeaves::wf);
        reveal(RuleLeaf::right);
        let x = open.all()[j];
        let id = request.at(k, x.node);
        assert(id.step == request.step(k));
        assert(x.right(w.d.reference_graph, l));
        lemma_leaf_in_optimized_graph(w.d, l, id.node, request.stage(k));
        assert(leaf_due(w, l, id)) by {
            reveal(links_ok);
            reveal(leaves_covered);
            reveal(LinksV::names);
            assert(l.leaves[j].0 == id.node);
            // The rule names no leaf that takes in an auxiliary input.
            reveal(aux_input_kinds_ok);
            assert forall|i: int| 0 <= i < l.aux_input_kinds.len() implies (
            #[trigger] l.aux_input_kinds[i]).leaf != id.node by {
                assert(value_leaf_ok(w.d.reference_graph, l, l.aux_input_kinds[i]) && l.names(
                    id.node,
                ));
            }
        }
        reveal(run_leaves);
        assert(leaf_held(w, l, v, t, id));
        assert(due_value(w, l, v, t, id) == rule_value::<O, R>(rule, asked, at(k), x));
        assert(!is_pad(optimized_graph(w.d), w.r.step_graph, id.step));
        assert(want.env.contains_key(id));
    }
}

/// **No leaf is missing from the list**: every leaf that is due at the `k`-th new step of the
/// batched request has a value in what `push_leaves` made.
pub proof fn lemma_due_listed(
    w: Served,
    l: LinksV,
    open: RuleLeaves,
    request: BatchedRequestAddedSteps,
    vs: Seq<LeafValue>,
    k: int,
    id: ValueId,
)
    requires
        open.wf(l) && open.graph() == w.d.reference_graph,
        batched_request_staged(w, l, request),
        links_ok(w.d.reference_graph, l),
        admissible_data(w.d.reference_graph, w.d.cert),
        0 <= k < request.count,
        leaves_listed(vs, open, request, request.count as int),
        leaf_due(w, l, id),
        id.step == request.step(k),
    ensures
        value_listed(vs, id),
{
    lemma_due_named(w, l, id);
    lemma_derive_fields(w.d.reference_graph, w.d.cert);
    lemma_optimized_graph_client_input(w.d.reference_graph, w.d.cert, id.node);
    reveal(RuleLeaves::wf);
    reveal(LinksV::names);
    reveal(batched_request_staged);
    reveal(RuleLeaf::right);
    reveal(leaves_listed);
    reveal(step_listed);
    let j = choose|j: int| 0 <= j < l.leaves.len() && (#[trigger] l.leaves[j]).0 == id.node;
    let x = open.all()[j];
    assert(reference_node_id(x.node.0) == id.node);
    assert(x.right(w.d.reference_graph, l));
    let st = request.stage(k);
    assert(w.r.step_graph.steps[request.step(k).0 as int].stage == st.of(l));
    assert(base_id(id.node) == id.node);
    assert(optimized_graph(w.d).stages[st.of(l)].contains(id.node));
    assert(w.d.reference_graph.stages[st.of(l)].contains(id.node));
    assert(x.has(st));
    assert(request.at(k, x.node) == id);
    assert(step_listed(vs, open, request, k, open.all().len() as int));
    assert(value_listed(vs, request.at(k, open.all()[j].node)));
}

/// A client leaf of a stage of the reference graph is a client leaf of that stage of the optimized
/// graph.
pub(super) proof fn lemma_leaf_in_optimized_graph(
    d: Deployment,
    l: LinksV,
    n: GraphNodeId,
    st: StepStage,
)
    requires
        admissible_data(d.reference_graph, d.cert),
        links_ok(d.reference_graph, l),
        is_client_leaf(d.reference_graph, n),
        n.sub == 0,
        d.reference_graph.stages[st.of(l)].contains(n),
    ensures
        optimized_graph(d).nodes.contains_key(n),
        input_node(d, n),
        optimized_graph(d).kinds.contains_key(optimized_graph(d).nodes[n].op),
        optimized_graph(d).stages.contains_key(st.of(l)) && optimized_graph(d).stages[st.of(
            l,
        )].contains(n),
{
    lemma_client_leaf_kept(d.reference_graph, d.cert, n);
    lemma_derive_fields(d.reference_graph, d.cert);
    reveal(links_ok);
    reveal(stages_ok);
}

/// The index of a step on its request's chain is its depth on the input edge, if no step is
/// padding. `chain` follows the edge from its first step on.
pub proof fn lemma_chain_before(
    g: OperatorGraph,
    step_graph: StepGraph,
    e: EdgeId,
    chain: Seq<StepId>,
    i: int,
)
    requires
        g.padding.pad is None,
        0 <= i < chain.len(),
        forall|k: int|
            0 <= k < chain.len() ==> parent(step_graph, #[trigger] chain[k], e) == if k == 0 {
                None
            } else {
                Some(chain[k - 1])
            },
    ensures
        steps_before(g, step_graph, chain[i], e) == i,
    decreases i,
{
    reveal_with_fuel(steps_before, 1);
    assert(parent(step_graph, chain[i], e) == if i == 0 {
        None
    } else {
        Some(chain[i - 1])
    });
    if i > 0 {
        lemma_chain_before(g, step_graph, e, chain, i - 1);
        assert(!is_pad(g, step_graph, chain[i - 1]));
    }
}

} // verus!
