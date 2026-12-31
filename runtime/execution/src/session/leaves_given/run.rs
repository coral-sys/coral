//! The values that a record takes in are the rule's, over the whole run: for every leaf of a
//! request's steps, and still after a later record.
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::leaves::lemma_optimized_graph_client_input;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    LineageLog, entry_agrees, is_value_stage, lemma_step_graph_links, line, map_agrees, reqs_later,
    step_asked, step_graph_links, steps_asked,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::requests::StepGraphLinks;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{
    is_client_leaf, leaves_covered, links_ok, load_stage_ok, weights_loaded,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::leaves_ok;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{StepRule, same_depths, same_inputs};
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::expand_lemmas::lemmas::lemma_derive_fields;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::{
    aux_input_kinds_ok, aux_input_node, takes_in, value_leaf_ok, value_stage_ok,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::optimized_graph;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, Tensor};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::admissible_data;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{
    EdgeId, GraphNodeId, OperatorGraph, StepGraph, StepId, ValueId, base_id, instantiated, is_pad,
    parent,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::{LeafDependence, LinksV};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{
    Depth, ReqId, ReqInput, Served, steps_before_on_edges, leaf_value, steps_before,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::input_node;
#[cfg(verus_keep_ghost)]
use super::{
    LeafValueRules, asker, askers_admitted, due_value, fed_apart, leaf_value_rules, gives_same,
    leaf_due, leaf_ground, leaf_held, leaves_come, leaves_from, reads_links, run_leaves,
    same_stages, value_due, value_means, values_mean,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- From the run to the claim's
// premise
/// **`leaves_ok` holds of the session's run**: every other leaf of a request's own steps holds the
/// rule's value for that request, and so does a leaf marked by place at the shared steps of its
/// input chain.
pub proof fn lemma_leaves_ok(w: Served, l: LinksV, v: LeafValueRules, t: LineageLog)
    requires
        run_leaves(w, l, v, t),
        map_agrees(w, l, t) && steps_asked(t, w.r.step_graph, step_graph_links(l)),
        links_ok(w.d.reference_graph, l),
        admissible_data(w.d.reference_graph, w.d.cert),
    ensures
        leaves_ok(w, l, v.place, v.request),
{
    let (place, request) = (v.place, v.request);
    reveal(leaves_ok);
    reveal(run_leaves);
    reveal(map_agrees);
    reveal(entry_agrees);
    assert forall|q: ReqId, s: StepId, n: GraphNodeId|
        #![auto]
        w.m.contains_key(q) && (w.m[q].own.contains(s) || l.marks(n, LeafDependence::ByPlace)) && n
            != l.input_node && instantiated(
            optimized_graph(w.d),
            w.r.step_graph,
            ValueId { step: s, node: n },
        ) && input_node(w.d, n) implies {
        &&& l.marks(n, LeafDependence::ByPlace) || l.marks(n, LeafDependence::ByRequestLocal)
        &&& w.r.ingress.contains_key(ValueId { step: s, node: n })
        &&& leaf_value(w, l, place, request, w.m[q], s, n).meaning(w.sem.codecs) == Some(
            w.r.ingress[ValueId { step: s, node: n }],
        )
    } by {
        let id = ValueId { step: s, node: n };
        assert(!aux_input_node(l, n)) by {
            if !l.marks(n, LeafDependence::ByPlace) {
                assert(entry_agrees(w, l, t, q, w.m[q]));
                assert(line(t.steps, s).req == Some(q));
            }
            lemma_no_value_leaf(w, l, t, id);
        }
        assert(leaf_due(w, l, id));
        lemma_due_named(w, l, id);
        assert(leaf_held(w, l, v, t, id));
        if !l.marks(n, LeafDependence::ByPlace) {
            assert(entry_agrees(w, l, t, q, w.m[q]));
            assert(line(t.steps, s).req == Some(q));
        }
    }
}

/// A leaf that the links mark by place, or a leaf at a step of a request, takes in no auxiliary
/// input. A leaf that does exists only at the stage of its kind, whose steps belong to no request.
pub proof fn lemma_no_value_leaf(w: Served, l: LinksV, t: LineageLog, id: ValueId)
    requires
        steps_asked(t, w.r.step_graph, step_graph_links(l)) && links_ok(w.d.reference_graph, l)
            && admissible_data(w.d.reference_graph, w.d.cert),
        input_node(w.d, id.node) && instantiated(optimized_graph(w.d), w.r.step_graph, id),
        l.marks(id.node, LeafDependence::ByPlace) || line(t.steps, id.step).req is Some,
    ensures
        !aux_input_node(l, id.node),
{
    let (g, st, n) = (w.d.reference_graph, w.r.step_graph.steps[id.step.0 as int].stage, id.node);
    lemma_optimized_graph_client_input(w.d.reference_graph, w.d.cert, n);
    lemma_derive_fields(w.d.reference_graph, w.d.cert);
    lemma_step_graph_links(l);
    reveal(links_ok);
    reveal(aux_input_kinds_ok);
    assert(base_id(n) == n && g.stages[st].contains(n));
    if aux_input_node(l, n) {
        let k = choose|k: int|
            0 <= k < l.aux_input_kinds.len() && (#[trigger] l.aux_input_kinds[k]).leaf == n;
        let b = l.aux_input_kinds[k];
        assert(value_leaf_ok(g, l, b) && value_stage_ok(g, l, b));
        if l.marks(n, LeafDependence::ByPlace) {
            reveal(LinksV::names);
            let j = choose|j: int|
                0 <= j < l.leaves.len() && l.leaves[j] == (n, LeafDependence::ByPlace);
            assert(l.leaves[j].0 == n);
        } else {
            assert(step_graph_links(l).values[k].stage == st);
            reveal(steps_asked);
            assert(step_asked(t, line(t.steps, id.step), is_value_stage(step_graph_links(l), st)));
        }
    }
}

/// The links name every leaf that is due, by place or by request.
pub proof fn lemma_due_named(w: Served, l: LinksV, id: ValueId)
    requires
        leaf_due(w, l, id),
        links_ok(w.d.reference_graph, l),
        admissible_data(w.d.reference_graph, w.d.cert),
    ensures
        is_client_leaf(w.d.reference_graph, id.node),
        l.names(id.node),
        l.marks(id.node, LeafDependence::ByPlace) || l.marks(
            id.node,
            LeafDependence::ByRequestLocal,
        ),
{
    lemma_optimized_graph_client_input(w.d.reference_graph, w.d.cert, id.node);
    reveal(links_ok);
    reveal(leaves_covered);
    reveal(LinksV::names);
    let k = choose|k: int| 0 <= k < l.leaves.len() && (#[trigger] l.leaves[k]).0 == id.node;
    assert(l.leaves[k] == (id.node, l.leaves[k].1));
    assert(l.leaves.contains(l.leaves[k]));
}

// ---------------------------------------------------------------- One record more
/// A step has as many steps before it, on every edge, after more steps follow.
pub(crate) proof fn lemma_before_kept(
    g: OperatorGraph,
    d: StepGraph,
    d2: StepGraph,
    s: StepId,
    e: EdgeId,
)
    requires
        d.steps.is_prefix_of(d2.steps),
        s.0 < d.steps.len(),
    ensures
        steps_before(g, d, s, e) == steps_before(g, d2, s, e),
    decreases s.0,
{
    reveal_with_fuel(steps_before, 2);
    assert(d2.steps.subrange(0, d.steps.len() as int)[s.0 as int] == d2.steps[s.0 as int]);
    assert(d.steps[s.0 as int] == d2.steps[s.0 as int]);
    if let Some(p) = parent(d, s, e) {
        assert(d2.steps.subrange(0, d.steps.len() as int)[p.0 as int] == d2.steps[p.0 as int]);
        assert(d.steps[p.0 as int] == d2.steps[p.0 as int]);
        lemma_before_kept(g, d, d2, p, e);
    }
}

/// A step has as many steps before it on edge `e` in two step graphs that have the same stages and
/// the same parents on `e`.
pub(super) proof fn lemma_before_same(
    g: OperatorGraph,
    d: StepGraph,
    d2: StepGraph,
    s: StepId,
    e: EdgeId,
)
    requires
        same_stages(d, d2),
        forall|x: StepId| #[trigger] parent(d, x, e) == parent(d2, x, e),
    ensures
        steps_before(g, d, s, e) == steps_before(g, d2, s, e),
    decreases s.0,
{
    reveal_with_fuel(steps_before, 2);
    reveal(same_stages);
    if let Some(p) = parent(d, s, e) {
        if p.0 < s.0 {
            lemma_before_same(g, d, d2, p, e);
        }
        assert(is_pad(g, d, p) == is_pad(g, d2, p));
    }
}

/// `reads_links` holds of every rule.
pub proof fn lemma_reads_links<O: OpList, R: StepRule<O>>(rule: R)
    ensures
        reads_links(leaf_value_rules::<O, R>(rule), R::links(rule.words())),
{
    let (v, l) = (leaf_value_rules::<O, R>(rule), R::links(rule.words()));
    assert forall|a: Depth, b: Depth, q: (ReqInput, u64), n: GraphNodeId| #[trigger]
        gives_same(v, l, a, b, q, n) by {
        if same_depths(a, b, l) {
            rule.lemma_leaf_by_links(q.0, q.1, a, b, n);
        }
    }
    reveal(reads_links);
}

/// **The other leaves are right whatever fed the steps**: they also hold the rule's values in a run
/// of the same steps that were fed in another way.
pub proof fn lemma_leaves_fed_apart(
    w: Served,
    w2: Served,
    l: LinksV,
    v: LeafValueRules,
    t: LineageLog,
)
    requires
        run_leaves(w, l, v, t),
        reads_links(v, l),
        w2.d == w.d && w2.sem == w.sem,
        fed_apart(w.r, w2.r, l),
    ensures
        run_leaves(w2, l, v, t),
{
    reveal(run_leaves);
    reveal(fed_apart);
    assert forall|id: ValueId| #[trigger] leaf_due(w2, l, id) == leaf_due(w, l, id) by {
        reveal(same_stages);
    }
    assert forall|id: ValueId| #[trigger] w2.r.ingress.contains_key(id) implies id.node
        == l.input_node || leaf_due(w2, l, id) || value_due(l, t, id) by {
        if id.node != l.input_node {
            assert(w.r.ingress.contains_key(id));
            assert(leaf_due(w, l, id) == leaf_due(w2, l, id));
        }
    }
    assert forall|id: ValueId| #[trigger] leaf_due(w2, l, id) implies leaf_held(
        w2,
        l,
        v,
        t,
        id,
    ) by {
        assert(leaf_due(w, l, id) && leaf_held(w, l, v, t, id));
        let (g, s, q) = (optimized_graph(w.d), id.step, asker(t, id.step));
        let (a, b) = (
            steps_before_on_edges(g, w.r.step_graph, s),
            steps_before_on_edges(g, w2.r.step_graph, s),
        );
        assert(same_depths(a, b, l)) by {
            lemma_before_same(g, w.r.step_graph, w2.r.step_graph, s, l.across);
            lemma_before_same(g, w.r.step_graph, w2.r.step_graph, s, l.within);
            lemma_before_same(g, w.r.step_graph, w2.r.step_graph, s, l.input_edge);
            reveal(same_depths);
        }
        assert((v.place)(a, id.node) == (v.place)(b, id.node) && (v.request)(
            q.input,
            q.resolved_seed,
            a,
            id.node,
        ) == (v.request)(q.input, q.resolved_seed, b, id.node)) by {
            reveal(reads_links);
            assert(gives_same(v, l, a, b, (q.input, q.resolved_seed), id.node));
        }
        assert(w.r.ingress.contains_key(id) == w2.r.ingress.contains_key(id));
    }
}

/// For an old step's leaf, whether it is due and what it holds do not change.
pub(super) proof fn lemma_old_due(
    w: Served,
    w2: Served,
    l: LinksV,
    v: LeafValueRules,
    t: LineageLog,
    t2: LineageLog,
    id: ValueId,
)
    requires
        w2.d == w.d && w2.sem == w.sem,
        w.r.step_graph.steps.is_prefix_of(w2.r.step_graph.steps),
        t.steps.len() == w.r.step_graph.steps.len(),
        t.steps.is_prefix_of(t2.steps),
        reqs_later(t, t2),
        steps_asked(t, w.r.step_graph, step_graph_links(l)),
        links_ok(w.d.reference_graph, l),
        admissible_data(w.d.reference_graph, w.d.cert),
        id.step.0 < w.r.step_graph.steps.len(),
        leaf_due(w2, l, id),
    ensures
        leaf_due(w, l, id),
        due_value(w, l, v, t, id) == due_value(w2, l, v, t2, id),
{
    let n = w.r.step_graph.steps.len();
    let s = id.step;
    assert(w2.r.step_graph.steps.subrange(0, n as int)[s.0 as int]
        == w2.r.step_graph.steps[s.0 as int]);
    assert(w.r.step_graph.steps[s.0 as int] == w2.r.step_graph.steps[s.0 as int]);
    assert(t2.steps.subrange(0, n as int)[s.0 as int] == t2.steps[s.0 as int]);
    assert(line(t.steps, s) == line(t2.steps, s));
    lemma_due_stage(w, l, id);
    assert(t.reqs.contains_key(line(t.steps, s).req->0)) by {
        reveal(steps_asked);
    }
    reveal(reqs_later);
    assert forall|e: EdgeId| #[trigger]
        steps_before_on_edges(optimized_graph(w.d), w.r.step_graph, s)(e) == steps_before_on_edges(
            optimized_graph(w.d),
            w2.r.step_graph,
            s,
        )(e) by {
        lemma_before_kept(optimized_graph(w.d), w.r.step_graph, w2.r.step_graph, s, e);
    }
    assert(steps_before_on_edges(optimized_graph(w.d), w.r.step_graph, s) =~= steps_before_on_edges(
        optimized_graph(w.d),
        w2.r.step_graph,
        s,
    ));
}

/// A step at which a leaf is due is not the load step, and holds no auxiliary input: at the stage
/// of a kind, the only client leaf is the one that takes in the auxiliary input.
pub(crate) proof fn lemma_due_stage(w: Served, l: LinksV, id: ValueId)
    requires
        leaf_due(w, l, id),
        links_ok(w.d.reference_graph, l),
        admissible_data(w.d.reference_graph, w.d.cert),
    ensures
        w.r.step_graph.steps[id.step.0 as int].stage != l.load_stage,
        step_graph_links(l).load_stage == l.load_stage && !is_value_stage(
            step_graph_links(l),
            w.r.step_graph.steps[id.step.0 as int].stage,
        ),
{
    lemma_due_named(w, l, id);
    lemma_optimized_graph_client_input(w.d.reference_graph, w.d.cert, id.node);
    lemma_derive_fields(w.d.reference_graph, w.d.cert);
    reveal(links_ok);
    reveal(weights_loaded);
    reveal(load_stage_ok);
    lemma_step_graph_links(l);
    let (g, st) = (w.d.reference_graph, w.r.step_graph.steps[id.step.0 as int].stage);
    assert(base_id(id.node) == id.node && g.stages[st].contains(id.node) && takes_in(g, id.node));
    if is_value_stage(step_graph_links(l), st) {
        reveal(aux_input_kinds_ok);
        let k = choose|k: int|
            0 <= k < step_graph_links(l).values.len() && (#[trigger] step_graph_links(
                l,
            ).values[k]).stage == st;
        assert(l.aux_input_kinds[k].stage == st && value_leaf_ok(g, l, l.aux_input_kinds[k]));
        assert(aux_input_node(l, id.node));
    }
}

/// **The run's own steps, which are the first ones of the session's, belong to registered requests
/// too**, except the load step. `t0`: the session's lines for them.
pub proof fn lemma_asked_first(
    t: LineageLog,
    d: StepGraph,
    t0: LineageLog,
    d0: StepGraph,
    l: StepGraphLinks,
)
    requires
        steps_asked(t, d, l),
        d0.steps.is_prefix_of(d.steps),
        t0.steps.is_prefix_of(t.steps),
        t0.steps.len() == d0.steps.len(),
        t0.reqs.dom() == t.reqs.dom(),
    ensures
        steps_asked(t0, d0, l),
{
    reveal(steps_asked);
    assert forall|s: StepId|
        s.0 < d0.steps.len() && d0.steps[s.0 as int].stage != l.load_stage implies step_asked(
        t0,
        #[trigger] line(t0.steps, s),
        is_value_stage(l, d0.steps[s.0 as int].stage),
    ) by {
        assert(d.steps.subrange(0, d0.steps.len() as int)[s.0 as int] == d.steps[s.0 as int]);
        assert(t.steps.subrange(0, t0.steps.len() as int)[s.0 as int] == t.steps[s.0 as int]);
        assert(line(t.steps, s) == line(t0.steps, s));
    }
}

/// **The leaves of an admitted request have a meaning**: a rule gives a named leaf an integer
/// tensor.
pub proof fn lemma_values_mean<O: OpList, R: StepRule<O>>(rule: R, t: LineageLog, cx: CodecEnv)
    requires
        askers_admitted::<O, R>(rule, t),
    ensures
        values_mean(R::links(rule.words()), leaf_value_rules::<O, R>(rule), t, cx),
{
    let l = R::links(rule.words());
    let v = leaf_value_rules::<O, R>(rule);
    reveal(askers_admitted);
    reveal(values_mean);
    assert forall|q: ReqId, at: Depth, n: GraphNodeId|
        t.reqs.contains_key(q) && #[trigger] l.names(n) implies #[trigger] value_means(
        v,
        t.reqs[q],
        at,
        n,
        cx,
    ) by {
        rule.lemma_leaf_named(t.reqs[q].input, t.reqs[q].resolved_seed, at, n);
    }
}

/// **A record keeps `run_leaves`**: the leaves of its steps are added with it (`leaves_from`), and
/// those of every earlier step stay. For a record without a new step this says that more lines and
/// requests change nothing.
pub(crate) proof fn lemma_leaves_added(
    w: Served,
    w2: Served,
    l: LinksV,
    v: LeafValueRules,
    t: LineageLog,
    t2: LineageLog,
)
    requires
        run_leaves(w, l, v, t),
        w2.d == w.d && w2.sem == w.sem,
        w.r.step_graph.steps.is_prefix_of(w2.r.step_graph.steps),
        t.steps.len() == w.r.step_graph.steps.len(),
        t2.steps.len() == w2.r.step_graph.steps.len(),
        t.steps.is_prefix_of(t2.steps),
        reqs_later(t, t2),
        steps_asked(t2, w2.r.step_graph, step_graph_links(l)),
        steps_asked(t, w.r.step_graph, step_graph_links(l)),
        values_mean(l, v, t2, w.sem.codecs),
        same_inputs(w.r, w2.r),
        leaves_come(
            w2,
            l,
            t2,
            leaves_from(w2, l, v, t2, w.r.step_graph.steps.len()),
            w.r.step_graph.steps.len(),
        ),
        links_ok(w.d.reference_graph, l),
        admissible_data(w.d.reference_graph, w.d.cert),
    ensures
        run_leaves(w2, l, v, t2),
{
    let n0 = w.r.step_graph.steps.len();
    reveal(run_leaves);
    reveal(leaves_come);
    assert forall|id: ValueId| #[trigger] w2.r.ingress.contains_key(id) implies id.node
        == l.input_node || leaf_due(w2, l, id) || value_due(l, t2, id) by {
        if id.node != l.input_node {
            if id.step.0 < n0 {
                reveal(same_inputs);
                assert(w.r.ingress.contains_key(id));
                assert(leaf_due(w, l, id) || value_due(l, t, id));
                assert(w2.r.step_graph.steps.subrange(0, n0 as int)[id.step.0 as int]
                    == w2.r.step_graph.steps[id.step.0 as int]);
                assert(t2.steps.subrange(0, n0 as int)[id.step.0 as int]
                    == t2.steps[id.step.0 as int]);
            } else {
                reveal(leaves_from);
                assert(leaves_from(w2, l, v, t2, n0).contains_key(id) || value_due(l, t2, id));
            }
        }
    }
    assert forall|id: ValueId| #[trigger] leaf_due(w2, l, id) implies leaf_held(
        w2,
        l,
        v,
        t2,
        id,
    ) by {
        if id.step.0 < n0 {
            lemma_old_due(w, w2, l, v, t, t2, id);
            assert(leaf_held(w, l, v, t, id));
            reveal(same_inputs);
        } else {
            reveal(leaves_from);
            let more = leaves_from(w2, l, v, t2, n0);
            assert(more.contains_key(id));
            assert(w2.r.ingress[id] == more[id]);
            lemma_due_named(w2, l, id);
            lemma_due_stage(w2, l, id);
            let q = line(t2.steps, id.step).req->0;
            assert(t2.reqs.contains_key(q)) by {
                reveal(steps_asked);
            }
            assert(value_means(
                v,
                t2.reqs[q],
                steps_before_on_edges(optimized_graph(w2.d), w2.r.step_graph, id.step),
                id.node,
                w.sem.codecs,
            )) by {
                reveal(values_mean);
            }
        }
    }
}

/// **More requests change nothing**, and neither does what the run did or emitted: the steps are
/// the same, and they took in the same. `t2`: the session's later lines, for the same steps.
pub(crate) proof fn lemma_leaves_later(
    w: Served,
    w2: Served,
    l: LinksV,
    v: LeafValueRules,
    t: LineageLog,
    t2: LineageLog,
)
    requires
        run_leaves(w, l, v, t),
        w2.d == w.d && w2.sem == w.sem && w2.r.step_graph == w.r.step_graph && w2.r.ingress
            == w.r.ingress,
        t.steps.len() == w.r.step_graph.steps.len() && t2.steps == t.steps,
        reqs_later(t, t2),
        steps_asked(t, w.r.step_graph, step_graph_links(l)),
        leaf_ground(w.d, l),
    ensures
        run_leaves(w2, l, v, t2),
{
    reveal(run_leaves);
    reveal(leaf_ground);
    assert(t.steps =~= t2.steps.subrange(0, t.steps.len() as int));
    assert(w.r.step_graph.steps =~= w2.r.step_graph.steps.subrange(
        0,
        w.r.step_graph.steps.len() as int,
    ));
    assert forall|id: ValueId| #[trigger] leaf_due(w2, l, id) implies leaf_held(
        w2,
        l,
        v,
        t2,
        id,
    ) by {
        lemma_old_due(w, w2, l, v, t, t2, id);
        assert(leaf_held(w, l, v, t, id));
    }
    assert forall|id: ValueId| #[trigger] w2.r.ingress.contains_key(id) implies id.node
        == l.input_node || leaf_due(w2, l, id) || value_due(l, t2, id) by {
        assert(w.r.ingress.contains_key(id));
        assert(id.node == l.input_node || leaf_due(w, l, id) || value_due(l, t, id));
    }
}

/// What a record takes in depends only on the steps, the deployment and the codecs.
pub(crate) proof fn lemma_from_same(
    w: Served,
    w2: Served,
    l: LinksV,
    v: LeafValueRules,
    ts: (LineageLog, LineageLog),
    n0: nat,
)
    requires
        w2.d == w.d && w2.sem == w.sem && w2.r.step_graph == w.r.step_graph,
        ts.0.reqs == ts.1.reqs,
        forall|s: StepId|
            s.0 < w.r.step_graph.steps.len() ==> #[trigger] line(ts.0.steps, s) == line(
                ts.1.steps,
                s,
            ),
    ensures
        leaves_from(w, l, v, ts.0, n0) == leaves_from(w2, l, v, ts.1, n0),
        w.r.step_graph.steps.len() <= n0 ==> leaves_from(w, l, v, ts.0, n0) == IMap::<
            ValueId,
            Tensor,
        >::empty(),
{
    reveal(leaves_from);
    let (a, b) = (leaves_from(w, l, v, ts.0, n0), leaves_from(w2, l, v, ts.1, n0));
    assert forall|id: ValueId|
        a.contains_key(id) == b.contains_key(id) && (a.contains_key(id) ==> #[trigger] a[id]
            == b[id]) by {
        if leaf_due(w, l, id) {
            assert(line(ts.0.steps, id.step) == line(ts.1.steps, id.step));
            assert(asker(ts.0, id.step) == asker(ts.1, id.step));
        }
    }
    assert(a =~= b);
    if w.r.step_graph.steps.len() <= n0 {
        assert(a =~= IMap::<ValueId, Tensor>::empty());
    }
}

/// `run_leaves` holds of a run without a step and without a value.
pub proof fn lemma_no_leaves(w: Served, l: LinksV, v: LeafValueRules, t: LineageLog)
    requires
        w.r.step_graph.steps.len() == 0,
        w.r.ingress == IMap::<ValueId, Tensor>::empty(),
    ensures
        run_leaves(w, l, v, t),
{
    reveal(run_leaves);
}

} // verus!
