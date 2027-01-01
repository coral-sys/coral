//! `request_map_ok` of the run cut after its last finished record (`lemma_cut_requests`), as the
//! session knows it: it comes from the session's request record
//! (`Lineage::lemma_request_map_below`). The other client leaves come from those of the live run
//! (`lemma_leaves_cut`). The cut keeps every leaf value of the run. A step below the cut keeps its
//! stage and its parents, and so its depth on every edge, so its leaves must have the same values.
//! `read_requests` makes `rule_requests_ok` of both, of the run as the claim reads it.
#[cfg(verus_keep_ghost)]
use super::premises::rule_checked;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    step_graph_links, entry_agrees, schema_links, map_agrees, record_below,
    requests::{
        map::{table_keyed, values_held},
        record_below::step_graph_upto,
    },
    run_matches_log_inputs, same_below, Lineage, LineageLog,
};
#[cfg(verus_keep_ghost)]
use super::steps_took::reqs_aux_inputs_keyed;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::{LeafDependence, LinksV};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{device_feed_ok, feed_edge_apart, links_ok};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::{
    leaves_ok, request_map_ok, lemma_chain_extends, lemma_last_input_below,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{
    Depth, ReqId, ReqInput, Served, chain_of, steps_before_on_edges, last_input, leaf_value,
    requests_before_step, steps_before,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::lemma_map_upto;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{optimized_graph, SemanticsEnv};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{
    instantiated, is_pad, parent, EdgeId, OperatorGraph, GraphNodeId, StepGraph, StepId, ValueId,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::input_node;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;

verus! {

/// A step has as many steps before it on an edge in a step graph as in a longer step graph that
/// begins with it.
proof fn lemma_steps_before_prefix(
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
    reveal_with_fuel(steps_before, 1);
    assert(d2.steps[s.0 as int] == d.steps[s.0 as int]);
    assert(parent(d2, s, e) == parent(d, s, e));
    if let Some(p) = parent(d, s, e) {
        lemma_steps_before_prefix(g, d, d2, p, e);
        assert(d2.steps[p.0 as int] == d.steps[p.0 as int]);
        assert(is_pad(g, d2, p) == is_pad(g, d, p));
    }
}

/// **If the other leaves are right in the live run, they are right in the cut run.** `w2` is `w`
/// with its step graph and its table cut at step `n`, and with the same leaf values at the steps
/// that stay. Values that the run holds at steps after the cut change nothing.
pub(crate) proof fn lemma_leaves_cut(
    w: Served,
    w2: Served,
    l: LinksV,
    place: spec_fn(Depth, GraphNodeId) -> TensorDataV,
    request: spec_fn(ReqInput, u64, Depth, GraphNodeId) -> TensorDataV,
    n: nat,
)
    requires
        leaves_ok(w, l, place, request),
        w2.d == w.d,
        w2.sem == w.sem,
        w2.r.step_graph.steps.is_prefix_of(w.r.step_graph.steps),
        w2.r.step_graph.steps.len() == n,
        w2.m == requests_before_step(w.m, n),
        same_below(w.r, w2.r, n),
    ensures
        leaves_ok(w2, l, place, request),
{
    reveal(leaves_ok);
    reveal(same_below);
    let (d, d2) = (w.r.step_graph, w2.r.step_graph);
    let g = optimized_graph(w.d);
    lemma_map_upto(w.m, n);
    assert forall|q: ReqId, s: StepId, x: GraphNodeId|
        #![trigger w2.m[q].own.contains(s), instantiated(optimized_graph(w2.d), w2.r.step_graph, ValueId { step: s, node: x })]
        #![trigger chain_of(w2.r, l, w2.m[q]).contains(s), instantiated(optimized_graph(w2.d), w2.r.step_graph, ValueId { step: s, node: x })]
        w2.m.contains_key(q) && (w2.m[q].own.contains(s) || l.marks(x, LeafDependence::ByPlace)
            && chain_of(w2.r, l, w2.m[q]).contains(s)) && x != l.input_node && instantiated(
            optimized_graph(w2.d),
            w2.r.step_graph,
            ValueId { step: s, node: x },
        ) && input_node(w2.d, x) implies {
        &&& l.marks(x, LeafDependence::ByPlace) || l.marks(x, LeafDependence::ByRequestLocal)
        &&& w2.r.ingress.contains_key(ValueId { step: s, node: x })
        &&& leaf_value(w2, l, place, request, w2.m[q], s, x).meaning(w2.sem.codecs) == Some(
            w2.r.ingress[ValueId { step: s, node: x }],
        )
    } by {
        let (a, b) = (w.m[q], w2.m[q]);
        let f = StepId(a.first_out);
        assert(d.steps[s.0 as int] == d2.steps[s.0 as int]);
        assert(instantiated(g, d, ValueId { step: s, node: x }));
        assert(w2.r.ingress.contains_key(ValueId { step: s, node: x }) == w.r.ingress.contains_key(
            ValueId { step: s, node: x },
        ));
        assert(d.steps[f.0 as int] == d2.steps[f.0 as int]);
        assert(last_input(w2.r, l, b) == last_input(w.r, l, a));
        lemma_last_input_below(w.r, l, a);
        if let Some(y) = last_input(w.r, l, a) {
            lemma_chain_extends(d2, d, l.input_edge, y);
        }
        assert(chain_of(w2.r, l, b) == chain_of(w.r, l, a));
        assert forall|e: EdgeId| #[trigger]
            steps_before(g, d2, s, e) == steps_before(g, d, s, e) by {
            lemma_steps_before_prefix(g, d2, d, s, e);
        }
        assert(steps_before_on_edges(g, d2, s) =~= steps_before_on_edges(g, d, s));
    }
}

/// **The requests of the cut run are placed as the theorem requires**, in the run as the host knows
/// it. The run is read between records: later ones may be in flight or have failed half way, and
/// the session may have linked steps that no record has run.
///
/// `z` is the run `w` as the host knows it (`Lineage::knows_run`): the run itself while no token
/// was learned, and else the run as the claim reads it (`tokens_read`). `w2` is `z` cut to its
/// first `n` steps, with the same leaf values at the steps that stay.
///
/// `steps` is the session's lineage. The caller shows that the run's steps are the session's first
/// ones (`holds_run`), that the graph is the one that the rule's links name (the session builds it
/// from them), and that the run and its table agree with the lines of the run's steps (`behind`,
/// which the session keeps).
///
/// It also shows that the cut run holds the auxiliary inputs that the lines say (`values_held`).
pub(crate) proof fn lemma_cut_requests<O: OpList, R: StepRule<O>>(
    steps: &Lineage,
    pe: SemanticsEnv,
    w: Served,
    z: Served,
    w2: Served,
    rule: R,
    n: nat,
)
    requires
        steps.inv(),
        schema_links(steps.schema()) == step_graph_links(R::links(rule.words())),
        rule_checked::<O, R>(w.d, pe, rule),
        w.r.step_graph.steps.is_prefix_of(steps.step_graph().steps),
        z == (Served { r: z.r, ..w }) && z.r.step_graph.group == R::links(rule.words()).input_edge,
        steps.knows_run(w.r, z.r, R::links(rule.words()), w.sem.codecs),
        n <= w.r.step_graph.steps.len(),
        w2.d == w.d && w2.sem == w.sem && w2.r.step_graph == step_graph_upto(z.r.step_graph, n),
        w2.m == requests_before_step(w.m, n) && same_below(z.r, w2.r, n),
        run_matches_log_inputs(
            w.r,
            R::links(rule.words()),
            w.sem.codecs,
            LineageLog {
                steps: steps.requests().steps.take(w.r.step_graph.steps.len() as int),
                reqs: steps.requests().reqs,
            },
        ),
        map_agrees(
            w,
            R::links(rule.words()),
            LineageLog {
                steps: steps.requests().steps.take(w.r.step_graph.steps.len() as int),
                reqs: steps.requests().reqs,
            },
        ),
        forall|q: ReqId| #[trigger]
            w.m.contains_key(q) ==> steps.requests().reqs[q].last is Some && (
            steps.requests().reqs[q].last->0).0 < w.r.step_graph.steps.len(),
        steps.no_group_crosses(n),
        values_held(w2, R::links(rule.words()), record_below(steps.known_requests(), n))
            && reqs_aux_inputs_keyed(R::links(rule.words()), steps.requests()),
    ensures
        request_map_ok(w2, R::links(rule.words())),
{
    let l = R::links(rule.words());
    reveal(rule_checked);
    lemma_map_upto(w.m, n);
    assert(l.feed matches Some(f) ==> feed_edge_apart(l, f.edge)) by {
        reveal(links_ok);
        reveal(device_feed_ok);
    }
    steps.lemma_known_run(w, z, l);
    assert(z.r.step_graph.steps.len() == w.r.step_graph.steps.len()
        <= steps.step_graph().steps.len());
    assert forall|q: ReqId| #[trigger]
        w.m.contains_key(q) implies steps.requests().reqs.contains_key(q) by {
        reveal(map_agrees);
        reveal(entry_agrees);
    }
    assert(table_keyed(w2, l, record_below(steps.known_requests(), n))) by {
        reveal(reqs_aux_inputs_keyed);
        steps.lemma_table_below(w2, l, n);
    }
    steps.lemma_request_map_below(z, w2, l, n);
}

} // verus!
