//! What it means that a graph with longer tables is still the caller's model, and the proof that
//! rows added behind the caller's leave it so.
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::{GraphData, RegisteredSpec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::operator_semantics_of;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{
    decided, exact_only_policy, explains, no_codecs, node_ok, ok_value, ok_values,
    choice_lengths_valid, choices_valid, reference_env, Choices, Env, OperatorSemantics, Tensor,
    EvaluationContext,
};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::inputs_have_graph_lengths;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{
    step_graph_wf, input_ids, instantiated, is_pad, OperatorGraph, GraphNodeId, OpId, StepGraph,
    ValueId,
};
#[cfg(verus_keep_ghost)]
use external_graph::Operators;
use vstd::prelude::*;

verus! {

/// The graph `now` under `q` is the model that `was` is under `p`: the same nodes, stages, outputs,
/// lengths and history; every node's operator is in the table of `was`; and each operator of that
/// table has the same kind, exact result and acceptable results. The tables of `now` may hold more.
// verus-lint: allow(no-new-open-spec): what `adopt` promises of the caller's graph; a caller reads it as stated
#[verifier::opaque]
pub open spec fn same_model(
    was: OperatorGraph,
    p: OperatorSemantics,
    now: OperatorGraph,
    q: OperatorSemantics,
) -> bool {
    &&& now.nodes == was.nodes
    &&& now.stages == was.stages
    &&& now.outputs == was.outputs
    &&& now.lens == was.lens
    &&& now.padding == was.padding
    &&& forall|n: GraphNodeId| #[trigger]
        was.nodes.contains_key(n) ==> was.kinds.contains_key(was.nodes[n].op)
    &&& forall|op: OpId| #[trigger]
        was.kinds.contains_key(op) ==> now.kinds.contains_key(op) && now.kinds[op] == was.kinds[op]
    &&& forall|op: OpId, ins: Seq<Seq<Tensor>>|
        was.kinds.contains_key(op) ==> #[trigger] (q.exact)(op, ins) == (p.exact)(op, ins)
    &&& forall|op: OpId, ins: Seq<Seq<Tensor>>, out: Tensor|
        was.kinds.contains_key(op) ==> #[trigger] (q.rel)(op, ins, out) == (p.rel)(op, ins, out)
}

/// However the choices that the caller's model leaves open are settled (`pick`), `now` under `q`
/// may settle them so too, and has then the very reference runs that the caller's graph `was` has
/// under `p`. So what `rewrites_keep_reference` says of the values of `now` it says of the
/// caller's.
// verus-lint: allow(no-new-open-spec): what `adopt` promises of the caller's graph; a caller reads it as stated
#[verifier::opaque]
pub open spec fn same_reference_runs(
    was: OperatorGraph,
    p: OperatorSemantics,
    now: OperatorGraph,
    q: OperatorSemantics,
) -> bool {
    forall|pick: Choices| #[trigger]
        choices_valid(p, was, pick) ==> {
            &&& choices_valid(q, now, pick)
            &&& forall|
                step_graph: StepGraph,
                ingress: IMap<ValueId, Tensor>,
                weights: IMap<GraphNodeId, Tensor>,
                env: Env,
            | #[trigger]
                reference_env(decided(q, pick), now, step_graph, ingress, weights, env)
                    == reference_env(decided(p, pick), was, step_graph, ingress, weights, env)
        }
}

/// Rows behind the caller's change nothing that the caller's graph says, if each of its nodes names
/// an operator of its own table.
pub proof fn lemma_same_model(
    was: GraphData,
    ops: Seq<RegisteredSpec>,
    now: GraphData,
    more: Seq<RegisteredSpec>,
)
    requires
        now.nodes == was.nodes && now.stages == was.stages && now.lens == was.lens && now.padding
            == was.padding,
        was.kinds@.len() == ops.len() <= now.kinds@.len(),
        forall|o: int| 0 <= o < ops.len() ==> #[trigger] now.kinds@[o] == was.kinds@[o],
        forall|b: int| 0 <= b < was.nodes@.len() ==> (#[trigger] was.nodes@[b]).op < ops.len(),
    ensures
        same_model(
            was.den(),
            operator_semantics_of::<Operators>(ops),
            now.den(),
            operator_semantics_of::<Operators>(ops + more),
        ),
{
    reveal(GraphData::den);
    reveal(operator_semantics_of);
    reveal(same_model);
    let (g, h, p, q) = (
        was.den(),
        now.den(),
        operator_semantics_of::<Operators>(ops),
        operator_semantics_of::<Operators>(ops + more),
    );
    assert(h.nodes =~= g.nodes);
    assert(h.stages =~= g.stages);
    assert(h.outputs =~= g.outputs);
    assert(h.lens =~= g.lens);
    assert forall|n: GraphNodeId| #[trigger] g.nodes.contains_key(n) implies g.kinds.contains_key(
        g.nodes[n].op,
    ) by {
        assert(g.nodes[n] == was.nodes@[n.base as int].den());
    }
    assert forall|op: OpId| #[trigger] g.kinds.contains_key(op) implies h.kinds.contains_key(op)
        && h.kinds[op] == g.kinds[op] by {
        assert(now.kinds@[op.0 as int] == was.kinds@[op.0 as int]);
    }
    assert forall|op: OpId, ins: Seq<Seq<Tensor>>| g.kinds.contains_key(op) implies #[trigger] (
    q.exact)(op, ins) == (p.exact)(op, ins) by {
        assert((ops + more)[op.0 as int] == ops[op.0 as int]);
    }
    assert forall|op: OpId, ins: Seq<Seq<Tensor>>, out: Tensor|
        g.kinds.contains_key(op) implies #[trigger] (q.rel)(op, ins, out) == (p.rel)(
        op,
        ins,
        out,
    ) by {
        assert((ops + more)[op.0 as int] == ops[op.0 as int]);
    }
}

/// The world in which `reference_env` reads the graph `g`.
spec fn reference_world(
    p: OperatorSemantics,
    g: OperatorGraph,
    step_graph: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
) -> EvaluationContext {
    EvaluationContext {
        operator_graph: g,
        step_graph,
        policy: exact_only_policy(p),
        codecs: no_codecs(),
        ingress,
        weights,
    }
}

/// One value is right in the one graph exactly when it is in the other.
proof fn lemma_same_node(
    was: OperatorGraph,
    p: OperatorSemantics,
    now: OperatorGraph,
    q: OperatorSemantics,
    step_graph: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    env: Env,
    id: ValueId,
)
    requires
        same_model(was, p, now, q),
    ensures
        node_ok(reference_world(q, now, step_graph, ingress, weights), ISet::empty(), env, id)
            == node_ok(
            reference_world(p, was, step_graph, ingress, weights),
            ISet::empty(),
            env,
            id,
        ),
{
    reveal(same_model);
    let (v, w) = (
        reference_world(p, was, step_graph, ingress, weights),
        reference_world(q, now, step_graph, ingress, weights),
    );
    assert(input_ids(now, step_graph, id) == input_ids(was, step_graph, id));
    assert(instantiated(now, step_graph, id) == instantiated(was, step_graph, id));
    assert(is_pad(now, step_graph, id.step) == is_pad(was, step_graph, id.step));
    if instantiated(was, step_graph, id) {
        let op = was.nodes[id.node].op;
        let ins = ok_values(env, input_ids(was, step_graph, id));
        assert(was.kinds.contains_key(op));
        assert((q.exact)(op, ins) == (p.exact)(op, ins));
        assert((w.policy.rel)(op, ins, ok_value(env[id])) == (v.policy.rel)(
            op,
            ins,
            ok_value(env[id]),
        ));
    }
}

/// The two graphs have the same reference runs.
pub proof fn lemma_same_reference(
    was: OperatorGraph,
    p: OperatorSemantics,
    now: OperatorGraph,
    q: OperatorSemantics,
    step_graph: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    env: Env,
)
    requires
        same_model(was, p, now, q),
    ensures
        reference_env(q, now, step_graph, ingress, weights, env) == reference_env(
            p,
            was,
            step_graph,
            ingress,
            weights,
            env,
        ),
{
    let (v, w) = (
        reference_world(p, was, step_graph, ingress, weights),
        reference_world(q, now, step_graph, ingress, weights),
    );
    assert forall|id: ValueId| #[trigger] env.contains_key(id) implies node_ok(
        w,
        ISet::empty(),
        env,
        id,
    ) == node_ok(v, ISet::empty(), env, id) by {
        lemma_same_node(was, p, now, q, step_graph, ingress, weights, env, id);
    }
    assert(explains(w, ISet::empty(), env) == explains(v, ISet::empty(), env));
}

/// Settling the open choices in the same way keeps the two graphs one model.
proof fn lemma_same_decided(
    was: OperatorGraph,
    p: OperatorSemantics,
    now: OperatorGraph,
    q: OperatorSemantics,
    pick: Choices,
)
    requires
        same_model(was, p, now, q),
    ensures
        same_model(was, decided(p, pick), now, decided(q, pick)),
{
    reveal(same_model);
    let (d, e) = (decided(p, pick), decided(q, pick));
    assert forall|op: OpId, ins: Seq<Seq<Tensor>>| was.kinds.contains_key(op) implies #[trigger] (
    e.exact)(op, ins) == (d.exact)(op, ins) by {
        assert((q.exact)(op, ins) == (p.exact)(op, ins));
    }
    assert forall|op: OpId, ins: Seq<Seq<Tensor>>, out: Tensor|
        was.kinds.contains_key(op) implies #[trigger] (e.rel)(op, ins, out) == (d.rel)(
        op,
        ins,
        out,
    ) by {
        assert((q.exact)(op, ins) == (p.exact)(op, ins));
    }
}

/// A way to settle the caller's open choices is one for the longer tables too.
proof fn lemma_same_pick(
    was: OperatorGraph,
    p: OperatorSemantics,
    now: OperatorGraph,
    q: OperatorSemantics,
    pick: Choices,
)
    requires
        same_model(was, p, now, q),
        choices_valid(p, was, pick),
    ensures
        choices_valid(q, now, pick),
{
    reveal(same_model);
    reveal(choices_valid);
    reveal(choice_lengths_valid);
    assert forall|op: OpId, ins: Seq<Seq<Tensor>>| (#[trigger] pick(op, ins)) is Some implies {
        &&& now.kinds.contains_key(op) && now.kinds[op] is Discrete
        &&& (q.exact)(op, ins) is None && (q.rel)(op, ins, pick(op, ins)->Some_0)
    } by {
        let t = pick(op, ins)->Some_0;
        assert(was.kinds.contains_key(op));
        assert((q.exact)(op, ins) == (p.exact)(op, ins));
        assert((q.rel)(op, ins, t) == (p.rel)(op, ins, t));
    }
    assert forall|step_graph: StepGraph, v: ValueId, ins: Seq<Seq<Tensor>>|
        #![trigger inputs_have_graph_lengths(now, step_graph, v, ins), pick(now.nodes[v.node].op, ins)]
        step_graph_wf(step_graph) && now.nodes.contains_key(v.node) && instantiated(
            now,
            step_graph,
            v,
        ) && !is_pad(now, step_graph, v.step) && inputs_have_graph_lengths(now, step_graph, v, ins)
            && pick(now.nodes[v.node].op, ins) is Some implies pick(
        now.nodes[v.node].op,
        ins,
    )->Some_0.len() == (now.lens)(v) by {
        assert(input_ids(now, step_graph, v) == input_ids(was, step_graph, v));
        assert(inputs_have_graph_lengths(was, step_graph, v, ins));
        assert(instantiated(was, step_graph, v) && !is_pad(was, step_graph, v.step));
        assert(pick(was.nodes[v.node].op, ins) is Some);
    }
    assert(choice_lengths_valid(now, pick));
}

/// One model has one set of reference runs, however its open choices are settled.
pub proof fn lemma_same_reference_runs(
    was: OperatorGraph,
    p: OperatorSemantics,
    now: OperatorGraph,
    q: OperatorSemantics,
)
    requires
        same_model(was, p, now, q),
    ensures
        same_reference_runs(was, p, now, q),
{
    reveal(same_reference_runs);
    assert forall|pick: Choices| #[trigger] choices_valid(p, was, pick) implies {
        &&& choices_valid(q, now, pick)
        &&& forall|
            step_graph: StepGraph,
            ingress: IMap<ValueId, Tensor>,
            weights: IMap<GraphNodeId, Tensor>,
            env: Env,
        | #[trigger]
            reference_env(decided(q, pick), now, step_graph, ingress, weights, env)
                == reference_env(decided(p, pick), was, step_graph, ingress, weights, env)
    } by {
        lemma_same_pick(was, p, now, q, pick);
        lemma_same_decided(was, p, now, q, pick);
        assert forall|
            step_graph: StepGraph,
            ingress: IMap<ValueId, Tensor>,
            weights: IMap<GraphNodeId, Tensor>,
            env: Env,
        | #[trigger]
            reference_env(decided(q, pick), now, step_graph, ingress, weights, env)
                == reference_env(decided(p, pick), was, step_graph, ingress, weights, env) by {
            lemma_same_reference(
                was,
                decided(p, pick),
                now,
                decided(q, pick),
                step_graph,
                ingress,
                weights,
                env,
            );
        }
    }
}

} // verus!
