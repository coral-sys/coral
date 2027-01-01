//! **One unit over the seen run** (`lemma_seen_unit`). Three kinds of unit, each through the core's
//! unit step as it is:
//! - a unit that computes something and no join reads no leaf that differs, so the seen world takes
//!   it as it is;
//! - a copy computes nothing, so it asks nothing of the world: a world whose values have no inputs
//!   (`flat_world`) takes it over the leaves as memory holds them;
//! - a unit that computes a join, alone or beside other nodes, goes in the run's own world, over
//!   what it found in memory (`found_env`): the placeholder in the leaf, and the read word at the
//!   fed output. What comes out for the join is the join of the placeholder and the word, and
//!   `join_right` makes it the join of the word alone. Every other node takes what it takes in the
//!   seen run.
mod beside;
mod joined;
pub(crate) mod same;

#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::piece::{lemma_carry_moves, lemma_extended_moves};
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::env_facts::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use coral_spec::execution::kernel_contract::{KernelContract, Unit, UnitEvent};
use coral_spec::model::eval::Env;
use coral_spec::execution::memory::Names;
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use same::{
    lemma_defined_node, lemma_held_leaf, lemma_holds_agree, lemma_other_edge, lemma_port_agree,
    lemma_stage_same, lemma_window_same,
};

#[cfg(verus_keep_ghost)]
use joined::lemma_join_unit;

verus! {

/// Each read word is as long as its value, and no padding step has one.
#[verifier::opaque]
pub open spec fn words_sized(d: Deployment, r: Run, a: TokenSources, rd: Seq<Emission>) -> bool {
    forall|id: ValueId|
        (#[trigger] word_out(rd, a, id)) matches Some(t) ==> t.len() == (optimized_graph(d).lens)(
            id,
        ) && !is_pad(optimized_graph(d), r.step_graph, id.step)
}

/// What unit `u` of invocation `j` needs: `lemma_unit_step`'s premises, with the binding of the run
/// as it was, the seen world explained by `env`, and the inputs in memory under the leaves as held.
#[verifier::opaque]
pub open spec fn unit_ready(sn: ReadRun, j: int, u: int, taint: ISet<ValueId>, env: Env) -> bool {
    let st = sn.r.invocations[j];
    let (k, un, ev) = (contract_of(sn.d, st.plan, u), plan_unit(sn.d, st.plan, u), st.units[u]);
    &&& 0 <= j < sn.r.invocations.len() && 0 <= u < st.units.len() && 0 <= st.plan
        < sn.d.plans.len() && u < sn.d.plans[st.plan as int].units.len()
    &&& event_chain_ok(ev) && step_graph_wf(sn.r.step_graph)
    &&& binding_ok(
        evaluation_context_of(sn.sem, sn.d, sn.r),
        k,
        un.binding,
        ev.args,
        st.names,
        entry(ev),
    )
    &&& words_stable(k, un.binding, ev)
    &&& meets_frame(k, sn.sem.codecs, ev)
    &&& all_int_pre(k, ev)
    &&& explains(evaluation_context_of(sn.sem, sn.d, seen_run(sn.r, sn.a, sn.rd)), taint, env)
    &&& explains(evaluation_context_of(sn.sem, sn.d, sn.r), taint, leaf_env(sn.d, sn.r))
    &&& inputs_hold(
        sn.sem.codecs,
        entry(ev),
        ev.args,
        st.names,
        k,
        un.binding,
        as_held(sn.d, sn.r, sn.a, env),
    )
    &&& fresh(env, k, un.binding, ev, st.names)
    &&& unit_taint(sn.sem, k, un.binding, ev, st.names).subset_of(taint)
}

/// What unit `u` of invocation `j` gives.
#[verifier::opaque]
pub open spec fn unit_gives(sn: ReadRun, j: int, u: int, taint: ISet<ValueId>, env: Env) -> bool {
    let st = sn.r.invocations[j];
    let (k, un, ev) = (contract_of(sn.d, st.plan, u), plan_unit(sn.d, st.plan, u), st.units[u]);
    let env1 = seen_extend(sn, st, u, env);
    &&& env.submap_of(env1)
    &&& forall|id: ValueId| #[trigger]
        env1.contains_key(id) <==> env.contains_key(id) || defines(k, un.binding, ev, st.names, id)
    &&& explains(evaluation_context_of(sn.sem, sn.d, seen_run(sn.r, sn.a, sn.rd)), taint, env1)
    &&& outputs_hold(
        sn.sem.codecs,
        exit(ev),
        ev.args,
        st.names,
        k,
        un.binding,
        as_held(sn.d, sn.r, sn.a, env1),
    )
}

// ---------------------------------------------------------------- Valuations that agree where
// memory looks
/// Two valuations agree on the values of node `n`.
spec fn agree_on(e1: Env, e2: Env, n: GraphNodeId) -> bool {
    forall|id: ValueId|
        id.node == n && #[trigger] e1.contains_key(id) ==> e2.contains_key(id) && e2[id] == e1[id]
}

// ---------------------------------------------------------------- A unit that computes something
// else
/// A node that is no copy of the join neither reads the leaf nor looks back over a feed edge.
proof fn lemma_other_node_reads(d: Deployment, a: TokenSources, n: GraphNodeId, x: int)
    requires
        join_placed(d, a),
        optimized_graph(d).nodes.contains_key(n) && !a.joins.contains(n),
        0 <= x < optimized_graph(d).nodes[n].inputs.len(),
    ensures
        optimized_graph(d).nodes[n].inputs[x].source != a.leaf,
        is_feed(a, optimized_graph(d).nodes[n].inputs[x].window.edge) ==> !looks_back(
            optimized_graph(d).nodes[n].inputs[x],
        ),
{
    reveal(join_placed);
}

proof fn lemma_binding_seen(
    sn: ReadRun,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        join_placed(sn.d, sn.a),
        step_graph_wf(sn.r.step_graph),
        !has_join(b, sn.a),
        binding_ok(evaluation_context_of(sn.sem, sn.d, sn.r), k, b, args, names, m),
    ensures
        binding_ok(
            evaluation_context_of(sn.sem, sn.d, seen_run(sn.r, sn.a, sn.rd)),
            k,
            b,
            args,
            names,
            m,
        ),
{
    reveal(operand_follows);
    reveal(join_reads);
    reveal(has_join);
    reveal(is_source);
    let (w, z) = (
        evaluation_context_of(sn.sem, sn.d, sn.r),
        evaluation_context_of(sn.sem, sn.d, seen_run(sn.r, sn.a, sn.rd)),
    );
    lemma_seen_rest(sn.r, sn.a, sn.rd);
    lemma_stage_same(optimized_graph(sn.d), sn.r, sn.a, sn.rd);
    assert forall|i: int, bi: int, x: int|
        0 <= i < item_count(m, args, k) && 0 <= bi < k.body.len() && 0 <= x
            < k.body[bi].args.len() implies #[trigger] members_exact(
        z,
        k,
        b,
        args,
        names,
        m,
        i,
        bi,
        x,
    ) by {
        assert(members_exact(w, k, b, args, names, m, i, bi, x));
        let n = b.body_nodes[bi];
        assert(b.body_nodes.contains(n));
        assert(!joins_as(b, sn.a, n));
        lemma_other_node_reads(sn.d, sn.a, n, x);
        let gi = optimized_graph(sn.d).nodes[n].inputs[x];
        if let Some(s) = item_step(m, args, names, b, i) {
            lemma_window_same(sn.r, sn.a, sn.rd, s, gi.window);
            if k.body[bi].args[x] is Carry {
                assert(operand_follows(w.operator_graph, k, b, bi, x));
                reveal(carry_follows);
                assert(!is_feed(sn.a, gi.window.edge));
                assert forall|d: nat| #[trigger]
                    ancestor(w.step_graph, s, gi.window.edge, d) == ancestor(
                        z.step_graph,
                        s,
                        gi.window.edge,
                        d,
                    ) by {
                    lemma_other_edge(sn.r, sn.a, sn.rd, s, gi.window.edge, d);
                }
                lemma_carry_moves(w, z, gi, k, b, ItemContext { args, names, m, i, s });
            }
            lemma_extended_moves(w, z, gi, k, b, ItemContext { args, names, m, i, s });
        }
    }
    assert forall|p: int| 0 <= p < k.inputs.len() implies port_zero_ok(
        z,
        k,
        #[trigger] k.inputs[p],
        b.inputs[p],
        args,
        names,
        m,
    ) by {
        assert(port_zero_ok(w, k, k.inputs[p], b.inputs[p], args, names, m));
    }
    assert(zero_points_ok(z, k, b, args, names, m));
    assert(coverage_ok(z, k, b, args, names, m));
    // The two conditions on an operator's kind, named by the body: the solver looks for a fact on a
    // node only where the node itself is asked for.
    assert forall|bi: int| 0 <= bi < k.body.len() implies z.operator_graph.kinds.contains_key(
        (#[trigger] k.body[bi]).op,
    ) && (z.operator_graph.kinds[k.body[bi].op] is Continuous
        || z.operator_graph.kinds[k.body[bi].op] is Discrete) by {
        assert(w.operator_graph.nodes.contains_key(b.body_nodes[bi]));
    }
}

proof fn lemma_plain_unit(sn: ReadRun, j: int, u: int, taint: ISet<ValueId>, env: Env)
    requires
        join_placed(sn.d, sn.a),
        join_apart(sn.d, sn.a),
        unit_ready(sn, j, u, taint, env),
        !has_join(plan_unit(sn.d, sn.r.invocations[j].plan, u).binding, sn.a),
        contract_of(sn.d, sn.r.invocations[j].plan, u).body.len() > 0,
    ensures
        unit_gives(sn, j, u, taint, env),
{
    reveal(join_reads);
    reveal(has_join);
    reveal(is_source);
    reveal(unit_ready);
    reveal(unit_gives);
    let st = sn.r.invocations[j];
    let (k, un, ev) = (contract_of(sn.d, st.plan, u), plan_unit(sn.d, st.plan, u), st.units[u]);
    let (b, m, args) = (un.binding, entry(ev), ev.args);
    let (w, z) = (
        evaluation_context_of(sn.sem, sn.d, sn.r),
        evaluation_context_of(sn.sem, sn.d, seen_run(sn.r, sn.a, sn.rd)),
    );
    let held = as_held(sn.d, sn.r, sn.a, env);
    lemma_binding_seen(sn, k, b, args, st.names, m);
    assert(sn.d.plans[st.plan as int].units[u] == un);
    assert forall|p: int| 0 <= p < k.inputs.len() implies (#[trigger] b.inputs[p]).node
        != sn.a.leaf by {
        reveal(join_apart);
        assert(unit_apart(k, plan_unit(sn.d, st.plan, u).binding, sn.a));
        reveal(unit_apart);
    }
    assert(inputs_hold(sn.sem.codecs, m, args, st.names, k, b, env)) by {
        assert forall|p: int| 0 <= p < k.inputs.len() implies port_stored(
            sn.sem.codecs,
            m,
            args,
            st.names,
            #[trigger] k.inputs[p],
            b.inputs[p],
            env,
        ) by {
            lemma_port_agree(
                sn.sem.codecs,
                m,
                args,
                st.names,
                k.inputs[p],
                b.inputs[p],
                (held, env),
            );
        }
    }
    assert(sem_of(z) == sn.sem && sem_of(w) == sn.sem);
    lemma_unit_step(z, un, k, ev, st.names, taint, env);
    let env1 = seen_extend(sn, st, u, env);
    assert forall|id: ValueId| #[trigger]
        defines(k, b, ev, st.names, id) implies !sn.a.joins.contains(id.node) && id.node
        != sn.a.leaf by {
        lemma_defined_node(k, b, ev, st.names, id);
        assert(!joins_as(b, sn.a, id.node));
        reveal(join_placed);
        let bi = choose|bi: int| 0 <= bi < b.body_nodes.len() && b.body_nodes[bi] == id.node;
        assert(w.operator_graph.nodes[b.body_nodes[bi]].op == k.body[bi].op);
    }
    assert(env1 =~= extend(z, un, k, ev, st.names, env));
    let held1 = as_held(sn.d, sn.r, sn.a, env1);
    assert forall|o: int| 0 <= o < k.outputs.len() implies holds(
        sn.sem.codecs,
        exit(ev),
        args,
        st.names,
        MemAssert::Stores { view: #[trigger] k.outputs[o].view, target: b.outputs[o] },
        held1,
    ) by {
        assert(output_follows(k, b, o));
        assert(b.outputs[o].node != sn.a.leaf) by {
            if let Operand::Body(bi) = k.outputs[o].source {
                reveal(join_placed);
                assert(w.operator_graph.nodes[b.body_nodes[bi as int]].op == k.body[bi as int].op);
            }
        }
        lemma_holds_agree(
            sn.sem.codecs,
            exit(ev),
            args,
            st.names,
            k.outputs[o].view,
            b.outputs[o],
            (env1, held1),
        );
    }
}

// ---------------------------------------------------------------- A copy
/// The world in which no value has an input, and every result is right.
pub closed spec fn flat_world(sem: Sem, d: Deployment, r: Run) -> EvaluationContext {
    let g = optimized_graph(d);
    EvaluationContext {
        operator_graph: OperatorGraph {
            nodes: IMap::new(
                |x: GraphNodeId| g.nodes.contains_key(x),
                |x: GraphNodeId| GraphNode { inputs: Seq::empty(), ..g.nodes[x] },
            ),
            kinds: IMap::new(|o: OpId| true, |o: OpId| OpKind::Continuous),
            ..g
        },
        step_graph: r.step_graph,
        policy: OperatorSemantics {
            rel: |o: OpId, ins: Seq<Seq<Tensor>>, t: Tensor| true,
            ..sem.policy
        },
        codecs: sem.codecs,
        ingress: r.ingress,
        weights: r.weights,
    }
}

/// The flat world reads memory by the same number formats, and has the run's steps.
pub proof fn lemma_flat_fields(sem: Sem, d: Deployment, r: Run)
    ensures
        flat_world(sem, d, r).codecs == sem.codecs,
        flat_world(sem, d, r).step_graph == r.step_graph,
{
}

/// The flat world asks of a value only its length, and zero at a padding step.
pub proof fn lemma_flat_explained(sem: Sem, d: Deployment, r: Run, env: Env)
    requires
        forall|id: ValueId| #[trigger]
            env.contains_key(id) ==> {
                &&& instantiated(optimized_graph(d), r.step_graph, id)
                &&& env[id] is Ok ==> ok_value(env[id]).len() == (optimized_graph(d).lens)(id)
                &&& is_pad(optimized_graph(d), r.step_graph, id.step) ==> env[id] == Outcome::Ok(
                    zero_tensor((optimized_graph(d).lens)(id)),
                )
            },
    ensures
        explains(flat_world(sem, d, r), ISet::full(), env),
{
    let w = flat_world(sem, d, r);
    assert forall|id: ValueId| #[trigger] env.contains_key(id) implies node_ok(
        w,
        ISet::full(),
        env,
        id,
    ) by {
        assert(input_ids(w.operator_graph, w.step_graph, id).len() == 0);
        assert(instantiated(w.operator_graph, w.step_graph, id));
        assert(is_pad(w.operator_graph, w.step_graph, id.step) == is_pad(
            optimized_graph(d),
            r.step_graph,
            id.step,
        ));
        assert(ok_values(env, input_ids(w.operator_graph, w.step_graph, id)).len() == 0);
    }
}

/// Each value of the valuation with the leaves as held is of the graph, has its length, and is zero
/// at a padding step: what `lemma_flat_explained` asks.
proof fn lemma_held_sized(sn: ReadRun, taint: ISet<ValueId>, env: Env)
    requires
        join_placed(sn.d, sn.a),
        explains(evaluation_context_of(sn.sem, sn.d, seen_run(sn.r, sn.a, sn.rd)), taint, env),
        explains(evaluation_context_of(sn.sem, sn.d, sn.r), taint, leaf_env(sn.d, sn.r)),
    ensures
        forall|id: ValueId| #[trigger]
            as_held(sn.d, sn.r, sn.a, env).contains_key(id) ==> {
                &&& instantiated(optimized_graph(sn.d), sn.r.step_graph, id)
                &&& as_held(sn.d, sn.r, sn.a, env)[id] is Ok ==> ok_value(
                    as_held(sn.d, sn.r, sn.a, env)[id],
                ).len() == (optimized_graph(sn.d).lens)(id)
                &&& is_pad(optimized_graph(sn.d), sn.r.step_graph, id.step) ==> as_held(
                    sn.d,
                    sn.r,
                    sn.a,
                    env,
                )[id] == Outcome::Ok(zero_tensor((optimized_graph(sn.d).lens)(id)))
            },
{
    let held = as_held(sn.d, sn.r, sn.a, env);
    lemma_stage_same(optimized_graph(sn.d), sn.r, sn.a, sn.rd);
    lemma_seen_rest(sn.r, sn.a, sn.rd);
    assert forall|id: ValueId| #[trigger] held.contains_key(id) implies {
        &&& instantiated(optimized_graph(sn.d), sn.r.step_graph, id)
        &&& held[id] is Ok ==> ok_value(held[id]).len() == (optimized_graph(sn.d).lens)(id)
        &&& is_pad(optimized_graph(sn.d), sn.r.step_graph, id.step) ==> held[id] == Outcome::Ok(
            zero_tensor((optimized_graph(sn.d).lens)(id)),
        )
    } by {
        assert(env.contains_key(id));
        assert(node_ok(
            evaluation_context_of(sn.sem, sn.d, seen_run(sn.r, sn.a, sn.rd)),
            taint,
            env,
            id,
        ));
        if id.node == sn.a.leaf {
            lemma_held_leaf(sn, taint, env, id);
        }
    }
}

/// A binding of a unit without a body that the run's world takes, the flat world takes: nothing is
/// asked of a node.
pub proof fn lemma_binding_flat(
    sn: ReadRun,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        binding_ok(evaluation_context_of(sn.sem, sn.d, sn.r), k, b, args, names, m),
        k.body.len() == 0,
    ensures
        binding_ok(flat_world(sn.sem, sn.d, sn.r), k, b, args, names, m),
{
    reveal(operand_follows);
    let (w, f) = (evaluation_context_of(sn.sem, sn.d, sn.r), flat_world(sn.sem, sn.d, sn.r));
    assert forall|s: StepId| #[trigger]
        is_pad(f.operator_graph, f.step_graph, s) == is_pad(w.operator_graph, w.step_graph, s) by {}
    assert forall|p: int| 0 <= p < k.inputs.len() implies port_zero_ok(
        f,
        k,
        #[trigger] k.inputs[p],
        b.inputs[p],
        args,
        names,
        m,
    ) by {
        assert(port_zero_ok(w, k, k.inputs[p], b.inputs[p], args, names, m));
    }
    assert(zero_points_ok(f, k, b, args, names, m));
    assert(coverage_ok(w, k, b, args, names, m));
    assert(coverage_ok(f, k, b, args, names, m));
    assert forall|p: int| 0 <= p < k.inputs.len() implies #[trigger] mirror_ok(
        f.operator_graph.nodes,
        f.operator_graph.kinds,
        k,
        b,
        p,
    ) by {
        assert(mirror_ok(w.operator_graph.nodes, w.operator_graph.kinds, k, b, p));
    }
}

proof fn lemma_copy_unit(sn: ReadRun, j: int, u: int, taint: ISet<ValueId>, env: Env)
    requires
        join_placed(sn.d, sn.a),
        unit_ready(sn, j, u, taint, env),
        contract_of(sn.d, sn.r.invocations[j].plan, u).body.len() == 0,
    ensures
        unit_gives(sn, j, u, taint, env),
{
    reveal(unit_ready);
    reveal(unit_gives);
    let st = sn.r.invocations[j];
    let (k, un, ev) = (contract_of(sn.d, st.plan, u), plan_unit(sn.d, st.plan, u), st.units[u]);
    let held = as_held(sn.d, sn.r, sn.a, env);
    let f = flat_world(sn.sem, sn.d, sn.r);
    assert forall|id: ValueId| !#[trigger] defines(k, un.binding, ev, st.names, id) by {}
    lemma_held_sized(sn, taint, env);
    lemma_flat_explained(sn.sem, sn.d, sn.r, held);
    lemma_binding_flat(sn, k, un.binding, ev.args, st.names, entry(ev));
    lemma_unit_step(f, un, k, ev, st.names, ISet::full(), held);
    assert(extend(f, un, k, ev, st.names, held) =~= held);
    assert(seen_extend(sn, st, u, env) =~= env);
}

proof fn lemma_kept_submap(e: Env, e1: Env)
    requires
        kept(e, e1),
    ensures
        e.submap_of(e1),
{
    assert forall|id: ValueId| #[trigger] e.dom().contains(id) implies #[trigger] e1.dom().contains(
        id,
    ) && e[id] == e1[id] by {
        assert(e.contains_key(id));
    }
}

/// A value is explained as before when the valuation grows.
proof fn lemma_node_kept(w: EvaluationContext, taint: ISet<ValueId>, e: Env, e1: Env, id: ValueId)
    requires
        node_ok(w, taint, e, id),
        kept(e, e1),
    ensures
        node_ok(w, taint, e1, id),
{
    let n = w.operator_graph.nodes[id.node];
    let ids = input_ids(w.operator_graph, w.step_graph, id);
    assert(e.contains_key(id));
    if !is_pad(w.operator_graph, w.step_graph, id.step) && !(
    w.operator_graph.kinds[n.op] is ClientInput) && !(w.operator_graph.kinds[n.op] is Weight) {
        assert forall|x: int, y: int|
            0 <= x < ids.len() && 0 <= y < ids[x].len() implies e1.contains_key(
            #[trigger] ids[x][y],
        ) && e1[ids[x][y]] == e[ids[x][y]] by {
            assert(e.contains_key(ids[x][y]));
        }
        assert(all_ok(e1, ids) == all_ok(e, ids));
        assert(ok_values(e1, ids) =~~= ok_values(e, ids));
    }
}

/// **One unit over the seen run**: what `lemma_unit_step` gives of the run, with the word at the
/// leaf and no edge at a step whose word was read.
pub proof fn lemma_seen_unit(sn: ReadRun, j: int, u: int, taint: ISet<ValueId>, env: Env)
    requires
        join_right(sn.sem, sn.d, sn.a),
        join_placed(sn.d, sn.a),
        join_apart(sn.d, sn.a),
        one_feed(sn.r.step_graph, sn.a),
        joins_took_words(sn.sem, sn.d, sn.r, sn.a, sn.rd),
        words_sized(sn.d, sn.r, sn.a, sn.rd),
        unit_ready(sn, j, u, taint, env),
    ensures
        unit_gives(sn, j, u, taint, env),
{
    reveal(has_join);
    reveal(is_source);
    if has_join(plan_unit(sn.d, sn.r.invocations[j].plan, u).binding, sn.a) {
        let join = choose|join: GraphNodeId| #[trigger]
            joins_as(plan_unit(sn.d, sn.r.invocations[j].plan, u).binding, sn.a, join);
        lemma_join_unit(sn, join, j, u, taint, env);
    } else if contract_of(sn.d, sn.r.invocations[j].plan, u).body.len() == 0 {
        lemma_copy_unit(sn, j, u, taint, env);
    } else {
        lemma_plain_unit(sn, j, u, taint, env);
    }
}

} // verus!
