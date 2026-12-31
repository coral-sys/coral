//! **One unit over the seen run** (`lemma_seen_unit`). Three kinds of unit, each through the core's
//! `lemma_unit_step` as it is:
//! - a unit that computes something else than the join reads no leaf that differs, so the seen
//!   world takes it as it is;
//! - a copy computes nothing, so it asks nothing of the world: a world whose values have no inputs
//!   (`flat_world`) takes it over the leaves as memory holds them;
//! - the unit of the join goes over the leaf as memory holds it and the read word at the edge
//!   (`join_env`), in a world where only the join has inputs. What comes out is the join of the
//!   placeholder and the word, and `join_right` makes it the join of the word alone.
mod joins;
mod made;
mod same;

#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::piece::lemma_carry_moves;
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
use made::lemma_join_unit;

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
        assert(sn.d.plans[st.plan as int].units[u].binding.inputs[p] == b.inputs[p]);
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
/// The world in which no value has an input, but those of node `n`, and every result is right that
/// has none.
pub closed spec fn flat_world(
    sem: Sem,
    d: Deployment,
    r: Run,
    n: Option<GraphNodeId>,
) -> EvaluationContext {
    let g = optimized_graph(d);
    EvaluationContext {
        operator_graph: OperatorGraph {
            nodes: IMap::new(
                |x: GraphNodeId| g.nodes.contains_key(x),
                |x: GraphNodeId|
                    if n == Some(x) {
                        g.nodes[x]
                    } else {
                        GraphNode { inputs: Seq::empty(), ..g.nodes[x] }
                    },
            ),
            kinds: IMap::new(|o: OpId| true, |o: OpId| OpKind::Continuous),
            ..g
        },
        step_graph: r.step_graph,
        policy: OperatorSemantics {
            rel: |o: OpId, ins: Seq<Seq<Tensor>>, t: Tensor|
                ins.len() == 0 || (sem.policy.rel)(o, ins, t),
            ..sem.policy
        },
        codecs: sem.codecs,
        ingress: r.ingress,
        weights: r.weights,
    }
}

/// The flat world reads memory by the same number formats, and has the run's steps.
pub proof fn lemma_flat_fields(sem: Sem, d: Deployment, r: Run, n: Option<GraphNodeId>)
    ensures
        flat_world(sem, d, r, n).codecs == sem.codecs,
        flat_world(sem, d, r, n).step_graph == r.step_graph,
{
}

/// The flat world asks of a value only its length, and zero at a padding step.
pub proof fn lemma_flat_explained(sem: Sem, d: Deployment, r: Run, n: Option<GraphNodeId>, env: Env)
    requires
        forall|id: ValueId| #[trigger]
            env.contains_key(id) ==> {
                &&& instantiated(optimized_graph(d), r.step_graph, id) && n != Some(id.node)
                &&& env[id] is Ok ==> ok_value(env[id]).len() == (optimized_graph(d).lens)(id)
                &&& is_pad(optimized_graph(d), r.step_graph, id.step) ==> env[id] == Outcome::Ok(
                    zero_tensor((optimized_graph(d).lens)(id)),
                )
            },
    ensures
        explains(flat_world(sem, d, r, n), ISet::full(), env),
{
    let w = flat_world(sem, d, r, n);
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

/// Every body node rests on each port that has a copy on another card.
#[verifier::opaque]
pub open spec fn mirrors_rested(k: KernelContract) -> bool {
    forall|p: int, bi: int|
        #![trigger k.inputs[p], k.body[bi]]
        0 <= p < k.inputs.len() && 0 <= bi < k.body.len() && k.inputs[p].mirror is Some
            ==> body_reads(k, bi, k.inputs[p].mirror->Some_0)
}

/// Then the copies are right in every graph, whatever is a leaf there.
proof fn lemma_mirrors_anywhere(
    w: (IMap<GraphNodeId, GraphNode>, IMap<OpId, OpKind>),
    f: (IMap<GraphNodeId, GraphNode>, IMap<OpId, OpKind>),
    k: KernelContract,
    b: Binding,
)
    requires
        mirrors_ok(w.0, w.1, k, b),
        k.body.len() == 0 || mirrors_rested(k),
    ensures
        mirrors_ok(f.0, f.1, k, b),
{
    assert forall|p: int| 0 <= p < k.inputs.len() implies #[trigger] mirror_ok(
        f.0,
        f.1,
        k,
        b,
        p,
    ) by {
        assert(mirror_ok(w.0, w.1, k, b, p));
        if let Some(q) = k.inputs[p].mirror {
            assert forall|bi: int| 0 <= bi < k.body.len() implies #[trigger] body_reads(
                k,
                bi,
                q,
            ) by {
                reveal(mirrors_rested);
                assert(k.body[bi] == k.body[bi]);
            }
        }
    }
}

/// A binding that the run's world takes, the flat world takes: of a body node it asks only what
/// node `n` has. In the flat world nothing is a leaf, and of a mirror of a leaf's value less is
/// asked (`mirror_ok`). So the node of a unit that computes `n` rests on every port that has a
/// mirror. A unit without a body rests on nothing.
pub proof fn lemma_binding_flat(
    sn: ReadRun,
    n: Option<GraphNodeId>,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        binding_ok(evaluation_context_of(sn.sem, sn.d, sn.r), k, b, args, names, m),
        forall|bi: int| 0 <= bi < k.body.len() ==> n == Some(#[trigger] b.body_nodes[bi]),
        k.body.len() == 0 || mirrors_rested(k),
    ensures
        binding_ok(flat_world(sn.sem, sn.d, sn.r, n), k, b, args, names, m),
{
    let (w, f) = (evaluation_context_of(sn.sem, sn.d, sn.r), flat_world(sn.sem, sn.d, sn.r, n));
    assert forall|s: StepId| #[trigger]
        is_pad(f.operator_graph, f.step_graph, s) == is_pad(w.operator_graph, w.step_graph, s) by {}
    assert forall|id: ValueId| #[trigger]
        instantiated(f.operator_graph, f.step_graph, id) == instantiated(
            w.operator_graph,
            w.step_graph,
            id,
        ) by {}
    assert forall|bi: int|
        0 <= bi < k.body.len() implies f.operator_graph.nodes[#[trigger] b.body_nodes[bi]]
        == w.operator_graph.nodes[b.body_nodes[bi]] by {}
    assert forall|bi: int, x: int|
        0 <= bi < k.body.len() && 0 <= x < k.body[bi].args.len() implies #[trigger] operand_follows(
        f.operator_graph,
        k,
        b,
        bi,
        x,
    ) by {
        assert(operand_follows(w.operator_graph, k, b, bi, x));
    }
    assert forall|i: int, bi: int, x: int|
        0 <= i < item_count(m, args, k) && 0 <= bi < k.body.len() && 0 <= x
            < k.body[bi].args.len() implies #[trigger] members_exact(
        f,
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
        if let Some(s) = item_step(m, args, names, b, i) {
            lemma_carry_moves(
                w,
                f,
                w.operator_graph.nodes[b.body_nodes[bi]].inputs[x],
                k,
                b,
                ItemContext { args, names, m, i, s },
            );
        }
    }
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
    assert(coverage_ok(f, k, b, args, names, m));
    assert(mirrors_ok(f.operator_graph.nodes, f.operator_graph.kinds, k, b)) by {
        lemma_mirrors_anywhere(
            (w.operator_graph.nodes, w.operator_graph.kinds),
            (f.operator_graph.nodes, f.operator_graph.kinds),
            k,
            b,
        );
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
    let f = flat_world(sn.sem, sn.d, sn.r, None);
    assert forall|id: ValueId| !#[trigger] defines(k, un.binding, ev, st.names, id) by {}
    lemma_held_sized(sn, taint, env);
    lemma_flat_explained(sn.sem, sn.d, sn.r, None, held);
    lemma_binding_flat(sn, None, k, un.binding, ev.args, st.names, entry(ev));
    lemma_unit_step(f, un, k, ev, st.names, ISet::full(), held);
    assert(extend(f, un, k, ev, st.names, held) =~= held);
    assert(seen_extend(sn, st, u, env) =~= env);
}

// ---------------------------------------------------------------- The unit of the join
/// What the join's unit reads: the leaves as held, and the words that the host has read. The values
/// of `join` itself are left out.
spec fn join_env(
    d: Deployment,
    r: Run,
    a: TokenSources,
    join: GraphNodeId,
    rd: Seq<Emission>,
    env: Env,
) -> Env {
    IMap::new(
        |id: ValueId| env.contains_key(id) && id.node != join,
        |id: ValueId|
            if id.node != a.leaf && word_out(rd, a, id) is Some {
                Outcome::Ok(word_out(rd, a, id)->0)
            } else {
                as_held(d, r, a, env)[id]
            },
    )
}

/// The flat world judges the join's items as the run does.
proof fn lemma_flat_taint(
    sem: Sem,
    d: Deployment,
    r: Run,
    join: GraphNodeId,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
)
    requires
        k.body.len() == 1 && k.body[0].args.len() > 0,
    ensures
        item_tainted(sem_of(flat_world(sem, d, r, Some(join))), k, ev, i) == item_tainted(
            sem,
            k,
            ev,
            i,
        ),
{
    reveal(item_tainted);
    let f = sem_of(flat_world(sem, d, r, Some(join)));
    if let Some(ins) = item_inputs(sem.codecs, entry(ev), ev.args, k, i) {
        assert(body_ins(k, ev, ins, i, 0).len() > 0);
        assert((f.policy.rel)(k.body[0].op, body_ins(k, ev, ins, i, 0), ev.body_values[(i, 0int)])
            == (sem.policy.rel)(
            k.body[0].op,
            body_ins(k, ev, ins, i, 0),
            ev.body_values[(i, 0int)],
        ));
    }
    assert(item_ok(f, k, ev, i) == item_ok(sem, k, ev, i));
}

/// A feed of step `s` brings a fault.
spec fn feed_fault(step_graph: StepGraph, a: TokenSources, s: StepId, e: Env, i: int) -> bool {
    0 <= i < a.feeds.len() && (fed_by(step_graph, a, s, i) matches Some(id) && e.contains_key(id)
        && e[id] is Fault)
}

/// Some feed of step `s` brings a fault. A name, so that no lemma has to match one `exists` with
/// another.
#[verifier::opaque]
spec fn fault_fed(step_graph: StepGraph, a: TokenSources, s: StepId, e: Env) -> bool {
    exists|x: int| #[trigger] feed_fault(step_graph, a, s, e, x)
}

/// A unit as it ran: its contract, the plan's unit, its event and the invocation's names.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost struct, made only by proofs, which plain cargo erases"))]
ghost struct Ran {
    /// The contract.
    k: KernelContract,
    /// The plan's unit.
    un: Unit,
    /// The event.
    ev: UnitEvent,
    /// The invocation's names.
    names: Names,
}

/// Unit `u` of invocation `j`, as it ran.
spec fn ran_of(sn: ReadRun, j: int, u: int) -> Ran {
    let st = sn.r.invocations[j];
    Ran {
        k: contract_of(sn.d, st.plan, u),
        un: plan_unit(sn.d, st.plan, u),
        ev: st.units[u],
        names: st.names,
    }
}

/// Item `i` of the join's unit, which is step `s`: what is asked of the unit, the item and the
/// leaf's value.
#[verifier::opaque]
spec fn join_asked(sn: ReadRun, join: GraphNodeId, ran: Ran, e: Env, i: int, s: StepId) -> bool {
    let id = ValueId { step: s, node: sn.a.leaf };
    &&& join_placed(sn.d, sn.a) && sn.a.joins.contains(join)
    &&& binding_ok(
        evaluation_context_of(sn.sem, sn.d, sn.r),
        ran.k,
        ran.un.binding,
        ran.ev.args,
        ran.names,
        entry(ran.ev),
    )
    &&& ran.k.body.len() == 1 && ran.k.body[0].args.len() == sn.a.feeds.len() + 1
        && ran.un.binding.body_nodes[0] == join
    &&& 0 <= i < item_count(entry(ran.ev), ran.ev.args, ran.k) && item_step(
        entry(ran.ev),
        ran.ev.args,
        ran.names,
        ran.un.binding,
        i,
    ) == Some(s)
    &&& e.contains_key(id) && e[id] is Ok
}

/// The value that operand `x` of the join takes at step `s`, if any: the leaf's for operand 0, else
/// that of feed `x - 1`.
spec fn operand_ids(sn: ReadRun, s: StepId, x: int) -> Seq<ValueId> {
    if x == 0 {
        seq![ValueId { step: s, node: sn.a.leaf }]
    } else {
        match fed_by(sn.r.step_graph, sn.a, s, x - 1) {
            Some(id) => seq![id],
            None => Seq::empty(),
        }
    }
}

/// `id` is a value of copy `join` of the join, in the graph of the run and at no padding step, and
/// the operator of `join` computes: it is no leaf.
spec fn join_there(d: Deployment, r: Run, a: TokenSources, join: GraphNodeId, id: ValueId) -> bool {
    let g = optimized_graph(d);
    &&& a.joins.contains(join) && id.node == join && instantiated(g, r.step_graph, id) && !is_pad(
        g,
        r.step_graph,
        id.step,
    )
    &&& g.kinds.contains_key(g.nodes[join].op) && (g.kinds[g.nodes[join].op] is Continuous
        || g.kinds[g.nodes[join].op] is Discrete)
}

/// What join `id` takes in, in the two valuations: `env` is the seen run's, `je` the unit's. They
/// differ where a word was read: the seen run has it in the leaf, the unit took it over the edge.
#[verifier::opaque]
spec fn join_takes(
    r: Run,
    a: TokenSources,
    join: GraphNodeId,
    rd: Seq<Emission>,
    env: Env,
    je: Env,
    id: ValueId,
) -> bool {
    let (s, leaf) = (id.step, ValueId { step: id.step, node: a.leaf });
    &&& env.contains_key(leaf) && env[leaf] is Ok && je.contains_key(leaf) && je[leaf] is Ok
    &&& word_read(r, a, rd, s) is None ==> je[leaf] == env[leaf]
    &&& word_read(r, a, rd, s) matches Some(t) ==> env[leaf] == Outcome::Ok(t)
    &&& forall|x: int|
        0 <= x < a.feeds.len() ==> (#[trigger] fed_by(r.step_graph, a, s, x) matches Some(o)
            ==> o.node != join && env.contains_key(o) && je.contains_key(o) && je[o]
            == match word_out(rd, a, o) {
            Some(t) => Outcome::Ok(t),
            None => env[o],
        })
}

/// The valuations before and after the join's unit: of the seen run, and of the unit in the flat
/// world.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost struct, made only by proofs, which plain cargo erases"))]
ghost struct Around {
    /// The seen run's, before.
    env: Env,
    /// The unit's, before (`join_env`).
    je: Env,
    /// The seen run's, after.
    env1: Env,
    /// The unit's, after.
    fe: Env,
}

/// What the unit and the seen run make of join `id`: `v`, the value that the unit left, or a fault.
#[verifier::opaque]
spec fn join_made(sn: ReadRun, e: Around, id: ValueId, tainted: bool, v: Tensor) -> bool {
    &&& adds_join(
        e.env,
        e.env1,
        id,
        or_fault(
            tainted || (word_read(sn.r, sn.a, sn.rd, id.step) is None && fault_fed(
                sn.r.step_graph,
                sn.a,
                id.step,
                e.env,
            )),
            v,
        ),
    )
    &&& adds_join(
        e.je,
        e.fe,
        id,
        or_fault(tainted || fault_fed(sn.r.step_graph, sn.a, id.step, e.je), v),
    )
}

/// `e1` is `e` with `v` for join `id`, as far as other nodes and `id` go.
#[verifier::opaque]
spec fn adds_join(e: Env, e1: Env, id: ValueId, v: Outcome) -> bool {
    &&& e1.contains_key(id) && e1[id] == v
    &&& forall|x: ValueId|
        x.node != id.node && #[trigger] e.contains_key(x) ==> e1.contains_key(x) && e1[x] == e[x]
}

/// A fault, if `bad`, or the value `v`.
spec fn or_fault(bad: bool, v: Tensor) -> Outcome {
    if bad {
        Outcome::Fault
    } else {
        Outcome::Ok(v)
    }
}

/// Item `i` of a unit, which computes the join `id` and nothing else.
#[verifier::opaque]
spec fn join_item(sn: ReadRun, join: GraphNodeId, ran: Ran, id: ValueId, i: int) -> bool {
    let (k, b, ev) = (ran.k, ran.un.binding, ran.ev);
    &&& sn.a.joins.contains(join) && id.node == join && b.body_nodes[0] == join
    &&& binding_ok(evaluation_context_of(sn.sem, sn.d, sn.r), k, b, ev.args, ran.names, entry(ev))
    &&& k.body.len() == 1 && k.body[0].args.len() == sn.a.feeds.len() + 1
    &&& 0 <= i < item_count(entry(ev), ev.args, k) && item_step(entry(ev), ev.args, ran.names, b, i)
        == Some(id.step)
    &&& defines(k, b, ev, ran.names, id) && item_and_body_index_of(k, b, ev, ran.names, id) == (
        i,
        0int,
    )
    &&& forall|x: ValueId| x.node != join ==> !#[trigger] defines(k, b, ev, ran.names, x)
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
