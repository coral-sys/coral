//! **A reference that settles the open choices goes past a router; the exact one does not**
//! (`rewrites_keep_reference`).
//!
//! The graph: a client input, a router that picks 0 or 1 (`Discrete`, no exact result), and a copy
//! of what it picked. The exact reading names no value after the router (`example_exact_stops`), so
//! a clause over it holds of nothing there. With the choice settled one way or the other a rollout
//! names them all (`example_settled_goes_on`). A pick that the policy refuses is none
//! (`example_wrong_pick_refused`).
//!
//! **A rewrite that is wrong only after the router** (`control_wrong_after_a_choice`): a law puts
//! "one more" in the place of the copy. The exact reading alone accepts it, since no reference
//! names the copy; with the choice settled it is refused.
#[cfg(verus_keep_ghost)]
use crate::optimization::eval::derive_proof::exact2::lemma_now_steps;
#[cfg(verus_keep_ghost)]
use crate::optimization::eval::expand_lemmas::lemmas::{
    lemma_derive_fields, lemma_derive_node, lemma_expand, lemma_expand_cases,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use vstd::prelude::*;

verus! {

/// Each number of `t`, and one more.
spec fn one_more(t: Tensor) -> Tensor {
    Seq::new(t.len(), |i: int| t[i] + 1real)
}

/// The router (1) accepts 0 and 1 and has no exact result; the copy (2) returns its input's one
/// member, and operator 3 one more than it.
spec fn ex_policy() -> OperatorSemantics {
    OperatorSemantics {
        rel: |o: OpId, cs: Seq<Seq<Tensor>>, t: Tensor|
            if o == OpId(1) {
                t == seq![0real] || t == seq![1real]
            } else {
                cs.len() == 1 && cs[0].len() == 1 && t == (if o == OpId(3) {
                    one_more(cs[0][0])
                } else {
                    cs[0][0]
                })
            },
        exact: |o: OpId, cs: Seq<Seq<Tensor>>|
            if o == OpId(2) && cs.len() == 1 && cs[0].len() == 1 {
                Some(cs[0][0])
            } else if o == OpId(3) && cs.len() == 1 && cs[0].len() == 1 {
                Some(one_more(cs[0][0]))
            } else {
                None
            },
    }
}

spec fn ex_node(n: nat) -> GraphNodeId {
    GraphNodeId { base: n, sub: 0 }
}

/// The law, a wrong one: operator 3 in the place of the copy.
spec fn ex_law(nodes: IMap<GraphNodeId, GraphNode>) -> (
    IMap<GraphNodeId, GraphNode>,
    IMap<GraphNodeId, LenRule>,
) {
    (
        IMap::empty().insert(
            ex_node(2),
            GraphNode { op: OpId(3), inputs: nodes[ex_node(2)].inputs },
        ),
        IMap::empty(),
    )
}

/// Node 0 is the client's, node 1 the router on it, node 2 the copy of the router's pick. Each has
/// one number.
spec fn ex_graph() -> OperatorGraph {
    OperatorGraph {
        nodes: IMap::new(
            |n: GraphNodeId| n.sub == 0 && n.base < 3,
            |n: GraphNodeId|
                GraphNode {
                    op: OpId(n.base),
                    inputs: if n.base == 0 {
                        Seq::empty()
                    } else {
                        seq![Input { source: ex_node((n.base - 1) as nat), window: now() }]
                    },
                },
        ),
        kinds: IMap::new(
            |o: OpId| o.0 < 4,
            |o: OpId|
                if o.0 == 0 {
                    OpKind::ClientInput
                } else if o.0 == 1 {
                    OpKind::Discrete
                } else {
                    OpKind::Continuous
                },
        ),
        laws: LawEnv {
            apply: |l: LawId, m: IMap<GraphNodeId, GraphNode>, n: GraphNodeId|
                if n == ex_node(2) {
                    Some(ex_law(m))
                } else {
                    None
                },
            partition: |o: OpId, a: PartitionAxis, e: nat, p: Seq<ISet<nat>>| None,
        },
        stages: IMap::new(
            |s: StageId| s == StageId(0),
            |s: StageId| ISet::new(|n: GraphNodeId| n.sub == 0 && n.base < 3),
        ),
        outputs: IMap::empty(),
        lens: |v: ValueId| 1,
        padding: PaddingSpec { pad: None, padded: IMap::empty() },
    }
}

/// One step.
spec fn ex_step_graph() -> StepGraph {
    StepGraph {
        steps: seq![Step { stage: StageId(0), parents: IMap::empty(), last: StepId(0) }],
        group: EdgeId(0),
    }
}

spec fn ex_value(n: nat) -> ValueId {
    ValueId { step: StepId(0), node: ex_node(n) }
}

/// The client sends 5.
spec fn ex_ingress() -> IMap<ValueId, Tensor> {
    IMap::empty().insert(ex_value(0), seq![5real])
}

/// The router picks `c`, whatever it reads.
spec fn ex_pick(c: real) -> Choices {
    |o: OpId, cs: Seq<Seq<Tensor>>|
        if o == OpId(1) {
            Some(seq![c])
        } else {
            None
        }
}

/// The rollout in which it picked `c`.
spec fn ex_env(c: real) -> Env {
    IMap::empty().insert(ex_value(0), Outcome::Ok(seq![5real])).insert(
        ex_value(1),
        Outcome::Ok(seq![c]),
    ).insert(ex_value(2), Outcome::Ok(seq![c]))
}

/// What nodes 1 and 2 read, in any run: the node before, in the same step.
proof fn lemma_ex_inputs(d: StepGraph, t: StepId, n: nat)
    requires
        n == 1 || n == 2,
    ensures
        input_ids(ex_graph(), d, ValueId { step: t, node: ex_node(n) }) == seq![
            seq![ValueId { step: t, node: ex_node((n - 1) as nat) }],
        ],
{
    let (g, v) = (ex_graph(), ValueId { step: t, node: ex_node(n) });
    lemma_now_steps(d, t);
    assert(g.nodes.contains_key(ex_node(n)));
    assert(input_ids(g, d, v)[0] =~= seq![ValueId { step: t, node: ex_node((n - 1) as nat) }]);
    assert(input_ids(g, d, v) =~= seq![seq![ValueId { step: t, node: ex_node((n - 1) as nat) }]]);
}

/// **The exact reading names no value after the router**, in any run and on any inputs: of this
/// graph it names the client's number alone.
proof fn example_exact_stops(
    q: OperatorSemantics,
    d: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    env: Env,
    v: ValueId,
)
    requires
        q.exact == ex_policy().exact,
        reference_env(q, ex_graph(), d, ingress, weights, env),
        env.contains_key(v),
    ensures
        v.node == ex_node(0) && ingress.contains_key(v) && env[v] == Outcome::Ok(ingress[v]),
{
    let w = EvaluationContext {
        operator_graph: ex_graph(),
        step_graph: d,
        policy: exact_only_policy(q),
        codecs: no_codecs(),
        ingress,
        weights,
    };
    assert(node_ok(w, ISet::empty(), env, v));
    assert(v.node == ex_node(v.node.base));
    if v.node.base == 1 {
        lemma_ex_inputs(d, v.step, 1);
        lemma_router_unnamed(q, d, ingress, weights, env, v.step);
    } else if v.node.base == 2 {
        lemma_ex_inputs(d, v.step, 2);
        let ids = input_ids(w.operator_graph, d, v);
        assert(env.contains_key(ids[0][0]));
        lemma_router_unnamed(q, d, ingress, weights, env, v.step);
    }
}

/// The router's own value is not named: no result of it is exact.
proof fn lemma_router_unnamed(
    q: OperatorSemantics,
    d: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    env: Env,
    t: StepId,
)
    requires
        q.exact == ex_policy().exact,
        reference_env(q, ex_graph(), d, ingress, weights, env),
    ensures
        !env.contains_key(ValueId { step: t, node: ex_node(1) }),
{
    let w = EvaluationContext {
        operator_graph: ex_graph(),
        step_graph: d,
        policy: exact_only_policy(q),
        codecs: no_codecs(),
        ingress,
        weights,
    };
    let v = ValueId { step: t, node: ex_node(1) };
    if env.contains_key(v) {
        lemma_ex_inputs(d, t, 1);
        assert(node_ok(w, ISet::empty(), env, v));
        let ids = input_ids(w.operator_graph, d, v);
        assert(env.contains_key(ids[0][0]));
        assert(node_ok(w, ISet::empty(), env, ids[0][0]));
        assert(all_ok(env, ids));
    }
}

/// **With the choice settled a rollout names them all**, whichever way it falls.
proof fn example_settled_goes_on(c: real)
    requires
        c == 0real || c == 1real,
    ensures
        choices_valid(ex_policy(), ex_graph(), ex_pick(c)),
        reference_env(
            decided(ex_policy(), ex_pick(c)),
            ex_graph(),
            ex_step_graph(),
            ex_ingress(),
            IMap::empty(),
            ex_env(c),
        ),
        ex_env(c)[ex_value(2)] == Outcome::Ok(seq![c]),
{
    reveal(choices_valid);
    reveal(choice_lengths_valid);
    let (p, g, d, env) = (decided(ex_policy(), ex_pick(c)), ex_graph(), ex_step_graph(), ex_env(c));
    let w = EvaluationContext {
        operator_graph: g,
        step_graph: d,
        policy: exact_only_policy(p),
        codecs: no_codecs(),
        ingress: ex_ingress(),
        weights: IMap::empty(),
    };
    assert forall|v: ValueId| #[trigger] env.contains_key(v) implies node_ok(
        w,
        ISet::empty(),
        env,
        v,
    ) by {
        if v == ex_value(0) {
            assert(g.nodes[v.node].op == OpId(0));
        } else {
            let n = v.node.base;
            lemma_ex_inputs(d, v.step, n);
            let ids = input_ids(g, d, v);
            assert(ids[0][0] == ex_value((n - 1) as nat));
            assert(all_ok(env, ids));
            assert(ok_values(env, ids)[0] =~= seq![ok_value(env[ids[0][0]])]);
            assert(ok_values(env, ids) =~= seq![seq![ok_value(env[ids[0][0]])]]);
            assert((p.exact)(OpId(n), ok_values(env, ids)) == Some(seq![c]));
        }
    }
}

// ---------------------------------------------------------------- A rewrite that is wrong after
// the router
/// The certificate that applies the wrong law to the copy.
spec fn ex_cert() -> RewriteCert {
    RewriteCert {
        rewrites: IMap::empty().insert(ex_node(2), Rewrite::ProvedLaw { law: LawId(0), added: 0 }),
    }
}

/// The rewritten graph: the first two nodes as they are, and operator 3 on the router's pick.
proof fn lemma_ex_rewritten(n: nat)
    requires
        n < 3,
    ensures
        ({
            let g2 = derive(ex_graph(), ex_cert());
            &&& g2.nodes.contains_key(ex_node(n)) && g2.nodes[ex_node(n)].op == OpId(
                if n == 2 {
                    3
                } else {
                    n
                },
            )
            &&& g2.nodes[ex_node(n)].inputs == ex_graph().nodes[ex_node(n)].inputs
        }),
{
    let (g, c, m) = (ex_graph(), ex_cert(), ex_node(n));
    lemma_derive_node(g, c, m);
    lemma_expand(g, c, m, m);
    lemma_expand_cases(g, c, m, m);
    assert(base_id(m) == m && g.nodes.contains_key(m));
    if n == 2 {
        assert((g.laws.apply)(LawId(0), g.nodes, m) == Some(ex_law(g.nodes)));
    } else {
        assert(derive(g, c).nodes[m].inputs =~= g.nodes[m].inputs);
    }
}

/// The rollout of the rewritten graph in which the router picked 0: the last value is 1.
spec fn ex_wrong_env() -> Env {
    ex_env(0real).insert(ex_value(2), Outcome::Ok(seq![1real]))
}

proof fn lemma_ex_wrong_explained()
    ensures
        explains(
            optimized_graph_world(
                decided(ex_policy(), ex_pick(0real)),
                ex_graph(),
                ex_cert(),
                ex_step_graph(),
                no_codecs(),
                ex_ingress(),
                IMap::empty(),
            ),
            ISet::empty(),
            ex_wrong_env(),
        ),
{
    let (q, g, c, d, env) = (
        decided(ex_policy(), ex_pick(0real)),
        ex_graph(),
        ex_cert(),
        ex_step_graph(),
        ex_wrong_env(),
    );
    let w = optimized_graph_world(q, g, c, d, no_codecs(), ex_ingress(), IMap::empty());
    lemma_derive_fields(g, c);
    assert forall|v: ValueId| #[trigger] env.contains_key(v) implies node_ok(
        w,
        ISet::empty(),
        env,
        v,
    ) by {
        let n = v.node.base;
        lemma_ex_rewritten(n);
        assert(v == ex_value(n) && base_id(v.node) == v.node);
        assert(w.operator_graph.stages[StageId(0)].contains(v.node));
        if n > 0 {
            lemma_ex_inputs(d, v.step, n);
            let ids = input_ids(w.operator_graph, d, v);
            assert(ids == input_ids(g, d, v));
            assert(ids[0][0] == ex_value((n - 1) as nat));
            assert(all_ok(env, ids));
            assert(ok_values(env, ids)[0] =~= seq![ok_value(env[ids[0][0]])]);
            assert(ok_values(env, ids) =~= seq![seq![ok_value(env[ids[0][0]])]]);
            if n == 2 {
                assert(one_more(seq![0real]) =~= seq![1real]);
                assert((q.exact)(OpId(3), ok_values(env, ids)) == Some(seq![1real]));
            } else {
                assert((q.exact)(OpId(1), ok_values(env, ids)) == Some(seq![0real]));
            }
        }
    }
}

/// **A rewrite that is wrong only after a choice**: the clause over the exact reading accepts it,
/// and the clause that settles the choices does not.
proof fn control_wrong_after_a_choice()
    ensures
        rewrites_keep_exact(exact_only_policy(ex_policy()), ex_graph(), ex_cert()),
        !rewrites_keep_reference(ex_policy(), ex_graph(), ex_cert()),
{
    let (p, g, c) = (exact_only_policy(ex_policy()), ex_graph(), ex_cert());
    lemma_derive_fields(g, c);
    lemma_ex_rewritten(0);
    assert(rewrites_keep_exact(p, g, c)) by {
        reveal(rewrites_keep_exact);
        assert forall|
            step_graph: StepGraph,
            cx: CodecEnv,
            ingress: IMap<ValueId, Tensor>,
            weights: IMap<GraphNodeId, Tensor>,
            faults: ISet<ValueId>,
            env: Env,
            ref_env: Env,
            w: ValueId,
        |
            explains(optimized_graph_world(p, g, c, step_graph, cx, ingress, weights), faults, env)
                && reference_env(p, g, step_graph, ingress, weights, ref_env) && clean(
                optimized_graph_world(p, g, c, step_graph, cx, ingress, weights),
                faults,
                w,
            ) && env.contains_key(w) && full_node(c, w.node) && ref_env.contains_key(
                ValueId { step: w.step, node: base_id(w.node) },
            ) implies env[w] == ref_env[ValueId { step: w.step, node: base_id(w.node) }] by {
            example_exact_stops(
                p,
                step_graph,
                ingress,
                weights,
                ref_env,
                ValueId { step: w.step, node: base_id(w.node) },
            );
            assert(w.node == ex_node(0));
            assert(node_ok(
                optimized_graph_world(p, g, c, step_graph, cx, ingress, weights),
                faults,
                env,
                w,
            ));
        }
    }
    let (pick, d, env) = (ex_pick(0real), ex_step_graph(), ex_wrong_env());
    let q = decided(ex_policy(), pick);
    let w2 = optimized_graph_world(q, g, c, d, no_codecs(), ex_ingress(), IMap::empty());
    example_settled_goes_on(0real);
    lemma_ex_wrong_explained();
    assert(clean(w2, ISet::empty(), ex_value(2))) by {
        let all = ISet::new(|x: ValueId| true);
        assert(all.contains(ex_value(2)) && ancestor_closed(w2, all));
    }
    assert(seq![1real][0] != seq![0real][0]);
    if rewrites_keep_reference(ex_policy(), g, c) {
        reveal(rewrites_keep_reference);
        reveal(rewrites_keep_exact);
        assert(rewrites_keep_exact(q, g, c));
        assert(base_id(ex_value(2).node) == ex_value(2).node);
        assert(env[ex_value(2)] == ex_env(0real)[ex_value(2)]);
    }
}

/// **A pick that the policy does not accept is none of the ways.**
proof fn example_wrong_pick_refused()
    ensures
        !choices_valid(ex_policy(), ex_graph(), ex_pick(2real)),
{
    reveal(choices_valid);
    let none = Seq::<Seq<Tensor>>::empty();
    assert(ex_pick(2real)(OpId(1), none) == Some(seq![2real]));
    assert(seq![2real][0] != seq![0real][0] && seq![2real][0] != seq![1real][0]);
}

} // verus!
