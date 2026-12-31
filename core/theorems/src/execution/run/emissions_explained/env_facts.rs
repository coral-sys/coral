//! Small facts about valuations and assertions that the proof of `theorem_serve` needs: `holds`
//! survives growing the valuation, integer facts ignore codecs, names and valuation, the domain of
//! `fold_env`, the leaf valuation explains the optimized graph, and `invocation_names_ok` reads
//! only the world's graph and step graph.
#[cfg(verus_keep_ghost)]
use crate::execution::miss::*;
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
use crate::execution::run::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// `env1` keeps every value of `env0` (single-trigger form of `submap_of`).
pub open spec fn kept(env0: Env, env1: Env) -> bool {
    forall|x: ValueId| #[trigger]
        env0.contains_key(x) ==> env1.contains_key(x) && env1[x] == env0[x]
}

/// A larger valuation keeps every value of a smaller one.
pub proof fn lemma_submap_kept(env0: Env, env1: Env)
    requires
        env0.submap_of(env1),
    ensures
        kept(env0, env1),
{
    assert forall|x: ValueId| #[trigger] env0.contains_key(x) implies env1.contains_key(x)
        && env1[x] == env0[x] by {
        assert(env0.dom().contains(x));
    }
}

/// `kept` is transitive.
pub proof fn lemma_kept_trans(e0: Env, e1: Env, e2: Env)
    requires
        kept(e0, e1),
        kept(e1, e2),
    ensures
        kept(e0, e2),
{
    assert forall|x: ValueId| #[trigger] e0.contains_key(x) implies e2.contains_key(x) && e2[x]
        == e0[x] by {
        assert(e1.contains_key(x));
    }
}

/// `holds` survives growing the valuation.
pub proof fn lemma_holds_mono(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    a: MemAssert,
    e0: Env,
    e1: Env,
)
    requires
        holds(cx, m, args, names, a, e0),
        kept(e0, e1),
    ensures
        holds(cx, m, args, names, a, e1),
{
    match a {
        MemAssert::Stores { view, target } => {
            assert forall|pt: Point| #[trigger]
                in_box(args, pt, view.rank, view.bounds) implies guards_defined(
                m,
                args,
                pt,
                view.guards,
            ) && (guards_hold(m, args, pt, view.guards) ==> stores_at(
                cx,
                m,
                args,
                names,
                view,
                target,
                e1,
                pt,
            )) by {
                if guards_hold(m, args, pt, view.guards) {
                    assert(stores_at(cx, m, args, names, view, target, e0, pt));
                    match target_id(m, args, names, target, pt) {
                        Some((id, el)) => {
                            assert(e0.contains_key(id));
                        },
                        None => {},
                    }
                }
            }
        },
        _ => {},
    }
}

/// An integer fact reads no codec, name or value.
pub proof fn lemma_holds_int(
    cx0: CodecEnv,
    cx1: CodecEnv,
    m: Mem,
    args: Args,
    n0: Names,
    n1: Names,
    a: MemAssert,
    e0: Env,
    e1: Env,
)
    requires
        !(a is Stores),
        holds(cx0, m, args, n0, a, e0),
    ensures
        holds(cx1, m, args, n1, a, e1),
{
}

/// Every value of `fold_env` is in `env0` or defined by one of the first `n` units.
pub proof fn lemma_fold_env_dom(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    env0: Env,
    n: nat,
    id: ValueId,
)
    requires
        fold_env(w, d, st, env0, n).contains_key(id),
    ensures
        env0.contains_key(id) || exists|u: int|
            0 <= u < n && #[trigger] defines(
                contract_of(d, st.plan, u),
                plan_unit(d, st.plan, u).binding,
                st.units[u],
                st.names,
                id,
            ),
    decreases n,
{
    if n > 0 {
        let u = n - 1;
        let prev = fold_env(w, d, st, env0, (n - 1) as nat);
        if prev.contains_key(id) {
            lemma_fold_env_dom(w, d, st, env0, (n - 1) as nat, id);
        } else {
            assert(defines(
                contract_of(d, st.plan, u),
                plan_unit(d, st.plan, u).binding,
                st.units[u],
                st.names,
                id,
            ));
        }
    }
}

/// `extend`'s domain: the old values and the defined ones.
pub proof fn lemma_extend_dom(
    w: EvaluationContext,
    un: Unit,
    k: KernelContract,
    ev: UnitEvent,
    names: Names,
    env0: Env,
    id: ValueId,
)
    requires
        env0.contains_key(id) || defines(k, un.binding, ev, names, id),
    ensures
        extend_at(true, w, un, k, ev, names, env0).contains_key(id),
{
}

/// A value unit `u` defines is in the valuation after any later prefix of units.
#[verifier::spinoff_prover]
pub proof fn lemma_fold_env_defines(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    env0: Env,
    n: nat,
    u: int,
    id: ValueId,
)
    requires
        0 <= u < n,
        defines(
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            st.units[u],
            st.names,
            id,
        ),
    ensures
        fold_env(w, d, st, env0, n).contains_key(id),
    decreases n,
{
    hide(extend_at);
    hide(defines);
    if n > u + 1 {
        lemma_fold_env_defines(w, d, st, env0, (n - 1) as nat, u, id);
    }
    lemma_extend_dom(
        w,
        plan_unit(d, st.plan, n - 1),
        contract_of(d, st.plan, n - 1),
        st.units[n - 1],
        st.names,
        fold_env(w, d, st, env0, (n - 1) as nat),
        id,
    );
}

/// The leaf valuation explains the optimized graph (any faults).
pub proof fn lemma_leaf_explains(sem: Sem, d: Deployment, r: Run, faults: ISet<ValueId>)
    requires
        ingress_ok(sem.codecs, d, r),
    ensures
        explains(evaluation_context_of(sem, d, r), faults, leaf_env(d, r)),
{
    let w = evaluation_context_of(sem, d, r);
    let env = leaf_env(d, r);
    assert forall|id: ValueId| #[trigger] env.contains_key(id) implies node_ok(
        w,
        faults,
        env,
        id,
    ) by {
        assert(ok_value(env[id]).len() == (optimized_graph(d).lens)(id));
    }
}

/// A `Stores` fact names a stored element at each of its points.
pub proof fn lemma_emit_stores_point(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    a: MemAssert,
    env: Env,
    pt: Point,
)
    requires
        holds(cx, m, args, names, a, env),
        match a {
            MemAssert::Stores { view, target } => point_ok(m, args, view, pt),
            _ => false,
        },
    ensures
        match a {
            MemAssert::Stores { view, target } => stores_at(
                cx,
                m,
                args,
                names,
                view,
                target,
                env,
                pt,
            ),
            _ => false,
        },
{
    match a {
        MemAssert::Stores { view, target } => {
            assert(in_box(args, pt, view.rank, view.bounds));
        },
        _ => {},
    }
}

/// An `Ok` value of a valuation that explains the graph has the length that the graph gives it.
pub proof fn lemma_ok_len(w: EvaluationContext, mk: Marks, env: Env, id: ValueId)
    requires
        explains_named(w, mk, env),
        env.contains_key(id),
        env[id] is Ok,
    ensures
        ok_value(env[id]).len() == (w.operator_graph.lens)(id),
{
    reveal(explains_named);
    reveal(has_a_number);
    assert(node_ok_named(w, mk, env, id));
}

/// `invocation_names_ok`, clause 1 at one item: a body value names one of the invocation's steps.
#[verifier::spinoff_prover]
pub proof fn lemma_names_body(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    u: int,
    i: int,
    bi: int,
)
    requires
        invocation_names_ok(w, d, st),
        0 <= u < st.units.len(),
        0 <= i < item_count(entry(st.units[u]), st.args, contract_of(d, st.plan, u)),
        0 <= bi < contract_of(d, st.plan, u).body.len(),
    ensures
        match body_value_id(
            entry(st.units[u]),
            st.args,
            st.names,
            plan_unit(d, st.plan, u).binding,
            i,
            bi,
        ) {
            Some(id) => st.steps.contains(id.step),
            None => false,
        },
{
    assert(match body_value_id(
        entry(st.units[u]),
        st.args,
        st.names,
        plan_unit(d, st.plan, u).binding,
        i,
        bi,
    ) {
        Some(id) => st.steps.contains(id.step) && instantiated(w.operator_graph, w.step_graph, id),
        None => false,
    });
}

/// The fields of the run's world.
pub proof fn lemma_world_fields(sem: Sem, d: Deployment, r: Run)
    ensures
        evaluation_context_of(sem, d, r).operator_graph == optimized_graph(d),
        evaluation_context_of(sem, d, r).codecs == sem.codecs,
        evaluation_context_of(sem, d, r).step_graph == r.step_graph,
{
}

/// `invocation_names_ok` reads only the world's graph and step graph.
pub proof fn lemma_names_world(
    w1: EvaluationContext,
    w2: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
)
    requires
        invocation_names_ok(w1, d, st),
        w1.operator_graph == w2.operator_graph,
        w1.step_graph == w2.step_graph,
    ensures
        invocation_names_ok(w2, d, st),
{
    assert forall|u: int, i: int, bi: int, a: int|
        0 <= u < st.units.len() && 0 <= i < item_count(
            entry(st.units[u]),
            st.args,
            contract_of(d, st.plan, u),
        ) && 0 <= bi < contract_of(d, st.plan, u).body.len() && 0 <= a < contract_of(
            d,
            st.plan,
            u,
        ).body[bi].args.len() implies #[trigger] members_exact(
        w2,
        contract_of(d, st.plan, u),
        plan_unit(d, st.plan, u).binding,
        st.args,
        st.names,
        entry(st.units[u]),
        i,
        bi,
        a,
    ) by {
        assert(members_exact(
            w1,
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            st.args,
            st.names,
            entry(st.units[u]),
            i,
            bi,
            a,
        ));
        let (k, b, m) = (
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            entry(st.units[u]),
        );
        if let Some(s) = item_step(m, st.args, st.names, b, i) {
            let gi = w1.operator_graph.nodes[b.body_nodes[bi]].inputs[a];
            lemma_carry_moves(
                w1,
                w2,
                gi,
                k,
                b,
                ItemContext { args: st.args, names: st.names, m, i, s },
            );
        }
    }
}

} // verus!
