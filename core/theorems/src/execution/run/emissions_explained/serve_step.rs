//! One invocation of the induction behind `theorem_serve`: the run's valuation after `k`
//! invocations (`run_env`) explains the optimized graph with the run's marks (`run_marks`), keeps
//! the leaves, holds only leaves and values of invocations before `k`, and makes every earlier exit
//! fact hold (`serve_inv`). Invocation `k` keeps this through `lemma_compose`. Its entry facts come
//! from ingress, from the startup integers, or from exit facts of earlier invocations, carried
//! whole (`lemma_carry`) or point by point (`lemma_points_carry`).
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use crate::execution::run::*;
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use super::env_facts::*;
#[cfg(verus_keep_ghost)]
use super::pre::*;
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::compose_proof::compose_induct::{
    lemma_args_same, lemma_invocation_matches_env_mono,
};
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::compose_proof::compose_seal::lemma_seal_units;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::named::*;
#[cfg(verus_keep_ghost)]
use crate::execution::miss::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::named_holds::*;
use vstd::prelude::*;

verus! {

/// The valuation after the first `k` invocations.
pub open spec fn run_env(sem: Sem, d: Deployment, r: Run, k: nat) -> Env
    decreases k,
{
    if k == 0 {
        leaf_env(d, r)
    } else {
        invocation_env(
            evaluation_context_of(sem, d, r),
            d,
            r.invocations[k - 1],
            run_env(sem, d, r, (k - 1) as nat),
        )
    }
}

/// The invariant after `k` invocations: the run's valuation explains the graph, keeps the leaf
/// values, says what those invocations were given and stored (`run_invocation_matches_env`), holds
/// nothing but leaves and values of their steps, and makes their exit facts true; and every value
/// their units define is in it.
#[verifier::opaque]
pub open spec fn serve_inv(sem: Sem, d: Deployment, r: Run, k: nat) -> bool {
    let env = run_env(sem, d, r, k);
    &&& explains_named(evaluation_context_of(sem, d, r), run_marks(sem, d, r), env)
    &&& kept(leaf_env(d, r), env)
    &&& forall|j: int| 0 <= j < k ==> #[trigger] run_invocation_matches_env(sem, d, r, j, env)
    &&& forall|id: ValueId| #[trigger]
        env.contains_key(id) ==> leaf_env(d, r).contains_key(id) || exists|j: int|
            0 <= j < k && #[trigger] in_invocation(r, j, id.step)
    &&& forall|j: int, y: int|
        #![trigger exit_of(d, r, j)[y]]
        0 <= j < k && 0 <= y < exit_of(d, r, j).len() ==> holds(
            sem.codecs,
            invocation_exit(r.invocations[j]),
            r.invocations[j].args,
            r.invocations[j].names,
            exit_of(d, r, j)[y],
            env,
        )
    &&& forall|j: int, u: int, id: ValueId|
        0 <= j < k && 0 <= u < r.invocations[j].units.len() && #[trigger] defines(
            contract_of(d, r.invocations[j].plan, u),
            plan_unit(d, r.invocations[j].plan, u).binding,
            r.invocations[j].units[u],
            r.invocations[j].names,
            id,
        ) ==> env.contains_key(id)
}

/// `serve_inv` from its parts.
pub proof fn lemma_inv_intro(sem: Sem, d: Deployment, r: Run, k: nat)
    requires
        explains_named(
            evaluation_context_of(sem, d, r),
            run_marks(sem, d, r),
            run_env(sem, d, r, k),
        ),
        kept(leaf_env(d, r), run_env(sem, d, r, k)),
        forall|j: int|
            0 <= j < k ==> #[trigger] run_invocation_matches_env(
                sem,
                d,
                r,
                j,
                run_env(sem, d, r, k),
            ),
        forall|id: ValueId| #[trigger]
            run_env(sem, d, r, k).contains_key(id) ==> leaf_env(d, r).contains_key(id) || exists|
                j: int,
            |
                0 <= j < k && #[trigger] in_invocation(r, j, id.step),
        forall|j: int, y: int|
            #![trigger exit_of(d, r, j)[y]]
            0 <= j < k && 0 <= y < exit_of(d, r, j).len() ==> holds(
                sem.codecs,
                invocation_exit(r.invocations[j]),
                r.invocations[j].args,
                r.invocations[j].names,
                exit_of(d, r, j)[y],
                run_env(sem, d, r, k),
            ),
        forall|j: int, u: int, id: ValueId|
            0 <= j < k && 0 <= u < r.invocations[j].units.len() && #[trigger] defines(
                contract_of(d, r.invocations[j].plan, u),
                plan_unit(d, r.invocations[j].plan, u).binding,
                r.invocations[j].units[u],
                r.invocations[j].names,
                id,
            ) ==> run_env(sem, d, r, k).contains_key(id),
    ensures
        serve_inv(sem, d, r, k),
{
    reveal(serve_inv);
}

/// Under the invariant, the valuation explains the graph.
pub proof fn lemma_inv_explains(sem: Sem, d: Deployment, r: Run, k: nat)
    requires
        serve_inv(sem, d, r, k),
    ensures
        explains_named(
            evaluation_context_of(sem, d, r),
            run_marks(sem, d, r),
            run_env(sem, d, r, k),
        ),
{
    reveal(serve_inv);
}

/// Under the invariant, the valuation keeps the leaf values.
pub proof fn lemma_inv_kept(sem: Sem, d: Deployment, r: Run, k: nat)
    requires
        serve_inv(sem, d, r, k),
    ensures
        kept(leaf_env(d, r), run_env(sem, d, r, k)),
{
    reveal(serve_inv);
}

/// Under the invariant, a value in the valuation is a leaf or a value of an earlier invocation.
pub proof fn lemma_inv_dom(sem: Sem, d: Deployment, r: Run, k: nat, id: ValueId)
    requires
        serve_inv(sem, d, r, k),
        run_env(sem, d, r, k).contains_key(id),
    ensures
        leaf_env(d, r).contains_key(id) || exists|j: int|
            0 <= j < k && #[trigger] in_invocation(r, j, id.step),
{
    reveal(serve_inv);
}

/// Under the invariant, an earlier invocation's exit fact holds.
pub proof fn lemma_inv_exit(sem: Sem, d: Deployment, r: Run, k: nat, j: int, y: int)
    requires
        serve_inv(sem, d, r, k),
        0 <= j < k,
        0 <= y < exit_of(d, r, j).len(),
    ensures
        holds(
            sem.codecs,
            invocation_exit(r.invocations[j]),
            r.invocations[j].args,
            r.invocations[j].names,
            exit_of(d, r, j)[y],
            run_env(sem, d, r, k),
        ),
{
    reveal(serve_inv);
}

/// Under the invariant, a value an earlier unit defines is in the valuation.
pub proof fn lemma_inv_defined(sem: Sem, d: Deployment, r: Run, k: nat, j: int, u: int, id: ValueId)
    requires
        serve_inv(sem, d, r, k),
        0 <= j < k,
        0 <= u < r.invocations[j].units.len(),
        defines(
            contract_of(d, r.invocations[j].plan, u),
            plan_unit(d, r.invocations[j].plan, u).binding,
            r.invocations[j].units[u],
            r.invocations[j].names,
            id,
        ),
    ensures
        run_env(sem, d, r, k).contains_key(id),
{
    reveal(serve_inv);
}

/// A value a unit of invocation `k` defines is a non-leaf value of one of invocation `k`'s steps.
#[verifier::spinoff_prover]
pub proof fn lemma_defined_in_invocation(
    pe: SemanticsEnv,
    sem: Sem,
    d: Deployment,
    r: Run,
    k: int,
    u: int,
    id: ValueId,
)
    requires
        serve_premises(pe, sem, d, r),
        0 <= k < r.invocations.len(),
        0 <= u < r.invocations[k].units.len(),
        defines(
            contract_of(d, r.invocations[k].plan, u),
            plan_unit(d, r.invocations[k].plan, u).binding,
            r.invocations[k].units[u],
            r.invocations[k].names,
            id,
        ),
    ensures
        in_invocation(r, k, id.step),
        !leaf_env(d, r).contains_key(id),
{
    let st = r.invocations[k];
    let kc = contract_of(d, st.plan, u);
    let b = plan_unit(d, st.plan, u).binding;
    let ev = st.units[u];
    lemma_pre_invocation(pe, sem, d, r, k);
    lemma_pre_bodies(pe, sem, d, r);
    let ib = choose|ib: (int, int)|
        0 <= ib.0 < item_count(entry(ev), ev.args, kc) && 0 <= ib.1 < kc.body.len()
            && #[trigger] body_value_id(entry(ev), ev.args, st.names, b, ib.0, ib.1) == Some(id);
    assert(ev.args == st.args);
    assert(body_value_id(entry(st.units[u]), st.args, st.names, b, ib.0, ib.1) == Some(id));
    lemma_names_body(evaluation_context_of(sem, d, r), d, st, u, ib.0, ib.1);
    assert(st.steps.contains(id.step));
    lemma_pre_not_pad(pe, sem, d, r, k, id.step);
    assert(id.node == b.body_nodes[ib.1]);
    let q = st.plan as int;
    assert(d.plans[q].units[u].binding.body_nodes[ib.1] == id.node);
    assert(contract_of(d, q as nat, u) == kc);
    assert(!(optimized_graph(d).kinds[optimized_graph(d).nodes[id.node].op] is ClientInput) && !(
    optimized_graph(d).kinds[optimized_graph(d).nodes[id.node].op] is Weight));
}

/// Invocation `k`'s entry facts hold of the valuation after `k` invocations.
#[verifier::spinoff_prover]
pub proof fn lemma_entry_holds(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run, k: nat)
    requires
        serve_premises(pe, sem, d, r),
        k < r.invocations.len(),
        serve_inv(sem, d, r, k),
    ensures
        entry_holds(sem.codecs, d, r.invocations[k as int], run_env(sem, d, r, k)),
{
    let cx = sem.codecs;
    let env = run_env(sem, d, r, k);
    let ki = k as int;
    let st = r.invocations[ki];
    lemma_inv_kept(sem, d, r, k);
    assert forall|x: int| 0 <= x < d.plans[st.plan as int].entry.len() implies holds(
        cx,
        invocation_entry(st),
        st.args,
        st.names,
        #[trigger] d.plans[st.plan as int].entry[x],
        env,
    ) by {
        assert(entry_of(d, r, ki) == d.plans[st.plan as int].entry);
        lemma_pre_sourced(pe, sem, d, r, ki, x);
        let a = entry_of(d, r, ki)[x];
        if is_ingress_assert(d, a) && arrives(d, r, ki, a) {
            lemma_pre_ingress(pe, sem, d, r, ki, x);
            lemma_holds_mono(cx, invocation_entry(st), st.args, st.names, a, leaf_env(d, r), env);
        } else if ki == 0 && !(a is Stores) {
            lemma_pre_startup(pe, sem, d, r, x);
            lemma_holds_int(
                no_codecs(),
                cx,
                invocation_entry(st),
                st.args,
                IMap::empty(),
                st.names,
                a,
                IMap::empty(),
                env,
            );
        } else {
            super::points::lemma_entry_carried(d, r, ki, x);
            if !(exists|j: int, y: int|
                0 <= j < ki && 0 <= y < exit_of(d, r, j).len() && #[trigger] carried(
                    d,
                    r,
                    j,
                    y,
                    ki,
                    x,
                )) {
                assert forall|j: int, y: int|
                    0 <= j < ki && 0 <= y < exit_of(d, r, j).len() implies #[trigger] holds(
                    cx,
                    invocation_exit(r.invocations[j]),
                    r.invocations[j].args,
                    r.invocations[j].names,
                    exit_of(d, r, j)[y],
                    env,
                ) by {
                    lemma_inv_exit(sem, d, r, k, j, y);
                }
                lemma_pre_points(pe, sem, d, r, ki, x, env);
            } else {
                let (j, y) = choose|j: int, y: int|
                    0 <= j < ki && 0 <= y < exit_of(d, r, j).len() && #[trigger] carried(
                        d,
                        r,
                        j,
                        y,
                        ki,
                        x,
                    );
                lemma_inv_exit(sem, d, r, k, j, y);
                lemma_pre_carry(pe, sem, d, r, j, y, ki, x, env);
            }
        }
    }
}

/// No value invocation `k` defines is in the valuation after `k` invocations.
#[verifier::spinoff_prover]
pub proof fn lemma_fresh(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run, k: nat)
    requires
        serve_premises(pe, sem, d, r),
        k < r.invocations.len(),
        serve_inv(sem, d, r, k),
    ensures
        invocation_fresh(d, r.invocations[k as int], run_env(sem, d, r, k)),
{
    let env = run_env(sem, d, r, k);
    let ki = k as int;
    let st = r.invocations[ki];
    assert forall|u: int, id: ValueId|
        0 <= u < st.units.len() && #[trigger] defines(
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            st.units[u],
            st.names,
            id,
        ) implies !env.contains_key(id) by {
        lemma_defined_in_invocation(pe, sem, d, r, ki, u, id);
        if env.contains_key(id) {
            lemma_inv_dom(sem, d, r, k, id);
            let j = choose|j: int| 0 <= j < k && #[trigger] in_invocation(r, j, id.step);
            lemma_pre_unique(pe, sem, d, r, j, ki, id.step);
        }
    }
}

/// Invocation `k`'s faults and misses are the run's.
pub proof fn lemma_invocation_taint_sub(sem: Sem, d: Deployment, r: Run, k: int)
    requires
        0 <= k < r.invocations.len(),
    ensures
        invocation_taint(sem, d, r.invocations[k]).subset_of(run_taint(sem, d, r)),
{
    reveal(run_taint);
    assert forall|id: ValueId|
        invocation_taint(sem, d, r.invocations[k]).contains(id) implies run_taint(
        sem,
        d,
        r,
    ).contains(id) by {
        assert(invocation_taint(sem, d, r.invocations[k]).contains(id));
    }
}

/// What the seal and the entry facts give of a unit: its binding is checked and its integer facts
/// held.
pub proof fn lemma_unit_checked(
    pe: SemanticsEnv,
    sem: Sem,
    d: Deployment,
    r: Run,
    k: int,
    u: int,
    env: Env,
)
    requires
        serve_premises(pe, sem, d, r),
        has_unit(r, k, u),
        entry_holds(sem.codecs, d, r.invocations[k], env),
    ensures
        binding_ok(
            evaluation_context_of(sem, d, r),
            ran_at(d, r, k, u).k,
            ran_at(d, r, k, u).u.binding,
            r.invocations[k].units[u].args,
            r.invocations[k].names,
            entry(r.invocations[k].units[u]),
        ),
        words_stable(ran_at(d, r, k, u).k, ran_at(d, r, k, u).u.binding, r.invocations[k].units[u]),
        all_int_pre(ran_at(d, r, k, u).k, r.invocations[k].units[u]),
{
    lemma_pre_world(pe, sem, d, r);
    lemma_pre_invocation(pe, sem, d, r, k);
    lemma_seal_units(evaluation_context_of(sem, d, r), d, r.invocations[k], env);
    assert(r.invocations[k].units[(u as nat) as int] == r.invocations[k].units[u]);
}

/// **A unit that the engine built never missed**: its proof is asked of each such unit
/// (`host_built_ok`).
pub proof fn lemma_engine_missed_nothing(
    pe: SemanticsEnv,
    sem: Sem,
    d: Deployment,
    r: Run,
    k: int,
    u: int,
    env: Env,
)
    requires
        serve_premises(pe, sem, d, r),
        has_unit(r, k, u),
        unit_engine_built(d, r, k, u),
        entry_holds(sem.codecs, d, r.invocations[k], env),
    ensures
        misses_in(sem, ran_at(d, r, k, u)) =~= ISet::<ValueId>::empty(),
{
    lemma_unit_checked(pe, sem, d, r, k, u, env);
    assert(unit_finished(r, k, u) && host_built_ok(sem, d, r)) by {
        reveal(serve_premises);
        reveal(reachable);
        lemma_unit_finished(d, r, k, u);
    }
    crate::execution::run::run_miss::lemma_engine_unit_no_miss(sem, d, r, k, u);
    lemma_sets_are_mains(sem, ran_at(d, r, k, u));
}

/// An invocation's marks are among the run's.
pub proof fn lemma_step_marks_sub(
    pe: SemanticsEnv,
    sem: Sem,
    d: Deployment,
    r: Run,
    k: int,
    env: Env,
)
    requires
        serve_premises(pe, sem, d, r),
        0 <= k < r.invocations.len(),
        entry_holds(sem.codecs, d, r.invocations[k], env),
    ensures
        invocation_has(sem, d, r.invocations[k], run_marks(sem, d, r)),
{
    reveal(invocation_has);
    let (st, all) = (r.invocations[k], run_marks(sem, d, r));
    assert forall|u: int| 0 <= u < st.units.len() implies #[trigger] unit_has(
        sem,
        d,
        st,
        u,
        all,
    ) by {
        reveal(unit_has);
        let x = ran_at(d, r, k, u);
        let (l, p) = (lost_in(sem, x), misses_in(sem, x));
        assert(has_unit(r, k, u));
        if unit_engine_built(d, r, k, u) {
            lemma_engine_missed_nothing(pe, sem, d, r, k, u, env);
        }
        assert forall|id: ValueId| #[trigger] l.contains(id) implies all.faults.contains(id) by {
            reveal(run_marks);
            assert(lost_in(sem, ran_at(d, r, k, u)).contains(id));
        }
        assert forall|id: ValueId| #[trigger] p.contains(id) implies all.misses.contains(id) by {
            reveal(run_marks);
            assert(misses_in(sem, ran_at(d, r, k, u)).contains(id));
        }
        assert(l.subset_of(all.faults));
        assert(p.subset_of(all.misses));
    }
}

/// Under the invariant, what an earlier invocation was given and stored is what the valuation says.
pub proof fn lemma_inv_invocation_matches_env(sem: Sem, d: Deployment, r: Run, k: nat, j: int)
    requires
        serve_inv(sem, d, r, k),
        0 <= j < k,
    ensures
        invocation_matches_env(sem.codecs, d, r.invocations[j], run_env(sem, d, r, k)),
{
    reveal(serve_inv);
    assert(run_invocation_matches_env(sem, d, r, j, run_env(sem, d, r, k)));
}

/// `lemma_compose`'s premises for invocation `k`, from the valuation after `k` invocations.
#[verifier::spinoff_prover]
pub proof fn lemma_compose_ready(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run, k: nat)
    requires
        serve_premises(pe, sem, d, r),
        k < r.invocations.len(),
        serve_inv(sem, d, r, k),
    ensures
        seal(evaluation_context_of(sem, d, r).policy, d),
        evaluation_context_of(sem, d, r).operator_graph == optimized_graph(d),
        step_graph_wf(evaluation_context_of(sem, d, r).step_graph),
        invocation_shape_ok(d, r.invocations[k as int]),
        invocation_args_ok(d, r.invocations[k as int]),
        invocation_names_ok(evaluation_context_of(sem, d, r), d, r.invocations[k as int]),
        invocation_framed(sem_of(evaluation_context_of(sem, d, r)), d, r.invocations[k as int]),
        explains_named(
            evaluation_context_of(sem, d, r),
            run_marks(sem, d, r),
            run_env(sem, d, r, k),
        ),
        entry_holds(
            evaluation_context_of(sem, d, r).codecs,
            d,
            r.invocations[k as int],
            run_env(sem, d, r, k),
        ),
        invocation_fresh(d, r.invocations[k as int], run_env(sem, d, r, k)),
        invocation_has(sem, d, r.invocations[k as int], run_marks(sem, d, r)),
{
    hide(invocation_names_ok);
    hide(invocation_shape_ok);
    hide(invocation_args_ok);
    hide(entry_holds);
    hide(invocation_fresh);
    hide(seal);
    hide(step_graph_wf);
    hide(evaluation_context_of);
    hide(optimized_graph);
    hide(run_env);
    let ki = k as int;
    lemma_pre_world(pe, sem, d, r);
    lemma_pre_invocation(pe, sem, d, r, ki);
    lemma_inv_explains(sem, d, r, k);
    lemma_entry_holds(pe, sem, d, r, k);
    lemma_fresh(pe, sem, d, r, k);
    lemma_step_marks_sub(pe, sem, d, r, ki, run_env(sem, d, r, k));
}

/// Invocation `k` through `lemma_compose`.
#[verifier::spinoff_prover]
pub proof fn lemma_step_compose(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run, k: nat)
    requires
        serve_premises(pe, sem, d, r),
        k < r.invocations.len(),
        serve_inv(sem, d, r, k),
    ensures
        explains_named(
            evaluation_context_of(sem, d, r),
            run_marks(sem, d, r),
            run_env(sem, d, r, k + 1),
        ),
        kept(run_env(sem, d, r, k), run_env(sem, d, r, k + 1)),
        exit_holds(sem.codecs, d, r.invocations[k as int], run_env(sem, d, r, k + 1)),
        invocation_matches_env(sem.codecs, d, r.invocations[k as int], run_env(sem, d, r, k + 1)),
{
    let w = evaluation_context_of(sem, d, r);
    let ki = k as int;
    let st = r.invocations[ki];
    let env0 = run_env(sem, d, r, k);
    lemma_compose_ready(pe, sem, d, r, k);
    lemma_run_env_pads(pe, sem, d, r, k);
    lemma_compose(w, d, st, run_marks(sem, d, r), env0);
    lemma_run_env_succ(sem, d, r, k);
    lemma_world_fields(sem, d, r);
    lemma_submap_kept(env0, invocation_env(w, d, st, env0));
}

/// Every optimized-graph node's op has a kind (the optimized graph's shape, from the seal).
pub proof fn lemma_pre_kinds(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run)
    requires
        serve_premises(pe, sem, d, r),
    ensures
        forall|n: GraphNodeId| #[trigger]
            optimized_graph(d).nodes.contains_key(n) ==> optimized_graph(d).kinds.contains_key(
                optimized_graph(d).nodes[n].op,
            ),
{
    reveal(serve_premises);
    assert(operator_graph_shape_ok(derive(d.reference_graph, d.cert)));
}

/// The valuation after `k` invocations names every padding-step value (`leaf_env` lists them and is
/// kept): the supplier of `lemma_compose`'s `pads_present` premise.
pub proof fn lemma_run_env_pads(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run, k: nat)
    requires
        serve_premises(pe, sem, d, r),
        serve_inv(sem, d, r, k),
    ensures
        pads_present(evaluation_context_of(sem, d, r), run_env(sem, d, r, k)),
{
    lemma_pre_kinds(pe, sem, d, r);
    lemma_inv_kept(sem, d, r, k);
    lemma_world_fields(sem, d, r);
    assert forall|id: ValueId|
        #![trigger instantiated(evaluation_context_of(sem, d, r).operator_graph, evaluation_context_of(sem, d, r).step_graph, id)]
        instantiated(optimized_graph(d), r.step_graph, id) && is_pad(
            optimized_graph(d),
            r.step_graph,
            id.step,
        ) implies run_env(sem, d, r, k).contains_key(id) by {
        assert(optimized_graph(d).nodes.contains_key(id.node));
        assert(leaf_env(d, r).contains_key(id));
    }
}

/// One invocation more.
pub proof fn lemma_run_env_succ(sem: Sem, d: Deployment, r: Run, k: nat)
    ensures
        run_env(sem, d, r, k + 1) == invocation_env(
            evaluation_context_of(sem, d, r),
            d,
            r.invocations[k as int],
            run_env(sem, d, r, k),
        ),
{
}

/// Every value after invocation `k` is a leaf or a value of an invocation up to `k`.
#[verifier::spinoff_prover]
pub proof fn lemma_step_dom(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run, k: nat)
    requires
        serve_premises(pe, sem, d, r),
        k < r.invocations.len(),
        serve_inv(sem, d, r, k),
    ensures
        forall|id: ValueId| #[trigger]
            run_env(sem, d, r, k + 1).contains_key(id) ==> leaf_env(d, r).contains_key(id)
                || exists|j: int| 0 <= j < k + 1 && #[trigger] in_invocation(r, j, id.step),
{
    let w = evaluation_context_of(sem, d, r);
    let ki = k as int;
    let st = r.invocations[ki];
    let env0 = run_env(sem, d, r, k);
    let env1 = run_env(sem, d, r, k + 1);
    assert(env1 == fold_env(w, d, st, env0, st.units.len()));
    assert forall|id: ValueId| #[trigger] env1.contains_key(id) implies leaf_env(d, r).contains_key(
        id,
    ) || exists|j: int| 0 <= j < k + 1 && #[trigger] in_invocation(r, j, id.step) by {
        lemma_fold_env_dom(w, d, st, env0, st.units.len(), id);
        if env0.contains_key(id) {
            lemma_inv_dom(sem, d, r, k, id);
            if !leaf_env(d, r).contains_key(id) {
                let j = choose|j: int| 0 <= j < k && #[trigger] in_invocation(r, j, id.step);
                assert(in_invocation(r, j, id.step));
            }
        } else {
            let u = choose|u: int|
                0 <= u < st.units.len() && #[trigger] defines(
                    contract_of(d, st.plan, u),
                    plan_unit(d, st.plan, u).binding,
                    st.units[u],
                    st.names,
                    id,
                );
            lemma_defined_in_invocation(pe, sem, d, r, ki, u, id);
            assert(in_invocation(r, ki, id.step));
        }
    }
}

/// Every value an invocation up to `k` defines is present after invocation `k`.
#[verifier::spinoff_prover]
pub proof fn lemma_step_defined(sem: Sem, d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        serve_inv(sem, d, r, k),
        kept(run_env(sem, d, r, k), run_env(sem, d, r, k + 1)),
    ensures
        forall|j: int, u: int, id: ValueId|
            0 <= j < k + 1 && 0 <= u < r.invocations[j].units.len() && #[trigger] defines(
                contract_of(d, r.invocations[j].plan, u),
                plan_unit(d, r.invocations[j].plan, u).binding,
                r.invocations[j].units[u],
                r.invocations[j].names,
                id,
            ) ==> run_env(sem, d, r, k + 1).contains_key(id),
{
    hide(defines);
    hide(run_env);
    hide(extend_at);
    let ki = k as int;
    let st = r.invocations[ki];
    let env0 = run_env(sem, d, r, k);
    assert forall|j: int, u: int, id: ValueId|
        0 <= j < k + 1 && 0 <= u < r.invocations[j].units.len() && #[trigger] defines(
            contract_of(d, r.invocations[j].plan, u),
            plan_unit(d, r.invocations[j].plan, u).binding,
            r.invocations[j].units[u],
            r.invocations[j].names,
            id,
        ) implies run_env(sem, d, r, k + 1).contains_key(id) by {
        if j < ki {
            lemma_inv_defined(sem, d, r, k, j, u, id);
        } else {
            lemma_fold_env_defines(
                evaluation_context_of(sem, d, r),
                d,
                st,
                env0,
                st.units.len(),
                u,
                id,
            );
            lemma_run_env_succ(sem, d, r, k);
        }
    }
}

/// Invocation `k` keeps the invariant.
#[verifier::spinoff_prover]
pub proof fn lemma_serve_step(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run, k: nat)
    requires
        serve_premises(pe, sem, d, r),
        k < r.invocations.len(),
        serve_inv(sem, d, r, k),
    ensures
        serve_inv(sem, d, r, k + 1),
{
    let cx = sem.codecs;
    let ki = k as int;
    let st = r.invocations[ki];
    let env0 = run_env(sem, d, r, k);
    let env1 = run_env(sem, d, r, k + 1);
    lemma_step_compose(pe, sem, d, r, k);
    lemma_step_dom(pe, sem, d, r, k);
    lemma_inv_kept(sem, d, r, k);
    lemma_kept_trans(leaf_env(d, r), env0, env1);
    assert forall|j: int, y: int| 0 <= j < k + 1 && 0 <= y < exit_of(d, r, j).len() implies holds(
        cx,
        invocation_exit(r.invocations[j]),
        r.invocations[j].args,
        r.invocations[j].names,
        #[trigger] exit_of(d, r, j)[y],
        env1,
    ) by {
        if j < ki {
            lemma_inv_exit(sem, d, r, k, j, y);
            lemma_holds_mono(
                cx,
                invocation_exit(r.invocations[j]),
                r.invocations[j].args,
                r.invocations[j].names,
                exit_of(d, r, j)[y],
                env0,
                env1,
            );
        } else {
            assert(exit_of(d, r, j) == d.plans[st.plan as int].exit);
        }
    }
    lemma_step_defined(sem, d, r, k);
    assert forall|j: int| 0 <= j < k + 1 implies #[trigger] run_invocation_matches_env(
        sem,
        d,
        r,
        j,
        env1,
    ) by {
        if j < ki {
            lemma_inv_invocation_matches_env(sem, d, r, k, j);
            lemma_pre_invocation(pe, sem, d, r, j);
            lemma_args_same(d, r.invocations[j], r.invocations[j].units.len() as int);
            lemma_invocation_matches_env_mono(cx, d, r.invocations[j], env0, env1);
        }
    }
    lemma_inv_intro(sem, d, r, k + 1);
}

} // verus!
