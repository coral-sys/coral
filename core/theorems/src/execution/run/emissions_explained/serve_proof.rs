//! The proof of `theorem_serve` (`theorem_serve_proof`, which `lemma_serve_holds` calls). The
//! valuation is the run's (`run_env` after every invocation). An emission's backing exit fact names
//! its value, and a clean value is `Ok` with the emitted elements.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use super::env_facts::*;
#[cfg(verus_keep_ghost)]
use super::pre::*;
#[cfg(verus_keep_ghost)]
use super::serve_step::*;
#[cfg(verus_keep_ghost)]
use super::window::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::named::*;
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::{inputs_before, invocation_matches_env};
#[cfg(verus_keep_ghost)]
use crate::execution::miss::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::named_holds::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::emissions_explained::serve_holds::serve_holds;
use vstd::prelude::*;

verus! {

/// The invariant holds after the first `k` invocations.
pub proof fn lemma_serve_invariant_after_invocations(
    pe: SemanticsEnv,
    sem: Sem,
    d: Deployment,
    r: Run,
    k: nat,
)
    requires
        serve_premises(pe, sem, d, r),
        k <= r.invocations.len(),
    ensures
        serve_inv(sem, d, r, k),
    decreases k,
{
    if k == 0 {
        lemma_pre_leaves_named(pe, sem, d, r, run_marks(sem, d, r));
        assert(run_env(sem, d, r, 0) == leaf_env(d, r));
        lemma_inv_intro(sem, d, r, 0);
    } else {
        lemma_serve_invariant_after_invocations(pe, sem, d, r, (k - 1) as nat);
        lemma_serve_step(pe, sem, d, r, (k - 1) as nat);
    }
}

/// **An emission's value in a valuation**: `o` was read through an exit fact that holds of `held`,
/// and `env` says of the value what `held` does. Then `env` has the value, and it is what was read
/// when its cone is clean, by the world and the faults `by` that explain `env`. `held` and `env`
/// are one valuation for `theorem_serve`; over the run as it is seen they differ at leaves alone.
pub proof fn lemma_backed_value(
    sem: Sem,
    d: Deployment,
    r: Run,
    by: (EvaluationContext, Marks),
    env: Env,
    held: Env,
    o: Emission,
)
    requires
        emission_backed(sem.codecs, d, r, o),
        holds(
            sem.codecs,
            invocation_exit(r.invocations[o.invocation as int]),
            r.invocations[o.invocation as int].args,
            r.invocations[o.invocation as int].names,
            exit_of(d, r, o.invocation as int)[o.via as int],
            held,
        ),
        held.contains_key(o.value) ==> env.contains_key(o.value) && env[o.value] == held[o.value],
        explains_named(by.0, by.1, env),
        by.0.operator_graph == optimized_graph(d),
        same_step_acyclic(optimized_graph(d)),
    ensures
        env.contains_key(o.value),
        env[o.value] is Ok ==> env[o.value] == Outcome::Ok(o.out),
        clean(by.0, by.1.faults, o.value) ==> env[o.value] is Ok,
{
    let (w, mk) = by;
    let cx = sem.codecs;
    let k = o.invocation as int;
    let st = r.invocations[k];
    let a = exit_of(d, r, k)[o.via as int];
    match a {
        MemAssert::Stores { view, target } => {
            assert(element_backed(cx, st, view, target, o, 0));
            reveal(element_backed);
            let pt0 = choose|pt: Point| #[trigger]
                point_ok(invocation_exit(st), st.args, view, pt) && target_id(
                    invocation_exit(st),
                    st.args,
                    st.names,
                    target,
                    pt,
                ) == Some((o.value, 0int)) && view_scalar(
                    cx,
                    invocation_exit(st),
                    st.args,
                    view,
                    pt,
                ) == Some(Scalar::Finite(o.out[0]));
            lemma_emit_stores_point(cx, invocation_exit(st), st.args, st.names, a, held, pt0);
            assert(held.contains_key(o.value));
            if clean(w, mk.faults, o.value) {
                let s = choose|s: ISet<ValueId>|
                    s.contains(o.value) && ancestor_closed(w, s) && forall|x: ValueId| #[trigger]
                        s.contains(x) ==> !mk.faults.contains(x);
                let rank = choose|rank: spec_fn(GraphNodeId) -> nat| #[trigger]
                    ranked_by(optimized_graph(d), rank);
                lemma_clean_ok_named(w, mk, env, s, rank, o.value);
            }
            if env[o.value] is Ok {
                lemma_ok_len(w, mk, env, o.value);
                let tt = ok_value(env[o.value]);
                assert(tt.len() == o.out.len());
                assert forall|el: int| 0 <= el < tt.len() implies tt[el] == o.out[el] by {
                    assert(element_backed(cx, st, view, target, o, el));
                    let pt = choose|pt: Point| #[trigger]
                        point_ok(invocation_exit(st), st.args, view, pt) && target_id(
                            invocation_exit(st),
                            st.args,
                            st.names,
                            target,
                            pt,
                        ) == Some((o.value, el)) && view_scalar(
                            cx,
                            invocation_exit(st),
                            st.args,
                            view,
                            pt,
                        ) == Some(Scalar::Finite(o.out[el]));
                    lemma_emit_stores_point(
                        cx,
                        invocation_exit(st),
                        st.args,
                        st.names,
                        a,
                        held,
                        pt,
                    );
                }
                assert(tt =~= o.out);
            }
        },
        _ => {},
    }
}

/// Emission `e` is a value of the run's valuation, equal to it when its cone is clean.
#[verifier::spinoff_prover]
pub proof fn lemma_emission(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run, e: int)
    requires
        serve_premises(pe, sem, d, r),
        serve_inv(sem, d, r, r.invocations.len()),
        0 <= e < r.emitted.len(),
    ensures
        run_env(sem, d, r, r.invocations.len()).contains_key(r.emitted[e].value),
        run_env(sem, d, r, r.invocations.len())[r.emitted[e].value] is Ok ==> run_env(
            sem,
            d,
            r,
            r.invocations.len(),
        )[r.emitted[e].value] == Outcome::Ok(r.emitted[e].out),
        clean(evaluation_context_of(sem, d, r), run_marks(sem, d, r).faults, r.emitted[e].value)
            ==> run_env(sem, d, r, r.invocations.len())[r.emitted[e].value] is Ok,
{
    let env = run_env(sem, d, r, r.invocations.len());
    let o = r.emitted[e];
    lemma_pre_emission(pe, sem, d, r, e);
    lemma_inv_exit(sem, d, r, r.invocations.len(), o.invocation as int, o.via as int);
    lemma_inv_explains(sem, d, r, r.invocations.len());
    lemma_pre_rank(pe, sem, d, r);
    lemma_world_fields(sem, d, r);
    lemma_backed_value(
        sem,
        d,
        r,
        (evaluation_context_of(sem, d, r), run_marks(sem, d, r)),
        env,
        env,
        o,
    );
}

/// `rests_right` holds in a valuation that explains the run.
proof fn lemma_rests_right(
    w: EvaluationContext,
    mk: Marks,
    env: Env,
    order: spec_fn(GraphNodeId) -> nat,
    id: ValueId,
)
    requires
        explains_named(w, mk, env),
        ranked_by(w.operator_graph, order),
        env.contains_key(id),
    ensures
        rests_right(w, mk, env, id),
{
    reveal(explains_named);
    reveal(has_a_number);
    reveal(rests_right);
    if clean(w, mk.faults, id) {
        let s = rests_on(w, id);
        lemma_clean_is_apart(w, mk.faults, id);
        lemma_rests_closed(w, id);
        assert forall|x: ValueId| #[trigger]
            s.contains(x) && env.contains_key(x) implies env[x] is Ok && (exceptions_rested_on(
            w,
            mk,
            id,
        ).contains(x) || node_ok(w, ISet::empty(), env, x)) by {
            assert(forall|y: ValueId| #[trigger]
                s.contains(y) && env.contains_key(y) ==> !mk.faults.contains(y));
            lemma_clean_ok_named(w, mk, env, s, order, x);
            assert(node_ok_named(w, mk, env, x));
        }
    }
}

/// **The whole run**, of any number of invocations with entry facts between them: the premises are
/// `theorem_serve`'s but for the declared contracts, and no other. A cut run is a run (`cut(r, k)`
/// is `reachable`), so the clauses on units are asked of finished invocations alone.
pub proof fn theorem_named_serve(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run)
    requires
        seal_data(d, pe),
        policy_env_ok(pe),
        env_matches(pe, sem),
        reachable(sem, d, r),
    ensures
        named_serve_holds(sem, d, r),
{
    reveal(emission_said);
    lemma_pre_intro(pe, sem, d, r);
    let (n, w, mk) = (r.invocations.len(), evaluation_context_of(sem, d, r), run_marks(sem, d, r));
    lemma_serve_invariant_after_invocations(pe, sem, d, r, n);
    lemma_inv_explains(sem, d, r, n);
    lemma_pre_rank(pe, sem, d, r);
    lemma_world_fields(sem, d, r);
    let env = run_env(sem, d, r, n);
    let order = choose|order: spec_fn(GraphNodeId) -> nat| #[trigger]
        ranked_by(optimized_graph(d), order);
    assert forall|j: int|
        0 <= j < r.invocations.len() implies #[trigger] run_invocation_matches_env(
        sem,
        d,
        r,
        j,
        env,
    ) by {
        lemma_inv_invocation_matches_env(sem, d, r, n, j);
    }
    assert forall|k: int| 0 <= k < r.emitted.len() implies emission_said(
        w,
        mk,
        env,
        #[trigger] r.emitted[k],
    ) by {
        lemma_emission(pe, sem, d, r, k);
        lemma_rests_right(w, mk, env, order, r.emitted[k].value);
    }
    lemma_run_judged_once(pe, sem, d, r);
    assert(explains_named(w, mk, env));
    reveal(named_serve_holds);
}

/// Each value is judged once in a run that is `reachable`: the naming rules and the binding check
/// say it.
proof fn lemma_run_judged_once(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run)
    requires
        serve_premises(pe, sem, d, r),
    ensures
        run_judged_once(d, r),
{
    reveal(run_judged_once);
    assert forall|k: int, u: int, ib: (int, int), k2: int, u2: int, jb: (int, int), id: ValueId|
        has_unit(r, k, u) && has_unit(r, k2, u2) && #[trigger] judges(ran_at(d, r, k, u), ib, id)
            && #[trigger] judges(ran_at(d, r, k2, u2), jb, id) implies k == k2 && u == u2 && ib
        == jb by {
        lemma_judged_once_at(pe, sem, d, r, ((k, u), ib), ((k2, u2), jb), id);
    }
}

/// `lemma_run_judged_once` at two places.
proof fn lemma_judged_once_at(
    pe: SemanticsEnv,
    sem: Sem,
    d: Deployment,
    r: Run,
    x: ((int, int), (int, int)),
    y: ((int, int), (int, int)),
    id: ValueId,
)
    requires
        serve_premises(pe, sem, d, r),
        has_unit(r, x.0.0, x.0.1),
        has_unit(r, y.0.0, y.0.1),
        judges(ran_at(d, r, x.0.0, x.0.1), x.1, id),
        judges(ran_at(d, r, y.0.0, y.0.1), y.1, id),
    ensures
        x.0 == y.0,
        x.1 == y.1,
{
    let ((a, ib), (b, jb)) = (x, y);
    let (v, z) = (ran_at(d, r, a.0, a.1), ran_at(d, r, b.0, b.1));
    assert(body_value_id(entry(v.ev), v.ev.args, v.names, v.u.binding, ib.0, ib.1) == Some(id));
    assert(body_value_id(entry(z.ev), z.ev.args, z.names, z.u.binding, jb.0, jb.1) == Some(id));
    assert(defines(v.k, v.u.binding, v.ev, v.names, id));
    assert(defines(z.k, z.u.binding, z.ev, z.names, id));
    lemma_defined_in_invocation(pe, sem, d, r, a.0, a.1, id);
    lemma_defined_in_invocation(pe, sem, d, r, b.0, b.1, id);
    lemma_pre_unique(pe, sem, d, r, a.0, b.0, id.step);
    lemma_pre_invocation(pe, sem, d, r, a.0);
    assert(a.1 == b.1) by {
        if a.1 != b.1 {
            assert(invocation_names_ok(evaluation_context_of(sem, d, r), d, r.invocations[a.0]));
            assert(false);
        }
    }
    let k = a.0 as nat;
    lemma_serve_invariant_after_invocations(pe, sem, d, r, k);
    lemma_entry_holds(pe, sem, d, r, k);
    lemma_unit_checked(pe, sem, d, r, a.0, a.1, run_env(sem, d, r, k));
    lemma_one_item(evaluation_context_of(sem, d, r), v, ib, jb, id);
}

/// **No value is both lost and a readable miss.**
pub proof fn lemma_run_marks_disjoint(sem: Sem, d: Deployment, r: Run)
    requires
        run_judged_once(d, r),
    ensures
        run_marks(sem, d, r).faults.disjoint(run_marks(sem, d, r).misses),
{
    let mk = run_marks(sem, d, r);
    assert forall|id: ValueId| !(#[trigger] mk.faults.contains(id) && mk.misses.contains(id)) by {
        if mk.faults.contains(id) && mk.misses.contains(id) {
            reveal(run_marks);
            reveal(run_judged_once);
            let (k, u) = choose|k: int, u: int|
                has_unit(r, k, u) && #[trigger] lost_in(sem, ran_at(d, r, k, u)).contains(id);
            let (k2, u2) = choose|k2: int, u2: int|
                has_unit(r, k2, u2) && !unit_engine_built(d, r, k2, u2) && #[trigger] misses_in(
                    sem,
                    ran_at(d, r, k2, u2),
                ).contains(id);
            let (x, y) = (ran_at(d, r, k, u), ran_at(d, r, k2, u2));
            let ib = lemma_lost_item(sem, x, id);
            let jb = lemma_missed_item(sem, y, id);
            assert(judges(x, ib, id) && judges(y, jb, id));
            lemma_lost_or_kept(sem, x.k, x.ev, ib.0);
        }
    }
}

/// The same of a run that the statement holds of: no second call takes back what a first one lost.
pub proof fn lemma_never_both(sem: Sem, d: Deployment, r: Run)
    requires
        named_serve_holds(sem, d, r),
    ensures
        run_marks(sem, d, r).faults.disjoint(run_marks(sem, d, r).misses),
{
    reveal(named_serve_holds);
    lemma_run_marks_disjoint(sem, d, r);
}

/// **No value of a unit that the engine built is an exception.**
pub proof fn lemma_engine_unit_never_named(
    sem: Sem,
    d: Deployment,
    r: Run,
    k: int,
    u: int,
    ib: (int, int),
    id: ValueId,
)
    requires
        run_judged_once(d, r),
        has_unit(r, k, u),
        unit_engine_built(d, r, k, u),
        judges(ran_at(d, r, k, u), ib, id),
    ensures
        !run_marks(sem, d, r).misses.contains(id),
{
    if run_marks(sem, d, r).misses.contains(id) {
        reveal(run_marks);
        reveal(run_judged_once);
        let (k2, u2) = choose|k2: int, u2: int|
            has_unit(r, k2, u2) && !unit_engine_built(d, r, k2, u2) && #[trigger] misses_in(
                sem,
                ran_at(d, r, k2, u2),
            ).contains(id);
        let jb = lemma_missed_item(sem, ran_at(d, r, k2, u2), id);
        assert(judges(ran_at(d, r, k2, u2), jb, id));
        assert(false);
    }
}

/// **What a claim over the run reads of one unit**: it was given what the valuation says, and
/// stored what the valuation says.
pub proof fn lemma_unit_matches_env(sem: Sem, d: Deployment, r: Run, env: Env, k: int, u: int)
    requires
        has_unit(r, k, u),
        invocation_shape_ok(d, r.invocations[k]),
        run_invocation_matches_env(sem, d, r, k, env),
    ensures
        given_as(sem.codecs, ran_at(d, r, k, u), env),
        stored_as(sem.codecs, ran_at(d, r, k, u), env),
{
    reveal(inputs_before);
    reveal(invocation_matches_env);
    assert(r.invocations[k].units[u].args == r.invocations[k].args);
}

/// **`serve_holds` follows**, for every run.
pub proof fn lemma_serve_holds_follows(sem: Sem, d: Deployment, r: Run)
    requires
        named_serve_holds(sem, d, r),
    ensures
        serve_holds(sem, d, r),
{
    reveal(emission_said);
    reveal(named_serve_holds);
    let (w, mk) = (evaluation_context_of(sem, d, r), run_marks(sem, d, r));
    let env = choose|env: Env|
        {
            &&& #[trigger] explains_named(w, mk, env)
            &&& forall|j: int|
                0 <= j < r.invocations.len() ==> #[trigger] run_invocation_matches_env(
                    sem,
                    d,
                    r,
                    j,
                    env,
                )
            &&& forall|k: int|
                0 <= k < r.emitted.len() ==> emission_said(w, mk, env, #[trigger] r.emitted[k])
        };
    let (t, big) = (mk.faults.union(mk.misses), run_taint(sem, d, r));
    lemma_unnamed_claim(w, mk, env);
    lemma_marks_in_taint(sem, d, r);
    let old = forget(w, t, env);
    assert(explains(w, big, old)) by {
        assert forall|id: ValueId| #[trigger] old.contains_key(id) implies node_ok(
            w,
            big,
            old,
            id,
        ) by {
            assert(node_ok(w, t, old, id));
        }
    }
    assert forall|k: int| #![trigger r.emitted[k]] 0 <= k < r.emitted.len() implies {
        &&& old.contains_key(r.emitted[k].value)
        &&& clean(w, big, r.emitted[k].value) ==> old[r.emitted[k].value] == Outcome::Ok(
            r.emitted[k].out,
        )
    } by {
        let id = r.emitted[k].value;
        assert(emission_said(w, mk, env, r.emitted[k]));
        lemma_forget_at(w, t, env, id);
        if clean(w, big, id) {
            lemma_clean_is_apart(w, big, id);
            assert(rests_on(w, id).disjoint(t));
            assert(rests_on(w, id).disjoint(mk.faults));
            lemma_clean_is_apart(w, t, id);
            lemma_clean_is_apart(w, mk.faults, id);
        }
    }
    reveal(serve_holds);
}

/// Whatever the run marks is in its `run_taint`.
pub proof fn lemma_marks_in_taint(sem: Sem, d: Deployment, r: Run)
    ensures
        run_marks(sem, d, r).faults.subset_of(run_taint(sem, d, r)),
        run_marks(sem, d, r).misses.subset_of(run_taint(sem, d, r)),
{
    let (mk, big) = (run_marks(sem, d, r), run_taint(sem, d, r));
    assert forall|id: ValueId| #[trigger] mk.faults.contains(id) implies big.contains(id) by {
        reveal(run_marks);
        let (k, u) = choose|k: int, u: int|
            has_unit(r, k, u) && #[trigger] lost_in(sem, ran_at(d, r, k, u)).contains(id);
        lemma_unit_in_taint(sem, d, r, k, u, id);
    }
    assert forall|id: ValueId| #[trigger] mk.misses.contains(id) implies big.contains(id) by {
        reveal(run_marks);
        let (k, u) = choose|k: int, u: int|
            has_unit(r, k, u) && !unit_engine_built(d, r, k, u) && #[trigger] misses_in(
                sem,
                ran_at(d, r, k, u),
            ).contains(id);
        lemma_unit_in_taint(sem, d, r, k, u, id);
    }
}

/// The same for one unit.
proof fn lemma_unit_in_taint(sem: Sem, d: Deployment, r: Run, k: int, u: int, id: ValueId)
    requires
        has_unit(r, k, u),
        lost_in(sem, ran_at(d, r, k, u)).contains(id) || misses_in(
            sem,
            ran_at(d, r, k, u),
        ).contains(id),
    ensures
        run_taint(sem, d, r).contains(id),
{
    reveal(run_taint);
    reveal(invocation_taint);
    let x = ran_at(d, r, k, u);
    lemma_sets_are_mains(sem, x);
    assert(lost_in(sem, x).union(misses_in(sem, x)).contains(id));
    assert(unit_taint(
        sem,
        contract_of(d, r.invocations[k].plan, u),
        plan_unit(d, r.invocations[k].plan, u).binding,
        r.invocations[k].units[u],
        r.invocations[k].names,
    ).contains(id));
    assert(invocation_taint(sem, d, r.invocations[k]).contains(id));
}

/// What the seal gives of unit `u` of invocation `k`, from the valuation that the run has made by
/// then.
proof fn lemma_unit_sealed(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run, k: int, u: int)
    requires
        serve_premises(pe, sem, d, r),
        has_unit(r, k, u),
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
    lemma_serve_invariant_after_invocations(pe, sem, d, r, k as nat);
    lemma_entry_holds(pe, sem, d, r, k as nat);
    lemma_unit_checked(pe, sem, d, r, k, u, run_env(sem, d, r, k as nat));
}

/// **What the statements about one call ask of it**: each unit of a `reachable` run has them.
pub proof fn lemma_unit_ran_ok(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run, k: int, u: int)
    requires
        serve_premises(pe, sem, d, r),
        has_unit(r, k, u),
    ensures
        ran_ok(evaluation_context_of(sem, d, r), ran_at(d, r, k, u)),
{
    reveal(ran_ok);
    lemma_unit_sealed(pe, sem, d, r, k, u);
    lemma_pre_unit(pe, sem, d, r, k, u);
    lemma_pre_chain(pe, sem, d, r, k, u);
}

/// What `serve_holds` says, written out, from the premises of `theorem_serve` without the declared
/// contracts.
pub proof fn theorem_serve_proof(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run)
    requires
        seal_data(d, pe),
        policy_env_ok(pe),
        env_matches(pe, sem),
        reachable(sem, d, r),
    ensures
        exists|env: Env| #[trigger]
            explains(evaluation_context_of(sem, d, r), run_taint(sem, d, r), env) && forall|k: int|
                #![trigger r.emitted[k]]
                0 <= k < r.emitted.len() ==> {
                    let o = r.emitted[k];
                    &&& env.contains_key(o.value)
                    &&& clean(evaluation_context_of(sem, d, r), run_taint(sem, d, r), o.value)
                        ==> env[o.value] == Outcome::Ok(o.out)
                },
{
    theorem_named_serve(pe, sem, d, r);
    lemma_serve_holds_follows(sem, d, r);
    reveal(serve_holds);
}

} // verus!
