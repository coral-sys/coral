//! The induction of `lemma_compose` over the units. The valuation after `n` units, `fold_env(..,
//! n)`, keeps the facts of `compose_inv`: it extends `env0`, its keys are exactly `env0`'s plus the
//! values that units `< n` define, it explains the optimized graph, and what those units were given
//! and stored is what it says. Each step calls `lemma_unit_step_at`. Four of that lemma's premises
//! come from the seal (`binding_ok`, `words_stable`, `all_int_pre`, `inputs_hold`; bundled as
//! `unit_premises`); the rest come from the invocation (`invocation_ok`). The seal half is the
//! hypothesis `seal_gives_premises`, which `lemma_seal_gives` of `compose_top` proves.
#![allow(unused_imports)]
use crate::execution::plan_verifier::*;
use coral_spec::execution::plan_verifier::*;
use crate::execution::kernel_contract::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use super::compose_holds::lemma_holds_env_mono;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::named::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::env_facts::{kept, lemma_submap_kept};
#[cfg(verus_keep_ghost)]
use crate::execution::miss::*;

use vstd::prelude::*;

verus! {

/// Some unit `u < n` of the invocation defines `id`.
pub open spec fn defined_before(d: Deployment, st: PlanInvocation, n: nat, id: ValueId) -> bool {
    exists|u: int|
        0 <= u < n && #[trigger] defines(
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            st.units[u],
            st.names,
            id,
        )
}

/// The invariant after `n` units.
pub open spec fn compose_inv(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    mk: Marks,
    env0: Env,
    n: nat,
) -> bool {
    &&& env0.submap_of(fold_env(w, d, st, env0, n))
    &&& forall|id: ValueId| #[trigger]
        fold_env(w, d, st, env0, n).contains_key(id) <==> env0.contains_key(id) || defined_before(
            d,
            st,
            n,
            id,
        )
    &&& explains_named(w, mk, fold_env(w, d, st, env0, n))
    &&& outputs_before(w.codecs, d, st, fold_env(w, d, st, env0, n), n as int)
    &&& inputs_before(w.codecs, d, st, fold_env(w, d, st, env0, n), n as int)
}

/// The seal-derived premises of `lemma_unit_step_at` at unit `n`, over the valuation after `n`
/// units.
pub open spec fn unit_premises(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    env0: Env,
    n: nat,
) -> bool {
    let k = contract_of(d, st.plan, n as int);
    let b = plan_unit(d, st.plan, n as int).binding;
    let ev = st.units[n as int];
    &&& binding_ok(w, k, b, ev.args, st.names, entry(ev))
    &&& words_stable(k, b, ev)
    &&& all_int_pre(k, ev)
    &&& inputs_hold(w.codecs, entry(ev), ev.args, st.names, k, b, fold_env(w, d, st, env0, n))
}

/// What the seal half must supply: at every unit reached with the invariant, its seal-derived
/// premises.
pub open spec fn seal_gives_premises(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    mk: Marks,
    env0: Env,
) -> bool {
    forall|n: nat|
        n < st.units.len() && compose_inv(w, d, st, mk, env0, n) ==> #[trigger] unit_premises(
            w,
            d,
            st,
            env0,
            n,
        )
}

/// The invocation's facts `lemma_compose` uses besides seal.
pub open spec fn invocation_ok(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    mk: Marks,
    env0: Env,
) -> bool {
    &&& invocation_shape_ok(d, st)
    &&& invocation_names_ok(w, d, st)
    &&& invocation_framed(sem_of(w), d, st)
    &&& invocation_fresh(d, st, env0)
    &&& invocation_has(sem_of(w), d, st, mk)
}

/// A larger valuation keeps what the first `n` units were given.
proof fn lemma_inputs_before_mono(
    cx: CodecEnv,
    d: Deployment,
    st: PlanInvocation,
    env: Env,
    env1: Env,
    n: int,
)
    requires
        inputs_before(cx, d, st, env, n),
        kept(env, env1),
        invocation_args_same(st, n),
    ensures
        inputs_before(cx, d, st, env1, n),
{
    hide(inputs_hold);
    reveal(invocation_args_same);
    reveal(inputs_before);
    assert forall|u: int| 0 <= u < n implies inputs_hold(
        cx,
        entry(#[trigger] st.units[u]),
        st.args,
        st.names,
        contract_of(d, st.plan, u),
        plan_unit(d, st.plan, u).binding,
        env1,
    ) by {
        let x = RanUnit {
            u: plan_unit(d, st.plan, u),
            k: contract_of(d, st.plan, u),
            ev: st.units[u],
            names: st.names,
        };
        assert(st.units[u].args == st.args);
        assert(given_as(cx, x, env));
        lemma_given_stays(cx, x, env, env1);
    }
}

/// The first `n` units ran with the invocation's arguments.
#[verifier::opaque]
pub open spec fn invocation_args_same(st: PlanInvocation, n: int) -> bool {
    forall|u: int| 0 <= u < n ==> (#[trigger] st.units[u]).args == st.args
}

/// An invocation of the right shape ran each of its units with its own arguments.
pub proof fn lemma_args_same(d: Deployment, st: PlanInvocation, n: int)
    requires
        invocation_shape_ok(d, st),
        n <= st.units.len(),
    ensures
        invocation_args_same(st, n),
{
    reveal(invocation_args_same);
}

/// One unit more.
proof fn lemma_inputs_step(
    cx: CodecEnv,
    d: Deployment,
    st: PlanInvocation,
    env: Env,
    env1: Env,
    n: nat,
)
    requires
        inputs_before(cx, d, st, env, n as int),
        env.submap_of(env1),
        invocation_args_same(st, (n + 1) as int),
        inputs_hold(
            cx,
            entry(st.units[n as int]),
            st.args,
            st.names,
            contract_of(d, st.plan, n as int),
            plan_unit(d, st.plan, n as int).binding,
            env,
        ),
    ensures
        inputs_before(cx, d, st, env1, (n + 1) as int),
{
    hide(inputs_hold);
    reveal(inputs_before);
    lemma_submap_kept(env, env1);
    assert(inputs_before(cx, d, st, env, (n + 1) as int));
    lemma_inputs_before_mono(cx, d, st, env, env1, (n + 1) as int);
}

/// A larger valuation keeps what an invocation was given and stored.
pub proof fn lemma_invocation_matches_env_mono(
    cx: CodecEnv,
    d: Deployment,
    st: PlanInvocation,
    env: Env,
    env1: Env,
)
    requires
        invocation_matches_env(cx, d, st, env),
        kept(env, env1),
        invocation_args_same(st, st.units.len() as int),
    ensures
        invocation_matches_env(cx, d, st, env1),
{
    reveal(invocation_args_same);
    reveal(invocation_matches_env);
    let n = st.units.len() as int;
    lemma_inputs_before_mono(cx, d, st, env, env1, n);
    assert forall|u: int| 0 <= u < n implies outputs_hold(
        cx,
        exit(#[trigger] st.units[u]),
        st.args,
        st.names,
        contract_of(d, st.plan, u),
        plan_unit(d, st.plan, u).binding,
        env1,
    ) by {
        let x = RanUnit {
            u: plan_unit(d, st.plan, u),
            k: contract_of(d, st.plan, u),
            ev: st.units[u],
            names: st.names,
        };
        assert(st.units[u].args == st.args);
        assert(stored_as(cx, x, env));
        lemma_stored_stays(cx, x, env, env1);
    }
}

/// Unit `n`'s marks are among the invocation's.
proof fn lemma_marks_at(w: EvaluationContext, d: Deployment, st: PlanInvocation, mk: Marks, n: nat)
    requires
        n < st.units.len(),
        invocation_has(sem_of(w), d, st, mk),
    ensures
        has_marks(
            true,
            sem_of(w),
            contract_of(d, st.plan, n as int),
            plan_unit(d, st.plan, n as int).binding,
            st.units[n as int],
            st.names,
            mk,
        ),
{
    reveal(invocation_has);
    reveal(unit_has);
    assert(unit_has(sem_of(w), d, st, n as int, mk));
}

/// Before the first unit.
pub proof fn lemma_inv_base(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    mk: Marks,
    env0: Env,
)
    requires
        explains_named(w, mk, env0),
    ensures
        compose_inv(w, d, st, mk, env0, 0),
{
    reveal(inputs_before);
    assert(fold_env(w, d, st, env0, 0) == env0);
    assert forall|id: ValueId| #[trigger]
        fold_env(w, d, st, env0, 0).contains_key(id) <==> env0.contains_key(id) || defined_before(
            d,
            st,
            0,
            id,
        ) by {
        if defined_before(d, st, 0, id) {
            let u = choose|u: int|
                0 <= u < 0 && #[trigger] defines(
                    contract_of(d, st.plan, u),
                    plan_unit(d, st.plan, u).binding,
                    st.units[u],
                    st.names,
                    id,
                );
        }
    }
}

/// Unit `n`'s values are fresh in the valuation after `n` units.
proof fn lemma_fresh_at(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    mk: Marks,
    env0: Env,
    n: nat,
)
    requires
        n < st.units.len(),
        invocation_names_ok(w, d, st),
        invocation_fresh(d, st, env0),
        compose_inv(w, d, st, mk, env0, n),
    ensures
        fresh(
            fold_env(w, d, st, env0, n),
            contract_of(d, st.plan, n as int),
            plan_unit(d, st.plan, n as int).binding,
            st.units[n as int],
            st.names,
        ),
{
    let k = contract_of(d, st.plan, n as int);
    let b = plan_unit(d, st.plan, n as int).binding;
    let ev = st.units[n as int];
    let env = fold_env(w, d, st, env0, n);
    assert forall|id: ValueId| #[trigger] defines(k, b, ev, st.names, id) implies !env.contains_key(
        id,
    ) by {
        assert(!env0.contains_key(id));
        if defined_before(d, st, n, id) {
            let u = choose|u: int|
                0 <= u < n && #[trigger] defines(
                    contract_of(d, st.plan, u),
                    plan_unit(d, st.plan, u).binding,
                    st.units[u],
                    st.names,
                    id,
                );
            assert(u != n as int);
            assert(false);
        }
    }
}

/// A set that holds the invocation's taint (`invocation_taint`) holds unit `n`'s (`unit_taint`).
pub(crate) proof fn lemma_faults_at(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    faults: ISet<ValueId>,
    n: nat,
)
    requires
        n < st.units.len(),
        invocation_taint(sem_of(w), d, st).subset_of(faults),
    ensures
        unit_taint(
            sem_of(w),
            contract_of(d, st.plan, n as int),
            plan_unit(d, st.plan, n as int).binding,
            st.units[n as int],
            st.names,
        ).subset_of(faults),
{
    reveal(invocation_taint);
    let s = unit_taint(
        sem_of(w),
        contract_of(d, st.plan, n as int),
        plan_unit(d, st.plan, n as int).binding,
        st.units[n as int],
        st.names,
    );
    assert forall|id: ValueId| s.contains(id) implies faults.contains(id) by {
        assert(invocation_taint(sem_of(w), d, st).contains(id));
    }
}

/// `lemma_unit_step_at` at unit `n`, over the valuation after `n` units.
#[verifier::spinoff_prover]
proof fn lemma_unit_at(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    mk: Marks,
    env0: Env,
    n: nat,
)
    requires
        n < st.units.len(),
        invocation_ok(w, d, st, mk, env0),
        compose_inv(w, d, st, mk, env0, n),
        unit_premises(w, d, st, env0, n),
    ensures
        ({
            let u = plan_unit(d, st.plan, n as int);
            let k = contract_of(d, st.plan, n as int);
            let ev = st.units[n as int];
            let env = fold_env(w, d, st, env0, n);
            let env1 = extend_at(true, w, u, k, ev, st.names, env);
            &&& env.submap_of(env1)
            &&& forall|id: ValueId| #[trigger]
                env1.contains_key(id) <==> env.contains_key(id) || defines(
                    k,
                    u.binding,
                    ev,
                    st.names,
                    id,
                )
            &&& explains_named(w, mk, env1)
            &&& outputs_hold(w.codecs, exit(ev), st.args, st.names, k, u.binding, env1)
        }),
{
    reveal(invocation_framed);
    let u = plan_unit(d, st.plan, n as int);
    let k = contract_of(d, st.plan, n as int);
    let ev = st.units[n as int];
    let env = fold_env(w, d, st, env0, n);
    assert(event_chain_ok(ev));
    assert(meets_frame(k, w.codecs, ev));
    lemma_fresh_at(w, d, st, mk, env0, n);
    lemma_marks_at(w, d, st, mk, n);
    lemma_unit_step_at(true, w, RanUnit { u, k, ev, names: st.names }, mk, env);
    assert(ev.args == st.args);
}

/// The outputs of units `< n + 1` hold under the valuation after `n + 1` units: the earlier ones
/// lifted along the submap, unit `n`'s from its own step.
#[verifier::spinoff_prover]
pub(crate) proof fn lemma_outputs_step(
    cx: CodecEnv,
    d: Deployment,
    st: PlanInvocation,
    env: Env,
    env1: Env,
    n: nat,
)
    requires
        outputs_before(cx, d, st, env, n as int),
        env.submap_of(env1),
        outputs_hold(
            cx,
            exit(st.units[n as int]),
            st.args,
            st.names,
            contract_of(d, st.plan, n as int),
            plan_unit(d, st.plan, n as int).binding,
            env1,
        ),
    ensures
        outputs_before(cx, d, st, env1, (n + 1) as int),
{
    hide(holds);
    assert forall|u: int| 0 <= u < n + 1 implies outputs_hold(
        cx,
        exit(#[trigger] st.units[u]),
        st.args,
        st.names,
        contract_of(d, st.plan, u),
        plan_unit(d, st.plan, u).binding,
        env1,
    ) by {
        if u < n {
            let k = contract_of(d, st.plan, u);
            let b = plan_unit(d, st.plan, u).binding;
            assert(outputs_hold(cx, exit(st.units[u]), st.args, st.names, k, b, env));
            assert forall|o: int| 0 <= o < k.outputs.len() implies holds(
                cx,
                exit(st.units[u]),
                st.args,
                st.names,
                MemAssert::Stores { view: #[trigger] k.outputs[o].view, target: b.outputs[o] },
                env1,
            ) by {
                lemma_holds_env_mono(
                    cx,
                    exit(st.units[u]),
                    st.args,
                    st.names,
                    MemAssert::Stores { view: k.outputs[o].view, target: b.outputs[o] },
                    env,
                    env1,
                );
            }
        }
    }
}

/// The key set after `n + 1` units, from the key set after `n` and unit `n`'s new keys.
#[verifier::spinoff_prover]
pub(crate) proof fn lemma_domain_step(
    d: Deployment,
    st: PlanInvocation,
    env0: Env,
    env: Env,
    env1: Env,
    n: nat,
)
    requires
        forall|id: ValueId| #[trigger]
            env.contains_key(id) <==> env0.contains_key(id) || defined_before(d, st, n, id),
        forall|id: ValueId| #[trigger]
            env1.contains_key(id) <==> env.contains_key(id) || defines(
                contract_of(d, st.plan, n as int),
                plan_unit(d, st.plan, n as int).binding,
                st.units[n as int],
                st.names,
                id,
            ),
    ensures
        forall|id: ValueId| #[trigger]
            env1.contains_key(id) <==> env0.contains_key(id) || defined_before(d, st, n + 1, id),
{
    hide(defines);
    assert forall|id: ValueId| #[trigger]
        env1.contains_key(id) <==> env0.contains_key(id) || defined_before(d, st, n + 1, id) by {
        assert(env.contains_key(id) <==> env0.contains_key(id) || defined_before(d, st, n, id));
        if defined_before(d, st, n + 1, id) {
            let v = choose|v: int|
                0 <= v < n + 1 && #[trigger] defines(
                    contract_of(d, st.plan, v),
                    plan_unit(d, st.plan, v).binding,
                    st.units[v],
                    st.names,
                    id,
                );
            if v < n {
                assert(defined_before(d, st, n, id));
            }
        }
        if defined_before(d, st, n, id) {
            let v = choose|v: int|
                0 <= v < n && #[trigger] defines(
                    contract_of(d, st.plan, v),
                    plan_unit(d, st.plan, v).binding,
                    st.units[v],
                    st.names,
                    id,
                );
            assert(defined_before(d, st, n + 1, id));
        }
        if defines(
            contract_of(d, st.plan, n as int),
            plan_unit(d, st.plan, n as int).binding,
            st.units[n as int],
            st.names,
            id,
        ) {
            assert(defined_before(d, st, n + 1, id));
        }
    }
}

/// One unit: the invariant after `n` units gives it after `n + 1`.
#[verifier::spinoff_prover]
pub proof fn lemma_inv_step(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    mk: Marks,
    env0: Env,
    n: nat,
)
    requires
        n < st.units.len(),
        invocation_ok(w, d, st, mk, env0),
        compose_inv(w, d, st, mk, env0, n),
        unit_premises(w, d, st, env0, n),
    ensures
        compose_inv(w, d, st, mk, env0, n + 1),
{
    let env = fold_env(w, d, st, env0, n);
    let env1 = fold_env(w, d, st, env0, n + 1);
    assert(env1 == extend_at(
        true,
        w,
        plan_unit(d, st.plan, n as int),
        contract_of(d, st.plan, n as int),
        st.units[n as int],
        st.names,
        env,
    ));
    lemma_unit_at(w, d, st, mk, env0, n);
    lemma_domain_step(d, st, env0, env, env1, n);
    lemma_outputs_step(w.codecs, d, st, env, env1, n);
    lemma_args_same(d, st, (n + 1) as int);
    lemma_inputs_step(w.codecs, d, st, env, env1, n);
}

/// The induction: the invariant after every prefix up to `n`.
pub proof fn lemma_invariant_after_units(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    mk: Marks,
    env0: Env,
    n: nat,
)
    requires
        n <= st.units.len(),
        invocation_ok(w, d, st, mk, env0),
        explains_named(w, mk, env0),
        seal_gives_premises(w, d, st, mk, env0),
    ensures
        compose_inv(w, d, st, mk, env0, n),
    decreases n,
{
    if n == 0 {
        lemma_inv_base(w, d, st, mk, env0);
    } else {
        let m = (n - 1) as nat;
        lemma_invariant_after_units(w, d, st, mk, env0, m);
        assert(unit_premises(w, d, st, env0, m));
        lemma_inv_step(w, d, st, mk, env0, m);
    }
}

/// The first two conclusions of `lemma_compose` and the per-unit `inputs_hold`, given the seal
/// half. (Its `exit_holds` comes from `reaching_defs_ok`.)
pub proof fn lemma_compose_env(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    mk: Marks,
    env0: Env,
)
    requires
        invocation_shape_ok(d, st),
        invocation_names_ok(w, d, st),
        invocation_framed(sem_of(w), d, st),
        explains_named(w, mk, env0),
        invocation_fresh(d, st, env0),
        invocation_has(sem_of(w), d, st, mk),
        seal_gives_premises(w, d, st, mk, env0),
    ensures
        env0.submap_of(invocation_env(w, d, st, env0)),
        explains_named(w, mk, invocation_env(w, d, st, env0)),
        compose_inv(w, d, st, mk, env0, st.units.len()),
        forall|u: int|
            0 <= u < st.units.len() ==> #[trigger] inputs_hold(
                w.codecs,
                entry(st.units[u]),
                st.args,
                st.names,
                contract_of(d, st.plan, u),
                plan_unit(d, st.plan, u).binding,
                fold_env(w, d, st, env0, u as nat),
            ),
{
    lemma_invariant_after_units(w, d, st, mk, env0, st.units.len());
    assert forall|u: int| 0 <= u < st.units.len() implies #[trigger] inputs_hold(
        w.codecs,
        entry(st.units[u]),
        st.args,
        st.names,
        contract_of(d, st.plan, u),
        plan_unit(d, st.plan, u).binding,
        fold_env(w, d, st, env0, u as nat),
    ) by {
        lemma_invariant_after_units(w, d, st, mk, env0, u as nat);
        assert(unit_premises(w, d, st, env0, u as nat));
        assert(st.units[u].args == st.args);
    }
}

} // verus!
