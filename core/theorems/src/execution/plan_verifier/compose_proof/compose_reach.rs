//! The part of `lemma_compose` that rests on the seal's value half (`reaching_values_ok`, inside
//! `reaching_defs_ok`): the invariant after `n` units gives unit `n`'s input `Stores`, and the
//! invariant after every unit gives the exit assertions. Each is stated under one valuation,
//! `fold_env` after `n` units or `invocation_env`; the entry assertions hold under it because it
//! extends `env0`.
#![allow(unused_imports)]
#[cfg(verus_keep_ghost)]
use crate::execution::miss::*;
use crate::execution::plan_verifier::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use super::compose_holds::lemma_holds_env_mono;
use super::compose_induct::*;
use vstd::prelude::*;

verus! {

/// The entry assertions are kept under a larger valuation.
pub proof fn lemma_entry_mono(cx: CodecEnv, d: Deployment, st: PlanInvocation, env: Env, env1: Env)
    requires
        entry_holds(cx, d, st, env),
        env.submap_of(env1),
    ensures
        entry_holds(cx, d, st, env1),
{
    let plan = d.plans[st.plan as int];
    assert forall|x: int| 0 <= x < plan.entry.len() implies holds(
        cx,
        invocation_entry(st),
        st.args,
        st.names,
        #[trigger] plan.entry[x],
        env1,
    ) by {
        lemma_holds_env_mono(cx, invocation_entry(st), st.args, st.names, plan.entry[x], env, env1);
    }
}

/// The invocation facts the value half reads (`reach_premises` less the valuation and
/// `entry_fresh`).
pub open spec fn reach_invocation(w: EvaluationContext, d: Deployment, st: PlanInvocation) -> bool {
    &&& w.operator_graph == optimized_graph(d)
    &&& step_graph_wf(w.step_graph)
    &&& invocation_shape_ok(d, st)
    &&& invocation_args_ok(d, st)
    &&& invocation_names_ok(w, d, st)
    &&& invocation_framed(sem_of(w), d, st)
    &&& entry_fresh(d, st)
}

/// The value half's premises hold under the valuation after `n` units.
proof fn lemma_reach_premises_at(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    mk: Marks,
    env0: Env,
    n: nat,
)
    requires
        reach_invocation(w, d, st),
        entry_holds(w.codecs, d, st, env0),
        compose_inv(w, d, st, mk, env0, n),
    ensures
        reach_premises(d, w, st, fold_env(w, d, st, env0, n)),
        outputs_before(w.codecs, d, st, fold_env(w, d, st, env0, n), n as int),
{
    lemma_entry_mono(w.codecs, d, st, env0, fold_env(w, d, st, env0, n));
}

/// Unit `n`'s input `Stores` at its entry, under the valuation after `n` units.
#[verifier::spinoff_prover]
pub proof fn lemma_inputs_stored_at(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    mk: Marks,
    env0: Env,
    n: nat,
)
    requires
        reaching_values_ok(d),
        n < st.units.len(),
        reach_invocation(w, d, st),
        entry_holds(w.codecs, d, st, env0),
        compose_inv(w, d, st, mk, env0, n),
    ensures
        unit_inputs_stored(w.codecs, d, st, fold_env(w, d, st, env0, n), n as int),
{
    let env = fold_env(w, d, st, env0, n);
    lemma_reach_premises_at(w, d, st, mk, env0, n);
    assert(reach_premises(d, w, st, env));
    assert(outputs_before(w.codecs, d, st, env, n as int));
}

/// The exit assertions at the step's exit, under the step's valuation.
#[verifier::spinoff_prover]
pub proof fn lemma_exit_from_reach(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    mk: Marks,
    env0: Env,
)
    requires
        reaching_values_ok(d),
        reach_invocation(w, d, st),
        entry_holds(w.codecs, d, st, env0),
        compose_inv(w, d, st, mk, env0, st.units.len()),
    ensures
        exit_holds(w.codecs, d, st, invocation_env(w, d, st, env0)),
{
    let env = fold_env(w, d, st, env0, st.units.len());
    lemma_reach_premises_at(w, d, st, mk, env0, st.units.len());
    assert(reach_premises(d, w, st, env));
    assert(outputs_before(w.codecs, d, st, env, st.units.len() as int));
}

/// Seal gives the value half.
pub proof fn lemma_seal_values(p: OperatorSemantics, d: Deployment)
    requires
        seal(p, d),
    ensures
        reaching_values_ok(d),
{
}

} // verus!
