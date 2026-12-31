//! `lemma_compose` assembled, with exactly the premises and conclusions of
//! `crate::execution::plan_verifier` and no other hypothesis.
//!
//! - `lemma_seal_gives`: seal and the invocation give every unit's premises for
//!   `lemma_unit_step_at`. The bindings and the integer preconditions come from `compose_seal`; the
//!   inputs from `compose_present`, which rests on the value half in `compose_reach`.
//! - `lemma_compose_top`: `crate::execution::plan_verifier::lemma_compose`. The induction is
//!   `compose_induct`; the exit assertions `compose_reach`.
//! - `lemma_compose_units`: the same premises give each unit's facts at its entry valuation, which
//!   the proof that a clean run computes only `Ok` values reads (certify's public
//!   `lemma_compose_units`).
#![allow(unused_imports)]
#[cfg(verus_keep_ghost)]
use crate::execution::miss::*;
use crate::execution::plan_verifier::*;
use coral_spec::execution::plan_verifier::*;
use crate::execution::kernel_contract::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use super::compose_induct::*;
use super::compose_present::*;
use super::compose_reach::*;
use super::compose_seal::*;
use vstd::prelude::*;

verus! {

/// Seal and the invocation give the premises of every unit that the induction reaches.
#[verifier::spinoff_prover]
pub(crate) proof fn lemma_seal_gives(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    mk: Marks,
    env0: Env,
)
    requires
        seal(w.policy, d),
        w.operator_graph == optimized_graph(d),
        step_graph_wf(w.step_graph),
        invocation_shape_ok(d, st),
        invocation_args_ok(d, st),
        invocation_names_ok(w, d, st),
        invocation_framed(sem_of(w), d, st),
        entry_holds(w.codecs, d, st, env0),
        invocation_fresh(d, st, env0),
        pads_present(w, env0),
    ensures
        reaching_values_ok(d),
        reach_invocation(w, d, st),
        seal_gives_premises(w, d, st, mk, env0),
{
    lemma_seal_values(w.policy, d);
    lemma_entry_fresh(w.codecs, d, st, env0);
    lemma_seal_units(w, d, st, env0);
    assert forall|n: nat|
        n < st.units.len() && compose_inv(w, d, st, mk, env0, n) implies #[trigger] unit_premises(
        w,
        d,
        st,
        env0,
        n,
    ) by {
        assert(st.units[n as int].args == st.args);
        lemma_inputs_at(w, d, st, mk, env0, n);
    }
}

/// `crate::execution::plan_verifier::lemma_compose`'s statement, proved.
#[verifier::spinoff_prover]
pub proof fn lemma_compose_top(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    mk: Marks,
    env0: Env,
)
    requires
        seal(w.policy, d),
        w.operator_graph == optimized_graph(d),
        step_graph_wf(w.step_graph),
        invocation_shape_ok(d, st),
        invocation_args_ok(d, st),
        invocation_names_ok(w, d, st),
        invocation_framed(sem_of(w), d, st),
        explains_named(w, mk, env0),
        entry_holds(w.codecs, d, st, env0),
        invocation_fresh(d, st, env0),
        invocation_has(sem_of(w), d, st, mk),
        pads_present(w, env0),
    ensures
        env0.submap_of(invocation_env(w, d, st, env0)),
        explains_named(w, mk, invocation_env(w, d, st, env0)),
        exit_holds(w.codecs, d, st, invocation_env(w, d, st, env0)),
        invocation_matches_env(w.codecs, d, st, invocation_env(w, d, st, env0)),
{
    reveal(invocation_matches_env);
    lemma_seal_gives(w, d, st, mk, env0);
    lemma_compose_env(w, d, st, mk, env0);
    lemma_exit_from_reach(w, d, st, mk, env0);
}

/// Each unit's facts at its entry valuation, from `lemma_compose`'s premises.
#[verifier::spinoff_prover]
pub proof fn lemma_compose_units(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    mk: Marks,
    env0: Env,
)
    requires
        seal(w.policy, d),
        w.operator_graph == optimized_graph(d),
        step_graph_wf(w.step_graph),
        invocation_shape_ok(d, st),
        invocation_args_ok(d, st),
        invocation_names_ok(w, d, st),
        invocation_framed(sem_of(w), d, st),
        explains_named(w, mk, env0),
        entry_holds(w.codecs, d, st, env0),
        invocation_fresh(d, st, env0),
        invocation_has(sem_of(w), d, st, mk),
        pads_present(w, env0),
    ensures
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
        forall|u: int|
            0 <= u < st.units.len() ==> #[trigger] all_int_pre(
                contract_of(d, st.plan, u),
                st.units[u],
            ),
        forall|u: int|
            0 <= u < st.units.len() ==> #[trigger] binding_ok(
                w,
                contract_of(d, st.plan, u),
                plan_unit(d, st.plan, u).binding,
                st.args,
                st.names,
                entry(st.units[u]),
            ),
        forall|u: int|
            0 <= u < st.units.len() ==> #[trigger] explains_named(
                w,
                mk,
                fold_env(w, d, st, env0, u as nat),
            ),
{
    lemma_seal_gives(w, d, st, mk, env0);
    lemma_compose_env(w, d, st, mk, env0);
    lemma_seal_units(w, d, st, env0);
    assert forall|u: int| 0 <= u < st.units.len() implies #[trigger] all_int_pre(
        contract_of(d, st.plan, u),
        st.units[u],
    ) by {
        assert(st.units[(u as nat) as int] == st.units[u]);
    }
    assert forall|u: int| 0 <= u < st.units.len() implies #[trigger] binding_ok(
        w,
        contract_of(d, st.plan, u),
        plan_unit(d, st.plan, u).binding,
        st.args,
        st.names,
        entry(st.units[u]),
    ) by {
        assert(st.units[(u as nat) as int].args == st.args);
    }
    assert forall|u: int| 0 <= u < st.units.len() implies #[trigger] explains_named(
        w,
        mk,
        fold_env(w, d, st, env0, u as nat),
    ) by {
        lemma_invariant_after_units(w, d, st, mk, env0, u as nat);
    }
}

} // verus!
