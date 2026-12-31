//! What seal gives `lemma_compose` at every unit of a valid invocation: the unit's integer
//! preconditions, from `reaching_defs_int_ok`, and then its bindings (`binding_ok`,
//! `words_stable`), from `bindings_static_ok`. No fact here reads the valuation beyond the
//! invocation's entry assertions, so it needs no induction over the units.
#![allow(unused_imports)]
use crate::execution::plan_verifier::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// Units that kept to their bytes (`invocation_framed`) are physically safe, event by event.
#[verifier::spinoff_prover]
pub proof fn lemma_meets_physical(sem: Sem, d: Deployment, st: PlanInvocation)
    requires
        invocation_shape_ok(d, st),
        invocation_args_ok(d, st),
        invocation_framed(sem, d, st),
    ensures
        events_physical_ok(d, st),
{
    reveal(invocation_framed);
    reveal(meets_frame);
    assert forall|u: int, j: int|
        0 <= u < st.units.len() && 0 <= j < st.units[u].events.len() implies event_ok(
        contract_of(d, st.plan, u).events[j],
        st.args,
        #[trigger] st.units[u].events[j],
    ) by {
        assert(meets_frame(contract_of(d, st.plan, u), sem.codecs, st.units[u]));
        assert(st.units[u].args == st.args);
        assert(event_ok(
            contract_of(d, st.plan, u).events[j],
            st.units[u].args,
            st.units[u].events[j],
        ));
    }
}

/// An entry assertion that is not `Stores` reads no codec, name or valuation, so it holds as an
/// integer fact.
#[verifier::spinoff_prover]
pub proof fn lemma_entry_ints(cx: CodecEnv, d: Deployment, st: PlanInvocation, env: Env)
    requires
        entry_holds(cx, d, st, env),
    ensures
        int_entry_holds(d, st),
{
    let plan = d.plans[st.plan as int];
    assert forall|x: int|
        0 <= x < plan.entry.len() && !((#[trigger] plan.entry[x]) is Stores) implies int_fact_holds(
        invocation_entry(st),
        st.args,
        plan.entry[x],
    ) by {
        assert(holds(cx, invocation_entry(st), st.args, st.names, plan.entry[x], env));
    }
}

/// Every unit's integer preconditions hold.
#[verifier::spinoff_prover]
pub proof fn lemma_seal_ints(
    p: OperatorSemantics,
    sem: Sem,
    d: Deployment,
    st: PlanInvocation,
    env0: Env,
)
    requires
        seal(p, d),
        invocation_shape_ok(d, st),
        invocation_args_ok(d, st),
        invocation_framed(sem, d, st),
        entry_holds(sem.codecs, d, st, env0),
    ensures
        forall|u: int|
            0 <= u < st.units.len() ==> #[trigger] all_int_pre(
                contract_of(d, st.plan, u),
                st.units[u],
            ),
{
    lemma_meets_physical(sem, d, st);
    lemma_entry_ints(sem.codecs, d, st, env0);
    assert(reaching_defs_int_ok(d));
    assert(events_int_pre(d, st));
    assert forall|u: int| 0 <= u < st.units.len() implies #[trigger] all_int_pre(
        contract_of(d, st.plan, u),
        st.units[u],
    ) by {
        let k = contract_of(d, st.plan, u);
        assert(st.units[u].args == st.args);
        assert forall|j: int| 0 <= j < k.events.len() implies ints_hold(
            #[trigger] k.events[j].int_pre,
            st.units[u].events[j].m0,
            st.units[u].args,
        ) by {
            assert(ints_hold(k.events[j].int_pre, st.units[u].events[j].m0, st.args));
        }
    }
}

/// Every unit's seal-derived premises except `inputs_hold`, in `unit_premises`' form.
#[verifier::spinoff_prover]
pub proof fn lemma_seal_units(w: EvaluationContext, d: Deployment, st: PlanInvocation, env0: Env)
    requires
        seal(w.policy, d),
        w.operator_graph == optimized_graph(d),
        step_graph_wf(w.step_graph),
        invocation_shape_ok(d, st),
        invocation_args_ok(d, st),
        invocation_names_ok(w, d, st),
        invocation_framed(sem_of(w), d, st),
        entry_holds(w.codecs, d, st, env0),
    ensures
        forall|n: nat|
            #![trigger st.units[n as int]]
            n < st.units.len() ==> {
                let k = contract_of(d, st.plan, n as int);
                let b = plan_unit(d, st.plan, n as int).binding;
                let ev = st.units[n as int];
                &&& binding_ok(w, k, b, ev.args, st.names, entry(ev))
                &&& words_stable(k, b, ev)
                &&& all_int_pre(k, ev)
            },
{
    lemma_seal_ints(w.policy, sem_of(w), d, st, env0);
    lemma_meets_physical(sem_of(w), d, st);
    lemma_entry_ints(w.codecs, d, st, env0);
    assert(events_int_pre(d, st)) by {
        assert(reaching_defs_int_ok(d));
    }
    assert(bindings_static_ok(d));
    assert forall|n: nat| #![trigger st.units[n as int]] n < st.units.len() implies {
        let k = contract_of(d, st.plan, n as int);
        let b = plan_unit(d, st.plan, n as int).binding;
        let ev = st.units[n as int];
        &&& binding_ok(w, k, b, ev.args, st.names, entry(ev))
        &&& words_stable(k, b, ev)
        &&& all_int_pre(k, ev)
    } by {
        assert(all_int_pre(contract_of(d, st.plan, n as int), st.units[n as int]));
        assert(st.units[n as int].args == st.args);
    }
}

} // verus!
