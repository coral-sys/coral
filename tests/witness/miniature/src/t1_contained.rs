//! Fault containment on the overflow run: request 0's attention value and its token (step 2) are
//! faults, so neither is clean. Both are outside the values that request 1's emission rests on (the
//! values off step 2), and every premise of `theorem_serve` still holds. So one request's bad value
//! takes nothing from another's: request 1's emission is clean, and the theorem equates it with the
//! valuation.
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::theorem_serve;
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use crate::chains::*;
use crate::deployment::*;
use crate::device::*;
use crate::model::*;
use crate::plans::*;
use crate::reach_run::*;
use crate::run::*;
use crate::run_names::*;
use crate::run_with::*;
use crate::seal::*;
use crate::seal_t1::*;
use crate::t1_witness::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::emissions_explained::serve_holds::serve_holds;
use vstd::prelude::*;

verus! {

/// Request 0's value of node `n`: at step 2, its decode step.
pub open spec fn b1_req0(n: GraphNodeId) -> ValueId {
    ValueId { step: StepId(2), node: n }
}

/// The faults of the overflow run.
pub open spec fn b1_t1_faults() -> ISet<ValueId> {
    run_faults(b1_codecs(), b1_deployment(), b1_run())
}

/// **Request 0's attention value (unit 6 of record 2) and its token (unit 13) are faults** of the
/// overflow run: the unit's one item faulted (`device::lemma_b1_w_unit_meets`), and that item's
/// body value is the node's at step 2 (`invocation_names_ok` puts it in the record's one step).
pub proof fn lemma_b1_req0_faulted(u: nat)
    requires
        u == 6 || u == 13,
    ensures
        b1_t1_faults().contains(
            b1_req0(
                if u == 6 {
                    b1_n_attn()
                } else {
                    b1_n_next()
                },
            ),
        ),
{
    reveal(b1_decode_binding);
    lemma_b1_run_with(false);
    lemma_b1_rw_invocations_names_ok(false);
    let v = b1_req0(
        if u == 6 {
            b1_n_attn()
        } else {
            b1_n_next()
        },
    );
    let d = b1_deployment();
    let r = b1_run();
    let st = r.invocations[2];
    assert(st == b1_run_record(false, 2));
    lemma_b1_unit_contract(2, u);
    lemma_b1_contract_shape(u);
    lemma_b1_decode_unit(u as int);
    let kc = contract_of(d, st.plan, u as int);
    let b = plan_unit(d, st.plan, u as int).binding;
    let ev = st.units[u as int];
    lemma_b1_run_unit_event(false, 2, u);
    lemma_b1_one_item(entry(ev), ev.args, kc);
    lemma_b1_w_unit_meets(0real, false, 2, u);
    assert(item_faulted(b1_codecs(), kc, ev, 0));
    let w = EvaluationContext {
        operator_graph: optimized_graph(d),
        step_graph: r.step_graph,
        policy: arbitrary(),
        codecs: b1_codecs(),
        ingress: r.ingress,
        weights: r.weights,
    };
    assert(invocation_names_ok(w, d, st));
    let id = body_value_id(entry(ev), st.args, st.names, b, 0, 0)->Some_0;
    assert(body_value_id(entry(ev), st.args, st.names, b, 0, 0) is Some);
    assert(st.steps.contains(id.step));
    assert(id.step == StepId(2));
    assert(b == b1_decode_binding(u));
    assert(id == v);
    assert(ev.args == st.args);
    let ib = (0int, 0int);
    assert(0 <= ib.0 < item_count(entry(ev), ev.args, kc) && 0 <= ib.1 < kc.body.len()
        && item_faulted(b1_codecs(), kc, ev, ib.0) && body_value_id(
        entry(ev),
        ev.args,
        st.names,
        b,
        ib.0,
        ib.1,
    ) == Some(v));
    assert(unit_faults(b1_codecs(), kc, b, ev, st.names).contains(v));
    assert(invocation_faults(b1_codecs(), d, st).contains(v));
}

/// **Fault containment on the miniature**: on the overflow run every premise of `theorem_serve`
/// holds. Request 0's attention value and its token are not clean. Request 1's emission is, and one
/// valuation that explains the run gives it `Outcome::Ok` of what was emitted. Nothing is assumed
/// but `eps >= 0`.
pub proof fn witness_t1_contained(eps: real)
    requires
        eps >= 0real,
    ensures
        seal_data(b1_deployment(), b1_pe(eps)),
        policy_env_ok(b1_pe(eps)),
        env_matches(b1_pe(eps), b1_sem(eps)),
        reachable(b1_sem(eps), b1_deployment(), b1_run()),
        ({
            let (w, e) = (
                evaluation_context_of(b1_sem(eps), b1_deployment(), b1_run()),
                b1_run().emitted[0],
            );
            &&& !clean(w, b1_t1_faults(), b1_req0(b1_n_attn()))
            &&& !clean(w, b1_t1_faults(), b1_req0(b1_n_next()))
            &&& clean(w, b1_t1_faults(), e.value)
            &&& exists|env: Env| #[trigger]
                explains(w, b1_t1_faults(), env) && env.contains_key(e.value) && env[e.value]
                    == Outcome::Ok(e.out)
        }),
{
    witness_t1(eps);
    lemma_b1_req0_faulted(6);
    lemma_b1_req0_faulted(13);
    let d = b1_deployment();
    // What the run's units run, and no more: the claim about a real server asks where such a set
    // comes from.
    let declared = ISet::new(
        |at: (nat, ContractId)|
            at.0 < d.plans.len() && exists|u: int|
                0 <= u < d.plans[at.0 as int].units.len() && (
                #[trigger] d.plans[at.0 as int].units[u]).contract == at.1,
    );
    assert(contracts_declared(d, declared)) by {
        reveal(contracts_declared);
    }
    theorem_serve(b1_pe(eps), b1_sem(eps), d, declared, b1_run());
    reveal(serve_holds);
    // Every unit of this run met its contract, so no item missed: the taint of the claim is the
    // faults alone.
    lemma_b1_w_all_meet(eps, false);
    lemma_b1_run_with(false);
    coral_theorems::execution::run::run_miss::lemma_all_meet_taint(
        b1_sem(eps),
        b1_deployment(),
        b1_run(),
    );
}

} // verus!
