//! `theorem_serve` is not vacuous on the miniature. On the overflow run (`b1_run()`: request 0's
//! token overflows in the attention chain at step 2, request 1 is decoded at step 3) every premise
//! holds (`t1_premises`), and request 1's emission is clean: it is a value off step 2
//! (`cone::b1_off_step2`), those values are closed under inputs, and none of them is a fault of the
//! run. So the theorem's conclusion is not empty: it equates that emission with the valuation's
//! value.
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::Names;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::emissions_explained::serve_holds::lemma_clean_by_set;
use coral_spec::execution::run::*;
use crate::chains::*;
use crate::cone::*;
use crate::deployment::*;
use crate::device::*;
use crate::model::*;
use crate::plans::*;
use crate::run::*;
use crate::run_names::*;
use crate::run_with::*;
use crate::seal::*;
use crate::seal_t1::*;
use crate::t1_premises::*;
use vstd::prelude::*;

verus! {

/// The faults of one unit are values of step `s` only.
#[verifier::opaque]
pub open spec fn unit_faults_at(
    cx: CodecEnv,
    kc: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    s: StepId,
) -> bool {
    forall|x: ValueId| #[trigger] unit_faults(cx, kc, b, ev, names).contains(x) ==> x.step == s
}

/// The faults of one record are values of step `s` only.
#[verifier::opaque]
pub open spec fn record_faults_at(
    cx: CodecEnv,
    d: Deployment,
    st: PlanInvocation,
    s: StepId,
) -> bool {
    forall|x: ValueId| #[trigger] invocation_faults(cx, d, st).contains(x) ==> x.step == s
}

/// A unit whose one item did not fault has no fault (any contract).
pub proof fn lemma_one_clean_item(
    cx: CodecEnv,
    kc: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    s: StepId,
)
    requires
        item_count(entry(ev), ev.args, kc) == 1,
        !item_faulted(cx, kc, ev, 0),
    ensures
        unit_faults_at(cx, kc, b, ev, names, s),
{
    reveal(unit_faults_at);
    assert forall|x: ValueId| #[trigger]
        unit_faults(cx, kc, b, ev, names).contains(x) implies x.step == s by {
        let ib = choose|ib: (int, int)|
            0 <= ib.0 < item_count(entry(ev), ev.args, kc) && 0 <= ib.1 < kc.body.len()
                && item_faulted(cx, kc, ev, ib.0) && #[trigger] body_value_id(
                entry(ev),
                ev.args,
                names,
                b,
                ib.0,
                ib.1,
            ) == Some(x);
        assert(ib.0 == 0);
    }
}

/// A unit of a record of the one step `s` defines only its values (any deployment and record).
pub proof fn lemma_one_step_unit(
    cx: CodecEnv,
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    u: int,
    s: StepId,
)
    requires
        invocation_names_ok(w, d, st),
        st.steps == seq![s],
        0 <= u < st.units.len(),
        st.units[u].args == st.args,
    ensures
        unit_faults_at(
            cx,
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            st.units[u],
            st.names,
            s,
        ),
{
    reveal(unit_faults_at);
    let (kc, b, ev) = (contract_of(d, st.plan, u), plan_unit(d, st.plan, u).binding, st.units[u]);
    assert forall|x: ValueId| #[trigger]
        unit_faults(cx, kc, b, ev, st.names).contains(x) implies x.step == s by {
        let ib = choose|ib: (int, int)|
            0 <= ib.0 < item_count(entry(ev), ev.args, kc) && 0 <= ib.1 < kc.body.len()
                && item_faulted(cx, kc, ev, ib.0) && #[trigger] body_value_id(
                entry(ev),
                ev.args,
                st.names,
                b,
                ib.0,
                ib.1,
            ) == Some(x);
        assert(body_value_id(
            entry(st.units[u]),
            st.args,
            st.names,
            plan_unit(d, st.plan, u).binding,
            ib.0,
            ib.1,
        ) == Some(x));
        assert(st.steps.contains(x.step));
    }
}

/// From its units to a record.
pub proof fn lemma_record_faults_at(cx: CodecEnv, d: Deployment, st: PlanInvocation, s: StepId)
    requires
        forall|u: int|
            0 <= u < st.units.len() ==> unit_faults_at(
                cx,
                contract_of(d, st.plan, u),
                plan_unit(d, st.plan, u).binding,
                #[trigger] st.units[u],
                st.names,
                s,
            ),
    ensures
        record_faults_at(cx, d, st, s),
{
    reveal(record_faults_at);
    assert forall|x: ValueId| #[trigger] invocation_faults(cx, d, st).contains(x) implies x.step
        == s by {
        let u = choose|u: int|
            0 <= u < st.units.len() && #[trigger] unit_faults(
                cx,
                contract_of(d, st.plan, u),
                plan_unit(d, st.plan, u).binding,
                st.units[u],
                st.names,
            ).contains(x);
        lemma_unit_fault_step(
            cx,
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            st.units[u],
            st.names,
            s,
            x,
        );
    }
}

/// One fault of such a unit.
proof fn lemma_unit_fault_step(
    cx: CodecEnv,
    kc: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    s: StepId,
    x: ValueId,
)
    requires
        unit_faults_at(cx, kc, b, ev, names, s),
        unit_faults(cx, kc, b, ev, names).contains(x),
    ensures
        x.step == s,
{
    reveal(unit_faults_at);
}

/// One fault of such a record.
proof fn lemma_record_fault_step(
    cx: CodecEnv,
    d: Deployment,
    st: PlanInvocation,
    s: StepId,
    x: ValueId,
)
    requires
        record_faults_at(cx, d, st, s),
        invocation_faults(cx, d, st).contains(x),
    ensures
        x.step == s,
{
    reveal(record_faults_at);
}

/// From its records to a run.
pub proof fn lemma_faults_at_step(cx: CodecEnv, d: Deployment, r: Run, s: StepId, x: ValueId)
    requires
        forall|k: int|
            0 <= k < r.invocations.len() ==> record_faults_at(
                cx,
                d,
                #[trigger] r.invocations[k],
                s,
            ),
        x.step != s,
    ensures
        !run_faults(cx, d, r).contains(x),
{
    if run_faults(cx, d, r).contains(x) {
        let k = choose|k: int|
            0 <= k < r.invocations.len() && #[trigger] invocation_faults(
                cx,
                d,
                r.invocations[k],
            ).contains(x);
        lemma_record_fault_step(cx, d, r.invocations[k], s, x);
    }
}

/// Unit `u` of record `k` of the overflow run has one item.
pub proof fn lemma_b1_unit_one_item(k: nat, u: nat)
    requires
        k < 4,
        u < b1_n_units(k),
    ensures
        item_count(
            entry(b1_run_unit_event(false, k, u)),
            b1_run_unit_event(false, k, u).args,
            b1_unit_contract(k, u),
        ) == 1,
{
    lemma_b1_unit_contract(k, u);
    let n = if k == 0 {
        0
    } else if k == 1 {
        b1_prefill_contract(u).0
    } else {
        b1_decode_contract(u).0
    };
    lemma_b1_contract_shape(n);
    lemma_b1_one_item(
        entry(b1_run_unit_event(false, k, u)),
        b1_run_unit_event(false, k, u).args,
        b1_unit_contract(k, u),
    );
}

/// **The overflow run faults only at step 2**: outside record 2 no item faulted
/// (`device::lemma_b1_w_unit_meets`), and record 2 is of the one step 2.
pub proof fn lemma_b1_unit_faults_at(k: int, u: int)
    requires
        invocations_names_ok(b1_codecs(), b1_deployment(), b1_run()),
        0 <= k < b1_run().invocations.len(),
        0 <= u < b1_run().invocations[k].units.len(),
    ensures
        ({
            let (d, st) = (b1_deployment(), b1_run().invocations[k]);
            unit_faults_at(
                b1_codecs(),
                contract_of(d, st.plan, u),
                plan_unit(d, st.plan, u).binding,
                st.units[u],
                st.names,
                StepId(2),
            )
        }),
{
    lemma_b1_run_with(false);
    let (d, r) = (b1_deployment(), b1_run());
    let st = r.invocations[k];
    assert(st == b1_run_record(false, k as nat));
    if k == 2 {
        let w = EvaluationContext {
            operator_graph: optimized_graph(d),
            step_graph: r.step_graph,
            policy: arbitrary(),
            codecs: b1_codecs(),
            ingress: r.ingress,
            weights: r.weights,
        };
        assert(invocation_names_ok(w, d, st));
        lemma_b1_run_unit_event(false, 2, u as nat);
        lemma_one_step_unit(b1_codecs(), w, d, st, u, StepId(2));
    } else {
        lemma_b1_unit_one_item(k as nat, u as nat);
        lemma_b1_w_unit_meets(0real, false, k as nat, u as nat);
        lemma_one_clean_item(
            b1_codecs(),
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            st.units[u],
            st.names,
            StepId(2),
        );
    }
}

/// **No value off step 2 is a fault of the overflow run.**
pub proof fn lemma_b1_no_fault_off_step2()
    requires
        invocations_names_ok(b1_codecs(), b1_deployment(), b1_run()),
    ensures
        forall|x: ValueId| #[trigger]
            b1_off_step2().contains(x) ==> !run_faults(
                b1_codecs(),
                b1_deployment(),
                b1_run(),
            ).contains(x),
{
    let (cx, d, r) = (b1_codecs(), b1_deployment(), b1_run());
    assert forall|k: int| 0 <= k < r.invocations.len() implies record_faults_at(
        cx,
        d,
        #[trigger] r.invocations[k],
        StepId(2),
    ) by {
        let st = r.invocations[k];
        assert forall|u: int| 0 <= u < st.units.len() implies unit_faults_at(
            cx,
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            #[trigger] st.units[u],
            st.names,
            StepId(2),
        ) by {
            lemma_b1_unit_faults_at(k, u);
        }
        lemma_record_faults_at(cx, d, st, StepId(2));
    }
    assert forall|x: ValueId| #[trigger] b1_off_step2().contains(x) implies !run_faults(
        cx,
        d,
        r,
    ).contains(x) by {
        lemma_faults_at_step(cx, d, r, StepId(2), x);
    }
}

/// **Request 1's emission is clean** on the overflow run, and it is the run's one emission.
pub proof fn lemma_b1_emission_clean(eps: real)
    ensures
        b1_run().emitted.len() == 1,
        b1_run().emitted[0].value == (ValueId { step: StepId(3), node: b1_n_next() }),
        clean(
            evaluation_context_of(b1_sem(eps), b1_deployment(), b1_run()),
            run_faults(b1_codecs(), b1_deployment(), b1_run()),
            b1_run().emitted[0].value,
        ),
{
    lemma_b1_run_with(false);
    lemma_b1_rw_invocations_names_ok(false);
    let w = evaluation_context_of(b1_sem(eps), b1_deployment(), b1_run());
    lemma_b1_off_step2_closed(w);
    lemma_b1_no_fault_off_step2();
    lemma_clean_by_set(
        w,
        run_faults(b1_codecs(), b1_deployment(), b1_run()),
        b1_off_step2(),
        b1_run().emitted[0].value,
    );
}

/// **`theorem_serve` is not vacuous on the miniature**: every premise of `theorem_serve` holds on
/// the miniature's deployment and the overflow run, and request 1's emission is clean, at every
/// tolerance `eps >= 0`. Nothing else is assumed. The miniature shows that the premises hold
/// together for a serial host; it does not exercise device waits, `Submitted` tokens or two records
/// in flight.
pub proof fn witness_t1(eps: real)
    requires
        eps >= 0real,
    ensures
        seal_data(b1_deployment(), b1_pe(eps)),
        seal_physical(b1_deployment()),
        policy_env_ok(b1_pe(eps)),
        env_matches(b1_pe(eps), b1_sem(eps)),
        reachable(b1_sem(eps), b1_deployment(), b1_run()),
        b1_run().emitted.len() == 1,
        clean(
            evaluation_context_of(b1_sem(eps), b1_deployment(), b1_run()),
            run_faults(b1_sem(eps).codecs, b1_deployment(), b1_run()),
            b1_run().emitted[0].value,
        ),
{
    lemma_b1_serve_premises(eps, false);
    lemma_b1_seal_physical();
    lemma_b1_emission_clean(eps);
}

} // verus!
