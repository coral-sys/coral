//! The core's serving theorem on the run. No item of any unit faulted (`wit_all_meet`), so the run
//! has no fault, every emission is clean, and the theorem equates each with the valuation's value.
use crate::full::WeightCuts;
use crate::one_item::*;
use crate::serve_run::*;
use crate::serve_witness::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::emissions_explained::serve_holds::lemma_clean_by_set;
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::emissions_explained::serve_holds::serve_holds;
use vstd::prelude::*;

verus! {

/// **The run has no fault.**
pub proof fn lemma_witness_no_fault(g1: OperatorGraph, p: WeightCuts, id: ValueId)
    ensures
        !run_faults(wit_codecs(), wit_d(g1, p), wit_run()).contains(id),
{
    let (cx, d, r) = (wit_codecs(), wit_d(g1, p), wit_run());
    lemma_witness_all_meet(g1, p);
    if run_faults(cx, d, r).contains(id) {
        let k = choose|k: int|
            0 <= k < r.invocations.len() && #[trigger] invocation_faults(
                cx,
                d,
                r.invocations[k],
            ).contains(id);
        let st = r.invocations[k];
        let u = choose|u: int|
            0 <= u < st.units.len() && #[trigger] unit_faults(
                cx,
                contract_of(d, st.plan, u),
                plan_unit(d, st.plan, u).binding,
                st.units[u],
                st.names,
            ).contains(id);
        assert(no_item_faulted(cx, contract_of(d, st.plan, u), r.invocations[k].units[u]));
        reveal(no_item_faulted);
    }
}

/// **The run has no fault and no miss**: every unit met its contract, and no item faulted. So every
/// word of the example is one that the claim speaks of, and `device_ok`, which asks for bytes and
/// copies alone, does not say that.
pub proof fn lemma_witness_no_miss(g1: OperatorGraph, p: WeightCuts)
    requires
        seal_physical(wit_d(g1, p)),
        reachable(wit_sem(), wit_d(g1, p), wit_run()),
    ensures
        run_misses(wit_sem(), wit_d(g1, p), wit_run()) == ISet::<ValueId>::empty(),
        run_taint(wit_sem(), wit_d(g1, p), wit_run()) == run_faults(
            wit_codecs(),
            wit_d(g1, p),
            wit_run(),
        ),
        run_taint(wit_sem(), wit_d(g1, p), wit_run()) == ISet::<ValueId>::empty(),
{
    lemma_witness_all_meet(g1, p);
    lemma_wit_run();
    coral_theorems::execution::run::run_miss::lemma_all_meet_taint(
        wit_sem(),
        wit_d(g1, p),
        wit_run(),
    );
    assert forall|id: ValueId| !run_faults(wit_codecs(), wit_d(g1, p), wit_run()).contains(id) by {
        lemma_witness_no_fault(g1, p, id);
    }
    assert(run_faults(wit_codecs(), wit_d(g1, p), wit_run()) =~= ISet::<ValueId>::empty());
}

/// **Every value is clean on the run.**
pub proof fn lemma_witness_clean(g1: OperatorGraph, p: WeightCuts, id: ValueId)
    ensures
        clean(
            evaluation_context_of(wit_sem(), wit_d(g1, p), wit_run()),
            run_faults(wit_codecs(), wit_d(g1, p), wit_run()),
            id,
        ),
{
    let (w, faults) = (
        evaluation_context_of(wit_sem(), wit_d(g1, p), wit_run()),
        run_faults(wit_codecs(), wit_d(g1, p), wit_run()),
    );
    let all = ISet::new(|x: ValueId| true);
    assert(ancestor_closed(w, all));
    assert forall|x: ValueId| #[trigger] all.contains(x) implies !faults.contains(x) by {
        lemma_witness_no_fault(g1, p, x);
    }
    lemma_clean_by_set(w, faults, all, id);
}

/// **The core's serving theorem on the run**: one valuation explains the optimized graph against
/// the run's taint, and every emission is clean of it and equals that valuation's value.
pub proof fn lemma_witness_serves(pe: SemanticsEnv, g1: OperatorGraph, p: WeightCuts)
    requires
        seal_data(wit_d(g1, p), pe),
        policy_env_ok(pe),
        env_matches(pe, wit_sem()),
        reachable(wit_sem(), wit_d(g1, p), wit_run()),
    ensures
        exists|env: Env| #[trigger]
            explains(
                evaluation_context_of(wit_sem(), wit_d(g1, p), wit_run()),
                run_taint(wit_sem(), wit_d(g1, p), wit_run()),
                env,
            ) && forall|k: int|
                #![trigger wit_run().emitted[k]]
                0 <= k < wit_run().emitted.len() ==> {
                    &&& clean(
                        evaluation_context_of(wit_sem(), wit_d(g1, p), wit_run()),
                        run_taint(wit_sem(), wit_d(g1, p), wit_run()),
                        wit_run().emitted[k].value,
                    )
                    &&& env.contains_key(wit_run().emitted[k].value)
                    &&& env[wit_run().emitted[k].value] == Outcome::Ok(wit_run().emitted[k].out)
                },
{
    let (sem, d, r) = (wit_sem(), wit_d(g1, p), wit_run());
    let (w, taint) = (evaluation_context_of(sem, d, r), run_taint(sem, d, r));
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
    theorem_serve(pe, sem, d, declared, r);
    reveal(serve_holds);
    assert(seal_physical(d));
    lemma_witness_no_miss(g1, p);
    assert forall|k: int| 0 <= k < r.emitted.len() implies clean(
        w,
        taint,
        (#[trigger] r.emitted[k]).value,
    ) by {
        lemma_witness_clean(g1, p, r.emitted[k].value);
    }
}

} // verus!
