//! The two conditions of the claim about an emission, apart: no fault among the values it was
//! computed from, which can be read from memory and which the server does not check, and no miss
//! among them, which is trusted of the kernels that computed it and of no others.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::miss::*;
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
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::serve_holds::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// One unit's taint is its faults and its misses.
proof fn lemma_unit_split(
    sem: Sem,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    id: ValueId,
)
    ensures
        unit_taint(sem, k, b, ev, names).contains(id) <==> unit_faults(
            sem.codecs,
            k,
            b,
            ev,
            names,
        ).contains(id) || unit_misses(sem, k, b, ev, names).contains(id),
{
    reveal(unit_taint);
    reveal(unit_misses);
    reveal(item_tainted);
    let of = |ib: (int, int)|
        0 <= ib.0 < item_count(entry(ev), ev.args, k) && 0 <= ib.1 < k.body.len() && body_value_id(
            entry(ev),
            ev.args,
            names,
            b,
            ib.0,
            ib.1,
        ) == Some(id);
    if unit_taint(sem, k, b, ev, names).contains(id) {
        let ib = choose|ib: (int, int)|
            0 <= ib.0 < item_count(entry(ev), ev.args, k) && 0 <= ib.1 < k.body.len()
                && item_tainted(sem, k, ev, ib.0) && #[trigger] body_value_id(
                entry(ev),
                ev.args,
                names,
                b,
                ib.0,
                ib.1,
            ) == Some(id);
        assert(of(ib) && (item_faulted(sem.codecs, k, ev, ib.0) || item_missed(sem, k, ev, ib.0)));
    }
}

/// One invocation's: its units' faults and misses.
proof fn lemma_step_split(sem: Sem, d: Deployment, st: PlanInvocation, id: ValueId)
    ensures
        invocation_taint(sem, d, st).contains(id) <==> invocation_faults(
            sem.codecs,
            d,
            st,
        ).contains(id) || invocation_misses(sem, d, st).contains(id),
{
    reveal(invocation_taint);
    reveal(invocation_misses);
    if invocation_taint(sem, d, st).contains(id) {
        let u = choose|u: int|
            0 <= u < st.units.len() && #[trigger] unit_taint(
                sem,
                contract_of(d, st.plan, u),
                plan_unit(d, st.plan, u).binding,
                st.units[u],
                st.names,
            ).contains(id);
        lemma_unit_split(
            sem,
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            st.units[u],
            st.names,
            id,
        );
    }
    if invocation_faults(sem.codecs, d, st).contains(id) {
        let u = choose|u: int|
            0 <= u < st.units.len() && #[trigger] unit_faults(
                sem.codecs,
                contract_of(d, st.plan, u),
                plan_unit(d, st.plan, u).binding,
                st.units[u],
                st.names,
            ).contains(id);
        lemma_unit_split(
            sem,
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            st.units[u],
            st.names,
            id,
        );
    }
    if invocation_misses(sem, d, st).contains(id) {
        let u = choose|u: int|
            0 <= u < st.units.len() && #[trigger] unit_misses(
                sem,
                contract_of(d, st.plan, u),
                plan_unit(d, st.plan, u).binding,
                st.units[u],
                st.names,
            ).contains(id);
        lemma_unit_split(
            sem,
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            st.units[u],
            st.names,
            id,
        );
    }
}

/// The taint of a run is its faults and its misses.
pub proof fn lemma_run_taint_split(sem: Sem, d: Deployment, r: Run)
    ensures
        run_taint(sem, d, r) == run_faults(sem.codecs, d, r).union(run_misses(sem, d, r)),
{
    reveal(run_taint);
    reveal(run_misses);
    assert forall|id: ValueId|
        run_taint(sem, d, r).contains(id) <==> run_faults(sem.codecs, d, r).union(
            run_misses(sem, d, r),
        ).contains(id) by {
        if run_taint(sem, d, r).contains(id) {
            let k = choose|k: int|
                0 <= k < r.invocations.len() && #[trigger] invocation_taint(
                    sem,
                    d,
                    r.invocations[k],
                ).contains(id);
            lemma_step_split(sem, d, r.invocations[k], id);
        }
        if run_faults(sem.codecs, d, r).contains(id) {
            let k = choose|k: int|
                0 <= k < r.invocations.len() && #[trigger] invocation_faults(
                    sem.codecs,
                    d,
                    r.invocations[k],
                ).contains(id);
            lemma_step_split(sem, d, r.invocations[k], id);
        }
        if run_misses(sem, d, r).contains(id) {
            let k = choose|k: int|
                0 <= k < r.invocations.len() && #[trigger] invocation_misses(
                    sem,
                    d,
                    r.invocations[k],
                ).contains(id);
            lemma_step_split(sem, d, r.invocations[k], id);
        }
    }
    assert(run_taint(sem, d, r) =~= run_faults(sem.codecs, d, r).union(run_misses(sem, d, r)));
}

/// **Clean of the taint is clean of its two halves**, for every value. So a reader of `serve_holds`
/// may ask the two conditions one by one.
pub proof fn lemma_clean_taint(sem: Sem, d: Deployment, r: Run)
    ensures
        forall|id: ValueId| #[trigger]
            clean(evaluation_context_of(sem, d, r), run_taint(sem, d, r), id) <==> clean(
                evaluation_context_of(sem, d, r),
                run_faults(sem.codecs, d, r),
                id,
            ) && clean(evaluation_context_of(sem, d, r), run_misses(sem, d, r), id),
{
    lemma_run_taint_split(sem, d, r);
    assert forall|id: ValueId| #[trigger]
        clean(evaluation_context_of(sem, d, r), run_taint(sem, d, r), id) <==> clean(
            evaluation_context_of(sem, d, r),
            run_faults(sem.codecs, d, r),
            id,
        ) && clean(evaluation_context_of(sem, d, r), run_misses(sem, d, r), id) by {
        lemma_clean_both(
            evaluation_context_of(sem, d, r),
            run_faults(sem.codecs, d, r),
            run_misses(sem, d, r),
            id,
        );
    }
}

/// **One emission**, a corollary of `theorem_serve` and not the claim: the claim is that ONE
/// valuation gives every such emission (`serve_holds`), and this names a valuation for `k` alone.
/// If no value it was computed from faulted, and no item it was computed from missed, the emission
/// is a value of a valuation that explains the graph that the server runs, a rewrite of the
/// reference model, on what came in. What the kernels did elsewhere in the run is no condition.
pub proof fn theorem_serve_emission(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run, k: int)
    requires
        seal_data(d, pe),
        policy_env_ok(pe),
        env_matches(pe, sem),
        reachable(sem, d, r),
        0 <= k < r.emitted.len(),
        clean(evaluation_context_of(sem, d, r), run_faults(sem.codecs, d, r), r.emitted[k].value),
        clean(evaluation_context_of(sem, d, r), run_misses(sem, d, r), r.emitted[k].value),
    ensures
        exists|env: Env| #[trigger]
            explains(evaluation_context_of(sem, d, r), run_taint(sem, d, r), env)
                && env.contains_key(r.emitted[k].value) && env[r.emitted[k].value] == Outcome::Ok(
                r.emitted[k].out,
            ),
{
    lemma_serve_holds(pe, sem, d, r);
    lemma_run_taint_split(sem, d, r);
    lemma_clean_both(
        evaluation_context_of(sem, d, r),
        run_faults(sem.codecs, d, r),
        run_misses(sem, d, r),
        r.emitted[k].value,
    );
    lemma_serve_clean_value(sem, d, r, k);
}

/// **A unit in which no item faulted keeps its numbers.**
pub proof fn lemma_unfaulted_numbers(sem: Sem, k: KernelContract, ev: UnitEvent)
    requires
        k.body.len() > 0 ==> forall|i: int|
            0 <= i < item_count(entry(ev), ev.args, k) ==> !#[trigger] item_faulted(
                sem.codecs,
                k,
                ev,
                i,
            ),
    ensures
        numbers_stay(sem, k, ev),
{
    reveal(numbers_stay);
    assert forall|i: int|
        k.body.len() > 0 && 0 <= i < item_count(entry(ev), ev.args, k) && item_inputs(
            sem.codecs,
            entry(ev),
            ev.args,
            k,
            i,
        ) is Some implies !#[trigger] output_nonfinite(sem.codecs, k, ev, i) by {
        assert(!item_faulted(sem.codecs, k, ev, i));
    }
}

/// **A unit that meets its contract has no miss.**
pub proof fn lemma_met_no_miss(sem: Sem, k: KernelContract, b: Binding, ev: UnitEvent, names: Names)
    requires
        meets(k, sem, ev),
        all_int_pre(k, ev),
    ensures
        unit_misses(sem, k, b, ev, names) == ISet::<ValueId>::empty(),
{
    reveal(unit_misses);
    lemma_meets_split(k, sem, ev);
    assert forall|id: ValueId| !unit_misses(sem, k, b, ev, names).contains(id) by {
        if unit_misses(sem, k, b, ev, names).contains(id) {
            let ib = choose|ib: (int, int)|
                0 <= ib.0 < item_count(entry(ev), ev.args, k) && 0 <= ib.1 < k.body.len()
                    && item_missed(sem, k, ev, ib.0) && #[trigger] body_value_id(
                    entry(ev),
                    ev.args,
                    names,
                    b,
                    ib.0,
                    ib.1,
                ) == Some(id);
            assert(item_missed(sem, k, ev, ib.0));
        }
    }
    assert(unit_misses(sem, k, b, ev, names) =~= ISet::<ValueId>::empty());
}

/// **What the engine built never missed**: a finished unit whose bytes are the engine's (a host
/// kernel's, or a staged upload) puts no value into `run_misses`. The engine proves such a unit
/// right (`host_built_ok`), so a miss is always a kernel's.
pub proof fn lemma_engine_unit_no_miss(sem: Sem, d: Deployment, r: Run, k: int, u: int)
    requires
        host_built_ok(sem, d, r),
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len(),
        unit_engine_built(d, r, k, u) && unit_finished(r, k, u),
        all_int_pre(contract_of(d, r.invocations[k].plan, u), r.invocations[k].units[u]),
    ensures
        unit_misses(
            sem,
            contract_of(d, r.invocations[k].plan, u),
            plan_unit(d, r.invocations[k].plan, u).binding,
            r.invocations[k].units[u],
            r.invocations[k].names,
        ) == ISet::<ValueId>::empty(),
{
    let st = r.invocations[k];
    assert(meets(contract_of(d, st.plan, u), sem, st.units[u]));
    lemma_met_no_miss(
        sem,
        contract_of(d, st.plan, u),
        plan_unit(d, st.plan, u).binding,
        st.units[u],
        st.names,
    );
}

/// **No unit wrong, no miss**: a run in which every unit met its contract has no miss, so every
/// fault-free emission is right.
pub proof fn lemma_all_met_no_miss(sem: Sem, d: Deployment, r: Run)
    requires
        forall|k: int, u: int|
            0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() ==> meets(
                contract_of(d, r.invocations[k].plan, u),
                sem,
                #[trigger] r.invocations[k].units[u],
            ) && all_int_pre(contract_of(d, r.invocations[k].plan, u), r.invocations[k].units[u]),
    ensures
        run_misses(sem, d, r) == ISet::<ValueId>::empty(),
{
    reveal(run_misses);
    reveal(invocation_misses);
    assert forall|id: ValueId| !run_misses(sem, d, r).contains(id) by {
        if run_misses(sem, d, r).contains(id) {
            let k = choose|k: int|
                0 <= k < r.invocations.len() && #[trigger] invocation_misses(
                    sem,
                    d,
                    r.invocations[k],
                ).contains(id);
            let u = choose|u: int|
                0 <= u < r.invocations[k].units.len() && #[trigger] unit_misses(
                    sem,
                    contract_of(d, r.invocations[k].plan, u),
                    plan_unit(d, r.invocations[k].plan, u).binding,
                    r.invocations[k].units[u],
                    r.invocations[k].names,
                ).contains(id);
            assert(r.invocations[k].units[u] == r.invocations[k].units[u]);
            lemma_met_no_miss(
                sem,
                contract_of(d, r.invocations[k].plan, u),
                plan_unit(d, r.invocations[k].plan, u).binding,
                r.invocations[k].units[u],
                r.invocations[k].names,
            );
        }
    }
    assert(run_misses(sem, d, r) =~= ISet::<ValueId>::empty());
}

/// **A finished run whose every unit met its contract has no miss, so its taint is its faults.**
pub proof fn lemma_all_meet_taint(sem: Sem, d: Deployment, r: Run)
    requires
        seal_physical(d),
        reachable(sem, d, r),
        forall|k: int, u: int|
            0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() ==> meets(
                contract_of(d, r.invocations[k].plan, u),
                sem,
                #[trigger] r.invocations[k].units[u],
            ),
    ensures
        run_misses(sem, d, r) == ISet::<ValueId>::empty(),
        run_taint(sem, d, r) == run_faults(sem.codecs, d, r),
{
    lemma_reachable_int_carry(sem, d, r);
    reveal(reachable);
    assert forall|k: int| 0 <= k < r.invocations.len() implies invocation_physical(
        d,
        #[trigger] r.invocations[k],
    ) by {
        crate::execution::run::physical_safety::lemma_invocation_physical(d, r, k);
    }
    lemma_met_invocations_taint(sem, d, r);
}

/// The same from the invocations alone, for a run that is still open:
/// `crate::execution::run::unfinished_run::lemma_finished_invocations` gives `invocation_physical`
/// of its finished ones. The integer preconditions that `lemma_all_met_no_miss` asks are the run's
/// own: every invocation met them at its own memories.
pub proof fn lemma_met_invocations_taint(sem: Sem, d: Deployment, r: Run)
    requires
        forall|k: int|
            0 <= k < r.invocations.len() ==> invocation_physical(d, #[trigger] r.invocations[k]),
        forall|k: int, u: int|
            0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() ==> meets(
                contract_of(d, r.invocations[k].plan, u),
                sem,
                #[trigger] r.invocations[k].units[u],
            ),
    ensures
        run_misses(sem, d, r) == ISet::<ValueId>::empty(),
        run_taint(sem, d, r) == run_faults(sem.codecs, d, r),
{
    assert forall|k: int, u: int|
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() implies meets(
        contract_of(d, r.invocations[k].plan, u),
        sem,
        #[trigger] r.invocations[k].units[u],
    ) && all_int_pre(contract_of(d, r.invocations[k].plan, u), r.invocations[k].units[u]) by {
        assert(invocation_physical(d, r.invocations[k]));
        reveal(invocation_physical);
        let (c, ev, st) = (
            contract_of(d, r.invocations[k].plan, u),
            r.invocations[k].units[u],
            r.invocations[k],
        );
        assert(ev.args == st.args && ev.events.len() == c.events.len());
        assert forall|j: int| 0 <= j < c.events.len() implies ints_hold(
            #[trigger] c.events[j].int_pre,
            ev.events[j].m0,
            ev.args,
        ) by {
            assert(ints_hold(
                contract_of(d, st.plan, u).events[j].int_pre,
                st.units[u].events[j].m0,
                st.args,
            ));
        }
    }
    lemma_all_met_no_miss(sem, d, r);
    lemma_run_taint_split(sem, d, r);
    assert(run_taint(sem, d, r) =~= run_faults(sem.codecs, d, r));
}

/// `device_ok` holds of a run whose every unit met its contract.
pub proof fn lemma_all_meet_units(sem: Sem, d: Deployment, r: Run)
    requires
        forall|k: int, u: int|
            0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() ==> meets(
                contract_of(d, r.invocations[k].plan, u),
                sem,
                #[trigger] r.invocations[k].units[u],
            ),
    ensures
        kernel_units_ok(sem, d, r),
        device_ok(sem, d, r),
{
    reveal(kernel_units_ok);
    assert forall|k: int, u: int|
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() implies meets_frame(
        contract_of(d, r.invocations[k].plan, u),
        sem.codecs,
        #[trigger] r.invocations[k].units[u],
    ) by {
        lemma_meets_split(contract_of(d, r.invocations[k].plan, u), sem, r.invocations[k].units[u]);
    }
}

/// **A wrong item leaves `device_ok` true.** Unit `u` of invocation `k` does not meet its contract,
/// as one with a wrong finite result does not (`lemma_one_item_wrong`), and every unit kept to its
/// bytes: `device_ok` still holds, so the claim of the other words has its premise.
pub proof fn lemma_miss_keeps_units(sem: Sem, d: Deployment, r: Run, k: int, u: int)
    requires
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len(),
        !meets(contract_of(d, r.invocations[k].plan, u), sem, r.invocations[k].units[u]),
        forall|k2: int|
            0 <= k2 < r.invocations.len() ==> invocation_framed(
                sem,
                d,
                #[trigger] r.invocations[k2],
            ),
    ensures
        device_ok(sem, d, r),
{
    reveal(invocation_framed);
    reveal(kernel_units_ok);
}

} // verus!
