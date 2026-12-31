//! **What a proof that kernels are right would give a client** (`theorem_right_contracts`). The
//! claim leaves out the words computed from a miss, and a miss is a declared kernel's alone
//! (`calls_ran`). So if each declared contract is right in the run (`contract_right`), nothing is a
//! miss, and a word is left out only for a number that is missing or not finite. Nothing here
//! proves `contract_right`: what a kernel does is trusted. It is the one place where a proof of a
//! kernel's program enters, and it asks nothing new of the server.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use crate::execution::run::unfinished_run::lemma_cut_parts;
#[cfg(verus_keep_ghost)]
use crate::execution::run::run_miss::lemma_clean_taint;
#[cfg(verus_keep_ghost)]
use crate::execution::run::written::lemma_written_shape;
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    bases_aligned, buffer_bytes, contract_of, plan_unit, invocation_args_ok, invocation_misses,
    invocation_shape_ok,
};
use coral_spec::execution::kernel_contract::ContractId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{
    body_value_id, entry, item_count, item_missed, unit_misses,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{ancestor_closed, clean};
use coral_spec::model::eval::Sem;
use coral_spec::model::graph::ValueId;
use coral_spec::execution::memory::{Addr, BufferId};
use coral_spec::execution::session::SessionTrace;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{
    kernel_assumption, run_of, steps_read_loaded_weights, executions_match_trace,
    execution_assumptions,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::read_run;
#[cfg(verus_keep_ghost)]
use coral_spec::claim::{release_claim, run_serves};
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::item_isolation::invocation_addresses_apart;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::calls_ran::{call_ran, calls_ran};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::device_assumptions::contract_right;
use coral_spec::execution::run::Run;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{
    addresses_apart, buffers_aligned_in_allocations, run_faults, run_misses, run_taint,
    invocations_args_ok, unit_engine_built, contracts_declared, evaluation_context_of,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::written;
use vstd::prelude::*;

verus! {

/// Every invocation of the run is of a plan, and has its units.
spec fn units_whole(d: Deployment, r: Run) -> bool {
    forall|k: int|
        0 <= k < r.invocations.len() ==> (#[trigger] r.invocations[k]).plan < d.plans.len()
            && r.invocations[k].units.len() == d.plans[r.invocations[k].plan as int].units.len()
}

/// If each declared contract is right in the run, nothing of it is a miss.
proof fn lemma_no_miss(sem: Sem, d: Deployment, declared: ISet<(nat, ContractId)>, r: Run)
    requires
        calls_ran(sem, d, r) && units_whole(d, r) && contracts_declared(d, declared),
        forall|p: nat, c: ContractId| #[trigger]
            declared.contains((p, c)) ==> contract_right(sem, d, r, c),
    ensures
        run_misses(sem, d, r) == ISet::<ValueId>::empty(),
{
    assert forall|id: ValueId| !run_misses(sem, d, r).contains(id) by {
        if run_misses(sem, d, r).contains(id) {
            reveal(run_misses);
            let k = choose|k: int|
                0 <= k < r.invocations.len() && #[trigger] invocation_misses(
                    sem,
                    d,
                    r.invocations[k],
                ).contains(id);
            let st = r.invocations[k];
            reveal(invocation_misses);
            let u = choose|u: int|
                0 <= u < st.units.len() && #[trigger] unit_misses(
                    sem,
                    contract_of(d, st.plan, u),
                    plan_unit(d, st.plan, u).binding,
                    st.units[u],
                    st.names,
                ).contains(id);
            let (k0, b, ev) = (
                contract_of(d, st.plan, u),
                plan_unit(d, st.plan, u).binding,
                st.units[u],
            );
            assert(call_ran(sem, d, r, k, u)) by {
                reveal(calls_ran);
            }
            reveal(call_ran);
            assert(!unit_engine_built(d, r, k, u));
            assert(declared.contains((st.plan, plan_unit(d, st.plan, u).contract))) by {
                reveal(contracts_declared);
            }
            reveal(unit_misses);
            let ib = choose|ib: (int, int)|
                0 <= ib.0 < item_count(entry(ev), ev.args, k0) && 0 <= ib.1 < k0.body.len()
                    && item_missed(sem, k0, ev, ib.0) && #[trigger] body_value_id(
                    entry(ev),
                    ev.args,
                    st.names,
                    b,
                    ib.0,
                    ib.1,
                ) == Some(id);
            reveal(contract_right);
            assert(!item_missed(sem, k0, ev, ib.0));
        }
    }
    assert(run_misses(sem, d, r) =~= ISet::<ValueId>::empty());
}

/// What is said of the addresses of all invocations holds of one.
proof fn lemma_numbers_apart(d: Deployment, r: Run, k: int)
    requires
        addresses_apart(d, r) && 0 <= k < r.invocations.len(),
    ensures
        invocation_addresses_apart(d, r.invocations[k].plan, r.invocations[k].args),
{
    reveal(invocation_addresses_apart);
    let (args, f) = (r.invocations[k].args, d.plans[r.invocations[k].plan as int].frame);
    assert forall|b: BufferId, b2: BufferId, x: Addr, y: Addr| #[trigger]
        buffer_bytes(args, f, b).contains(x) && #[trigger] buffer_bytes(args, f, b2).contains(y)
            && x.device != y.device && x.device.0 < d.devices.len() && y.device.0 < d.devices.len()
            && d.devices[x.device.0 as int].node
            == d.devices[y.device.0 as int].node implies x.offset != y.offset by {
        reveal(addresses_apart);
        assert(buffer_bytes(
            r.invocations[k].args,
            d.plans[r.invocations[k].plan as int].frame,
            b,
        ).contains(x) && buffer_bytes(
            r.invocations[k].args,
            d.plans[r.invocations[k].plan as int].frame,
            b2,
        ).contains(y));
    }
}

/// **The invocations that were read, as the claim has them**: every call of them ran, every unit of
/// the deployment runs a contract that verified startup declares, but one whose launches are all a
/// host's, and each invocation has the shape of its plan and arguments that the plan can have.
pub(crate) proof fn lemma_read_calls(t: SessionTrace, w: Served)
    requires
        release_claim(t) && run_of(t, w),
        execution_assumptions(t, w.r) && kernel_assumption(t, w.r),
    ensures
        calls_ran(t.opened.sem, t.opened.d, read_run(t, w).r) && contracts_declared(
            t.opened.d,
            t.opened.declared,
        ),
        forall|k: int|
            0 <= k < read_run(t, w).r.invocations.len() ==> invocation_shape_ok(
                t.opened.d,
                #[trigger] read_run(t, w).r.invocations[k],
            ) && invocation_args_ok(t.opened.d, read_run(t, w).r.invocations[k]) && bases_aligned(
                read_run(t, w).r.invocations[k].args,
                t.opened.d.plans[read_run(t, w).r.invocations[k].plan as int].frame,
                t.opened.d.devices,
            ) && invocation_addresses_apart(
                t.opened.d,
                read_run(t, w).r.invocations[k].plan,
                read_run(t, w).r.invocations[k].args,
            ),
{
    let (sem, d, r) = (t.opened.sem, t.opened.d, read_run(t, w).r);
    assert(calls_ran(sem, d, r) && invocations_args_ok(d, w.r) && contracts_declared(
        d,
        t.opened.declared,
    )) by {
        reveal(release_claim);
        reveal(run_serves);
    }
    assert(executions_match_trace(t, w.r)) by {
        reveal(run_of);
        reveal(coral_spec::execution::run::unfinished_run::cut);
    }
    reveal(executions_match_trace);
    let b = choose|b: coral_spec::execution::run::written::BodyValues|
        w.r.invocations == #[trigger] written(d, t.submitted_invocations, w.r.trace, b);
    lemma_written_shape(d, t.submitted_invocations, w.r.trace, b);
    assert(t.upto < t.submitted_invocations.len()) by {
        reveal(release_claim);
        reveal(steps_read_loaded_weights);
    }
    lemma_cut_parts(w.r, t.upto);
    assert forall|k: int| 0 <= k < r.invocations.len() implies invocation_shape_ok(
        d,
        #[trigger] r.invocations[k],
    ) && invocation_args_ok(d, r.invocations[k]) && bases_aligned(
        r.invocations[k].args,
        d.plans[r.invocations[k].plan as int].frame,
        d.devices,
    ) && invocation_addresses_apart(d, r.invocations[k].plan, r.invocations[k].args) by {
        assert(r.invocations[k] == w.r.invocations[k] && k < t.submitted_invocations.len());
        reveal(buffers_aligned_in_allocations);
        lemma_numbers_apart(d, w.r, k);
    }
}

/// **If each declared contract is right in the run, a value is clean unless a number that it was
/// computed from is missing or not finite.** So of `one_client` no word is left out for a wrong
/// number.
pub proof fn theorem_right_contracts(t: SessionTrace, w: Served)
    requires
        release_claim(t) && run_of(t, w),
        execution_assumptions(t, w.r) && kernel_assumption(t, w.r),
        forall|p: nat, c: ContractId| #[trigger]
            t.opened.declared.contains((p, c)) ==> contract_right(
                t.opened.sem,
                t.opened.d,
                read_run(t, w).r,
                c,
            ),
    ensures
        run_misses(t.opened.sem, t.opened.d, read_run(t, w).r) == ISet::<ValueId>::empty(),
        forall|id: ValueId| #[trigger]
            clean(
                evaluation_context_of(t.opened.sem, t.opened.d, read_run(t, w).r),
                run_taint(t.opened.sem, t.opened.d, read_run(t, w).r),
                id,
            ) <==> clean(
                evaluation_context_of(t.opened.sem, t.opened.d, read_run(t, w).r),
                run_faults(t.opened.sem.codecs, t.opened.d, read_run(t, w).r),
                id,
            ),
{
    let (sem, d, r) = (t.opened.sem, t.opened.d, read_run(t, w).r);
    lemma_read_calls(t, w);
    lemma_no_miss(sem, d, t.opened.declared, r);
    lemma_clean_taint(sem, d, r);
    let world = evaluation_context_of(sem, d, r);
    assert forall|id: ValueId| clean(world, run_misses(sem, d, r), id) by {
        let all = ISet::<ValueId>::full();
        assert(all.contains(id) && ancestor_closed(world, all));
    }
}

/// Control: **a contract under which one item of a call that ran missed is not right.** From inputs
/// that were there it stored a result that its operator does not accept.
proof fn control_a_miss_is_not_right(sem: Sem, d: Deployment, r: Run, k: int, u: int, i: int)
    requires
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len(),
        0 <= i < item_count(
            entry(r.invocations[k].units[u]),
            r.invocations[k].units[u].args,
            contract_of(d, r.invocations[k].plan, u),
        ),
        call_ran(sem, d, r, k, u) && item_missed(
            sem,
            contract_of(d, r.invocations[k].plan, u),
            r.invocations[k].units[u],
            i,
        ),
    ensures
        !contract_right(sem, d, r, plan_unit(d, r.invocations[k].plan, u).contract),
{
    reveal(contract_right);
}

} // verus!
