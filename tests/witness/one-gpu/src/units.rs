//! **Every unit of the run meets its contract** (`device_ok`, `engine_units_meet`): the copies, the
//! runs of the two kernels, and the reads of the outbox, which compute nothing. `copy_runs` and
//! `unit_runs` have each unit; here the contracts are the deployment's. One text for the examples
//! whose words are the leaves'.
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_execution::session::host_meets::{
        engine_units_meet, lemma_engine_units_meet_intro,
    },
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::model::eval::*,
    coral_spec::model::graph::ValueId,
    coral_spec::execution::run::*,
    super::deploy::*,
    super::plan_numbers::*,
    super::fits::{contract_at, lemma_contract_at},
    super::plans::*,
    super::run::*,
    super::stated::lemma_run_decides,
    super::copy_runs::{is_copy_unit, lemma_copy_unit},
    super::unit_runs::*,
    super::untainted::*,
    super::values::formats_are,
    super::world::*,
};
use vstd::prelude::*;

verus! {

/// Event `j` stayed inside its contract.
proof fn lemma_event_safe(j: nat)
    requires
        runs_on(one_d()),
        j < n_events(),
    ensures
        ({
            let c = contract_of(one_d(), plan_of(record_of(j)), unit_of(j) as int);
            &&& c.events.len() == 1 && event_ok(c.events[0], run_args(record_of(j)), step_event(j))
            &&& ints_hold(c.events[0].int_pre, step_event(j).m0, run_args(record_of(j)))
        }),
{
    let d = one_d();
    lemma_event_at(j);
    lemma_event_bytes(d, j, run_mem(j));
    lemma_run_decides(j);
    lemma_mem_step(j);
    assert(event_right(d, j));
    reveal(event_right);
}

/// A unit of one event whose integer facts hold at its start.
proof fn lemma_facts_held(c: KernelContract, ev: UnitEvent)
    requires
        c.events.len() == 1 && ev.events.len() == 1 && ints_hold(
            c.events[0].int_pre,
            ev.events[0].m0,
            ev.args,
        ),
    ensures
        all_int_pre(c, ev),
{
}

/// The contract of unit `u` of record `k`, by its number.
proof fn lemma_unit_is(k: nat, u: nat)
    requires
        k < n_records() && u < n_units(k),
    ensures
        contract_of(one_d(), plan_of(k), u as int) == one_contracts()[contract_at(
            event_at(k, u),
        ) as int],
{
    lemma_unit_at(k, u);
    lemma_contract_at(event_at(k, u));
}

/// The unit stayed inside it, and its integer facts held at its start.
proof fn lemma_unit_safe(k: nat, u: nat)
    requires
        runs_on(one_d()) && k < n_records() && u < n_units(k),
    ensures
        ({
            let c = contract_of(one_d(), plan_of(k), u as int);
            &&& c.events.len() == 1 && event_ok(
                c.events[0],
                run_args(k),
                step_event(event_at(k, u)),
            )
            &&& all_int_pre(c, run_unit(k, u))
        }),
{
    lemma_unit_ends(k, u);
    lemma_event_safe(event_at(k, u));
    lemma_facts_held(contract_of(one_d(), plan_of(k), u as int), run_unit(k, u));
}

/// The two kernels of a token record and its read meet their contracts.
proof fn lemma_other_unit(sem: Sem, k: nat, u: nat)
    requires
        formats_are(sem.codecs) && kernel_computes(sem),
        0 < k < n_records() && u < n_units(k) && !is_copy_unit(k, u),
        event_ok(
            one_contracts()[contract_at(event_at(k, u)) as int].events[0],
            run_args(k),
            step_event(event_at(k, u)),
        ),
    ensures
        ({
            let c = one_contracts()[contract_at(event_at(k, u)) as int];
            meets(c, sem, run_unit(k, u)) && no_item_faulted(sem.codecs, c, run_unit(k, u))
        }),
{
    lemma_unit_ends(k, u);
    lemma_contract_list();
    if u == 2 || u == 3 {
        lemma_kernel(sem, k, u);
    } else {
        lemma_reads(sem, k);
    }
}

/// **Every unit of the run meets its contract**, its integer facts held at its start, and no item
/// of a kernel faulted.
pub proof fn lemma_units(sem: Sem, k: nat, u: nat)
    requires
        runs_on(one_d()) && formats_are(sem.codecs) && kernel_computes(sem),
        k < n_records() && u < n_units(k),
    ensures
        meets(contract_of(one_d(), plan_of(k), u as int), sem, run_unit(k, u)),
        all_int_pre(contract_of(one_d(), plan_of(k), u as int), run_unit(k, u)),
        no_item_faulted(sem.codecs, contract_of(one_d(), plan_of(k), u as int), run_unit(k, u)),
{
    lemma_unit_is(k, u);
    lemma_unit_safe(k, u);
    if is_copy_unit(k, u) {
        lemma_copy_unit(sem, k, u);
    } else {
        lemma_other_unit(sem, k, u);
    }
}

/// **The device computed what its contracts say, and so did the engine's own units** (`device_ok`,
/// `engine_units_meet`), and no value of it faulted or missed, in every run `r` with the example's
/// records, whatever its logs are; at any last record.
pub proof fn lemma_units_met(sem: Sem, r: Run, k: nat)
    requires
        runs_on(one_d()) && formats_are(sem.codecs) && kernel_computes(sem),
        r.invocations == run_records(),
    ensures
        device_ok(sem, one_d(), r),
        engine_units_meet(sem, one_d(), r, k),
        run_taint(sem, one_d(), r) == ISet::<ValueId>::empty(),
{
    let d = one_d();
    assert forall|q: int, u: int|
        0 <= q < r.invocations.len() && 0 <= u < r.invocations[q].units.len() implies meets(
        contract_of(d, r.invocations[q].plan, u),
        sem,
        #[trigger] r.invocations[q].units[u],
    ) && unit_right(sem, d, r.invocations[q], u) && numbers_stay(
        sem,
        contract_of(d, r.invocations[q].plan, u),
        r.invocations[q].units[u],
    ) by {
        assert(r.invocations[q] == run_invocation(q as nat));
        lemma_run_record(q as nat);
        assert(run_invocation(q as nat).units[u] == run_unit(q as nat, u as nat));
        lemma_units(sem, q as nat, u as nat);
        coral_theorems::execution::run::run_miss::lemma_unfaulted_numbers(
            sem,
            contract_of(d, r.invocations[q].plan, u),
            r.invocations[q].units[u],
        );
    }
    coral_theorems::execution::run::run_miss::lemma_all_meet_units(sem, d, r);
    lemma_engine_units_meet_intro(sem, d, r, k);
    lemma_untainted(sem, d, r);
}

} // verus!
