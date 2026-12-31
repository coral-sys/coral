//! **Every unit of the run meets its contract** (`device_ok`, `engine_units_meet`): the six copies,
//! the two rounds, and the two reads of the outbox, which compute nothing. `unit_runs` has each
//! unit; here the contracts are the deployment's.
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_execution::session::host_meets::{
        engine_units_meet, lemma_engine_units_meet_intro,
    },
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::model::eval::*,
    coral_spec::model::graph::*,
    coral_spec::execution::run::*,
    super::deploy::*,
    super::fits::{contract_no, lemma_contract_no},
    super::plans::*,
    super::run::*,
    super::unit_runs::*,
    super::untainted::*,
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
    lemma_mem_step(j);
    assert(event_right(d, j));
    reveal(event_right);
}

/// **Every unit of the run meets its contract**, its integer facts held at its start, and no item
/// of a kernel faulted.
pub proof fn lemma_units(sem: Sem, k: nat, u: nat)
    requires
        runs_on(one_d()) && kernel_computes(sem),
        k < n_records() && u < n_units(k),
    ensures
        meets(contract_of(one_d(), plan_of(k), u as int), sem, run_unit(k, u)),
        all_int_pre(contract_of(one_d(), plan_of(k), u as int), run_unit(k, u)),
        no_item_faulted(sem.codecs, contract_of(one_d(), plan_of(k), u as int), run_unit(k, u)),
{
    let j = event_at(k, u);
    lemma_unit_ends(k, u);
    lemma_event_safe(j);
    lemma_contract_no(j);
    if k >= 2 && u == 0 {
        lemma_round(sem, k);
    } else if k >= 2 && u == 2 {
        lemma_reads(sem, k);
    } else {
        lemma_copy(sem, contract_no(j), k, u);
    }
}

/// **The device computed what its contracts say, and so did the engine's own units** (`device_ok`,
/// `engine_units_meet`), and no value of it faulted or missed, in every run `r` with the four
/// records, whatever its logs are; at any last record.
pub proof fn lemma_units_met(sem: Sem, r: Run, k: nat)
    requires
        runs_on(one_d()) && kernel_computes(sem),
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
