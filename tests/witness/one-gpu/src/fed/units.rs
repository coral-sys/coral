//! **Every unit of the run meets its contract** (`device_ok`, `engine_units_meet`): the eight
//! copies, the four runs of the two kernels, and the two reads of the outbox, which compute
//! nothing. `unit_runs` has each unit; here the contracts are the deployment's.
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
    super::feed::{block_fill, block_upload},
    super::fits::{contract_at, lemma_contract_at},
    super::plans::*,
    super::run::*,
    super::stated::lemma_run_decides,
    super::unit_runs::*,
    super::untainted::*,
    super::values::*,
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

/// The contract of unit `u` of record `k` in the deployment. Opaque: the proofs below say what it
/// is, and then need nothing more of the deployment.
#[verifier::opaque]
spec fn contract_here(k: nat, u: nat) -> KernelContract {
    contract_of(one_d(), plan_of(k), u as int)
}

/// Contract `c` of the deployment's list. Opaque too: the list is opened once, in
/// `lemma_listed_no`.
#[verifier::opaque]
spec fn contract_no(c: nat) -> KernelContract {
    one_contracts()[c as int]
}

/// The list, by number.
spec fn listed_no(c: nat) -> KernelContract {
    if c == 0 {
        table_contract(fill(4), 2, 1)
    } else if c == 1 {
        table_contract(upload(0, 4), 1, 0)
    } else if c == 2 {
        client_contract(block_fill(), 2, 1)
    } else if c == 3 {
        client_contract(block_upload(), 1, 3)
    } else if c == 4 {
        look_contract()
    } else if c == 5 {
        pick_contract()
    } else if c == 6 {
        back_contract()
    } else {
        read_contract()
    }
}

/// Which contract unit `u` of record `k` has.
spec fn listed_contract(k: nat, u: nat) -> KernelContract {
    listed_no(
        if k == 0 {
            u
        } else {
            2 + u
        },
    )
}

/// Contract `c` is the one that the list says.
proof fn lemma_listed_no(c: nat)
    requires
        c < 8,
    ensures
        contract_no(c) == listed_no(c),
{
    reveal(contract_no);
    lemma_contract_list();
    assert(c == 0 || c == 1 || c == 2 || c == 3 || c == 4 || c == 5 || c == 6 || c == 7);
}

/// The unit has the contract of its number.
proof fn lemma_unit_no(k: nat, u: nat)
    requires
        k < 3 && u < n_units(k),
    ensures
        contract_here(k, u) == contract_no(
            if k == 0 {
                u
            } else {
                2 + u
            },
        ),
{
    reveal(contract_here);
    reveal(contract_no);
    lemma_unit_at(k, u);
    lemma_contract_at(event_at(k, u));
}

/// So the unit's contract is the one that `listed_contract` says.
proof fn lemma_contract_listed(k: nat, u: nat)
    requires
        k < 3 && u < n_units(k),
    ensures
        contract_here(k, u) == listed_contract(k, u),
{
    lemma_unit_no(k, u);
    lemma_listed_no(
        if k == 0 {
            u
        } else {
            2 + u
        },
    );
}

/// The unit's one event stayed inside its contract, and the contract's integer facts held where it
/// started.
proof fn lemma_unit_safe(k: nat, u: nat)
    requires
        runs_on(one_d()),
        k < 3 && u < n_units(k),
    ensures
        contract_here(k, u).events.len() == 1 && event_ok(
            contract_here(k, u).events[0],
            run_args(k),
            step_event(event_at(k, u)),
        ),
        ints_hold(
            contract_here(k, u).events[0].int_pre,
            step_event(event_at(k, u)).m0,
            run_args(k),
        ),
{
    reveal(contract_here);
    lemma_unit_at(k, u);
    lemma_event_safe(event_at(k, u));
}

/// The fill and the upload of each record meet their contracts, and compute nothing that could
/// fault.
proof fn lemma_input_units(sem: Sem, k: nat, u: nat)
    requires
        formats_are(sem.codecs),
        k < 3 && u < 2,
        event_ok(listed_contract(k, u).events[0], run_args(k), step_event(event_at(k, u))),
    ensures
        meets(listed_contract(k, u), sem, run_unit(k, u)),
        no_item_faulted(sem.codecs, listed_contract(k, u), run_unit(k, u)),
{
    if k == 0 && u == 0 {
        lemma_table_copy(sem, u, fill(4), 2, 1);
    } else if k == 0 {
        lemma_table_copy(sem, u, upload(0, 4), 1, 0);
    } else if u == 0 {
        lemma_client_copy(sem, k, u, block_fill(), 2, 1);
    } else {
        lemma_client_copy(sem, k, u, block_upload(), 1, 3);
    }
}

/// The two kernels, the copy to the outbox and its read, of a token record, meet theirs, and no
/// item of a kernel faulted.
proof fn lemma_output_units(sem: Sem, k: nat, u: nat)
    requires
        formats_are(sem.codecs) && kernel_computes(sem),
        0 < k < 3 && 2 <= u < n_units(k),
        event_ok(listed_contract(k, u).events[0], run_args(k), step_event(event_at(k, u))),
    ensures
        meets(listed_contract(k, u), sem, run_unit(k, u)),
        no_item_faulted(sem.codecs, listed_contract(k, u), run_unit(k, u)),
{
    if u == 2 || u == 3 {
        lemma_kernel(sem, k, u);
    } else if u == 4 {
        lemma_back(sem, k);
    } else {
        lemma_reads(sem, k);
    }
}

/// The same of the contract by its opaque name, with its integer facts at the unit's start.
proof fn lemma_unit_here(sem: Sem, k: nat, u: nat)
    requires
        formats_are(sem.codecs) && kernel_computes(sem),
        k < 3 && u < n_units(k),
        contract_here(k, u).events.len() == 1 && event_ok(
            contract_here(k, u).events[0],
            run_args(k),
            step_event(event_at(k, u)),
        ),
        ints_hold(
            contract_here(k, u).events[0].int_pre,
            step_event(event_at(k, u)).m0,
            run_args(k),
        ),
    ensures
        meets(contract_here(k, u), sem, run_unit(k, u)),
        all_int_pre(contract_here(k, u), run_unit(k, u)),
        no_item_faulted(sem.codecs, contract_here(k, u), run_unit(k, u)),
{
    lemma_contract_listed(k, u);
    lemma_unit_ends(k, u);
    if u < 2 {
        lemma_input_units(sem, k, u);
    } else {
        lemma_output_units(sem, k, u);
    }
}

/// **Every unit of the run meets its contract**, its integer facts held at its start, and no item
/// of a kernel faulted.
pub proof fn lemma_units(sem: Sem, k: nat, u: nat)
    requires
        runs_on(one_d()) && formats_are(sem.codecs) && kernel_computes(sem),
        k < 3 && u < n_units(k),
    ensures
        meets(contract_of(one_d(), plan_of(k), u as int), sem, run_unit(k, u)),
        all_int_pre(contract_of(one_d(), plan_of(k), u as int), run_unit(k, u)),
        no_item_faulted(sem.codecs, contract_of(one_d(), plan_of(k), u as int), run_unit(k, u)),
{
    lemma_unit_safe(k, u);
    lemma_unit_here(sem, k, u);
    reveal(contract_here);
}

/// **The device computed what its contracts say, and so did the engine's own units** (`device_ok`,
/// `engine_units_meet`), and no value of it faulted or missed, in every run `r` with the three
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
