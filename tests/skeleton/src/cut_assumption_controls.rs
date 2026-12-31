//! Runs that a machine can make and that the trusted rows about bytes must not contradict: a call
//! with a false integer fact beside a good one, and an op of the engine that leaves its contract.
//! Each run keeps every other rule of ours. Of each, a row with one condition less would say what
//! is not so.
#[cfg(verus_keep_ghost)]
use crate::control_fixture::*;
#[cfg(verus_keep_ghost)]
use crate::vendor_assumption_controls::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{
    host_entries_own, host_memory_truthful, host_works_in_views, HostWorkEntry,
};
#[cfg(verus_keep_ghost)]
use crate::submit_controls::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::{
    host_buffer_one_use, host_buffer_users, host_buffers_have_one_use, names_host_buffer,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// What the two ops are: unit 0 first, each finished, unit `u` of contract `apart_contract(v, u)`.
proof fn lemma_acts(v: nat, a: Acts)
    requires
        unit_1_placements(v),
    ensures
        ({
            let (d, r) = (apart_deployment(v), apart_run(v, 0, a));
            &&& r.trace.ops.len() == 2 && r.invocations.len() == 1 && r.invocations[0].args
                == no_args()
            &&& forall|i: int|
                0 <= i < 2 ==> {
                    let o = #[trigger] r.trace.ops[i];
                    &&& o.step == 0 && o.plan == 0 && o.unit == i && o.local == 0 && o.event == act(
                        a,
                        i as nat,
                    )
                    &&& finished(o) && o.staged is None && ev_of(d, r, i) == apart_contract(
                        v,
                        i as nat,
                    ).events[0]
                }
        }),
{
    let d = apart_deployment(v);
    assert(d.contracts.contains_key(ContractId(0)) && d.contracts.contains_key(ContractId(1)));
}

/// Unit 1's fact is false, so nobody can say of the whole run that every call met its facts; unit
/// 0, the first call, has none.
proof fn lemma_second_false(a: Acts)
    ensures
        ({
            let (d, r) = (apart_deployment(3), apart_run(3, 0, a));
            &&& entry_facts_hold_below(d, past_run(d, r), 1) && !entry_facts_hold_below(
                d,
                past_run(d, r),
                2,
            )
            &&& entry_facts_hold_below(d, r, 0)
        }),
{
    let (d, r) = (apart_deployment(3), apart_run(3, 0, a));
    lemma_acts(3, a);
    reveal(entry_facts_hold_below);
    assert(op_entry_facts_hold(d, past_run(d, r), 0)) by {
        assert(ev_of(d, r, 0).int_pre.len() == 0);
    }
    if op_entry_facts_hold(d, past_run(d, r), 1) {
        assert(ev_of(d, r, 1).int_pre[0] == never());
        lemma_never(past_mem(d, r, 1), no_args());
    }
}

/// No collective runs in it.
proof fn lemma_no_joint(v: nat, a: Acts)
    requires
        unit_1_placements(v),
    ensures
        forall|i: int| #[trigger]
            collective_on_participants(apart_deployment(v), apart_run(v, 0, a), i),
{
    lemma_acts(v, a);
    reveal(collective_on_participants);
}

/// **A call with a false integer fact beside a good one.** GPU 1 runs unit 0, whose contract asks
/// nothing, and GPU 3 runs unit 1, whose fact is false; nothing orders them. Unit 1 may write
/// anywhere, and unit 0 left its contract. Every call before unit 0 met its facts (there is none),
/// so a row that asks no more than that is false of this run. `device_safe` holds: of a call that
/// had not ended before another one started it speaks only once every call of the run met its
/// facts.
proof fn control_false_call_beside_a_good_one(a: Acts)
    requires
        !event_ok(apart_contract(3, 0).events[0], no_args(), a.e0),
    ensures
        ({
            let (d, r) = (apart_deployment(3), apart_run(3, 0, a));
            &&& engine_duties(d, r)
            &&& !op_engine_built(d, r.trace.ops[0]) && entry_facts_hold_below(d, r, 0)
                && !op_event_ok(d, r, 0)
            &&& entry_facts_hold_below(d, past_run(d, r), 1) && !entry_facts_hold_below(
                d,
                past_run(d, r),
                2,
            )
            &&& device_safe(d, r)
        }),
{
    let (d, r) = (apart_deployment(3), apart_run(3, 0, a));
    lemma_acts(3, a);
    lemma_apart_duties(3, 0, a);
    lemma_apart_no_order(3, 0, a);
    lemma_second_false(a);
    lemma_no_joint(3, a);
    assert(!unit_host_built(d, 0, 0)) by {
        assert(apart_contract(3, 0).events[0].launches[0].device == DeviceId(1));
    }
    reveal(device_safe);
}

/// **The same run and the order of the trace.** Unit 0 changed memory outside its stores, as the
/// trace shows it: the other call wrote there meanwhile. So `back_to_back` is false, and it would
/// be claimed by a row that does not ask that every call met its facts.
proof fn control_false_call_breaks_the_order(a: Acts)
    requires
        !same_outside(a.e0.m0, a.e0.m1, a.e0.stores),
    ensures
        ({
            let (d, r) = (apart_deployment(3), apart_run(3, 0, a));
            &&& engine_duties(d, r) && !back_to_back(d, r)
            &&& device_trace_wf_ok(d, r)
        }),
{
    let (d, r) = (apart_deployment(3), apart_run(3, 0, a));
    lemma_acts(3, a);
    lemma_apart_duties(3, 0, a);
    lemma_second_false(a);
    assert(!op_on_host(d, r.trace.ops[0])) by {
        reveal(op_on_host);
        assert(apart_contract(3, 0).events[0].launches[0].device == DeviceId(1));
    }
    assert(!back_to_back(d, r)) by {
        reveal(back_to_back);
    }
    reveal(unfinished_in_parts);
}

/// **The same run and the values.** Unit 0 finished with values that its contract does not allow,
/// and nothing about its own loads shows why. `device_ok` holds, since a call of the run had a
/// false fact.
proof fn control_false_call_spoils_values(sem: Sem, a: Acts)
    requires
        !kernel_units_ok(sem, apart_deployment(3), apart_run(3, 0, a)),
    ensures
        engine_duties(apart_deployment(3), apart_run(3, 0, a)),
        device_ok(sem, apart_deployment(3), apart_run(3, 0, a)),
{
    lemma_acts(3, a);
    lemma_apart_duties(3, 0, a);
    lemma_second_false(a);
}

/// Each host entry of the run names an event with one launch, on its own row; and no plan has a
/// host buffer.
proof fn lemma_host_side(a: Acts)
    ensures
        host_entries_own(apart_deployment(4), apart_run(4, 0, a)),
        host_buffers_have_one_use(apart_deployment(4)),
{
    let (d, r) = (apart_deployment(4), apart_run(4, 0, a));
    lemma_apart_logs(4, 0, a);
    reveal(host_entries_own);
    assert(!is_host(d.devices, dev(1)));
    assert forall|h: DeviceId, n: int, e: EventRef|
        is_host(d.devices, h) && #[trigger] logged(r.logs, h, n, e) implies is_event(d, r, e)
        && forall|y: DeviceId| #[trigger] parts(d, r, e).contains(y) <==> y == h by {
        assert(e == at(0, 1) && h == dev(4));
        assert(event_of(d, r, at(0, 1)).launches[0].device == dev(4));
    }
    assert(host_buffers_have_one_use(d)) by {
        reveal(host_buffers_have_one_use);
        reveal(host_buffer_users);
        reveal(host_buffer_one_use);
        reveal(names_host_buffer);
        assert(d.plans.len() == 1 && d.plans[0].frame.buffers == IMap::<
            BufferId,
            BufferFrame,
        >::empty());
    }
}

/// In the run beside host work the call of unit 0 has the false fact, so the cut stands before
/// op 1.
proof fn lemma_first_false(a: Acts)
    ensures
        ({
            let (d, r) = (apart_deployment(4), apart_run(4, 0, a));
            !entry_facts_hold_below(d, past_run(d, r), 1) && !entry_facts_hold_below(
                d,
                past_run(d, r),
                2,
            )
        }),
{
    let (d, r) = (apart_deployment(4), apart_run(4, 0, a));
    lemma_acts(4, a);
    assert(!op_entry_facts_hold(d, past_run(d, r), 0)) by {
        assert(ev_of(d, r, 0).int_pre[0] == never());
        lemma_never(past_mem(d, r, 0), no_args());
    }
    reveal(entry_facts_hold_below);
}

/// **A call with a false integer fact beside host work.** GPU 1 runs unit 0, whose fact is false,
/// and the host runs unit 1; nothing orders them. Memory changed outside the host op's stores while
/// it ran: the GPU's call wrote there, as one with a false fact may. Host work kept to its views,
/// and every other condition of `host_memory_truthful` holds; the row is silent, since not every
/// call met its facts, and a row that does not ask that would claim `host_back_to_back`.
proof fn control_false_call_beside_host_work(a: Acts, ran: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        !same_outside(a.e1.m0, a.e1.m1, a.e1.stores),
        host_works_in_views(apart_deployment(4), apart_run(4, 0, a), ran),
    ensures
        ({
            let (d, r) = (apart_deployment(4), apart_run(4, 0, a));
            &&& engine_duties(d, r) && host_buffers_have_one_use(d) && host_entries_own(d, r)
                && host_works_in_views(d, r, ran)
            &&& !host_back_to_back(d, r)
            &&& host_memory_truthful(d, r, ran)
        }),
{
    let (d, r) = (apart_deployment(4), apart_run(4, 0, a));
    lemma_acts(4, a);
    lemma_apart_duties(4, 0, a);
    lemma_apart_no_order(4, 0, a);
    lemma_host_side(a);
    assert(op_on_host(d, r.trace.ops[1])) by {
        reveal(op_on_host);
        assert(ev_of(d, r, 1).launches[0].device == dev(4));
        assert(is_host(d.devices, dev(4)));
    }
    assert(!host_back_to_back(d, r)) by {
        reveal(host_back_to_back);
    }
    lemma_first_false(a);
    assert(!is_host(d.devices, dev(1)));
    reveal(host_memory_truthful);
}

/// **Our own work that leaves its contract does not contradict `device_safe`.** Unit 1 is host work
/// and did not do what its contract says; unit 0, a kernel, did. The row holds, and `ops_in_events`
/// does not: the engine owes the rest (`host_built_given`).
proof fn control_engine_op_leaves_its_contract(a: Acts)
    requires
        event_ok(apart_contract(0, 0).events[0], no_args(), a.e0),
        !event_ok(apart_contract(0, 1).events[0], no_args(), a.e1),
    ensures
        ({
            let (d, r) = (apart_deployment(0), apart_run(0, 0, a));
            &&& engine_duties(d, r)
            &&& op_engine_built(d, r.trace.ops[1]) && !op_event_ok(d, r, 1) && !ops_in_events(d, r)
            &&& device_safe(d, r)
        }),
{
    reveal(ops_in_events);
    let (d, r) = (apart_deployment(0), apart_run(0, 0, a));
    let p = past_run(d, r);
    lemma_acts(0, a);
    lemma_apart_duties(0, 0, a);
    lemma_no_joint(0, a);
    assert(unit_host_built(d, 0, 1)) by {
        assert(apart_contract(0, 1).events[0].launches[0].device == DeviceId(0));
        assert(is_host(d.devices, DeviceId(0)));
    }
    assert(r.trace.ops[1].unit == 1 && r.trace.ops[1].event == a.e1);
    assert(op_engine_built(d, r.trace.ops[1]));
    assert(ev_of(d, r, 1) == apart_contract(0, 1).events[0]);
    assert(!op_event_ok(d, r, 1));
    assert forall|i: int, dev: DeviceId, n: int| #[trigger]
        part_before(d, r, i, dev, n) && !op_engine_built(d, r.trace.ops[i])
            && entry_facts_hold_below(d, p, n) implies op_event_ok(
        d,
        #[trigger] part_run(d, p, i, dev),
        i,
    ) by {
        assert(i == 0) by {
            if i == 1 {
                assert(op_engine_built(d, r.trace.ops[1]));
            }
        }
        assert(ev_of(d, p, 0) == ev_of(d, r, 0));
        assert(ev_of(d, r, 0).launches.len() == 1);
        assert(part_run(d, p, 0, dev).trace.ops[0].event == p.trace.ops[0].event);
        assert(p.trace.ops[0] == past_op(d, r, 0));
        let e = apart_contract(0, 0).events[0];
        lemma_no_views(a.e0.m0, no_args(), e.reads);
        lemma_no_views(a.e0.m0, no_args(), e.writes);
        assert(ints_hold(e.int_pre, a.e0.m0, no_args()));
        assert(a.e0.stores =~= ISet::<Addr>::empty() && a.e0.loads =~= ISet::<Addr>::empty());
        assert(past_mem(d, r, 0) == a.e0.m0);
        lemma_no_views(past_mem(d, r, 0), no_args(), e.reads);
        lemma_no_views(past_mem(d, r, 0), no_args(), e.writes);
    }
    reveal(device_safe);
}

} // verus!
