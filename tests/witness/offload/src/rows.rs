//! The ten assumptions of the claim, of this run: what the card did, op by op, what the log says of
//! it, and what stood in the slot.
#[cfg(verus_keep_ghost)]
use super::deploy::*;
#[cfg(verus_keep_ghost)]
use super::kept::*;
#[cfg(verus_keep_ghost)]
use super::order::*;
#[cfg(verus_keep_ghost)]
use super::rules::*;
#[cfg(verus_keep_ghost)]
use super::run::*;
#[cfg(verus_keep_ghost)]
use super::sealed::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::device_trace_linearizes_hb;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Sem;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::physical_safety::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// **No two calls race**: the four pairs that nothing orders share no byte that one of them writes.
pub proof fn lemma_apart()
    ensures
        contracts_apart(offload(), past_run(offload(), page_run())),
{
    let (d, r) = (offload(), page_run());
    let p = past_run(d, r);
    lemma_shape(0);
    lemma_places();
    reveal(contracts_apart);
    assert forall|i: int, i2: int|
        0 <= i < 6 && 0 <= i2 < 6 && #[trigger] ops_unordered(d, p, i, i2) implies contract_writes(
        d,
        p,
        i,
    ).disjoint(contract_consults(d, p, i2)) by {
        lemma_past_hb(d, r, i, i2);
        lemma_past_hb(d, r, i2, i);
        lemma_hb_iff_ends_before(i, i2);
        lemma_hb_iff_ends_before(i2, i);
        lemma_named(i);
        lemma_named(i2);
        assert(to_of(i) != from_of(i2) && to_of(i) != to_of(i2));
    }
}

/// What op `i`'s contract names, on its own past.
proof fn lemma_named(i: int)
    requires
        0 <= i < 6,
    ensures
        contract_writes(offload(), past_run(offload(), page_run()), i) == byte(to_of(i)),
        contract_consults(offload(), past_run(offload(), page_run()), i) == byte(from_of(i)).union(
            byte(to_of(i)),
        ),
{
    let (d, r) = (offload(), page_run());
    let p = past_run(d, r);
    lemma_shape(i);
    lemma_plan(i);
    assert(p.trace.ops[i] == past_op(d, r, i));
    let o = p.trace.ops[i];
    lemma_event_views(o.event.m0, args(), i);
    assert(contract_consults(d, p, i) =~= byte(from_of(i)).union(byte(to_of(i))));
}

/// No call asks an integer fact, so each has them.
pub proof fn lemma_facts()
    ensures
        entry_facts_hold_below(offload(), past_run(offload(), page_run()), 6),
{
    let (d, r) = (offload(), page_run());
    let p = past_run(d, r);
    reveal(entry_facts_hold_below);
    assert forall|i: int| 0 <= i < 6 implies #[trigger] op_entry_facts_hold(d, p, i) by {
        lemma_shape(i);
        lemma_plan(i);
        assert(p.trace.ops[i] == past_op(d, r, i));
    }
}

/// Each op stayed in its event, and changed memory at its stores alone.
proof fn lemma_op_ok(i: int)
    requires
        0 <= i < 6,
    ensures
        event_ok(event_at(i), args(), did(i)),
        same_outside(did(i).m0, did(i).m1, did(i).stores),
{
    lemma_plan(i);
    lemma_mem(i);
    lemma_event_views(did(i).m0, args(), i);
}

/// The order in which they ran keeps each edge of the plan.
proof fn lemma_in_order()
    ensures
        device_trace_linearizes_hb(offload(), page_run()),
{
    let (d, r) = (offload(), page_run());
    lemma_shape(0);
    assert forall|i: int, i2: int|
        0 <= i < 6 && 0 <= i2 < 6 && hb_edge(
            d,
            run_fences(r),
            #[trigger] r.trace.ops[i],
            #[trigger] r.trace.ops[i2],
        ) implies i < i2 by {
        lemma_edge(i, i2);
    }
}

/// Operation `i` is over, in its plan, as its contract says, and of record `i` alone.
spec fn op_as_planned(d: Deployment, r: Run, i: int) -> bool {
    let o = r.trace.ops[i];
    same_outside(o.event.m0, o.event.m1, o.event.stores) && op_in_plan(d, o) && op_event_ok(d, r, i)
        && o.step == i && o.unfinished == ISet::<DeviceId>::empty()
}

/// So is each of the six, and it starts from the memory that the one before it left.
proof fn lemma_op_as_planned(i: int)
    requires
        0 <= i < 6,
    ensures
        op_as_planned(offload(), page_run(), i),
        i < 5 ==> page_run().trace.ops[i].event.m1 == page_run().trace.ops[i + 1].event.m0,
{
    lemma_shape(i);
    lemma_plan(i);
    lemma_op_ok(i);
    if i < 5 {
        lemma_shape(i + 1);
    }
}

/// What a trace of such operations is, whatever they are.
proof fn lemma_trace_as_planned(d: Deployment, r: Run)
    requires
        r.trace.ops.len() > 0 ==> r.trace.ops[0].event.m0 == r.trace.mem0,
        forall|i: int| 0 <= i < r.trace.ops.len() ==> #[trigger] op_as_planned(d, r, i),
        forall|i: int|
            0 <= i < r.trace.ops.len() - 1 ==> #[trigger] r.trace.ops[i].event.m1 == r.trace.ops[i
                + 1].event.m0,
    ensures
        device_trace_wf(r.trace),
        back_to_back(d, r),
        unfinished_in_parts(d, r),
        ops_in_events(d, r),
        device_trace_ops_wf(d, r.trace),
{
    let ops = r.trace.ops;
    assert forall|i: int| 0 <= i < ops.len() implies same_outside(
        #[trigger] ops[i].event.m0,
        ops[i].event.m1,
        ops[i].event.stores,
    ) by {
        assert(op_as_planned(d, r, i));
    }
    assert(back_to_back(d, r)) by {
        reveal(back_to_back);
    }
    assert(unfinished_in_parts(d, r)) by {
        reveal(unfinished_in_parts);
        assert forall|i: int| 0 <= i < ops.len() implies (#[trigger] ops[i]).unfinished.subset_of(
            parts(d, r, op_ref(ops[i])),
        ) by {
            assert(op_as_planned(d, r, i));
        }
    }
    assert(ops_in_events(d, r)) by {
        reveal(ops_in_events);
        assert forall|i: int| 0 <= i < ops.len() implies #[trigger] op_event_ok(d, r, i) by {
            assert(op_as_planned(d, r, i));
        }
    }
    assert forall|i: int| 0 <= i < ops.len() implies op_in_plan(d, #[trigger] ops[i]) by {
        assert(op_as_planned(d, r, i));
    }
    assert forall|i: int, i2: int|
        0 <= i < ops.len() && 0 <= i2 < ops.len() && (#[trigger] ops[i]).step == (
        #[trigger] ops[i2]).step implies ops[i].plan == ops[i2].plan by {
        assert(op_as_planned(d, r, i) && op_as_planned(d, r, i2));
    }
}

/// The ops ran one after another, each in its event.
proof fn lemma_device_trace()
    ensures
        device_trace_wf(page_run().trace),
        back_to_back(offload(), page_run()),
        unfinished_in_parts(offload(), page_run()),
        ops_in_events(offload(), page_run()),
        device_trace_ops_wf(offload(), page_run().trace),
        device_trace_linearizes_hb(offload(), page_run()),
{
    let (d, r) = (offload(), page_run());
    lemma_shape(0);
    assert forall|i: int| 0 <= i < 6 implies #[trigger] op_as_planned(d, r, i) by {
        lemma_op_as_planned(i);
    }
    assert forall|i: int| 0 <= i < 5 implies #[trigger] r.trace.ops[i].event.m1 == r.trace.ops[i
        + 1].event.m0 by {
        lemma_op_as_planned(i);
    }
    lemma_trace_as_planned(d, r);
    lemma_in_order();
}

/// The card's rows about bytes.
pub proof fn lemma_device_rows()
    ensures
        device_trace_wf_ok(offload(), page_run()),
        device_safe(offload(), page_run()),
{
    let (d, r) = (offload(), page_run());
    lemma_device_trace();
    lemma_shape(0);
    assert forall|i: int| !#[trigger] is_joint(d, r, i) by {
        if 0 <= i < 6 {
            lemma_shape(i);
            lemma_plan(i);
        }
    }
    lemma_safe_from_events(d, r);
}

/// Each op ran the entry of the log that names it, and the upload stored just the staged byte.
pub proof fn lemma_launch_row()
    ensures
        device_ran_logged_calls(offload(), page_run()),
        device_trace_logged(offload(), page_run()),
{
    let (d, r) = (offload(), page_run());
    lemma_log();
    lemma_shape(0);
    assert forall|i: int, x: DeviceId|
        0 <= i < 6 && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(x) implies logged(
        r.logs,
        x,
        i,
        op_ref(r.trace.ops[i]),
    ) && entry_ran(d, r, x, i, r.trace.ops[i]) by {
        lemma_shape(i);
        lemma_ref(i);
        lemma_plan(i);
        lemma_one_launch(i);
        assert(r.logs[card()][i] == entry_at(i));
        assert(calls_received(op_at(i), seq![call_of(i)], seq![0int])) by {
            reveal(calls_received);
        }
        reveal(entry_ran);
    }
    assert forall|i: int| 0 <= i < 6 implies staged_op_ok(#[trigger] r.trace.ops[i]) by {
        lemma_shape(i);
        lemma_mem(3);
        lemma_mem(4);
        lemma_places();
        reveal(staged_partial_ok);
        reveal(staged_ok);
        if i == 3 {
            assert(did(3).stores =~= staged_byte().bytes.dom());
            assert forall|x: Addr| #[trigger] staged_byte().bytes.contains_key(x) implies did(
                3,
            ).m1.bytes.contains_key(x) && did(3).m1.bytes[x] == staged_byte().bytes[x] by {
                assert(x == place(2));
            }
        }
    }
    assert(device_trace_logged(d, r)) by {
        reveal(device_trace_logged);
        assert forall|i: int| 0 <= i < r.trace.ops.len() implies #[trigger] op_logged(r, i) by {
            lemma_shape(i);
            reveal(op_logged);
            assert(logged(r.logs, card(), i, op_ref(r.trace.ops[i])));
        }
        assert forall|i: int| 0 <= i < 6 implies (#[trigger] r.trace.ops[i]).step == i
            && r.trace.ops[i].plan == i && r.invocations[i].plan == i by {
            lemma_shape(i);
        }
    }
}

/// The queues and the waits held, and each end that a call held was one.
pub proof fn lemma_order_rows()
    ensures
        device_respects_waits(offload(), page_run()),
        completion_reports_truthful(offload(), page_run()),
{
    let (d, r) = (offload(), page_run());
    lemma_shape(0);
    lemma_log();
    assert forall|i: int| 0 <= i < 6 implies #[trigger] r.trace.ops[i] == op_at(i) && op_ref(
        op_at(i),
    ) == ref_of(i) && op_at(i).unfinished == ISet::<DeviceId>::empty() by {
        lemma_shape(i);
    }
    assert forall|a: Part, b: Part| #[trigger] device_order_wait(r.logs, a, b) implies edge(
        a.0.step as int,
        b.0.step as int,
    ) && a.0 == ref_of(a.0.step as int) && b.0 == ref_of(b.0.step as int) by {
        reveal(waits_for);
        reveal(wait_kind);
        lemma_waits(a.0, a.1, b.0, b.1);
    }
    assert(device_waits_ran(d, r)) by {
        reveal(device_waits_ran);
        assert forall|i2: int, e: EventRef, d1: DeviceId, d2: DeviceId|
            0 <= i2 < r.trace.ops.len() && #[trigger] device_order_wait(
                r.logs,
                (e, d1),
                (op_ref(r.trace.ops[i2]), d2),
            ) implies exists|i: int|
            0 <= i < i2 && #[trigger] op_ref(r.trace.ops[i]) == e
                && !r.trace.ops[i].unfinished.contains(d1) by {
            assert(op_ref(r.trace.ops[e.step as int]) == e);
        }
    }
    assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId| #[trigger]
        knew_done(r, x, n, e, y) implies x == card() && 0 <= n < 6 && e.step < n && e == ref_of(
        e.step as int,
    ) by {
        reveal(knew_done);
        let num = choose|num: nat| #[trigger] knew(r, x, n, Know::Done(r.sid, num, e, y));
        assert(known_of(n).contains(Know::Done(0, num, e, y)));
    }
    assert forall|x: DeviceId, n: int, n2: int, e: EventRef, y: DeviceId, i: int, i2: int|
     #[trigger]
        knew_done(r, x, n, e, y) && 0 <= i < 6 && 0 <= i2 < 6 && op_ref(#[trigger] r.trace.ops[i])
            == e && n <= n2 && #[trigger] logged(r.logs, x, n2, op_ref(r.trace.ops[i2])) implies i
        < i2 && !r.trace.ops[i].unfinished.contains(y) by {
        assert(op_ref(op_at(i)) == ref_of(i) && op_ref(r.trace.ops[i2]) == ref_of(i2));
        assert(ref_of(i).step == i && ref_of(i2).step == i2 && ref_of(n2).step == n2);
    }
    assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId| #[trigger]
        knew_done(r, x, n, e, y) implies exists|i: int|
        0 <= i < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i]) == e
            && !r.trace.ops[i].unfinished.contains(y) by {
        let i = e.step as int;
        assert(r.trace.ops[i] == op_at(i) && op_ref(r.trace.ops[i]) == e
            && !r.trace.ops[i].unfinished.contains(y));
    }
    reveal(completion_reports_truthful);
}

/// No event is a host's own, so what the host did is nothing, whatever `ran` says.
pub proof fn lemma_host_rows(ran: IMap<(DeviceId, int), HostWorkEntry>)
    ensures
        host_entries_own(offload(), page_run()),
        host_works_in_views(offload(), page_run(), ran),
        host_thread_logged(offload(), page_run(), ran),
        host_memory_truthful(offload(), page_run(), ran),
{
    let (d, r) = (offload(), page_run());
    lemma_log();
    lemma_places();
    lemma_shape(0);
    lemma_device_duties();
    reveal(submission_prefix_rules);
    assert forall|i: int, x: DeviceId|
        0 <= i < 6 && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(x) implies x
        == card() by {
        lemma_shape(i);
        lemma_ref(i);
    }
    assert(host_entries_own(d, r)) by {
        reveal(host_entries_own);
    }
    assert(host_works_in_views(d, r, ran)) by {
        reveal(host_works_in_views);
    }
    assert(host_thread_logged(d, r, ran)) by {
        reveal(host_thread_logged);
        reveal(host_named);
    }
    assert(host_back_to_back(d, r)) by {
        reveal(host_back_to_back);
        assert forall|i: int| 0 <= i < 6 implies !op_on_host(d, #[trigger] r.trace.ops[i]) by {
            reveal(op_on_host);
            lemma_shape(i);
            lemma_plan(i);
        }
    }
    reveal(host_memory_truthful);
}

/// **The copy back sent what the copy out had left in the slot.**
pub proof fn lemma_slot_row(ran: IMap<(DeviceId, int), HostWorkEntry>)
    ensures
        kept_slots_truthful(offload(), page_run(), ran),
{
    let (d, r) = (offload(), page_run());
    let p = past_run(d, r);
    lemma_shape(0);
    lemma_log();
    reveal(kept_slots_truthful);
    assert forall|i: int, i0: int, dev: DeviceId, k: int, k0: int, n: int|
        #![trigger part_before(d, r, i, dev, n), kept_from(d, r, dev, (k, op_ref(r.trace.ops[i])), (k0, op_ref(r.trace.ops[i0])))]
        part_before(d, r, i, dev, n) && 0 <= i0 < i && kept_upload(
            d,
            r,
            dev,
            k,
            op_ref(r.trace.ops[i]),
        ) && kept_from(
            d,
            r,
            dev,
            (k, op_ref(r.trace.ops[i])),
            (k0, op_ref(r.trace.ops[i0])),
        ) implies sent_what_was_left(r.logs[dev][k], p.trace.ops[i0].event.m1) by {
        lemma_who(dev, k, op_ref(r.trace.ops[i]));
        lemma_shape(i0);
        let from = (k0, op_ref(r.trace.ops[i0]));
        assert(kept_from(d, r, dev, (k, op_ref(r.trace.ops[i])), from));
        assert(i0 == 1);
        assert(p.trace.ops[1] == past_op(d, r, 1));
        lemma_mem(2);
        assert(byte(1).contains(place(1)));
        assert(r.logs[card()][3] == entry_at(3));
        lemma_sent_left(p.trace.ops[1].event.m1);
    }
}

/// Each unit kept to its bytes. The contracts have no items, so nothing is said of a value.
pub proof fn lemma_kernel_row(sem: Sem)
    ensures
        device_ok(sem, offload(), page_run()),
{
    let (d, r) = (offload(), page_run());
    lemma_shape(0);
    assert(kernel_units_ok(sem, d, r)) by {
        reveal(kernel_units_ok);
        assert forall|k: int, u: int|
            #![trigger r.invocations[k].units[u]]
            0 <= k < r.invocations.len() && 0 <= u
                < r.invocations[k].units.len() implies meets_frame(
            contract_of(d, r.invocations[k].plan, u),
            sem.codecs,
            r.invocations[k].units[u],
        ) by {
            lemma_shape(k);
            lemma_plan(k);
            lemma_op_ok(k);
            assert(u == 0);
            reveal(meets_frame);
        }
    }
}

} // verus!
