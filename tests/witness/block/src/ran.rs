//! **What the devices and the host did in this run**, one assumption at a time: the trace runs back
//! to back in the order of the logs, each call ran what its entry says, each upload stored the
//! bytes that the host staged, and every completion that a call held was true.
//!
//! Each is shown without the conditions that stand in front of it, so it holds of the run whatever
//! else is true of it.
use crate::plans::*;
use crate::run::*;
#[cfg(verus_keep_ghost)]
use crate::trace::*;
use coral_spec::execution::host::HostWorkEntry;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::host_thread_logged;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::Part;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The op of event `j` is op `j`.
proof fn lemma_op_of(i: int, j: nat)
    requires
        0 <= i < 7 && j < 7,
        op_ref(block_run().trace.ops[i]) == event_ref(j),
    ensures
        i == j,
{
    lemma_op(i);
    lemma_ref_order(i as nat, j);
}

// ---------------------------------------------------------------- Memory from op to op
/// Outside what event `j` stores, memory stays.
pub proof fn lemma_only_stores(j: nat)
    requires
        j < 7,
    ensures
        same_outside(run_event(j).m0, run_event(j).m1, run_event(j).stores),
{
    let e = run_event(j);
    assert forall|x: Addr| #[trigger] e.stores.contains(x) implies e.m1.bytes.contains_key(x) by {
        lemma_run_mem(j + 1, x);
    }
    assert(agree_on(e.m0, e.m1, e.stores.complement())) by {
        assert forall|x: Addr| #[trigger]
            e.stores.complement().contains(x) implies e.m0.bytes.contains_key(x)
            == e.m1.bytes.contains_key(x) && e.m0.bytes[x] == e.m1.bytes[x] by {
            lemma_run_mem(j, x);
            lemma_run_mem(j + 1, x);
            assert(byte_at(j, x) == byte_at(j + 1, x)) by {
                lemma_same_byte(j, x);
            }
            reveal(run_mem);
        }
    }
}

/// A byte that event `j` does not store is the same after it.
pub proof fn lemma_same_byte(j: nat, x: Addr)
    requires
        !run_event(j).stores.contains(x),
    ensures
        byte_at(j, x) == byte_at(j + 1, x),
{
    lemma_place_of(x);
    if let Some(i) = place_of(x) {
        assert(in_place(x, i));
        assert(place_at(i).since != j + 1);
    }
}

/// **The trace runs back to back**, and each op, a host's too, changes memory at its stores alone.
pub proof fn lemma_back_to_back()
    ensures
        device_trace_wf_ok(block_d(), block_run()),
        back_to_back(block_d(), block_run()),
        host_back_to_back(block_d(), block_run()),
{
    let (d, r) = (block_d(), block_run());
    lemma_block_run();
    assert(unfinished_in_parts(d, r)) by {
        reveal(unfinished_in_parts);
        assert forall|i: int| 0 <= i < 7 implies (#[trigger] r.trace.ops[i]).unfinished.subset_of(
            parts(d, r, op_ref(r.trace.ops[i])),
        ) by {
            lemma_op(i);
        }
    }
    assert forall|i: int| 0 <= i < 7 implies same_outside(
        (#[trigger] r.trace.ops[i]).event.m0,
        r.trace.ops[i].event.m1,
        r.trace.ops[i].event.stores,
    ) by {
        lemma_op(i);
        lemma_only_stores(i as nat);
    }
    assert(back_to_back(d, r)) by {
        reveal(back_to_back);
        lemma_op(0);
        assert forall|i: int| 0 <= i < 6 implies #[trigger] r.trace.ops[i].event.m1 == r.trace.ops[i
            + 1].event.m0 by {
            lemma_op(i);
            lemma_op(i + 1);
        }
    }
    reveal(host_back_to_back);
}

// ---------------------------------------------------------------- Order
/// **A completion that an entry holds is of an op that finished before the ops of that entry and of
/// each later one.**
proof fn lemma_done_true(x: DeviceId, n: int, e: EventRef, y: DeviceId) -> (i: nat)
    requires
        knew_done(block_run(), x, n, e, y),
    ensures
        i < 7 && e == event_ref(i) && y == DeviceId(event_row(i)),
        forall|n2: int, e2: EventRef| #[trigger]
            logged(block_run().logs, x, n2, e2) && n <= n2 ==> ref_lt(e, e2),
{
    reveal(knew_done);
    let num = choose|num: nat| #[trigger]
        knew(block_run(), x, n, Know::Done(block_run().sid, num, e, y));
    let known = lemma_knows(x, n);
    assert(entry_known(block_run().logs[x][n]).contains(Know::Done(block_run().sid, num, e, y)));
    known->0
}

/// The order that the tokens tell is the trace's.
proof fn lemma_done_order(x: DeviceId, n: int, n2: int, e: EventRef, y: DeviceId, i: int, i2: int)
    requires
        knew_done(block_run(), x, n, e, y) && n <= n2,
        0 <= i < 7 && 0 <= i2 < 7,
        op_ref(block_run().trace.ops[i]) == e,
        logged(block_run().logs, x, n2, op_ref(block_run().trace.ops[i2])),
    ensures
        i < i2 && block_run().trace.ops[i].unfinished == ISet::<DeviceId>::empty(),
{
    let j = lemma_done_true(x, n, e, y);
    lemma_op(i);
    lemma_op(i2);
    lemma_ref_order(i as nat, i2 as nat);
}

/// Two entries of one log are in the order of the trace.
proof fn lemma_log_order(x: DeviceId, n: int, n2: int, i: int, i2: int)
    requires
        n < n2 && 0 <= i < 7 && 0 <= i2 < 7,
        logged(block_run().logs, x, n, op_ref(block_run().trace.ops[i])),
        logged(block_run().logs, x, n2, op_ref(block_run().trace.ops[i2])),
    ensures
        i < i2 && block_run().trace.ops[i].unfinished == ISet::<DeviceId>::empty(),
{
    let (a, b) = (
        lemma_logged_at(x, n, op_ref(block_run().trace.ops[i])),
        lemma_logged_at(x, n2, op_ref(block_run().trace.ops[i2])),
    );
    lemma_op_of(i, a);
    lemma_op_of(i2, b);
    lemma_op(i);
}

/// The tokens that calls held about devices are true.
pub proof fn lemma_known_true()
    ensures
        completion_reports_truthful(block_d(), block_run()),
{
    let (d, r) = (block_d(), block_run());
    lemma_block_run();
    reveal(completion_reports_truthful);
    assert forall|x: DeviceId, n: int, n2: int, e: EventRef, y: DeviceId, i: int, i2: int|
     #[trigger]
        knew_done(r, x, n, e, y) && !is_host(d.devices, y) && (y == x || complete(
            d,
            r,
            r.sid,
            done_at(r, x, n),
            e,
        )) && 0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && op_ref(
            #[trigger] r.trace.ops[i],
        ) == e && n <= n2 && #[trigger] logged(r.logs, x, n2, op_ref(r.trace.ops[i2])) implies i
        < i2 && !r.trace.ops[i].unfinished.contains(y) by {
        lemma_done_order(x, n, n2, e, y, i, i2);
    }
    assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId| #[trigger]
        knew_done(r, x, n, e, y) && !is_host(d.devices, y) implies exists|i: int|
        0 <= i < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i]) == e
            && !r.trace.ops[i].unfinished.contains(y) by {
        let j = lemma_done_true(x, n, e, y);
        lemma_op(j as int);
        assert(op_ref(r.trace.ops[j as int]) == e);
    }
}

/// The host's own order.
pub proof fn lemma_host_order()
    ensures
        host_order_ok(block_d(), block_run()),
        host_waits_ran(block_d(), block_run()),
        host_parts_logged(block_d(), block_run()),
{
    let (d, r) = (block_d(), block_run());
    lemma_block_run();
    assert(host_order_ok(d, r)) by {
        reveal(host_order_ok);
        assert forall|x: DeviceId, n: int, n2: int, e: EventRef, y: DeviceId, i: int, i2: int|
         #[trigger]
            knew_done(r, x, n, e, y) && is_host(d.devices, y) && (y == x || complete(
                d,
                r,
                r.sid,
                done_at(r, x, n),
                e,
            )) && 0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && op_ref(
                #[trigger] r.trace.ops[i],
            ) == e && n <= n2 && #[trigger] logged(r.logs, x, n2, op_ref(r.trace.ops[i2])) implies i
            < i2 && !r.trace.ops[i].unfinished.contains(y) by {
            lemma_done_order(x, n, n2, e, y, i, i2);
        }
        assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId| #[trigger]
            knew_done(r, x, n, e, y) && is_host(d.devices, y) implies exists|i: int|
            0 <= i < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i]) == e
                && !r.trace.ops[i].unfinished.contains(y) by {
            let j = lemma_done_true(x, n, e, y);
            lemma_op(j as int);
            assert(op_ref(r.trace.ops[j as int]) == e);
        }
        assert forall|h: DeviceId, n: int, n2: int, i: int, i2: int|
            is_host(d.devices, h) && n < n2 && 0 <= i < r.trace.ops.len() && 0 <= i2
                < r.trace.ops.len() && #[trigger] logged(r.logs, h, n, op_ref(r.trace.ops[i]))
                && #[trigger] logged(r.logs, h, n2, op_ref(r.trace.ops[i2])) implies i < i2
            && !r.trace.ops[i].unfinished.contains(h) by {
            lemma_log_order(h, n, n2, i, i2);
        }
    }
    assert(host_waits_ran(d, r)) by {
        reveal(host_waits_ran);
        assert forall|h: DeviceId, n: int, n2: int, e: EventRef, i2: int|
            is_host(d.devices, h) && n < n2 && 0 <= i2 < r.trace.ops.len() && #[trigger] logged(
                r.logs,
                h,
                n,
                e,
            ) && #[trigger] logged(r.logs, h, n2, op_ref(r.trace.ops[i2])) implies exists|i: int|
            0 <= i < i2 && #[trigger] op_ref(r.trace.ops[i]) == e
                && !r.trace.ops[i].unfinished.contains(h) by {
            let j = lemma_logged_at(h, n, e);
            lemma_op(j as int);
            lemma_log_order(h, n, n2, j as int, i2);
            assert(op_ref(r.trace.ops[j as int]) == e);
        }
    }
    reveal(host_parts_logged);
    assert forall|i: int, x: DeviceId|
        0 <= i < r.trace.ops.len() && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(x)
            && is_host(d.devices, x) implies exists|n: int| #[trigger]
        logged(r.logs, x, n, op_ref(r.trace.ops[i])) by {
        lemma_op(i);
        lemma_event(i as nat);
        lemma_entry(i as nat);
    }
}

/// **The host's logs are what its thread ran**, whatever work `ran` keeps, as long as it keeps some
/// for each host entry of an event.
pub proof fn lemma_thread_logged(ran: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        ran.contains_key((DeviceId(0), 0int)) && ran.contains_key((DeviceId(0), 1int))
            && ran.contains_key((DeviceId(2), 0int)),
    ensures
        host_thread_logged(block_d(), block_run(), ran),
{
    let (d, r) = (block_d(), block_run());
    lemma_block_run();
    lemma_block_deployment();
    lemma_host_order();
    lemma_ops_named();
    lemma_once();
    reveal(host_thread_logged);
    reveal(device_trace_logged);
    assert forall|h: DeviceId, i: int|
        is_host(d.devices, h) && 0 <= i < r.trace.ops.len() && #[trigger] parts(
            d,
            r,
            op_ref(r.trace.ops[i]),
        ).contains(h) implies exists|n: int| #[trigger]
        logged(r.logs, h, n, op_ref(r.trace.ops[i])) && ran.contains_key((h, n)) by {
        lemma_op(i);
        lemma_event(i as nat);
        lemma_entry(i as nat);
        assert(ran.contains_key((h, pos_of(i as nat))));
    }
}

// ---------------------------------------------------------------- The GPU's order
/// The GPU's entries are in one stream, and none waits on a device or replays.
pub proof fn lemma_gpu_order()
    ensures
        device_respects_waits(block_d(), block_run()),
{
    let (d, r) = (block_d(), block_run());
    lemma_block_run();
    assert forall|a: Part, b: Part| #[trigger] device_order_wait(r.logs, a, b) implies a.1 == b.1
        && exists|n1: int, n2: int|
        n1 < n2 && #[trigger] logged(r.logs, a.1, n1, a.0) && #[trigger] logged(
            r.logs,
            b.1,
            n2,
            b.0,
        ) by {
        reveal(stream_wait);
        reveal(captured_wait);
        reveal(device_wait);
        if captured_wait(r.logs, a, b) {
            let n = choose|n: int| #[trigger]
                logged(r.logs, a.1, n, a.0) && logged(r.logs, a.1, n, b.0) && entry_edges(
                    r.logs[a.1][n],
                ).contains((a.0, b.0));
            let j = lemma_logged_at(a.1, n, a.0);
        }
        if device_wait(r.logs, a, b) {
            let n = choose|n: int| #[trigger]
                logged(r.logs, b.1, n, b.0) && entry_waits(r.logs[b.1][n]).contains(
                    Wait::Device(a.0, a.1),
                );
            let known = lemma_knows(b.1, n);
        }
    }
    assert forall|i: int, i2: int, x: DeviceId, y: DeviceId|
        0 <= i < 7 && 0 <= i2 < 7 && #[trigger] device_order_wait(
            r.logs,
            (op_ref(r.trace.ops[i]), x),
            (op_ref(r.trace.ops[i2]), y),
        ) implies i < i2 && !r.trace.ops[i].unfinished.contains(x) by {
        let (n1, n2) = choose|n1: int, n2: int|
            n1 < n2 && #[trigger] logged(r.logs, x, n1, op_ref(r.trace.ops[i]))
                && #[trigger] logged(r.logs, y, n2, op_ref(r.trace.ops[i2]));
        lemma_log_order(x, n1, n2, i, i2);
    }
    reveal(device_waits_ran);
    assert forall|i2: int, e: EventRef, x: DeviceId, y: DeviceId|
        0 <= i2 < 7 && #[trigger] device_order_wait(
            r.logs,
            (e, x),
            (op_ref(r.trace.ops[i2]), y),
        ) implies exists|i: int|
        0 <= i < i2 && #[trigger] op_ref(r.trace.ops[i]) == e
            && !r.trace.ops[i].unfinished.contains(x) by {
        let (n1, n2) = choose|n1: int, n2: int|
            n1 < n2 && #[trigger] logged(r.logs, x, n1, e) && #[trigger] logged(
                r.logs,
                y,
                n2,
                op_ref(r.trace.ops[i2]),
            );
        let j = lemma_logged_at(x, n1, e);
        lemma_op(j as int);
        lemma_log_order(x, n1, n2, j as int, i2);
        assert(op_ref(r.trace.ops[j as int]) == e);
    }
}

// ---------------------------------------------------------------- What each call ran
/// One launch is the launch on its row.
pub proof fn lemma_one_launch(l: Launch)
    ensures
        launches_on(seq![l], l.device) == seq![0int],
{
    let all = Seq::new(1, |i: int| i);
    let here = |i: int| seq![l][i].device == l.device;
    assert(all =~= Seq::<int>::empty().push(0int));
    reveal(Seq::filter);
    assert(all.drop_last() =~= Seq::<int>::empty());
    assert(all.filter(here) =~= seq![0int]);
    assert(launches_on(seq![l], l.device) =~= all.filter(here));
}

/// The entry of event `j` is what the device ran.
proof fn lemma_entry_ran(j: nat)
    requires
        j < 7,
    ensures
        entry_ran(block_d(), block_run(), DeviceId(event_row(j)), pos_of(j), run_op(j)),
{
    lemma_event(j);
    lemma_entry(j);
    lemma_one_launch(launch_at(j));
    reveal(entry_ran);
    reveal(calls_received);
    assert(run_op(j).sent.contains_key(0nat) && run_op(j).sent[0nat] == sent_at(j));
}

/// An upload stored the staged bytes and loaded nothing.
proof fn lemma_staged_stored(j: nat)
    requires
        j < 7,
    ensures
        staged_ok(run_op(j)) && staged_partial_ok(run_op(j)),
{
    reveal(staged_ok);
    reveal(staged_partial_ok);
    lemma_staged_of(j);
    if j == 1 || j == 3 {
        let b = staged_of(j)->0;
        assert(run_event(j).loads =~= ISet::<Addr>::empty());
        assert(run_event(j).stores =~= b.bytes.dom());
        assert forall|x: Addr| #[trigger] b.bytes.contains_key(x) implies run_mem(
            j + 1,
        ).bytes.contains_key(x) by {
            lemma_run_mem(j + 1, x);
        }
    }
}

/// **Each call on the GPU ran what its entry says.**
pub proof fn lemma_calls_ran()
    ensures
        device_ran_logged_calls(block_d(), block_run()),
        staged_ops_ok(block_d(), block_run()),
{
    let (d, r) = (block_d(), block_run());
    lemma_block_run();
    assert forall|i: int, x: DeviceId|
        0 <= i < r.trace.ops.len() && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(x)
            && !is_host(d.devices, x) implies exists|n: int| #[trigger]
        logged(r.logs, x, n, op_ref(r.trace.ops[i])) && entry_ran(d, r, x, n, r.trace.ops[i]) by {
        lemma_op(i);
        lemma_event(i as nat);
        lemma_entry(i as nat);
        lemma_entry_ran(i as nat);
    }
    reveal(staged_ops_ok);
    assert forall|i: int| 0 <= i < r.trace.ops.len() implies staged_op_ok(
        #[trigger] r.trace.ops[i],
    ) by {
        lemma_op(i);
        lemma_staged_stored(i as nat);
    }
}

} // verus!
