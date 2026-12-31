//! The miniature's submission record, the ordering rules and the device rows that read the order:
//! host order (`host_order_ok`), the `Done` tokens' truth (`completion_reports_truthful`), the
//! device's own order (`device_respects_waits`), collectives on one communicator (`comm_ordered`)
//! and the waits' cover of happens-before (`waits_cover_hb`). With a serial host each comes down to
//! "an earlier trace op is a lower position", one wait long. And the host ops' stores
//! (`host_back_to_back`).
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::plan_edges::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::plan_edges::*;
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use crate::deployment::*;
use crate::log::*;
use crate::log_rules::*;
use crate::plans::*;
use crate::run::*;
use crate::run_with::*;
use crate::run_with_wf::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Positions
/// The trace op running occurrence `b1_ref(j)` is op `j`.
pub proof fn lemma_b1_idx(clean: bool, i: int, j: nat)
    requires
        0 <= i < b1_n_device_trace(),
        j < b1_n_device_trace(),
        op_ref(b1_run_with(clean).trace.ops[i]) == b1_ref(j),
    ensures
        i == j,
{
    lemma_b1_op_event(clean, i as nat);
    if i != j {
        lemma_b1_ref_inj(i as nat, j);
    }
}

/// An earlier occurrence is an earlier trace op.
pub proof fn lemma_b1_ref_order(i: nat, i2: nat)
    requires
        i < b1_n_device_trace(),
        i2 < b1_n_device_trace(),
        ref_lt(b1_ref(i), b1_ref(i2)),
    ensures
        i < i2,
{
    if i2 < i {
        lemma_b1_ref_lt(i2, i);
    }
}

/// Two `Op` entries of one log at `n < n2` are of trace ops `n / 5 < n2 / 5`.
pub proof fn lemma_b1_entries_order(
    clean: bool,
    dev: DeviceId,
    n: int,
    n2: int,
    e: EventRef,
    e2: EventRef,
)
    requires
        n < n2,
        logged(b1_logs(clean), dev, n, e),
        logged(b1_logs(clean), dev, n2, e2),
    ensures
        n / 5 < n2 / 5,
{
    lemma_b1_op_entry(clean, dev, n, e);
    lemma_b1_op_entry(clean, dev, n2, e2);
}

// ---------------------------------------------------------------- What a Done token says
/// A `Done` held at entry `n` of `dev`'s log is for an op `j` before every op logged at or after
/// `n` in that log, and that op finished.
pub proof fn lemma_b1_done_before(
    clean: bool,
    dev: DeviceId,
    n: int,
    e: EventRef,
    x: DeviceId,
    i: int,
    i2: int,
    n2: int,
)
    requires
        knew_done(b1_run_with(clean), dev, n, e, x),
        0 <= i < b1_n_device_trace(),
        0 <= i2 < b1_n_device_trace(),
        op_ref(b1_run_with(clean).trace.ops[i]) == e,
        n <= n2,
        logged(b1_run_with(clean).logs, dev, n2, op_ref(b1_run_with(clean).trace.ops[i2])),
    ensures
        i < i2,
        !b1_run_with(clean).trace.ops[i].unfinished.contains(x),
{
    reveal(knew_done);
    let r = b1_run_with(clean);
    lemma_b1_run_submission_fields(clean);
    let num = choose|num: nat| #[trigger] knew(r, dev, n, Know::Done(r.sid, num, e, x));
    lemma_b1_knew(clean, dev, n, Know::Done(r.sid, num, e, x));
    let (j, x2) = choose|j: nat, x2: DeviceId|
        j < (n / 5) as nat && b1_ref(j).step == (n % 5) as nat && #[trigger] b1_on(j, x2)
            && Know::Done(r.sid, num, e, x) == Know::Done(b1_sid(), 5 * j + 4, b1_ref(j), x2);
    lemma_b1_idx(clean, i, j);
    lemma_b1_op_entry(clean, dev, n2, op_ref(r.trace.ops[i2]));
    lemma_b1_idx(clean, i2, (n2 / 5) as nat);
    lemma_b1_op_event(clean, i as nat);
}

/// A `Done` held by a call names an occurrence some finished trace op ran.
pub proof fn lemma_b1_done_ran(clean: bool, dev: DeviceId, n: int, e: EventRef, x: DeviceId)
    requires
        knew_done(b1_run_with(clean), dev, n, e, x),
    ensures
        exists|i: int|
            0 <= i < b1_run_with(clean).trace.ops.len() && op_ref(
                #[trigger] b1_run_with(clean).trace.ops[i],
            ) == e && !b1_run_with(clean).trace.ops[i].unfinished.contains(x),
{
    reveal(knew_done);
    let r = b1_run_with(clean);
    lemma_b1_run_submission_fields(clean);
    let num = choose|num: nat| #[trigger] knew(r, dev, n, Know::Done(r.sid, num, e, x));
    lemma_b1_knew(clean, dev, n, Know::Done(r.sid, num, e, x));
    let (j, x2) = choose|j: nat, x2: DeviceId|
        j < (n / 5) as nat && b1_ref(j).step == (n % 5) as nat && #[trigger] b1_on(j, x2)
            && Know::Done(r.sid, num, e, x) == Know::Done(b1_sid(), 5 * j + 4, b1_ref(j), x2);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(n, 5);
    assert(j < b1_n_device_trace());
    lemma_b1_op_event(clean, j);
    assert(op_ref(r.trace.ops[j as int]) == e);
}

/// Host work runs in order: the host's `Done` truths and its log in order.
pub proof fn lemma_b1_host_order_ok(clean: bool)
    ensures
        host_order_ok(b1_deployment(), b1_run_with(clean)),
{
    reveal(host_order_ok);
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    lemma_b1_run_submission_fields(clean);
    lemma_b1_run_with(clean);
    assert forall|dev: DeviceId, n: int, n2: int, e: EventRef, x: DeviceId, i: int, i2: int|
     #[trigger]
        knew_done(r, dev, n, e, x) && is_host(d.devices, x) && (x == dev || complete(
            d,
            r,
            r.sid,
            done_at(r, dev, n),
            e,
        )) && 0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && op_ref(
            #[trigger] r.trace.ops[i],
        ) == e && n <= n2 && #[trigger] logged(r.logs, dev, n2, op_ref(r.trace.ops[i2])) implies i
        < i2 && !r.trace.ops[i].unfinished.contains(x) by {
        lemma_b1_done_before(clean, dev, n, e, x, i, i2, n2);
    }
    assert forall|dev: DeviceId, n: int, e: EventRef, x: DeviceId| #[trigger]
        knew_done(r, dev, n, e, x) && is_host(d.devices, x) implies exists|i: int|
        0 <= i < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i]) == e
            && !r.trace.ops[i].unfinished.contains(x) by {
        lemma_b1_done_ran(clean, dev, n, e, x);
    }
    assert forall|h: DeviceId, n: int, n2: int, i: int, i2: int|
        is_host(d.devices, h) && n < n2 && 0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len()
            && #[trigger] logged(r.logs, h, n, op_ref(r.trace.ops[i])) && #[trigger] logged(
            r.logs,
            h,
            n2,
            op_ref(r.trace.ops[i2]),
        ) implies i < i2 && !r.trace.ops[i].unfinished.contains(h) by {
        lemma_b1_entries_order(clean, h, n, n2, op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2]));
        lemma_b1_op_entry(clean, h, n, op_ref(r.trace.ops[i]));
        lemma_b1_op_entry(clean, h, n2, op_ref(r.trace.ops[i2]));
        lemma_b1_idx(clean, i, (n / 5) as nat);
        lemma_b1_idx(clean, i2, (n2 / 5) as nat);
        lemma_b1_op_event(clean, i as nat);
    }
}

/// A host op changes memory only at its stores, as every op of the trace does.
pub proof fn lemma_b1_host_back_to_back(clean: bool)
    ensures
        host_back_to_back(b1_deployment(), b1_run_with(clean)),
{
    reveal(host_back_to_back);
    lemma_b1_rw_device_trace_wf(clean);
}

/// The driver's `Done` reports are true (a part reported done finished, before every later entry's
/// op).
pub proof fn lemma_b1_known_truthful(clean: bool)
    ensures
        completion_reports_truthful(b1_deployment(), b1_run_with(clean)),
{
    reveal(completion_reports_truthful);
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    lemma_b1_run_submission_fields(clean);
    lemma_b1_run_with(clean);
    assert forall|dev: DeviceId, n: int, n2: int, e: EventRef, x: DeviceId, i: int, i2: int|
     #[trigger]
        knew_done(r, dev, n, e, x) && !is_host(d.devices, x) && (x == dev || complete(
            d,
            r,
            r.sid,
            done_at(r, dev, n),
            e,
        )) && 0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && op_ref(
            #[trigger] r.trace.ops[i],
        ) == e && n <= n2 && #[trigger] logged(r.logs, dev, n2, op_ref(r.trace.ops[i2])) implies i
        < i2 && !r.trace.ops[i].unfinished.contains(x) by {
        lemma_b1_done_before(clean, dev, n, e, x, i, i2, n2);
    }
    assert forall|dev: DeviceId, n: int, e: EventRef, x: DeviceId| #[trigger]
        knew_done(r, dev, n, e, x) && !is_host(d.devices, x) implies exists|i: int|
        0 <= i < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i]) == e
            && !r.trace.ops[i].unfinished.contains(x) by {
        lemma_b1_done_ran(clean, dev, n, e, x);
    }
}

/// The device's own order between trace ops: a stream wait joins an earlier op to a later one
/// (there are no replays and no device waits), and every op finished.
pub proof fn lemma_b1_device_order_pairs(clean: bool)
    ensures
        ({
            let d = b1_deployment();
            let r = b1_run_with(clean);
            forall|i: int, i2: int, d1: DeviceId, d2: DeviceId|
                0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && !is_host(d.devices, d1)
                    && !is_host(d.devices, d2) && #[trigger] device_order_wait(
                    r.logs,
                    (op_ref(r.trace.ops[i]), d1),
                    (op_ref(r.trace.ops[i2]), d2),
                ) ==> i < i2 && !r.trace.ops[i].unfinished.contains(d1)
        }),
{
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    lemma_b1_run_submission_fields(clean);
    lemma_b1_run_with(clean);
    let logs = r.logs;
    assert forall|i: int, i2: int, d1: DeviceId, d2: DeviceId|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && !is_host(d.devices, d1)
            && !is_host(d.devices, d2) && #[trigger] device_order_wait(
            logs,
            (op_ref(r.trace.ops[i]), d1),
            (op_ref(r.trace.ops[i2]), d2),
        ) implies i < i2 && !r.trace.ops[i].unfinished.contains(d1) by {
        let (a, b) = (op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2]));
        lemma_b1_op_event(clean, i as nat);
        if stream_wait(logs, (a, d1), (b, d2)) {
            reveal(stream_wait);
            let (n1, n2) = choose|n1: int, n2: int|
                n1 < n2 && #[trigger] logged(logs, d1, n1, a) && #[trigger] logged(logs, d1, n2, b)
                    && entry_stream(logs[d1][n1]) == entry_stream(logs[d1][n2]);
            lemma_b1_entries_order(clean, d1, n1, n2, a, b);
            lemma_b1_op_entry(clean, d1, n1, a);
            lemma_b1_op_entry(clean, d1, n2, b);
            lemma_b1_idx(clean, i, (n1 / 5) as nat);
            lemma_b1_idx(clean, i2, (n2 / 5) as nat);
        } else if captured_wait(logs, (a, d1), (b, d2)) {
            reveal(captured_wait);
            let n = choose|n: int| #[trigger]
                logged(logs, d1, n, a) && logged(logs, d1, n, b) && entry_edges(
                    logs[d1][n],
                ).contains((a, b));
            lemma_b1_op_entry(clean, d1, n, a);
            lemma_b1_entry_num(clean, d1, n);
        } else {
            reveal(device_wait);
            let n = choose|n: int| #[trigger]
                logged(logs, d2, n, b) && entry_waits(logs[d2][n]).contains(Wait::Device(a, d1));
            lemma_b1_op_entry(clean, d2, n, b);
            lemma_b1_entry_num(clean, d2, n);
        }
    }
}

/// Every part an op waits on through the device ran before it, finished (`device_waits_ran`): the
/// run is complete and meets the submission rules.
pub proof fn lemma_b1_device_waits_ran(clean: bool)
    ensures
        device_waits_ran(b1_deployment(), b1_run_with(clean)),
{
    lemma_b1_device_order_pairs(clean);
    crate::log_calls::lemma_b1_records_complete(clean);
    crate::log_calls::lemma_b1_submission_prefix_rules(clean);
    lemma_device_waits_ran_complete(b1_deployment(), b1_run_with(clean));
}

/// The device's own order (`device_respects_waits`): the order of pairs, and the parts waited on
/// ran.
pub proof fn lemma_b1_device_orders_ok(clean: bool)
    ensures
        device_respects_waits(b1_deployment(), b1_run_with(clean)),
{
    lemma_b1_device_order_pairs(clean);
    lemma_b1_device_waits_ran(clean);
}

// ---------------------------------------------------------------- Part paths
/// For trace ops `j < i` and a participant `y` of op `i`, a part path from any part of op `j` to
/// `(i, y)`: one wait.
pub proof fn lemma_b1_part_path(clean: bool, j: nat, i: nat, x: DeviceId, y: DeviceId)
    requires
        j < i < b1_n_device_trace(),
        b1_on(i, y),
    ensures
        part_path(b1_logs(clean), (b1_ref(j), x), (b1_ref(i), y)),
{
    let logs = b1_logs(clean);
    lemma_b1_saw_wait(clean, j, i, x, y);
    let path: Seq<Part> = seq![(b1_ref(j), x), (b1_ref(i), y)];
    assert(path.len() == 2 && path[0] == (b1_ref(j), x) && path.last() == (b1_ref(i), y));
    assert(part_link(logs, path, 0));
    assert(forall|k: int| 0 <= k < path.len() - 1 ==> #[trigger] part_link(logs, path, k));
}

/// A participant of an occurrence logged in the run is a participant of its trace op.
pub proof fn lemma_b1_parts_on(clean: bool, i: nat, x: DeviceId)
    requires
        i < b1_n_device_trace(),
        parts(b1_deployment(), b1_run_with(clean), b1_ref(i)).contains(x),
    ensures
        b1_on(i, x),
{
    lemma_b1_op_event(clean, i);
}

/// A trace op on a communicator is the decode plan's unit 11, the all-reduce: every other event has
/// one launch, which names none.
proof fn lemma_b1_collective_unit(i: nat)
    requires
        i < b1_n_device_trace(),
        b1_ev_of(i).launches[0].comm is Some,
    ensures
        b1_plan_idx(b1_ref(i).step) == 2,
        b1_ref(i).unit == 11,
{
    let e = b1_ref(i);
    crate::run_with::lemma_b1_sidx_inv(i);
    lemma_b1_ev_at_index(e.step, b1_st(i));
    lemma_b1_events_len(e.step, e.unit);
    lemma_b1_unit_contract(e.step, e.unit);
    let c = if e.step == 0 {
        0
    } else if e.step == 1 {
        b1_prefill_contract(e.unit).0
    } else {
        b1_decode_contract(e.unit).0
    };
    crate::slots::lemma_b1_event_launches(c, e.local as int);
    reveal(event_launches_ok);
    if b1_ev_of(i).launches.len() == 1 {
        assert(!launches_span_devices(b1_ev_of(i))) by {
            reveal(launches_span_devices);
        }
    }
    assert(c == 11);
}

/// The entry of a part of the run: every part is logged.
proof fn lemma_b1_part_at(clean: bool, e: EventRef, y: DeviceId) -> (n: int)
    requires
        is_event(b1_deployment(), b1_run_with(clean), e),
        parts(b1_deployment(), b1_run_with(clean), e).contains(y),
    ensures
        logged(b1_logs(clean), y, n, e),
        part_logged(b1_logs(clean), (e, y)),
{
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    lemma_b1_run_submission_fields(clean);
    crate::log_calls::lemma_b1_records_complete(clean);
    lemma_invocations_complete(d, r, r.invocations.len() - 1);
    let (k, u, j) = (e.step as int, e.unit as int, e.local as int);
    assert(e == (EventRef { step: k as nat, unit: u as nat, local: j as nat }));
    assert(parts(d, r, EventRef { step: k as nat, unit: u as nat, local: j as nat }).contains(y));
    let n = choose|n: int| #[trigger] logged(r.logs, y, n, e);
    let p: Part = (e, y);
    assert(logged(r.logs, p.1, n, p.0));
    reveal(part_logged);
    n
}

/// Two collectives' parts on one device, the earlier event first: their entries are on the
/// all-reduce unit's one stream.
proof fn lemma_b1_two_collectives(
    clean: bool,
    y: DeviceId,
    e1: EventRef,
    e2: EventRef,
    n1: int,
    n2: int,
)
    requires
        logged(b1_logs(clean), y, n1, e1),
        logged(b1_logs(clean), y, n2, e2),
        comm_of(b1_deployment(), b1_run_with(clean), e1) is Some,
        comm_of(b1_deployment(), b1_run_with(clean), e2) is Some,
        ref_lt(e1, e2),
    ensures
        call_path(b1_logs(clean), (e1, y), (e2, y)),
{
    let logs = b1_logs(clean);
    lemma_b1_op_entry(clean, y, n1, e1);
    lemma_b1_op_entry(clean, y, n2, e2);
    let (i1, i2) = ((n1 / 5) as nat, (n2 / 5) as nat);
    if i2 < i1 {
        lemma_b1_ref_lt(i2, i1);
    }
    assert(i1 < i2);
    lemma_b1_op_event(clean, i1);
    lemma_b1_op_event(clean, i2);
    lemma_b1_collective_unit(i1);
    lemma_b1_collective_unit(i2);
    assert(entry_stream(logs[y][n1]) == entry_stream(logs[y][n2])) by {
        reveal(b1_logs);
        reveal(b1_entry);
    }
    let (a, b): (Part, Part) = ((e1, y), (e2, y));
    assert(logged(logs, a.1, n1, a.0) && logged(logs, b.1, n2, b.0));
    assert(stream_wait(logs, a, b)) by {
        reveal(stream_wait);
    }
    lemma_stream_calls(logs, a, b);
}

/// Every GPU makes its collective calls in one order and skips none: each one's part is logged, on
/// the all-reduce unit's stream.
pub proof fn lemma_b1_comm_ordered(clean: bool)
    ensures
        comm_ordered(b1_deployment(), b1_run_with(clean)),
{
    reveal(comm_ordered);
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    lemma_b1_run_submission_fields(clean);
    assert forall|e1: EventRef, e2: EventRef, y: DeviceId|
        #![trigger parts(d, r, e1).contains(y), parts(d, r, e2).contains(y)]
        ref_lt(e1, e2) && is_event(d, r, e1) && is_event(d, r, e2) && comm_of(d, r, e1) is Some
            && comm_of(d, r, e1) == comm_of(d, r, e2) && parts(d, r, e1).contains(y) && parts(
            d,
            r,
            e2,
        ).contains(y) && !is_host(d.devices, y) && part_logged(r.logs, (e2, y)) implies part_logged(
        r.logs,
        (e1, y),
    ) && call_path(r.logs, (e1, y), (e2, y)) by {
        let n1 = lemma_b1_part_at(clean, e1, y);
        let n2 = lemma_b1_part_at(clean, e2, y);
        lemma_b1_two_collectives(clean, y, e1, e2, n1, n2);
    }
}

// ---------------------------------------------------------------- The waits cover happens-before
/// A direct happens-before edge between two trace ops runs forward.
proof fn lemma_b1_edge_forward(clean: bool, i: int, i2: int)
    requires
        0 <= i < b1_n_device_trace(),
        0 <= i2 < b1_n_device_trace(),
        hb_edge(
            b1_deployment(),
            run_fences(b1_run_with(clean)),
            b1_run_with(clean).trace.ops[i],
            b1_run_with(clean).trace.ops[i2],
        ),
    ensures
        i < i2,
{
    lemma_b1_op_event(clean, i as nat);
    lemma_b1_op_event(clean, i2 as nat);
    lemma_b1_rw_hb_pair(clean, i as nat, i2 as nat);
}

/// Every plan edge is a fence: every event has a trace op, and the fences are every earlier event
/// before every later one.
pub proof fn lemma_b1_plan_edges(clean: bool)
    ensures
        plan_edges_logged(b1_deployment(), b1_run_with(clean)),
{
    reveal(plan_edges_logged);
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    lemma_b1_run_fences(clean);
    lemma_b1_run_with(clean);
    crate::log_calls::lemma_b1_records_complete(clean);
    assert forall|e1: EventRef, e2: EventRef| #[trigger]
        plan_edge(d, r, e1, e2) && fully_logged(d, r, e2) implies fence_chain(
        run_fences(r),
        e1,
        e2,
    ) by {
        let i = lemma_b1_event_at(clean, e1);
        let i2 = lemma_b1_event_at(clean, e2);
        assert(hb_edge(d, run_fences(r), r.trace.ops[i as int], r.trace.ops[i2 as int]));
        lemma_b1_edge_forward(clean, i as int, i2 as int);
        assert(b1_order().contains((b1_ref(i), b1_ref(i2)))) by {
            reveal(b1_order);
        }
        lemma_fence_chain_one(run_fences(r), e1, e2);
    }
}

/// The trace op of an event.
proof fn lemma_b1_event_at(clean: bool, e: EventRef) -> (i: nat)
    requires
        is_event(b1_deployment(), b1_run_with(clean), e),
    ensures
        i < b1_n_device_trace(),
        b1_ref(i) == e,
        op_ref(b1_run_with(clean).trace.ops[i as int]) == e,
        b1_run_with(clean).trace.ops[i as int].plan == b1_run_with(
            clean,
        ).invocations[e.step as int].plan,
{
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    crate::log_calls::lemma_b1_records_complete(clean);
    lemma_b1_op_event(clean, 0);
    lemma_event_op(d, r, r.invocations.len() - 1, e.step as int, e.unit as int, e.local as int);
    let i = choose|i: int|
        0 <= i < r.trace.ops.len() && #[trigger] r.trace.ops[i].step == e.step
            && r.trace.ops[i].unit == e.unit && r.trace.ops[i].local == e.local;
    lemma_b1_op_event(clean, i as nat);
    i as nat
}

/// Every pair happens-before orders has a part path between any parts of the two (one wait).
pub proof fn lemma_b1_parts_waited(clean: bool)
    ensures
        ordered_parts_have_waits(b1_deployment(), b1_run_with(clean)),
{
    reveal(ordered_parts_have_waits);
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    lemma_b1_run_submission_fields(clean);
    lemma_b1_run_with(clean);
    lemma_b1_run_fences(clean);
    lemma_b1_plans_forward();
    lemma_b1_rw_ops_ok(clean);
    assert(submitted_waits(r.logs) == run_fences(r)) by {
        reveal(run_fences);
    }
    assert forall|i: int, i2: int, d1: DeviceId, d2: DeviceId|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && #[trigger] hb(
            d,
            submitted_waits(r.logs),
            r.trace,
            i,
            i2,
        ) && parts(d, r, op_ref(r.trace.ops[i])).contains(d1) && parts(
            d,
            r,
            op_ref(r.trace.ops[i2]),
        ).contains(d2) && part_logged(r.logs, (op_ref(r.trace.ops[i]), d1)) && part_logged(
            r.logs,
            (op_ref(r.trace.ops[i2]), d2),
        ) && #[trigger] order_meet(
            d,
            r,
            (op_ref(r.trace.ops[i]), d1),
            (op_ref(r.trace.ops[i2]), d2),
        ) implies part_path(
        r.logs,
        (op_ref(r.trace.ops[i]), d1),
        (op_ref(r.trace.ops[i2]), d2),
    ) by {
        lemma_hb_submission(d, r, i, i2);
        lemma_b1_op_event(clean, i as nat);
        lemma_b1_op_event(clean, i2 as nat);
        lemma_b1_ref_order(i as nat, i2 as nat);
        lemma_b1_parts_on(clean, i2 as nat, d2);
        lemma_b1_part_path(clean, i as nat, i2 as nat, d1, d2);
    }
}

/// The runner's ordering duty.
pub proof fn lemma_b1_waits_cover_hb(clean: bool)
    ensures
        waits_cover_hb(b1_deployment(), b1_run_with(clean)),
{
    lemma_b1_plan_edges(clean);
    lemma_b1_parts_waited(clean);
}

} // verus!
