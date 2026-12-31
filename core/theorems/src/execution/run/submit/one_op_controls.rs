//! **Runs that `device_trace_logged`'s third clause must not speak of**: in each, two ops of the
//! trace carry one name, and exactly one of the clause's six conditions refuses the run
//! (`seal_physical` in the last two). The others are proved of the run or assumed (`seal_physical`,
//! `host_buffers_have_one_use` and `submitted_launches_ok` speak of the whole deployment, which the
//! runs leave open).
#[cfg(verus_keep_ghost)]
use crate::execution::run::submit::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::submit::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::{
    host_buffer_users, host_buffers_have_one_use, names_host_buffer,
};
use vstd::prelude::*;

verus! {

/// The logs hold no occurrence but `e`, which is no collective: no call to put in order.
proof fn lemma_no_collective(d: Deployment, r: Run, e: EventRef)
    requires
        forall|x: DeviceId, n: int, e2: EventRef| #[trigger] logged(r.logs, x, n, e2) ==> e2 == e,
        comm_of(d, r, e) is None,
    ensures
        comm_ordered(d, r),
{
    reveal(comm_ordered);
    reveal(part_logged);
}

/// Control of `device_trace_logged`'s third clause: GPUs `x` and `y` each log a kernel of their own
/// (no communicator) under one name `e`, and each runs it. Two ops are named `e`, while no log
/// holds `e` twice, no graph is replayed, no call is skipped and the plans may be sealed. Only
/// `submitted_launches_ok`, with the sealed plans, refuses the run: a sealed event with launches on
/// both GPUs names a communicator.
proof fn lemma_two_gpus_one_name(
    d: Deployment,
    r: Run,
    e: EventRef,
    x: DeviceId,
    y: DeviceId,
    i: int,
    i2: int,
)
    requires
        seal_physical(d),
        host_buffers_have_one_use(d),
        0 <= i < i2 < r.trace.ops.len() && op_ref(r.trace.ops[i]) == e && op_ref(r.trace.ops[i2])
            == e,
        x != y,
        r.logs.dom() == ISet::empty().insert(x).insert(y),
        r.logs[x].len() == 1 && r.logs[x][0] is Op && r.logs[x][0]->Op_at == e,
        r.logs[y].len() == 1 && r.logs[y][0] is Op && r.logs[y][0]->Op_at == e,
        forall|l: int|
            0 <= l < event_of(d, r, e).launches.len() ==> (#[trigger] event_of(
                d,
                r,
                e,
            ).launches[l]).comm is None,
    ensures
        submissions_at_most_once(r),
        replays_match(d, r),
        comm_ordered(d, r),
        !ops_name_events(r),
        !submitted_launches_ok(d, r),
{
    assert(!ops_name_events(r)) by {
        reveal(ops_name_events);
        assert(r.trace.ops[i].step == r.trace.ops[i2].step);
    }
    assert(comm_ordered(d, r)) by {
        reveal(entry_has);
        lemma_no_collective(d, r, e);
    }
    assert(submissions_at_most_once(r)) by {
        reveal(submissions_at_most_once);
    }
    assert(replays_match(d, r)) by {
        reveal(replays_match);
        reveal(replay_ok);
    }
    if submitted_launches_ok(d, r) {
        let ev = event_of(d, r, e);
        assert(r.logs[x][0] is Op && r.logs[y][0] is Op);
        assert(is_event(d, r, e) && parts(d, r, e).contains(x) && parts(d, r, e).contains(y));
        let l = choose|l: int|
            0 <= l < ev.launches.len() && (#[trigger] ev.launches[l]).device == x;
        let l2 = choose|l: int|
            0 <= l < ev.launches.len() && (#[trigger] ev.launches[l]).device == y;
        assert(launches_span_devices(ev)) by {
            reveal(launches_span_devices);
            assert(ev.launches[l].device != ev.launches[l2].device);
        }
        let q = r.invocations[e.step as int].plan as int;
        assert(contract_of(d, q as nat, e.unit as int).events[e.local as int] == ev);
        assert(event_launches_ok(d.devices, d.plans[q].frame, ev));
        reveal(event_launches_ok);
        assert(ev.launches[0].comm is Some);
    }
}

/// Control of `device_trace_logged`'s third clause: GPU `x` replays a graph of two nodes, and its
/// entry lists launch 0 of `e` for both. Two ops are named `e`, while no log holds `e` in two
/// entries, the graph has one node for each listed launch, no call is skipped and the plans may be
/// sealed. Only `submitted_launches_ok` refuses the run: a replay lists its launches in strict
/// order.
proof fn lemma_replay_one_name_twice(
    d: Deployment,
    r: Run,
    e: EventRef,
    x: DeviceId,
    s: Sent,
    i: int,
    i2: int,
)
    requires
        seal_physical(d),
        host_buffers_have_one_use(d),
        comm_of(d, r, e) is None,
        0 <= i < i2 < r.trace.ops.len() && op_ref(r.trace.ops[i]) == e && op_ref(r.trace.ops[i2])
            == e,
        r.logs.dom() == ISet::empty().insert(x),
        r.logs[x].len() == 1,
        r.logs[x][0] matches Submission::Replay { launches, graph, node_of, edges, .. } && launches
            == seq![(e, 0nat), (e, 0nat)] && node_of == seq![0nat, 1nat] && edges == ISet::<
            (EventRef, EventRef),
        >::empty() && r.captured.contains_key((x, graph)) && r.captured[(x, graph)] == (
        RecordedGraph {
            nodes: seq![s, s],
            edges: ISet::empty().insert((0nat, 1nat)),
            library: ISet::empty(),
        }),
        sent_matches(d, r, e, 0, s),
    ensures
        submissions_at_most_once(r),
        replays_match(d, r),
        comm_ordered(d, r),
        !ops_name_events(r),
        !submitted_launches_ok(d, r),
{
    assert(!ops_name_events(r)) by {
        reveal(ops_name_events);
        assert(r.trace.ops[i].step == r.trace.ops[i2].step);
    }
    assert(comm_ordered(d, r)) by {
        reveal(entry_has);
        lemma_no_collective(d, r, e);
    }
    let entry = r.logs[x][0];
    assert(submissions_at_most_once(r)) by {
        reveal(submissions_at_most_once);
    }
    assert(replays_match(d, r)) by {
        reveal(replays_match);
        reveal(replay_ok);
        let c = r.captured[(x, entry->Replay_graph)];
        assert(node_before(c, 0, 1)) by {
            reveal(node_before);
            let path = seq![0nat, 1nat];
            assert(node_link(c, path, 0));
            assert(path.len() == 2 && path[0] == 0 && path.last() == 1);
        }
        reveal(nothing_beside_a_collective);
        reveal(library_calls_in_line);
    }
    if submitted_launches_ok(d, r) {
        let at = entry->Replay_launches;
        assert(at[0] == (e, 0nat) && at[1] == (e, 0nat));
        assert(ref_lt(at[0].0, at[1].0) || (at[0].0 == at[1].0 && at[0].1 < at[1].1));
    }
}

/// Control of `device_trace_logged`'s third clause: event `e` has a launch on each of the hosts `x`
/// and `y`, which log their parts and run them one apart from the other: host work is a call of our
/// own code, and no library joins two of them. Two ops are named `e`, while every rule on the logs
/// holds and the plans may be sealed: the seal asks an event on several devices for a communicator,
/// not that no device is a host. Only `host_buffers_have_one_use` refuses the run.
proof fn lemma_two_hosts_one_name(
    d: Deployment,
    r: Run,
    e: EventRef,
    x: DeviceId,
    y: DeviceId,
    i: int,
    i2: int,
)
    requires
        seal_physical(d),
        submitted_launches_ok(d, r),
        0 <= i < i2 < r.trace.ops.len() && op_ref(r.trace.ops[i]) == e && op_ref(r.trace.ops[i2])
            == e,
        x != y && is_host(d.devices, x) && is_host(d.devices, y),
        r.logs.dom() == ISet::empty().insert(x).insert(y),
        r.logs[x].len() == 1 && r.logs[x][0] is Op && r.logs[x][0]->Op_at == e,
        r.logs[y].len() == 1 && r.logs[y][0] is Op && r.logs[y][0]->Op_at == e,
    ensures
        submissions_at_most_once(r),
        replays_match(d, r),
        comm_ordered(d, r),
        !ops_name_events(r),
        !host_buffers_have_one_use(d),
{
    assert(!ops_name_events(r)) by {
        reveal(ops_name_events);
        assert(r.trace.ops[i].step == r.trace.ops[i2].step);
    }
    assert(comm_ordered(d, r)) by {
        // Both logs are hosts', and the rule speaks of GPUs.
        reveal(comm_ordered);
        reveal(part_logged);
    }
    assert(submissions_at_most_once(r)) by {
        reveal(submissions_at_most_once);
    }
    assert(replays_match(d, r)) by {
        reveal(replays_match);
        reveal(replay_ok);
    }
    let ev = event_of(d, r, e);
    assert(r.logs[x][0] is Op && r.logs[y][0] is Op);
    assert(is_event(d, r, e) && parts(d, r, e).contains(x) && parts(d, r, e).contains(y));
    let l = choose|l: int| 0 <= l < ev.launches.len() && (#[trigger] ev.launches[l]).device == x;
    let l2 = choose|l: int| 0 <= l < ev.launches.len() && (#[trigger] ev.launches[l]).device == y;
    assert(launches_span_devices(ev)) by {
        reveal(launches_span_devices);
        assert(ev.launches[l].device != ev.launches[l2].device);
    }
    let q = r.invocations[e.step as int].plan as int;
    let (u, j) = (e.unit as int, e.local as int);
    let f = d.plans[q].frame;
    assert(contract_of(d, q as nat, u).events[j] == ev);
    assert(event_on_devices(f, ev) && event_launches_ok(d.devices, f, ev));
    assert(reads_and_writes_on(f, ev, ev.launches[l].device)) by {
        reveal(event_launches_ok);
    }
    reveal(reads_and_writes_on);
    let (v, b) = choose|v: int, b: BufferId|
        0 <= v < ev.reads.len() && #[trigger] view_touches(ev.reads[v], b) && buffer_device(f, b)
            == x;
    assert(event_touches(ev, b));
    assert(names_host_buffer(d, q as nat, u, j, b)) by {
        reveal(names_host_buffer);
    }
    if host_buffers_have_one_use(d) {
        reveal(host_buffers_have_one_use);
        reveal(host_buffer_users);
        assert(host_buffer_users(d, q as nat, b));
        assert(ev.launches.len() == 1);
    }
}

/// The log of device `x` is two calls, of `e` and then of `f`, on one stream.
spec fn two_calls(r: Run, x: DeviceId, e: EventRef, f: EventRef) -> bool {
    &&& r.logs.contains_key(x) && r.logs[x].len() == 2
    &&& r.logs[x][0] is Op && r.logs[x][0]->Op_at == e
    &&& r.logs[x][1] is Op && r.logs[x][1]->Op_at == f
    &&& r.logs[x][0]->Op_stream == r.logs[x][1]->Op_stream
}

/// Two GPUs `x` and `y`, their logs of two calls each, and three collectives `e1`, `e2`, `e3` of
/// one communicator, in this order, with a part on each GPU.
spec fn two_gpus_calls(
    d: Deployment,
    r: Run,
    x: DeviceId,
    y: DeviceId,
    es: (EventRef, EventRef, EventRef),
) -> bool {
    &&& x != y && !is_host(d.devices, x) && !is_host(d.devices, y)
    &&& r.logs.dom() == ISet::empty().insert(x).insert(y)
    &&& ref_lt(es.0, es.1) && ref_lt(es.1, es.2)
    &&& forall|e: EventRef|
        e == es.0 || e == es.1 || e == es.2 ==> #[trigger] is_event(d, r, e) && comm_of(
            d,
            r,
            e,
        ) is Some && comm_of(d, r, e) == comm_of(d, r, es.0) && parts(d, r, e).contains(x) && parts(
            d,
            r,
            e,
        ).contains(y)
}

/// A log of two calls holds the parts of these two events and no other.
proof fn lemma_calls_are(r: Run, x: DeviceId, e: EventRef, f: EventRef)
    requires
        two_calls(r, x, e, f),
    ensures
        forall|g: EventRef| #[trigger] part_logged(r.logs, (g, x)) <==> g == e || g == f,
{
    reveal(part_logged);
    reveal(entry_has);
    let (a, b) = ((e, x), (f, x));
    assert(logged(r.logs, a.1, 0, a.0) && logged(r.logs, b.1, 1, b.0));
}

/// Nothing comes after the last call of a log of two calls in the device's own order.
proof fn lemma_last_call(r: Run, y: DeviceId, e: EventRef, f: EventRef, b: Part)
    requires
        two_calls(r, y, e, f),
        e != f,
    ensures
        !call_path(r.logs, (f, y), b),
{
    if call_path(r.logs, (f, y), b) {
        reveal(call_path);
        let path = choose|path: Seq<Part>|
            #![trigger path.len(), path[0]]
            path.len() >= 2 && path[0] == (f, y) && path.last() == b && forall|k: int|
                0 <= k < path.len() - 1 ==> #[trigger] call_link(r.logs, path, k);
        assert(call_link(r.logs, path, 0));
        reveal(entry_has);
        assert(!stream_wait(r.logs, path[0], path[1])) by {
            reveal(stream_wait);
        }
        assert(!captured_wait(r.logs, path[0], path[1])) by {
            reveal(captured_wait);
        }
    }
}

/// Control of `device_trace_logged`'s third clause: GPU `x` makes its calls for `e1` and `e2`, GPU
/// `y` for `e2` and `e3`. The library joins the first calls, of `e1` and `e2`, and the second ones,
/// of `e2` and `e3`: two ops hold a part of `e2`, which may name both. Every other condition of the
/// clause may hold. Only `comm_ordered` refuses the run: GPU `y` skipped its call for `e1`.
proof fn lemma_skipped_call(
    d: Deployment,
    r: Run,
    x: DeviceId,
    y: DeviceId,
    es: (EventRef, EventRef, EventRef),
    i: int,
    i2: int,
)
    requires
        seal_physical(d),
        host_buffers_have_one_use(d),
        submitted_launches_ok(d, r),
        two_gpus_calls(d, r, x, y, es),
        two_calls(r, x, es.0, es.1),
        two_calls(r, y, es.1, es.2),
        0 <= i < i2 < r.trace.ops.len() && op_ref(r.trace.ops[i]) == es.1 && op_ref(r.trace.ops[i2])
            == es.1,
    ensures
        submissions_at_most_once(r),
        replays_match(d, r),
        !ops_name_events(r),
        !comm_ordered(d, r),
{
    let (e1, e2) = (es.0, es.1);
    assert(!ops_name_events(r)) by {
        reveal(ops_name_events);
        assert(r.trace.ops[i].step == r.trace.ops[i2].step);
    }
    lemma_calls_once(d, r, x, y);
    lemma_calls_are(r, y, e2, es.2);
    assert(is_event(d, r, e1) && is_event(d, r, e2));
    assert(part_logged(r.logs, (e2, y)) && !part_logged(r.logs, (e1, y)));
    reveal(comm_ordered);
    assert(parts(d, r, e1).contains(y) && parts(d, r, e2).contains(y));
}

/// Control of `device_trace_logged`'s third clause: GPU `x` makes its calls for `e1` and `e2`, GPU
/// `y` for `e2` and then `e1`, and its entry for `e2` names a wait on `e1` that nothing backs. The
/// library joins the first calls, of `e1` and `e2`, and the second ones: each event has a part in
/// two ops. Every other condition of the clause may hold. Only `comm_ordered` refuses the run: no
/// order of GPU `y` itself puts `e1` first, and a named wait is none.
proof fn lemma_swapped_calls(
    d: Deployment,
    r: Run,
    x: DeviceId,
    y: DeviceId,
    es: (EventRef, EventRef, EventRef),
    i: int,
    i2: int,
)
    requires
        seal_physical(d),
        host_buffers_have_one_use(d),
        submitted_launches_ok(d, r),
        two_gpus_calls(d, r, x, y, es),
        two_calls(r, x, es.0, es.1),
        two_calls(r, y, es.1, es.0),
        entry_waits(r.logs[y][0]).contains(Wait::HostObserved(es.0, y)),
        0 <= i < i2 < r.trace.ops.len() && op_ref(r.trace.ops[i]) == es.1 && op_ref(r.trace.ops[i2])
            == es.1,
    ensures
        submissions_at_most_once(r),
        replays_match(d, r),
        !ops_name_events(r),
        !comm_ordered(d, r),
{
    let (e1, e2) = (es.0, es.1);
    assert(!ops_name_events(r)) by {
        reveal(ops_name_events);
        assert(r.trace.ops[i].step == r.trace.ops[i2].step);
    }
    lemma_calls_once(d, r, x, y);
    let b = (e2, y);
    lemma_calls_are(r, y, e2, e1);
    lemma_last_call(r, y, e2, e1, b);
    assert(is_event(d, r, e1) && is_event(d, r, e2));
    assert(part_logged(r.logs, b));
    reveal(comm_ordered);
    assert(parts(d, r, e1).contains(y) && parts(d, r, e2).contains(y));
}

/// Two collectives `e1` and `e2` of one communicator, `e1` first, and no other event of the run on
/// it. Every log holds the call for `e1` and then that for `e2` on one stream, or, on a device that
/// takes no part in `e1`, that for `e2` alone.
spec fn both_called(d: Deployment, r: Run, e1: EventRef, e2: EventRef) -> bool {
    &&& ref_lt(e1, e2) && is_event(d, r, e1) && is_event(d, r, e2) && comm_of(d, r, e1) is Some
        && comm_of(d, r, e1) == comm_of(d, r, e2)
    &&& forall|e: EventRef| #[trigger]
        is_event(d, r, e) && comm_of(d, r, e) == comm_of(d, r, e1) ==> e == e1 || e == e2
    &&& forall|x: DeviceId| #[trigger]
        r.logs.contains_key(x) ==> two_calls(r, x, e1, e2) || lone_call(r, x, e2) && !parts(
            d,
            r,
            e1,
        ).contains(x)
}

/// The log of device `x` is one call, of `e`.
spec fn lone_call(r: Run, x: DeviceId, e: EventRef) -> bool {
    r.logs[x].len() == 1 && r.logs[x][0] is Op && r.logs[x][0]->Op_at == e
}

/// Such logs keep every rule on the logs: no GPU skips a call or makes two in the other order.
proof fn lemma_both_called(d: Deployment, r: Run, e1: EventRef, e2: EventRef)
    requires
        both_called(d, r, e1, e2),
    ensures
        submissions_at_most_once(r),
        replays_match(d, r),
        comm_ordered(d, r),
{
    reveal(entry_has);
    assert(submissions_at_most_once(r)) by {
        reveal(submissions_at_most_once);
    }
    assert(replays_match(d, r)) by {
        reveal(replays_match);
        reveal(replay_ok);
    }
    assert forall|f1: EventRef, f2: EventRef, y: DeviceId|
        #![trigger parts(d, r, f1).contains(y), parts(d, r, f2).contains(y)]
        ref_lt(f1, f2) && is_event(d, r, f1) && is_event(d, r, f2) && comm_of(d, r, f1) is Some
            && comm_of(d, r, f1) == comm_of(d, r, f2) && parts(d, r, f1).contains(y) && parts(
            d,
            r,
            f2,
        ).contains(y) && !is_host(d.devices, y) && part_logged(r.logs, (f2, y)) implies part_logged(
        r.logs,
        (f1, y),
    ) && call_path(r.logs, (f1, y), (f2, y)) by {
        reveal(part_logged);
        let n = choose|n: int| #[trigger] logged(r.logs, y, n, f2);
        assert(r.logs.contains_key(y) && r.logs[y][n]->Op_at == f2);
        assert(f2 == e1 || f2 == e2);
        assert(f1 == e1 && f2 == e2);
        assert(two_calls(r, y, e1, e2));
        let (a, b) = ((e1, y), (e2, y));
        assert(logged(r.logs, a.1, 0, a.0) && logged(r.logs, b.1, 1, b.0));
        assert(stream_wait(r.logs, a, b)) by {
            reveal(stream_wait);
            assert(entry_stream(r.logs[a.1][0]) == entry_stream(r.logs[a.1][1]));
        }
        lemma_stream_calls(r.logs, a, b);
    }
    reveal(comm_ordered);
}

/// Control of `device_trace_logged`'s third clause, with plans that are not sealed: `e1` has two
/// launches on GPU `x` and one on GPU `y`, and `e2` one on each. Both GPUs call for `e1` and then
/// for `e2`. The library joins the second call of `x`, still of `e1`, with the second of `y`, of
/// `e2`: two ops hold a part of `e1`, which may name both. Every rule on the logs holds, and every
/// other condition of the clause may hold. Only the seal refuses the run, by
/// `collectives_call_every_device`.
proof fn lemma_two_launches_one_gpu(
    d: Deployment,
    r: Run,
    x: DeviceId,
    e1: EventRef,
    e2: EventRef,
    i: int,
    i2: int,
)
    requires
        host_buffers_have_one_use(d),
        submitted_launches_ok(d, r),
        both_called(d, r, e1, e2),
        event_of(d, r, e1).launches.len() == 3 && event_of(d, r, e1).launches[0].device == x
            && event_of(d, r, e1).launches[1].device == x,
        0 <= i < i2 < r.trace.ops.len() && op_ref(r.trace.ops[i]) == e1 && op_ref(r.trace.ops[i2])
            == e1,
    ensures
        submissions_at_most_once(r),
        replays_match(d, r),
        comm_ordered(d, r),
        !ops_name_events(r),
        !collectives_call_every_device(d) && !seal_physical(d),
{
    lemma_both_called(d, r, e1, e2);
    assert(!ops_name_events(r)) by {
        reveal(ops_name_events);
        assert(r.trace.ops[i].step == r.trace.ops[i2].step);
    }
    if collectives_call_every_device(d) {
        reveal(collectives_call_every_device);
        assert(plan_event(d, r.invocations[e1.step as int].plan, e1.unit as int, e1.local as int));
        assert(one_launch_each(event_of(d, r, e1)));
        reveal(one_launch_each);
        assert(event_of(d, r, e1).launches[0].device != event_of(d, r, e1).launches[1].device);
    }
}

/// Control of `device_trace_logged`'s third clause, with plans that are not sealed: `e1` and `e2`
/// name one communicator, and GPU `y` takes part in `e2` alone. The other GPUs call for `e1` and
/// then for `e2`, and `y` for `e2`. The library joins the first calls, of `e1` on the others and of
/// `e2` on `y`, and then the second ones: two ops hold a part of `e2`, which may name both. Every
/// rule on the logs holds, and every other condition of the clause may hold. Only the seal refuses
/// the run, by `collectives_call_every_device`.
proof fn lemma_other_gpus(
    d: Deployment,
    r: Run,
    y: DeviceId,
    e1: EventRef,
    e2: EventRef,
    i: int,
    i2: int,
)
    requires
        host_buffers_have_one_use(d),
        submitted_launches_ok(d, r),
        both_called(d, r, e1, e2),
        parts(d, r, e2).contains(y) && !parts(d, r, e1).contains(y),
        0 <= i < i2 < r.trace.ops.len() && op_ref(r.trace.ops[i]) == e2 && op_ref(r.trace.ops[i2])
            == e2,
    ensures
        submissions_at_most_once(r),
        replays_match(d, r),
        comm_ordered(d, r),
        !ops_name_events(r),
        !collectives_call_every_device(d) && !seal_physical(d),
{
    lemma_both_called(d, r, e1, e2);
    assert(!ops_name_events(r)) by {
        reveal(ops_name_events);
        assert(r.trace.ops[i].step == r.trace.ops[i2].step);
    }
    if collectives_call_every_device(d) {
        reveal(collectives_call_every_device);
        assert(plan_event(d, r.invocations[e1.step as int].plan, e1.unit as int, e1.local as int));
        assert(plan_event(d, r.invocations[e2.step as int].plan, e2.unit as int, e2.local as int));
        assert(same_devices(event_of(d, r, e1), event_of(d, r, e2)));
        reveal(same_devices);
        assert(launched_on(event_of(d, r, e2), y) && !launched_on(event_of(d, r, e1), y));
    }
}

/// Two logs of calls, each of two events: no event is twice in a log, and no graph is replayed.
proof fn lemma_calls_once(d: Deployment, r: Run, x: DeviceId, y: DeviceId)
    requires
        r.logs.dom() == ISet::empty().insert(x).insert(y),
        exists|e: EventRef, f: EventRef| e != f && #[trigger] two_calls(r, x, e, f),
        exists|e: EventRef, f: EventRef| e != f && #[trigger] two_calls(r, y, e, f),
    ensures
        submissions_at_most_once(r),
        replays_match(d, r),
{
    reveal(submissions_at_most_once);
    reveal(entry_has);
    reveal(replays_match);
    reveal(replay_ok);
}

} // verus!
