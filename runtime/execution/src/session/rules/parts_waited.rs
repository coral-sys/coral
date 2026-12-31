//! **Parts that happens-before orders and that share memory are joined by waits**, for any number
//! of devices. Happens-before is about whole occurrences. A part path is about the part of an
//! occurrence that one device runs, and it leaves an occurrence from the same part that it entered.
//! For two logged parts that share memory and need an order (`order_meet`) there are four cases.
//!
//! On one queue of one log, the order of the log joins them, if they are in two entries. Inside one
//! graph, happens-before is a chain of steps (`lemma_graph_waited`). A step that stays on the GPU
//! is an edge of the plan, which the graph keeps (`graphs_keep_plan`), or a wait there. One that
//! leaves the GPU leaves at a collective, and the chain comes back at one (`in_graph`); the plan
//! orders those two (`joints_ordered`), so the graph does too.
//!
//! On the two queues of a GPU, every event is one launch (`copy_stream_needs_lone_launches`), so it
//! has one part. Each step of happens-before is then a wait between the two parts, or an edge of
//! the plan that the runner's waits join (`plan_edges_joined`), so the chain of steps is itself a
//! chain of waits.
//!
//! On two logs, in two records, they share no GPU, because the peer of a copy is a host. So they
//! share host bytes, and the waits on the host buffers join them (`host_parts_ordered`).
//!
//! On two logs, in one record, one of them writes a host buffer that overlaps one that the other
//! accesses. So the plan orders the two events (`buffer_writers_ordered`), and the runner's waits
//! join them (`host_writes_waited`).
//!
//! The last two cases join the parts in one direction or the other. Every wait points forward, so
//! that direction is the one of happens-before.
//!
//! In the last case the plan itself has to order the pair, because happens-before orders more than
//! the plan does: through a collective it leads from one GPU's part to another's, and no wait joins
//! those two parts.
//!
//! This file proves a submission rule, so it uses none of the facts that rest on the rules
//! (`device_respects_waits`, `completion_reports_truthful`, `device_ran_logged_calls`,
//! `device_trace_wf_ok`, `device_safe`, `device_ok`).
#[cfg(verus_keep_ghost)]
use super::early_parts::{lemma_lone_event, lemma_touch_gpu, lemma_two_queues_lone};
#[cfg(verus_keep_ghost)]
use super::host_parts::lemma_path_one;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::host_live::{gpu_meet, host_parts_ordered};
#[cfg(verus_keep_ghost)]
use super::order_meet::{lemma_meet_on_host, lemma_order_meet_meets};
#[cfg(verus_keep_ghost)]
use super::same_record::{host_writes_waited, lemma_edge_between, lemma_wait_ends, lemma_write_touched};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::buffer_writers_ordered;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::logs::{
    graphs_keep_plan, lemma_edge_planned, lemma_entry_wait_path, lemma_logged_order,
    lemma_one_log_path, lemma_part_path_join, logs_in_order, plan_edges_joined, saws_list_nothing,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::in_graph::{
    earlier_logged, graphs_launch, graphs_unwatched, lone_parts,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::parts::logs_on_streams;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::two_queues::{
    copy_stream_needs_lone_launches, host_logs_ops, lemma_host_entry_one, lemma_host_owner_queue,
    lemma_joints_planned, lone_launches,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::AtomicEvent;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Addr, BufferId, DeviceId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::{
    copy_peers_host, host_buffers_have_one_use, joints_ordered,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::plan_edges::plan_edge;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::plan_edges::lemma_plan_edge_forward;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

verus! {

/// What the proof reads: the order of the logs, what each log entry holds
/// (`submitted_launches_ok`), the names of the trace ops, the two facts about host bytes, what is
/// known of a GPU with two queues and of the waits, the records' arguments, and static facts of the
/// plans.
spec fn wait_facts(d: Deployment, r: Run) -> bool {
    &&& logs_in_order(r) && fences_forward(r)
    &&& submitted_launches_ok(d, r) && ops_name_events(r) && device_trace_logged(d, r)
    &&& host_parts_ordered(d, r) && host_writes_waited(d, r)
    &&& host_logs_ops(d, r) && copy_stream_needs_lone_launches(d, r)
    &&& waits_named(d, r) && saws_list_nothing(r.logs) && plan_edges_joined(d, r)
    &&& invocations_args_ok(d, r)
    &&& plans_forward(d) && plans_have_contracts(d) && events_touch_own_devices(d)
        && copy_peers_host(d) && host_buffers_have_one_use(d)
    &&& buffer_writers_ordered(d) && joints_ordered(d)
    &&& graphs_keep_plan(d, r) && earlier_logged(d, r) && graphs_launch(d, r) && graphs_unwatched(
        d,
        r,
    )
}

// ---------------------------------------------------------------- Paths go forward
/// A wait between two parts is a fence between their occurrences.
proof fn lemma_wait_fence(r: Run, a: Part, b: Part)
    requires
        waits_for(r.logs, a, b),
    ensures
        run_fences(r).contains((a.0, b.0)),
{
    reveal(run_fences);
    reveal(submitted_waits);
    let p = (a.0, b.0);
    assert(waits_for(r.logs, (p.0, a.1), (p.1, b.1)));
}

/// A chain of fences goes forward in occurrence order.
proof fn lemma_chain_up(r: Run, c: Seq<EventRef>)
    requires
        fences_forward(r),
        c.len() >= 2,
        forall|k: int| 0 <= k < c.len() - 1 ==> #[trigger] run_fences(r).contains((c[k], c[k + 1])),
    ensures
        ref_lt(c[0], c.last()),
    decreases c.len(),
{
    assert(run_fences(r).contains((c[0int], c[0int + 1])));
    if c.len() > 2 {
        let t = c.drop_first();
        assert forall|k: int| 0 <= k < t.len() - 1 implies #[trigger] run_fences(r).contains(
            (t[k], t[k + 1]),
        ) by {
            assert(run_fences(r).contains((c[k + 1], c[k + 1 + 1])));
        }
        lemma_chain_up(r, t);
        assert(t[0] == c[1] && t.last() == c.last());
    }
}

/// A part path goes forward in occurrence order.
proof fn lemma_path_up(r: Run, a: Part, b: Part)
    requires
        fences_forward(r),
        part_path(r.logs, a, b),
    ensures
        ref_lt(a.0, b.0),
{
    let p = choose|p: Seq<Part>|
        #![trigger p.len(), p[0]]
        p.len() >= 2 && p[0] == a && p.last() == b && forall|k: int|
            0 <= k < p.len() - 1 ==> #[trigger] part_link(r.logs, p, k);
    let c = Seq::new(p.len(), |k: int| p[k].0);
    assert forall|k: int| 0 <= k < c.len() - 1 implies #[trigger] run_fences(r).contains(
        (c[k], c[k + 1]),
    ) by {
        assert(part_link(r.logs, p, k));
        lemma_wait_fence(r, p[k], p[k + 1]);
    }
    lemma_chain_up(r, c);
}

// ---------------------------------------------------------------- Happens-before goes forward
/// Each occurrence in a log is an event of the records, and the log's device runs a part of it.
proof fn lemma_logged_is_part(d: Deployment, r: Run, x: DeviceId, n: int, e: EventRef)
    requires
        submitted_launches_ok(d, r),
        logged(r.logs, x, n, e),
    ensures
        is_event(d, r, e),
        parts(d, r, e).contains(x),
{
    reveal(submitted_launches_ok);
    reveal(entry_has);
    match r.logs[x][n] {
        Submission::Op { at, .. } => {},
        Submission::Replay { launches, .. } => {
            let j = choose|j: int| 0 <= j < launches.len() && (#[trigger] launches[j]).0 == e;
            assert(event_of(d, r, e).launches[launches[j].1 as int].device == x);
        },
        Submission::Saw { .. } => {},
    }
}

/// Trace op `i` names an event of the records, one part of which is logged.
proof fn lemma_op_part(d: Deployment, r: Run, i: int) -> (x: DeviceId)
    requires
        submitted_launches_ok(d, r),
        device_trace_logged(d, r),
        0 <= i < r.trace.ops.len(),
    ensures
        is_event(d, r, op_ref(r.trace.ops[i])),
        parts(d, r, op_ref(r.trace.ops[i])).contains(x),
        part_logged(r.logs, (op_ref(r.trace.ops[i]), x)),
{
    reveal(device_trace_logged);
    reveal(part_logged);
    assert(op_logged(r, i));
    reveal(op_logged);
    let e = op_ref(r.trace.ops[i]);
    let (x, n) = choose|x: DeviceId, n: int| #[trigger]
        logged(r.logs, x, n, op_ref(r.trace.ops[i]));
    lemma_logged_is_part(d, r, x, n, e);
    let p = (e, x);
    assert(logged(r.logs, p.1, n, p.0));
    x
}

/// One edge of happens-before between two trace ops is a fence or an edge of the plan, and it goes
/// forward.
proof fn lemma_edge_kind(d: Deployment, r: Run, i: int, i2: int)
    requires
        wait_facts(d, r),
        0 <= i < r.trace.ops.len(),
        0 <= i2 < r.trace.ops.len(),
        hb_edge(d, run_fences(r), r.trace.ops[i], r.trace.ops[i2]),
    ensures
        ({
            let (e, e2) = (op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2]));
            &&& ref_lt(e, e2)
            &&& run_fences(r).contains((e, e2)) || plan_edge(d, r, e, e2)
        }),
{
    let (e, e2) = (op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2]));
    if !run_fences(r).contains((e, e2)) {
        reveal(ops_name_events);
        let _ = lemma_op_part(d, r, i);
        let _ = lemma_op_part(d, r, i2);
        assert(plan_edge(d, r, e, e2));
        lemma_plan_edge_forward(d, r, e, e2);
    }
}

/// `p` lists trace ops, each joined to the next by an edge of happens-before.
spec fn hb_steps(d: Deployment, r: Run, p: Seq<int>) -> bool {
    &&& p.len() >= 2
    &&& forall|k: int| 0 <= k < p.len() ==> 0 <= #[trigger] p[k] < r.trace.ops.len()
    &&& forall|k: int|
        #![trigger p[k]]
        0 <= k < p.len() - 1 ==> hb_edge(d, run_fences(r), r.trace.ops[p[k]], r.trace.ops[p[k + 1]])
}

/// Without its first op, a list of more than two such steps is still one.
proof fn lemma_steps_rest(d: Deployment, r: Run, p: Seq<int>)
    requires
        hb_steps(d, r, p),
        p.len() > 2,
    ensures
        hb_steps(d, r, p.drop_first()),
        p.drop_first()[0] == p[1],
        p.drop_first().last() == p.last(),
{
    let t = p.drop_first();
    assert forall|k: int| 0 <= k < t.len() implies 0 <= #[trigger] t[k] < r.trace.ops.len() by {
        assert(t[k] == p[k + 1]);
    }
    assert forall|k: int| #![trigger t[k]] 0 <= k < t.len() - 1 implies hb_edge(
        d,
        run_fences(r),
        r.trace.ops[t[k]],
        r.trace.ops[t[k + 1]],
    ) by {
        assert(t[k] == p[k + 1] && t[k + 1] == p[k + 1 + 1]);
    }
}

/// Happens-before goes forward in occurrence order.
proof fn lemma_steps_up(d: Deployment, r: Run, p: Seq<int>)
    requires
        wait_facts(d, r),
        hb_steps(d, r, p),
    ensures
        ref_lt(op_ref(r.trace.ops[p[0]]), op_ref(r.trace.ops[p.last()])),
    decreases p.len(),
{
    assert(0 <= p[0] < r.trace.ops.len() && 0 <= p[1] < r.trace.ops.len());
    lemma_edge_kind(d, r, p[0], p[1]);
    if p.len() > 2 {
        lemma_steps_rest(d, r, p);
        lemma_steps_up(d, r, p.drop_first());
    }
}

/// Two trace ops that happens-before orders are the ends of a list of steps.
proof fn lemma_hb_steps(d: Deployment, r: Run, i: int, i2: int) -> (p: Seq<int>)
    requires
        hb(d, submitted_waits(r.logs), r.trace, i, i2),
    ensures
        hb_steps(d, r, p),
        p[0] == i,
        p.last() == i2,
{
    reveal(run_fences);
    choose|p: Seq<int>|
        #![trigger p.len(), p[0]]
        p.len() >= 2 && p[0] == i && p.last() == i2 && (forall|k: int|
            0 <= k < p.len() ==> 0 <= #[trigger] p[k] < r.trace.ops.len()) && (forall|k: int|
            #![trigger p[k]]
            0 <= k < p.len() - 1 ==> hb_edge(
                d,
                submitted_waits(r.logs),
                r.trace.ops[p[k]],
                r.trace.ops[p[k + 1]],
            ))
}

// ---------------------------------------------------------------- Events of one launch: the order
// is a chain of waits
/// An event of one launch has one part.
proof fn lemma_sole_part(d: Deployment, r: Run, a: Part)
    requires
        lone_launches(d),
        is_event(d, r, a.0),
        parts(d, r, a.0).contains(a.1),
    ensures
        event_of(d, r, a.0).launches.len() == 1,
        forall|y: DeviceId| #[trigger] parts(d, r, a.0).contains(y) ==> y == a.1,
{
    lemma_lone_event(d, r, a.0);
}

/// One edge of happens-before between two trace ops of one launch each joins their parts.
proof fn lemma_lone_edge(d: Deployment, r: Run, i: int, i2: int, a: Part, b: Part)
    requires
        wait_facts(d, r) && lone_launches(d),
        0 <= i < r.trace.ops.len(),
        0 <= i2 < r.trace.ops.len(),
        hb_edge(d, run_fences(r), r.trace.ops[i], r.trace.ops[i2]),
        a.0 == op_ref(r.trace.ops[i]) && parts(d, r, a.0).contains(a.1),
        b.0 == op_ref(r.trace.ops[i2]) && parts(d, r, b.0).contains(b.1),
    ensures
        part_path(r.logs, a, b),
{
    lemma_edge_kind(d, r, i, i2);
    let _ = lemma_op_part(d, r, i);
    let y = lemma_op_part(d, r, i2);
    lemma_sole_part(d, r, a);
    lemma_sole_part(d, r, b);
    if run_fences(r).contains((a.0, b.0)) {
        let (x, y) = lemma_fence_wait(r, a.0, b.0);
        lemma_wait_ends(d, r, (a.0, x), (b.0, y));
        lemma_path_one(r.logs, (a.0, x), (b.0, y));
        assert((a.0, x) == a && (b.0, y) == b);
    } else {
        assert((b.0, y) == b);
        lemma_edge_between(d, r, a, b);
    }
}

/// A fence is a wait between a part of each of its two occurrences.
proof fn lemma_fence_wait(r: Run, e: EventRef, e2: EventRef) -> (at: (DeviceId, DeviceId))
    requires
        run_fences(r).contains((e, e2)),
    ensures
        waits_for(r.logs, (e, at.0), (e2, at.1)),
{
    reveal(run_fences);
    reveal(submitted_waits);
    choose|x: DeviceId, y: DeviceId| #[trigger] waits_for(r.logs, (e, x), (e2, y))
}

/// **Where every event is one launch, happens-before is a chain of waits**, from the one part of
/// the first op to the one part of the last.
proof fn lemma_lone_path(d: Deployment, r: Run, p: Seq<int>, a: Part, b: Part)
    requires
        wait_facts(d, r) && lone_launches(d),
        hb_steps(d, r, p),
        a.0 == op_ref(r.trace.ops[p[0]]) && parts(d, r, a.0).contains(a.1),
        b.0 == op_ref(r.trace.ops[p.last()]) && parts(d, r, b.0).contains(b.1),
    ensures
        part_path(r.logs, a, b),
    decreases p.len(),
{
    assert(0 <= p[0] < r.trace.ops.len() && 0 <= p[1] < r.trace.ops.len());
    assert(hb_edge(d, run_fences(r), r.trace.ops[p[0]], r.trace.ops[p[0int + 1]]));
    if p.len() == 2 {
        lemma_lone_edge(d, r, p[0], p[1], a, b);
    } else {
        let c = (op_ref(r.trace.ops[p[1]]), lemma_op_part(d, r, p[1]));
        lemma_lone_edge(d, r, p[0], p[1], a, c);
        lemma_steps_rest(d, r, p);
        lemma_lone_path(d, r, p.drop_first(), c, b);
        lemma_part_path_join(r.logs, a, c, b);
    }
}

// ---------------------------------------------------------------- Inside one graph
/// Trace op `i` stands in entry `n` of the log of GPU `x`.
spec fn in_entry(r: Run, i: int, x: DeviceId, n: int) -> bool {
    0 <= i < r.trace.ops.len() && logged(r.logs, x, n, op_ref(r.trace.ops[i]))
}

/// The entry is no `Op` where it holds two occurrences.
proof fn lemma_entry_replay(r: Run, x: DeviceId, n: int, e: EventRef, e2: EventRef)
    requires
        logged(r.logs, x, n, e) && logged(r.logs, x, n, e2),
        e != e2,
    ensures
        r.logs[x][n] is Replay,
{
    reveal(entry_has);
}

/// Event `e` has a part on another device than `x`.
spec fn away(d: Deployment, r: Run, e: EventRef, x: DeviceId) -> bool {
    exists|y: DeviceId| y != x && #[trigger] parts(d, r, e).contains(y)
}

/// An event with parts on two devices launches more than once.
proof fn lemma_two_parts(d: Deployment, r: Run, e: EventRef, x: DeviceId)
    requires
        parts(d, r, e).contains(x) && away(d, r, e, x),
    ensures
        event_of(d, r, e).launches.len() > 1,
{
    let y = choose|y: DeviceId| y != x && #[trigger] parts(d, r, e).contains(y);
    let ls = event_of(d, r, e).launches;
    let l = choose|l: int| 0 <= l < ls.len() && (#[trigger] ls[l]).device == x;
    let l2 = choose|l2: int| 0 <= l2 < ls.len() && (#[trigger] ls[l2]).device == y;
    assert(l != l2);
}

/// What stands between two occurrences of one entry and has a part on its GPU is in the entry.
proof fn lemma_between_in(d: Deployment, r: Run, at: (int, int, int), x: DeviceId, n: int)
    requires
        wait_facts(d, r),
        !is_host(d.devices, x),
        in_entry(r, at.0, x, n) && in_entry(r, at.2, x, n),
        0 <= at.1 < r.trace.ops.len(),
        ref_lt(op_ref(r.trace.ops[at.0]), op_ref(r.trace.ops[at.1])) && ref_lt(
            op_ref(r.trace.ops[at.1]),
            op_ref(r.trace.ops[at.2]),
        ),
        parts(d, r, op_ref(r.trace.ops[at.1])).contains(x),
    ensures
        in_entry(r, at.1, x, n),
{
    let (a, b, c) = (
        op_ref(r.trace.ops[at.0]),
        op_ref(r.trace.ops[at.1]),
        op_ref(r.trace.ops[at.2]),
    );
    let _ = lemma_op_part(d, r, at.1);
    lemma_logged_is_part(d, r, x, n, c);
    assert(part_logged(r.logs, (b, x))) by {
        reveal(earlier_logged);
        assert(part_logged(r.logs, (c, x))) by {
            reveal(part_logged);
            let q = (c, x);
            assert(logged(r.logs, q.1, n, q.0));
        }
    }
    let m = {
        reveal(part_logged);
        choose|m: int| #[trigger] logged(r.logs, (b, x).1, m, (b, x).0)
    };
    assert(logged(r.logs, x, m, b)) by {
        reveal(part_logged);
    }
    lemma_logged_order(r, x, m, n, b, a);
    lemma_logged_order(r, x, n, m, c, b);
}

/// A wait of an entry of `x` for a part on another device is of an event before all that the entry
/// holds.
proof fn lemma_wait_before_entry(
    d: Deployment,
    r: Run,
    u: Part,
    v: EventRef,
    x: DeviceId,
    n: int,
    e: EventRef,
)
    requires
        wait_facts(d, r),
        waits_for(r.logs, u, (v, x)),
        u.1 != x,
        logged(r.logs, x, n, v) && logged(r.logs, x, n, e),
    ensures
        ref_lt(u.0, e),
{
    reveal(waits_for);
    reveal(wait_kind);
    reveal(stream_wait);
    reveal(captured_wait);
    reveal(saws_list_nothing);
    let b = (v, x);
    let m = if device_wait(r.logs, u, b) {
        reveal(device_wait);
        choose|m: int| #[trigger]
            logged(r.logs, b.1, m, b.0) && entry_waits(r.logs[b.1][m]).contains(
                Wait::Device(u.0, u.1),
            )
    } else {
        reveal(host_seen_wait);
        choose|m: int| #[trigger]
            logged(r.logs, b.1, m, b.0) && (entry_waits(r.logs[b.1][m]).contains(
                Wait::HostObserved(u.0, u.1),
            ) || exists|n0: int| 0 <= n0 < m && #[trigger] entry_saw(r.logs[b.1][n0]).contains(u.0))
    };
    lemma_logged_order(r, x, m, n, v, v);
    lemma_entry_wait_path(r.logs, x, n, u, e);
    lemma_path_up(r, u, (e, x));
}

/// A wait of another row for a part that stands in a graph on `x`: then every event has one part.
proof fn lemma_watched(d: Deployment, r: Run, u: EventRef, v: Part, x: DeviceId, n: int)
    requires
        wait_facts(d, r),
        waits_for(r.logs, (u, x), v),
        v.1 != x,
        logged(r.logs, x, n, u) && r.logs[x][n] is Replay,
    ensures
        lone_parts(d, r),
{
    reveal(waits_for);
    reveal(wait_kind);
    reveal(stream_wait);
    reveal(captured_wait);
    reveal(saws_list_nothing);
    reveal(graphs_unwatched);
    let a = (u, x);
    if device_wait(r.logs, a, v) {
        reveal(device_wait);
        let m = choose|m: int| #[trigger]
            logged(r.logs, v.1, m, v.0) && entry_waits(r.logs[v.1][m]).contains(
                Wait::Device(a.0, a.1),
            );
        let w = Wait::Device(a.0, a.1);
        assert(entry_waits(r.logs[v.1][m]).contains(w) && logged(
            r.logs,
            wait_dev(w),
            n,
            wait_ref(w),
        ));
    } else {
        reveal(host_seen_wait);
        let m = choose|m: int| #[trigger]
            logged(r.logs, v.1, m, v.0) && (entry_waits(r.logs[v.1][m]).contains(
                Wait::HostObserved(a.0, a.1),
            ) || exists|n0: int|
                0 <= n0 < m && #[trigger] entry_saw(r.logs[v.1][n0]).contains(a.0));
        let w = Wait::HostObserved(a.0, a.1);
        assert(entry_waits(r.logs[v.1][m]).contains(w) && logged(
            r.logs,
            wait_dev(w),
            n,
            wait_ref(w),
        ));
    }
}

/// Where two events share a card and only one of them has a part on GPU `x`, that one has a part
/// elsewhere too, if it is no copy.
proof fn lemma_meet_elsewhere(d: Deployment, r: Run, u: EventRef, v: EventRef, x: DeviceId)
    requires
        copy_peers_host(d) && !is_host(d.devices, x),
        is_event(d, r, u) && is_event(d, r, v),
        share_card(event_of(d, r, u), event_of(d, r, v)) || share_card(
            event_of(d, r, v),
            event_of(d, r, u),
        ),
        parts(d, r, u).contains(x) && !parts(d, r, v).contains(x),
        forall|l: int|
            0 <= l < event_of(d, r, u).launches.len() ==> (#[trigger] event_of(
                d,
                r,
                u,
            ).launches[l]).peer is None,
    ensures
        away(d, r, u, x),
{
    reveal(share_card);
    let (a, b) = (event_of(d, r, u), event_of(d, r, v));
    let m = choose|m: DeviceId|
        (launched_on(a, m) && may_touch(b, m)) || (launched_on(b, m) && may_touch(a, m));
    assert(m != x) by {
        if m == x {
            // `v` has no part on `x`, so it would name `x` as its peer; a peer is a host.
            assert(b.launches.len() == 1 && b.launches[0].peer == Some(x));
            reveal(copy_peers_host);
            let (q, w, j) = (
                r.invocations[v.step as int].plan as int,
                v.unit as int,
                v.local as int,
            );
            assert(contract_of(d, q as nat, w).events[j].launches[0].peer == Some(x));
        }
    }
    assert(launched_on(a, m)) by {
        if !launched_on(a, m) {
            assert(a.launches[0].peer == Some(m));
        }
    }
    assert(parts(d, r, u).contains(m));
}

/// One step of happens-before between two calls of one graph is a path of waits on its GPU.
proof fn lemma_step_inside(d: Deployment, r: Run, i: int, i2: int, x: DeviceId, n: int)
    requires
        wait_facts(d, r),
        !is_host(d.devices, x),
        in_entry(r, i, x, n) && in_entry(r, i2, x, n),
        hb_edge(d, run_fences(r), r.trace.ops[i], r.trace.ops[i2]),
    ensures
        part_path(r.logs, (op_ref(r.trace.ops[i]), x), (op_ref(r.trace.ops[i2]), x)),
{
    let (e, e2) = (op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2]));
    lemma_edge_kind(d, r, i, i2);
    lemma_logged_is_part(d, r, x, n, e);
    lemma_logged_is_part(d, r, x, n, e2);
    lemma_entry_replay(r, x, n, e, e2);
    if plan_edge(d, r, e, e2) {
        lemma_edge_planned(d, r, e, e2);
        lemma_one_log_path(d, r, x, n, n, e, e2);
    } else {
        let (g, g2) = lemma_fence_wait(r, e, e2);
        lemma_wait_ends(d, r, (e, g), (e2, g2));
        if g == x && g2 == x {
            lemma_path_one(r.logs, (e, x), (e2, x));
        } else if g == x {
            lemma_watched(d, r, e, (e2, g2), x, n);
            reveal(lone_parts);
            assert(parts(d, r, e2).contains(x) && parts(d, r, e2).contains(g2));
        } else if g2 == x {
            lemma_wait_before_entry(d, r, (e, g), e2, x, n, e);
        } else {
            lemma_joints_path(d, r, e, e2, x, n);
        }
    }
}

/// Two calls of one graph that each have a part on another device too: the plan orders them, and
/// the graph keeps its order.
proof fn lemma_joints_path(d: Deployment, r: Run, e: EventRef, e2: EventRef, x: DeviceId, n: int)
    requires
        wait_facts(d, r),
        logged(r.logs, x, n, e) && logged(r.logs, x, n, e2),
        ref_lt(e, e2),
        away(d, r, e, x) && away(d, r, e2, x),
    ensures
        part_path(r.logs, (e, x), (e2, x)),
{
    lemma_logged_is_part(d, r, x, n, e);
    lemma_logged_is_part(d, r, x, n, e2);
    lemma_one_step(d, r, x, n, e, e2);
    lemma_two_parts(d, r, e, x);
    lemma_two_parts(d, r, e2, x);
    lemma_joints_planned(d, r, e, e2, x);
    lemma_one_log_path(d, r, x, n, n, e, e2);
}

/// One entry holds occurrences of one record.
proof fn lemma_one_step(d: Deployment, r: Run, x: DeviceId, n: int, e: EventRef, e2: EventRef)
    requires
        submitted_launches_ok(d, r),
        logged(r.logs, x, n, e) && logged(r.logs, x, n, e2),
    ensures
        e.step == e2.step,
{
    reveal(entry_has);
    match r.logs[x][n] {
        Submission::Replay { launches: at, .. } => {
            let j = choose|j: int| 0 <= j < at.len() && (#[trigger] at[j]).0 == e;
            let j2 = choose|j: int| 0 <= j < at.len() && (#[trigger] at[j]).0 == e2;
            assert(at[j].0.step == at[0].0.step && at[j2].0.step == at[0].0.step);
        },
        _ => {},
    }
}

/// **An order that leaves the GPU leaves at a collective**, or every event has one part: from a
/// call of the graph on `x` to an op with no part there.
proof fn lemma_step_out(d: Deployment, r: Run, i: int, i2: int, x: DeviceId, n: int)
    requires
        wait_facts(d, r),
        !is_host(d.devices, x),
        in_entry(r, i, x, n) && r.logs[x][n] is Replay,
        0 <= i2 < r.trace.ops.len(),
        !parts(d, r, op_ref(r.trace.ops[i2])).contains(x),
        hb_edge(d, run_fences(r), r.trace.ops[i], r.trace.ops[i2]),
    ensures
        away(d, r, op_ref(r.trace.ops[i]), x) || lone_parts(d, r),
{
    let (e, e2) = (op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2]));
    lemma_edge_kind(d, r, i, i2);
    lemma_logged_is_part(d, r, x, n, e);
    if plan_edge(d, r, e, e2) {
        lemma_no_peer(d, r, x, n, e);
        assert(share_card(event_of(d, r, e), event_of(d, r, e2))) by {
            reveal(events_meet);
        }
        lemma_meet_elsewhere(d, r, e, e2, x);
    } else {
        let (g, g2) = lemma_fence_wait(r, e, e2);
        lemma_wait_ends(d, r, (e, g), (e2, g2));
        if g == x {
            lemma_watched(d, r, e, (e2, g2), x, n);
        }
    }
}

/// **An order that comes back to the graph comes back at a collective**: from an op with no part on
/// `x`, later than call `e` of the graph, to a call of the graph.
proof fn lemma_step_in(d: Deployment, r: Run, i: int, i2: int, x: DeviceId, n: int, e: EventRef)
    requires
        wait_facts(d, r),
        !is_host(d.devices, x),
        in_entry(r, i2, x, n) && r.logs[x][n] is Replay && logged(r.logs, x, n, e),
        0 <= i < r.trace.ops.len(),
        !parts(d, r, op_ref(r.trace.ops[i])).contains(x),
        ref_lt(e, op_ref(r.trace.ops[i])),
        hb_edge(d, run_fences(r), r.trace.ops[i], r.trace.ops[i2]),
    ensures
        away(d, r, op_ref(r.trace.ops[i2]), x),
{
    let (u, v) = (op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2]));
    lemma_edge_kind(d, r, i, i2);
    lemma_logged_is_part(d, r, x, n, v);
    if plan_edge(d, r, u, v) {
        lemma_no_peer(d, r, x, n, v);
        assert(share_card(event_of(d, r, u), event_of(d, r, v))) by {
            reveal(events_meet);
        }
        lemma_meet_elsewhere(d, r, v, u, x);
    } else {
        let (g, g2) = lemma_fence_wait(r, u, v);
        lemma_wait_ends(d, r, (u, g), (v, g2));
        if g2 == x {
            lemma_wait_before_entry(d, r, (u, g), v, x, n, e);
        }
    }
}

/// A call of a graph names no peer.
proof fn lemma_no_peer(d: Deployment, r: Run, x: DeviceId, n: int, e: EventRef)
    requires
        graphs_launch(d, r),
        logged(r.logs, x, n, e) && r.logs[x][n] is Replay,
    ensures
        forall|l: int|
            0 <= l < event_of(d, r, e).launches.len() ==> (#[trigger] event_of(
                d,
                r,
                e,
            ).launches[l]).peer is None,
{
    reveal(graphs_launch);
}

/// The rest of a list of steps from place `j` on.
proof fn lemma_steps_from(d: Deployment, r: Run, p: Seq<int>, j: int)
    requires
        hb_steps(d, r, p),
        0 <= j < p.len() - 1,
    ensures
        hb_steps(d, r, p.subrange(j, p.len() as int)),
        p.subrange(j, p.len() as int)[0] == p[j],
        p.subrange(j, p.len() as int).last() == p.last(),
{
    let t = p.subrange(j, p.len() as int);
    assert forall|k: int| 0 <= k < t.len() implies 0 <= #[trigger] t[k] < r.trace.ops.len() by {
        assert(t[k] == p[k + j]);
    }
    assert forall|k: int| #![trigger t[k]] 0 <= k < t.len() - 1 implies hb_edge(
        d,
        run_fences(r),
        r.trace.ops[t[k]],
        r.trace.ops[t[k + 1]],
    ) by {
        assert(t[k] == p[k + j] && t[k + 1] == p[k + j + 1]);
    }
}

/// The first `j` steps of a list go forward.
proof fn lemma_steps_upto(d: Deployment, r: Run, p: Seq<int>, j: int)
    requires
        wait_facts(d, r),
        hb_steps(d, r, p),
        1 <= j < p.len(),
    ensures
        ref_lt(op_ref(r.trace.ops[p[0]]), op_ref(r.trace.ops[p[j]])),
{
    let t = p.subrange(0, j + 1);
    assert forall|k: int| 0 <= k < t.len() implies 0 <= #[trigger] t[k] < r.trace.ops.len() by {
        assert(t[k] == p[k]);
    }
    assert forall|k: int| #![trigger t[k]] 0 <= k < t.len() - 1 implies hb_edge(
        d,
        run_fences(r),
        r.trace.ops[t[k]],
        r.trace.ops[t[k + 1]],
    ) by {
        assert(t[k] == p[k] && t[k + 1] == p[k + 1]);
    }
    lemma_steps_up(d, r, t);
    assert(t[0] == p[0] && t.last() == p[j]);
}

/// The first place from `from` on at which the list is on `x` again.
proof fn lemma_back_at(d: Deployment, r: Run, p: Seq<int>, x: DeviceId, from: int) -> (j: int)
    requires
        1 <= from < p.len(),
        parts(d, r, op_ref(r.trace.ops[p.last()])).contains(x),
    ensures
        from <= j < p.len(),
        parts(d, r, op_ref(r.trace.ops[p[j]])).contains(x),
        forall|k: int|
            from <= k < j ==> !parts(d, r, op_ref(r.trace.ops[#[trigger] p[k]])).contains(x),
    decreases p.len() - from,
{
    if parts(d, r, op_ref(r.trace.ops[p[from]])).contains(x) {
        from
    } else {
        assert(from < p.len() - 1);
        lemma_back_at(d, r, p, x, from + 1)
    }
}

/// The steps of such a chain up to `j`, the first place at which it is on `x` again, are a path of
/// waits on `x`: one step inside the graph, or a way out at a collective and back at one.
proof fn lemma_first_stretch(d: Deployment, r: Run, p: Seq<int>, j: int, x: DeviceId, n: int)
    requires
        wait_facts(d, r),
        !is_host(d.devices, x),
        hb_steps(d, r, p),
        1 <= j < p.len(),
        in_entry(r, p[0], x, n) && in_entry(r, p[j], x, n),
        forall|k: int|
            1 <= k < j ==> !parts(d, r, op_ref(r.trace.ops[#[trigger] p[k]])).contains(x),
    ensures
        part_path(r.logs, (op_ref(r.trace.ops[p[0]]), x), (op_ref(r.trace.ops[p[j]]), x)),
{
    let (e, o) = (op_ref(r.trace.ops[p[0]]), op_ref(r.trace.ops[p[j]]));
    assert(hb_edge(d, run_fences(r), r.trace.ops[p[0]], r.trace.ops[p[0int + 1]]));
    if j == 1 {
        lemma_step_inside(d, r, p[0], p[1], x, n);
    } else {
        lemma_steps_upto(d, r, p, j);
        lemma_entry_replay(r, x, n, e, o);
        assert(0 <= p[1] < r.trace.ops.len() && 0 <= p[j - 1] < r.trace.ops.len());
        lemma_step_out(d, r, p[0], p[1], x, n);
        lemma_steps_upto(d, r, p, j - 1);
        assert(hb_edge(d, run_fences(r), r.trace.ops[p[j - 1]], r.trace.ops[p[(j - 1) + 1]]));
        lemma_step_in(d, r, p[j - 1], p[j], x, n, e);
        lemma_logged_is_part(d, r, x, n, o);
        if !away(d, r, e, x) {
            // Every event has one part, and `o` has two.
            reveal(lone_parts);
            let y = choose|y: DeviceId| y != x && #[trigger] parts(d, r, o).contains(y);
        }
        lemma_joints_path(d, r, e, o, x, n);
    }
}

/// **Happens-before between two calls of one graph is a chain of waits on its GPU.** Step by step
/// along the chain: to the next op that has a part on `x`, which is in the graph; if there
/// are others between, the chain left at a collective and came back at one.
proof fn lemma_graph_waited(d: Deployment, r: Run, p: Seq<int>, x: DeviceId, n: int)
    requires
        wait_facts(d, r),
        !is_host(d.devices, x),
        hb_steps(d, r, p),
        in_entry(r, p[0], x, n) && in_entry(r, p.last(), x, n),
    ensures
        part_path(r.logs, (op_ref(r.trace.ops[p[0]]), x), (op_ref(r.trace.ops[p.last()]), x)),
    decreases p.len(),
{
    let last = p.len() - 1;
    let (e, z) = (op_ref(r.trace.ops[p[0]]), op_ref(r.trace.ops[p.last()]));
    lemma_logged_is_part(d, r, x, n, e);
    lemma_logged_is_part(d, r, x, n, z);
    lemma_steps_up(d, r, p);
    lemma_entry_replay(r, x, n, e, z);
    let j = lemma_back_at(d, r, p, x, 1);
    let o = op_ref(r.trace.ops[p[j]]);
    assert(0 <= p[j] < r.trace.ops.len() && 0 <= p[0] < r.trace.ops.len());
    lemma_steps_upto(d, r, p, j);
    if j < last {
        lemma_steps_from(d, r, p, j);
        lemma_steps_up(d, r, p.subrange(j, p.len() as int));
        lemma_between_in(d, r, (p[0], p[j], p.last()), x, n);
    }
    lemma_first_stretch(d, r, p, j, x, n);
    if j < last {
        lemma_graph_waited(d, r, p.subrange(j, p.len() as int), x, n);
        lemma_part_path_join(r.logs, (e, x), (o, x), (z, x));
    }
}

// ---------------------------------------------------------------- The four cases
/// Two parts on one log, of two trace ops that happens-before orders: along their queue, or by the
/// chain of waits.
proof fn lemma_one_log_waited(d: Deployment, r: Run, p: Seq<int>, x: DeviceId, n: (int, int))
    requires
        wait_facts(d, r),
        hb_steps(d, r, p),
        logged(r.logs, x, n.0, op_ref(r.trace.ops[p[0]])),
        logged(r.logs, x, n.1, op_ref(r.trace.ops[p.last()])),
    ensures
        part_path(r.logs, (op_ref(r.trace.ops[p[0]]), x), (op_ref(r.trace.ops[p.last()]), x)),
{
    let (e, e2) = (op_ref(r.trace.ops[p[0]]), op_ref(r.trace.ops[p.last()]));
    if entry_stream(r.logs[x][n.0]) == entry_stream(r.logs[x][n.1]) {
        lemma_steps_up(d, r, p);
        if n.0 != n.1 {
            lemma_one_log_path(d, r, x, n.0, n.1, e, e2);
        } else {
            if is_host(d.devices, x) {
                lemma_host_entry_one(d, r, x, n.0, (e, e2));
            }
            lemma_graph_waited(d, r, p, x, n.0);
        }
    } else {
        if is_host(d.devices, x) {
            lemma_host_owner_queue(d, r, x, n, (e, e2));
        }
        assert(logs_on_streams(r)) by {
            reveal(logs_in_order);
        }
        lemma_two_queues_lone(d, r, x, n, e, e2);
        lemma_logged_is_part(d, r, x, n.0, e);
        lemma_logged_is_part(d, r, x, n.1, e2);
        lemma_lone_path(d, r, p, (e, x), (e2, x));
    }
}

/// Parts on two different devices share no GPU.
proof fn lemma_no_gpu_meet(d: Deployment, r: Run, a: Part, b: Part)
    requires
        copy_peers_host(d),
        is_event(d, r, a.0),
        is_event(d, r, b.0),
        a.1 != b.1,
    ensures
        !gpu_meet(d, r, a, b),
{
    reveal(gpu_meet);
    if gpu_meet(d, r, a, b) {
        let g = choose|g: DeviceId|
            !is_host(d.devices, g) && #[trigger] touches(d, r, a.0, a.1).contains(g) && touches(
                d,
                r,
                b.0,
                b.1,
            ).contains(g);
        lemma_touch_gpu(d, r, a.0, a.1, g);
        lemma_touch_gpu(d, r, b.0, b.1, g);
    }
}

/// Parts on two logs of different records: the waits on the host buffers join them, the earlier
/// record's first.
proof fn lemma_two_records_path(d: Deployment, r: Run, a: Part, b: Part)
    requires
        fences_forward(r),
        host_parts_ordered(d, r),
        part_logged(r.logs, a),
        part_logged(r.logs, b),
        a.0.step < b.0.step,
        meet(d, r, a, b),
        !gpu_meet(d, r, a, b),
    ensures
        part_path(r.logs, a, b),
{
    lemma_meet_on_host(d, r, a, b);
    reveal(host_parts_ordered);
    assert(part_path(r.logs, a, b) || part_path(r.logs, b, a));
    if part_path(r.logs, b, a) {
        lemma_path_up(r, b, a);
    }
}

/// Suppose one event may write a host byte that another event of its record accesses. The byte lies
/// in a buffer of each, so the plan orders the two events.
proof fn lemma_byte_planned(d: Deployment, r: Run, a: Part, b: Part, x: Addr)
    requires
        buffer_writers_ordered(d),
        events_touch_own_devices(d),
        is_event(d, r, a.0),
        is_event(d, r, b.0),
        a.0.step == b.0.step,
        a.0 != b.0,
        invocation_args_ok(d, r.invocations[a.0.step as int]),
        host_write_bytes(d, r, a.0).contains(x),
        host_access_bytes(d, r, b.0).contains(x),
    ensures
        plan_ordered(d, r, a.0, b.0),
{
    let k = a.0.step as int;
    let q = r.invocations[k].plan;
    let qi = q as int;
    let f = d.plans[qi].frame;
    let (e, e2) = (event_of(d, r, a.0), event_of(d, r, b.0));
    reveal(host_write_bytes);
    reveal(host_access_bytes);
    let c = choose|c: BufferId| #[trigger]
        event_writes_buffer(e, c) && buffer_bytes(r.invocations[k].args, f, c).contains(x);
    let c2 = choose|c: BufferId| #[trigger]
        event_accesses(e2, c) && buffer_bytes(r.invocations[k].args, f, c).contains(x);
    lemma_write_touched(e, c);
    lemma_access_touches(e2, c2);
    assert(contract_of(d, qi as nat, a.0.unit as int).events[a.0.local as int] == e);
    assert(contract_of(d, qi as nat, b.0.unit as int).events[b.0.local as int] == e2);
    assert(f.buffers.contains_key(c) && f.buffers.contains_key(c2));
    assert(!buffer_bytes(r.invocations[k].args, f, c).disjoint(
        buffer_bytes(r.invocations[k].args, f, c2),
    ));
    assert(plan_event(d, q, a.0.unit as int, a.0.local as int) && plan_event(
        d,
        q,
        b.0.unit as int,
        b.0.local as int,
    ));
    reveal(buffer_writers_ordered);
    reveal(plan_ordered);
}

/// Two parts of one record on two logs that share memory and need an order: the plan orders their
/// events.
proof fn lemma_pair_planned(d: Deployment, r: Run, a: Part, b: Part)
    requires
        buffer_writers_ordered(d),
        events_touch_own_devices(d),
        is_event(d, r, a.0),
        is_event(d, r, b.0),
        a.0.step == b.0.step,
        a.0 != b.0,
        invocation_args_ok(d, r.invocations[a.0.step as int]),
        order_meet(d, r, a, b),
        !gpu_meet(d, r, a, b),
    ensures
        plan_ordered(d, r, b.0, a.0),
        !host_write_bytes(d, r, a.0).disjoint(host_access_bytes(d, r, b.0)) || !host_write_bytes(
            d,
            r,
            b.0,
        ).disjoint(host_access_bytes(d, r, a.0)),
{
    reveal(order_meet);
    reveal(gpu_meet);
    if !host_write_bytes(d, r, a.0).disjoint(host_access_bytes(d, r, b.0)) {
        let x = choose|x: Addr|
            host_write_bytes(d, r, a.0).contains(x) && host_access_bytes(d, r, b.0).contains(x);
        lemma_byte_planned(d, r, a, b, x);
        reveal(plan_ordered);
    } else {
        let x = choose|x: Addr|
            host_write_bytes(d, r, b.0).contains(x) && host_access_bytes(d, r, a.0).contains(x);
        lemma_byte_planned(d, r, b, a, x);
    }
}

/// Parts on two logs of one record: the plan orders their events, and the runner's waits join them.
proof fn lemma_one_record_path(d: Deployment, r: Run, a: Part, b: Part)
    requires
        fences_forward(r),
        host_writes_waited(d, r),
        part_logged(r.logs, a),
        part_logged(r.logs, b),
        a.1 != b.1,
        ref_lt(a.0, b.0),
        plan_ordered(d, r, b.0, a.0),
        !host_write_bytes(d, r, a.0).disjoint(host_access_bytes(d, r, b.0)) || !host_write_bytes(
            d,
            r,
            b.0,
        ).disjoint(host_access_bytes(d, r, a.0)),
    ensures
        part_path(r.logs, a, b),
{
    reveal(host_writes_waited);
    assert(part_path(r.logs, a, b) || part_path(r.logs, b, a));
    if part_path(r.logs, b, a) {
        lemma_path_up(r, b, a);
    }
}

/// **Two logged parts of ordered trace ops that share memory and need an order are joined by a part
/// path.**
proof fn lemma_pair_waited(d: Deployment, r: Run, i: int, i2: int, x: DeviceId, y: DeviceId)
    requires
        wait_facts(d, r),
        hb(d, submitted_waits(r.logs), r.trace, i, i2),
        part_logged(r.logs, (op_ref(r.trace.ops[i]), x)),
        part_logged(r.logs, (op_ref(r.trace.ops[i2]), y)),
        order_meet(d, r, (op_ref(r.trace.ops[i]), x), (op_ref(r.trace.ops[i2]), y)),
    ensures
        part_path(r.logs, (op_ref(r.trace.ops[i]), x), (op_ref(r.trace.ops[i2]), y)),
{
    hide(hb);
    let p = lemma_hb_steps(d, r, i, i2);
    lemma_steps_up(d, r, p);
    let (a, b) = ((op_ref(r.trace.ops[i]), x), (op_ref(r.trace.ops[i2]), y));
    let (na, nb) = {
        reveal(part_logged);
        (
            choose|n: int| #[trigger] logged(r.logs, a.1, n, a.0),
            choose|n: int| #[trigger] logged(r.logs, b.1, n, b.0),
        )
    };
    assert(logged(r.logs, x, na, a.0) && logged(r.logs, y, nb, b.0)) by {
        reveal(part_logged);
    }
    if x == y {
        lemma_one_log_waited(d, r, p, x, (na, nb));
    } else {
        lemma_logged_is_part(d, r, x, na, a.0);
        lemma_logged_is_part(d, r, y, nb, b.0);
        lemma_no_gpu_meet(d, r, a, b);
        lemma_order_meet_meets(d, r, a, b);
        if a.0.step == b.0.step {
            lemma_pair_planned(d, r, a, b);
            lemma_one_record_path(d, r, a, b);
        } else {
            lemma_two_records_path(d, r, a, b);
        }
    }
}

/// **`ordered_parts_have_waits`**, one half of `waits_cover_hb`. The other half is
/// `plan_edges_logged`.
pub proof fn lemma_parts_waited(d: Deployment, r: Run)
    requires
// The session's logs.

        logs_in_order(r),
        fences_forward(r),
        // Each log entry is its plan's, and the trace runs what the logs hold.
        submitted_launches_ok(d, r),
        ops_name_events(r),
        device_trace_logged(d, r),
        // The waits on host memory: between records, and inside one.
        host_parts_ordered(d, r),
        host_writes_waited(d, r),
        // Two queues: a host has only one, and where a GPU uses its copy stream every event is one
        // launch. Then an order is a chain of waits between parts of its events, and the runner's
        // waits join every edge of the plan.
        host_logs_ops(d, r),
        copy_stream_needs_lone_launches(d, r),
        waits_named(d, r),
        saws_list_nothing(r.logs),
        plan_edges_joined(d, r),
        // The records' arguments, and what the accepted plans give.
        invocations_args_ok(d, r),
        plans_forward(d),
        plans_have_contracts(d),
        events_touch_own_devices(d),
        copy_peers_host(d),
        host_buffers_have_one_use(d),
        buffer_writers_ordered(d) && joints_ordered(d),
        // What the logs say of the calls inside one graph.
        graphs_keep_plan(d, r) && earlier_logged(d, r) && graphs_launch(d, r) && graphs_unwatched(
            d,
            r,
        ),
    ensures
        ordered_parts_have_waits(d, r),
{
    reveal(ordered_parts_have_waits);
    assert forall|i: int, i2: int, x: DeviceId, y: DeviceId|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && #[trigger] hb(
            d,
            submitted_waits(r.logs),
            r.trace,
            i,
            i2,
        ) && parts(d, r, op_ref(r.trace.ops[i])).contains(x) && parts(
            d,
            r,
            op_ref(r.trace.ops[i2]),
        ).contains(y) && part_logged(r.logs, (op_ref(r.trace.ops[i]), x)) && part_logged(
            r.logs,
            (op_ref(r.trace.ops[i2]), y),
        ) && #[trigger] order_meet(
            d,
            r,
            (op_ref(r.trace.ops[i]), x),
            (op_ref(r.trace.ops[i2]), y),
        ) implies part_path(r.logs, (op_ref(r.trace.ops[i]), x), (op_ref(r.trace.ops[i2]), y)) by {
        lemma_pair_waited(d, r, i, i2, x, y);
    }
}

} // verus!
