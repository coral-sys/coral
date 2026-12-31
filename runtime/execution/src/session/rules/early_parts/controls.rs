//! Controls for a GPU with two queues: of `early_parts_apart`, and of `ordered_parts_have_waits` on
//! the same logs.
//!
//! **Refused**: half of a collective on the steps' queue beside a copy of its buffer on the copy
//! stream, with no wait between the two. The half may have stored something before its event is in
//! the trace, so `early_parts_apart` is false for such logs. The fact that excludes them,
//! `copy_stream_needs_lone_launches`, is false for them too, because the collective has more than
//! one launch.
//!
//! **Accepted**: a copy between two steps, joined to neither. `ordered_parts_have_waits` holds for
//! the run, since no order leads to the copy or from it, and `early_parts_apart` requires no wait
//! for work that is one launch.
#[cfg(verus_keep_ghost)]
use super::{lemma_logged_event, lemma_lone_event};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::{
    logs::lemma_queue_path,
    two_queues::{copy_stream_needs_lone_launches, off_step_stream, lone_launches},
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{is_host, Deployment};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::host_run;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// A chain of waits cannot end in a part that waits for nothing.
proof fn lemma_no_wait_no_path(logs: IMap<DeviceId, SubmitLog>, a: Part, b: Part)
    requires
        forall|c: Part| !#[trigger] waits_for(logs, c, b),
    ensures
        !part_path(logs, a, b),
{
    if part_path(logs, a, b) {
        let p = choose|p: Seq<Part>|
            #![trigger p.len(), p[0]]
            p.len() >= 2 && p[0] == a && p.last() == b && forall|k: int|
                0 <= k < p.len() - 1 ==> #[trigger] part_link(logs, p, k);
        assert(part_link(logs, p, p.len() - 2));
        assert(waits_for(logs, p[p.len() - 2], b));
    }
}

/// **Half of a collective beside a copy of its buffer is refused by `early_parts_apart`**: both are
/// submitted on GPU `g`, the collective's event `e` is not in the trace, trace op `i` is of another
/// record and names a byte that `e` may write, and neither waits for anything.
proof fn control_half_concurrent_with_copy(d: Deployment, r: Run, g: DeviceId, e: EventRef, i: int)
    requires
        !is_host(d.devices, g),
        part_logged(r.logs, (e, g)) && is_event(d, r, e) && event_of(d, r, e).launches.len() > 1
            && !op_present(r, e),
        0 <= i < r.trace.ops.len() && r.trace.ops[i].step != e.step,
        part_logged(r.logs, (op_ref(r.trace.ops[i]), g)) && parts(
            d,
            r,
            op_ref(r.trace.ops[i]),
        ).contains(g),
        !event_write_bytes(d, r, e).disjoint(contract_consults(d, r, i)),
        forall|c: Part| !#[trigger] waits_for(r.logs, c, (e, g)),
        forall|c: Part| !#[trigger] waits_for(r.logs, c, (op_ref(r.trace.ops[i]), g)),
    ensures
        !early_parts_apart(d, r),
{
    let (a, b) = ((op_ref(r.trace.ops[i]), g), (e, g));
    lemma_no_wait_no_path(r.logs, a, b);
    lemma_no_wait_no_path(r.logs, b, a);
    assert(order_meet(d, r, a, b)) by {
        reveal(order_meet);
        assert(touches(d, r, a.0, a.1).contains(g) && touches(d, r, b.0, b.1).contains(g));
    }
    if early_parts_apart(d, r) {
        reveal(early_parts_apart);
        assert(part_logged(r.logs, (e, g)) && r.trace.ops[i].step != e.step);
        assert(order_meet(d, r, (op_ref(r.trace.ops[i]), g), (e, g)));
    }
}

/// **`copy_stream_needs_lone_launches` is false for it too**: that rule says that if the copy
/// stream of some GPU has an entry, no log holds a part of an event with more than one launch.
proof fn control_half_not_lone(
    d: Deployment,
    r: Run,
    g: DeviceId,
    n: int,
    half: (DeviceId, int, EventRef),
)
    requires
        submitted_launches_ok(d, r),
        r.logs.contains_key(g) && !is_host(d.devices, g) && 0 <= n < r.logs[g].len()
            && off_step_stream(r.logs[g][n]),
        logged(r.logs, half.0, half.1, half.2) && event_of(d, r, half.2).launches.len() > 1,
    ensures
        !copy_stream_needs_lone_launches(d, r),
{
    lemma_logged_event(d, r, half.0, half.1, half.2);
    if copy_stream_needs_lone_launches(d, r) {
        reveal(copy_stream_needs_lone_launches);
        lemma_lone_event(d, r, half.2);
    }
}

// ---------------------------------------------------------------- What is let in
/// **`early_parts_apart` requires no wait for a copy concurrent with a step**, whichever page the
/// two name: if every event is one launch and none is the host's own code, work that is not in the
/// trace has stored nothing. What the two may not share is stated by `cross_stream_conflict_free`.
proof fn witness_lone_copy(d: Deployment, r: Run)
    requires
        lone_launches(d),
        forall|e: EventRef| #[trigger] is_event(d, r, e) ==> !host_run(d, event_of(d, r, e)),
    ensures
        early_parts_apart(d, r) && copy_stream_needs_lone_launches(d, r),
{
    assert forall|e: EventRef| #[trigger] is_event(d, r, e) implies !runs_early(
        d,
        event_of(d, r, e),
    ) by {
        lemma_lone_event(d, r, e);
    }
    reveal(early_parts_apart);
    reveal(copy_stream_needs_lone_launches);
}

/// The one event of record `k`.
spec fn lone_event_of(k: nat) -> EventRef {
    EventRef { step: k, unit: 0, local: 0 }
}

/// One call of record `k` on queue `stream` that waits for nothing.
spec fn call(k: nat, stream: nat) -> Submission {
    Submission::Op {
        at: lone_event_of(k),
        num: k,
        stream,
        sent: Seq::empty(),
        staged: None,
        waits: ISet::empty(),
        known: ISet::empty(),
    }
}

/// The trace op of record `k`'s event.
spec fn op_of(o0: DeviceOp, k: nat) -> DeviceOp {
    DeviceOp { step: k, unit: 0, local: 0, ..o0 }
}

/// Three records on GPU `g`: a step, a copy and a step. The copy is on a queue of its own, and all
/// three are in the trace.
spec fn copy_between(r0: Run, o0: DeviceOp, g: DeviceId) -> Run {
    Run {
        logs: IMap::empty().insert(g, seq![call(0, 0), call(1, 1), call(2, 0)]),
        trace: DeviceTrace { ops: seq![op_of(o0, 0), op_of(o0, 1), op_of(o0, 2)], ..r0.trace },
        ..r0
    }
}

/// Entry `n` of that log is record `n`'s one call.
proof fn lemma_calls(r0: Run, o0: DeviceOp, g: DeviceId, dev: DeviceId, n: int, e: EventRef)
    requires
        logged(copy_between(r0, o0, g).logs, dev, n, e),
    ensures
        dev == g && 0 <= n < 3 && e == lone_event_of(n as nat),
        copy_between(r0, o0, g).logs[dev][n] == call(
            n as nat,
            if n == 1 {
                1
            } else {
                0
            },
        ),
{
    reveal(entry_has);
    let log = copy_between(r0, o0, g).logs[g];
    assert(log[0] == call(0, 0) && log[1] == call(1, 1) && log[2] == call(2, 0));
}

/// The only wait in that run is that of the later step for the earlier one.
proof fn lemma_one_wait(r0: Run, o0: DeviceOp, g: DeviceId, a: Part, b: Part)
    requires
        waits_for(copy_between(r0, o0, g).logs, a, b),
    ensures
        a == (lone_event_of(0), g) && b == (lone_event_of(2), g),
{
    let logs = copy_between(r0, o0, g).logs;
    reveal(waits_for);
    reveal(wait_kind);
    if stream_wait(logs, a, b) {
        reveal(stream_wait);
        let (n1, n2) = choose|n1: int, n2: int|
            n1 < n2 && #[trigger] logged(logs, a.1, n1, a.0) && #[trigger] logged(
                logs,
                b.1,
                n2,
                b.0,
            ) && entry_stream(logs[a.1][n1]) == entry_stream(logs[a.1][n2]);
        lemma_calls(r0, o0, g, a.1, n1, a.0);
        lemma_calls(r0, o0, g, b.1, n2, b.0);
    } else if captured_wait(logs, a, b) {
        reveal(captured_wait);
        let n = choose|n: int| #[trigger]
            logged(logs, a.1, n, a.0) && logged(logs, a.1, n, b.0) && entry_edges(
                logs[a.1][n],
            ).contains((a.0, b.0));
        lemma_calls(r0, o0, g, a.1, n, a.0);
    } else if device_wait(logs, a, b) {
        reveal(device_wait);
        let n = choose|n: int| #[trigger]
            logged(logs, b.1, n, b.0) && entry_waits(logs[b.1][n]).contains(Wait::Device(a.0, a.1));
        lemma_calls(r0, o0, g, b.1, n, b.0);
    } else {
        reveal(host_seen_wait);
        let n = choose|n: int| #[trigger]
            logged(logs, b.1, n, b.0) && (entry_waits(logs[b.1][n]).contains(
                Wait::HostObserved(a.0, a.1),
            ) || exists|n0: int| 0 <= n0 < n && #[trigger] entry_saw(logs[b.1][n0]).contains(a.0));
        lemma_calls(r0, o0, g, b.1, n, b.0);
        let n0 = choose|n0: int| 0 <= n0 < n && #[trigger] entry_saw(logs[b.1][n0]).contains(a.0);
        assert(logs[g][n0] is Op);
    }
}

/// Every chain of waits in that run leads from the first step to the last.
proof fn lemma_one_path(r0: Run, o0: DeviceOp, g: DeviceId, a: Part, b: Part)
    requires
        part_path(copy_between(r0, o0, g).logs, a, b),
    ensures
        a == (lone_event_of(0), g) && b == (lone_event_of(2), g),
{
    let logs = copy_between(r0, o0, g).logs;
    let p = choose|p: Seq<Part>|
        #![trigger p.len(), p[0]]
        p.len() >= 2 && p[0] == a && p.last() == b && forall|k: int|
            0 <= k < p.len() - 1 ==> #[trigger] part_link(logs, p, k);
    assert(part_link(logs, p, 0) && part_link(logs, p, p.len() - 2));
    lemma_one_wait(r0, o0, g, p[0], p[1]);
    lemma_one_wait(r0, o0, g, p[p.len() - 2], p[p.len() - 1]);
}

/// Every edge of happens-before in that run leads from the first step to the last, if no plan puts
/// an event after itself.
proof fn lemma_one_edge(d: Deployment, r0: Run, o0: DeviceOp, g: DeviceId, i: int, i2: int)
    requires
        forall|k: nat| !hb_edge(d, ISet::empty(), #[trigger] op_of(o0, k), op_of(o0, k)),
        0 <= i < 3 && 0 <= i2 < 3,
        hb_edge(
            d,
            submitted_waits(copy_between(r0, o0, g).logs),
            copy_between(r0, o0, g).trace.ops[i],
            copy_between(r0, o0, g).trace.ops[i2],
        ),
    ensures
        i == 0 && i2 == 2,
{
    let r = copy_between(r0, o0, g);
    let (a, b) = (r.trace.ops[i], r.trace.ops[i2]);
    assert(a == op_of(o0, i as nat) && b == op_of(o0, i2 as nat));
    assert(op_ref(a) == lone_event_of(i as nat) && op_ref(b) == lone_event_of(i2 as nat));
    if submitted_waits(r.logs).contains((op_ref(a), op_ref(b))) {
        reveal(submitted_waits);
        let (x, y) = choose|x: DeviceId, y: DeviceId| #[trigger]
            waits_for(r.logs, (op_ref(a), x), (op_ref(b), y));
        lemma_one_wait(r0, o0, g, (op_ref(a), x), (op_ref(b), y));
        assert(lone_event_of(i as nat).step == 0 && lone_event_of(i2 as nat).step == 2);
    } else {
        assert(i == i2);
        assert(!hb_edge(d, ISet::empty(), op_of(o0, i as nat), op_of(o0, i as nat)));
    }
}

/// **`ordered_parts_have_waits` accepts a copy between two steps that is joined to neither**: the
/// two steps are joined along their queue, and no order requires a wait for the copy.
proof fn witness_copy_between_steps(d: Deployment, r0: Run, o0: DeviceOp, g: DeviceId)
    requires
        forall|k: nat| !hb_edge(d, ISet::empty(), #[trigger] op_of(o0, k), op_of(o0, k)),
    ensures
        ordered_parts_have_waits(d, copy_between(r0, o0, g)),
        part_path(copy_between(r0, o0, g).logs, (lone_event_of(0), g), (lone_event_of(2), g)),
        !part_path(copy_between(r0, o0, g).logs, (lone_event_of(0), g), (lone_event_of(1), g))
            && !part_path(
            copy_between(r0, o0, g).logs,
            (lone_event_of(1), g),
            (lone_event_of(2), g),
        ),
{
    let r = copy_between(r0, o0, g);
    let f = submitted_waits(r.logs);
    assert(r.logs[g][0] == call(0, 0) && r.logs[g][2] == call(2, 0));
    assert(logged(r.logs, g, 0, lone_event_of(0)) && logged(r.logs, g, 2, lone_event_of(2))) by {
        reveal(entry_has);
    }
    lemma_queue_path(r.logs, g, (0, 2), lone_event_of(0), lone_event_of(2));
    if part_path(r.logs, (lone_event_of(0), g), (lone_event_of(1), g)) {
        lemma_one_path(r0, o0, g, (lone_event_of(0), g), (lone_event_of(1), g));
        assert(lone_event_of(1).step == 1 && lone_event_of(2).step == 2);
    }
    if part_path(r.logs, (lone_event_of(1), g), (lone_event_of(2), g)) {
        lemma_one_path(r0, o0, g, (lone_event_of(1), g), (lone_event_of(2), g));
        assert(lone_event_of(1).step == 1 && lone_event_of(0).step == 0);
    }
    assert(ordered_parts_have_waits(d, r)) by {
        reveal(ordered_parts_have_waits);
        assert forall|i: int, i2: int, x: DeviceId, y: DeviceId|
            0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && #[trigger] hb(
                d,
                f,
                r.trace,
                i,
                i2,
            ) && part_logged(r.logs, (op_ref(r.trace.ops[i]), x)) && part_logged(
                r.logs,
                (op_ref(r.trace.ops[i2]), y),
            ) && #[trigger] order_meet(
                d,
                r,
                (op_ref(r.trace.ops[i]), x),
                (op_ref(r.trace.ops[i2]), y),
            ) implies part_path(
            r.logs,
            (op_ref(r.trace.ops[i]), x),
            (op_ref(r.trace.ops[i2]), y),
        ) by {
            lemma_one_order(d, r0, o0, g, i, i2);
            assert(op_ref(r.trace.ops[0]) == lone_event_of(0) && op_ref(r.trace.ops[2])
                == lone_event_of(2));
            reveal(part_logged);
            let n = choose|n: int| #[trigger] logged(r.logs, x, n, op_ref(r.trace.ops[i]));
            let n2 = choose|n: int| #[trigger] logged(r.logs, y, n, op_ref(r.trace.ops[i2]));
            lemma_calls(r0, o0, g, x, n, op_ref(r.trace.ops[i]));
            lemma_calls(r0, o0, g, y, n2, op_ref(r.trace.ops[i2]));
        }
    }
}

/// In that run, happens-before orders only the two steps.
proof fn lemma_one_order(d: Deployment, r0: Run, o0: DeviceOp, g: DeviceId, i: int, i2: int)
    requires
        forall|k: nat| !hb_edge(d, ISet::empty(), #[trigger] op_of(o0, k), op_of(o0, k)),
        hb(d, submitted_waits(copy_between(r0, o0, g).logs), copy_between(r0, o0, g).trace, i, i2),
    ensures
        i == 0 && i2 == 2,
{
    let r = copy_between(r0, o0, g);
    let f = submitted_waits(r.logs);
    let p = choose|path: Seq<int>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == i && path.last() == i2 && (forall|k: int|
            0 <= k < path.len() ==> 0 <= #[trigger] path[k] < r.trace.ops.len()) && (forall|k: int|
            #![trigger path[k]]
            0 <= k < path.len() - 1 ==> hb_edge(
                d,
                f,
                r.trace.ops[path[k]],
                r.trace.ops[path[k + 1]],
            ));
    assert(r.trace.ops.len() == 3);
    let m = p.len() - 2;
    assert(0 <= p[0] < 3 && 0 <= p[0int + 1] < 3 && 0 <= p[m] < 3 && 0 <= p[m + 1] < 3);
    lemma_one_edge(d, r0, o0, g, p[0], p[0int + 1]);
    lemma_one_edge(d, r0, o0, g, p[m], p[m + 1]);
}

} // verus!
