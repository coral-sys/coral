//! Proofs about what `coral_spec::execution::run::plan_edges` defines, and what only they name.
#![allow(
    unused_imports,
    reason = "statements only: every item here is erased by plain cargo"
)]
use coral_spec::execution::run::plan_edges::*;
use crate::execution::plan_verifier::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use crate::execution::run::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// One fence is a chain.
pub proof fn lemma_fence_chain_one(f: Fences, e1: EventRef, e2: EventRef)
    requires
        f.contains((e1, e2)),
    ensures
        fence_chain(f, e1, e2),
{
    reveal(fence_chain);
    let p = seq![e1, e2];
    assert(p.len() == 2 && p[0] == e1 && p.last() == e2 && p[1] == e2);
    assert forall|k: int| 0 <= k < p.len() - 1 implies #[trigger] f.contains((p[k], p[k + 1])) by {
        assert(k == 0);
    }
}

/// **A plan edge points forward** in occurrence order: an event's declared predecessors come before
/// it in its unit, and a sync edge goes from a lower unit to a higher one (`plans_forward`).
pub proof fn lemma_plan_edge_forward(d: Deployment, r: Run, e1: EventRef, e2: EventRef)
    requires
        plan_edge(d, r, e1, e2),
        plans_forward(d),
        plans_have_contracts(d),
    ensures
        ref_lt(e1, e2),
{
    let q = r.invocations[e2.step as int].plan;
    let c = d.plans[q as int].units[e2.unit as int].contract;
    assert(d.contracts.contains_key(c));
    if e1.unit == e2.unit && event_of(d, r, e2).preds.contains(EventId(e1.local)) {
        let preds = d.contracts[c].events[e2.local as int].preds;
        let p = choose|p: int| 0 <= p < preds.len() && preds[p] == EventId(e1.local);
        assert(d.contracts[c].events[e2.local as int].preds[p].0 < e2.local);
    } else {
        assert(d.plans[q as int].sync.contains((e1.unit, e2.unit)));
    }
}

/// What the walk back reads: the submitter's rules (the order and the log of host work are among
/// them), the run's arguments, the seal, the device's order assumptions with their existence
/// clauses, and that every GPU part of a trace op is logged (`device_ran_logged_calls`). It does
/// not ask `device_trace_wf_ok`: the order of host buffers comes from here, and it must stand
/// before anything that speaks of whole calls one after another.
#[verifier::opaque]
pub open spec fn walk_ctx(d: Deployment, r: Run) -> bool {
    &&& submission_prefix_rules(d, r)
    &&& invocations_args_ok(d, r)
    &&& seal_physical(d)
    &&& device_respects_waits(d, r)
    &&& completion_reports_truthful(d, r)
    &&& device_ran_logged_calls(d, r)
}

/// The device of an entry naming occurrence `e` takes part in `e`.
pub proof fn lemma_logged_part(d: Deployment, r: Run, dev: DeviceId, n: int, e: EventRef)
    requires
        submitted_launches_ok(d, r),
        logged(r.logs, dev, n, e),
    ensures
        parts(d, r, e).contains(dev),
{
    reveal(entry_has);
    assert(r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len());
    match r.logs[dev][n] {
        Submission::Op { at, .. } => {
            assert(at == e);
        },
        Submission::Replay { launches: at, .. } => {
            let j = choose|j: int| 0 <= j < at.len() && (#[trigger] at[j]).0 == e;
            assert(event_of(d, r, at[j].0).launches[at[j].1 as int].device == dev);
        },
        Submission::Saw { .. } => {},
    }
}

/// The call of entry `n` of `dev`'s log held the completion of part `a`, and that entry or a later
/// one of the log (`n2`) names op `i2`'s occurrence: then `a`'s occurrence has a trace op before
/// `i2`, finished on `a`'s device. If `a` is a part on another device, the call held the completion
/// of every part of the occurrence.
proof fn lemma_done_source_ran(
    d: Deployment,
    r: Run,
    dev: DeviceId,
    n: int,
    a: Part,
    n2: int,
    i2: int,
) -> (i: int)
    requires
        walk_ctx(d, r),
        knew_done(r, dev, n, a.0, a.1),
        a.1 == dev || complete(d, r, r.sid, done_at(r, dev, n), a.0),
        n <= n2,
        0 <= i2 < r.trace.ops.len(),
        logged(r.logs, dev, n2, op_ref(r.trace.ops[i2])),
    ensures
        0 <= i < i2,
        op_ref(r.trace.ops[i]) == a.0,
        !r.trace.ops[i].unfinished.contains(a.1),
{
    reveal(walk_ctx);
    lemma_submission_prefix_rules(d, r);
    reveal(completion_reports_truthful);
    reveal(host_order_ok);
    let (e, x) = a;
    let i = choose|i: int|
        0 <= i < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i]) == e
            && !r.trace.ops[i].unfinished.contains(x);
    assert(op_ref(r.trace.ops[i]) == e);
    i
}

/// A stream wait on a host's log: `host_waits_ran` gives the source's op.
proof fn lemma_host_wait_ran(d: Deployment, r: Run, e: EventRef, x: DeviceId, i2: int) -> (i: int)
    requires
        walk_ctx(d, r),
        0 <= i2 < r.trace.ops.len(),
        stream_wait(r.logs, (e, x), (op_ref(r.trace.ops[i2]), x)) && is_host(d.devices, x),
    ensures
        0 <= i < i2,
        op_ref(r.trace.ops[i]) == e,
        parts(d, r, e).contains(x) && !r.trace.ops[i].unfinished.contains(x),
{
    reveal(walk_ctx);
    lemma_submission_prefix_rules(d, r);
    reveal(host_waits_ran);
    reveal(stream_wait);
    let (n1, n2) = choose|n1: int, n2: int|
        n1 < n2 && #[trigger] logged(r.logs, x, n1, e) && #[trigger] logged(
            r.logs,
            x,
            n2,
            op_ref(r.trace.ops[i2]),
        ) && entry_stream(r.logs[x][n1]) == entry_stream(r.logs[x][n2]);
    lemma_logged_part(d, r, x, n1, e);
    choose|i: int|
        0 <= i < i2 && #[trigger] op_ref(r.trace.ops[i]) == e
            && !r.trace.ops[i].unfinished.contains(x)
}

/// A wait of a device's own order joins two parts on GPUs, not on a host, and its source is a part
/// of its event.
proof fn lemma_device_wait_ends(d: Deployment, r: Run, a: Part, b: Part)
    requires
        walk_ctx(d, r),
        device_order_wait(r.logs, a, b),
        stream_wait(r.logs, a, b) ==> !is_host(d.devices, a.1),
    ensures
        !is_host(d.devices, a.1) && !is_host(d.devices, b.1) && parts(d, r, a.0).contains(a.1),
{
    reveal(walk_ctx);
    lemma_submission_prefix_rules(d, r);
    if stream_wait(r.logs, a, b) {
        reveal(stream_wait);
        let (n1, n2) = choose|n1: int, n2: int|
            n1 < n2 && #[trigger] logged(r.logs, a.1, n1, a.0) && #[trigger] logged(
                r.logs,
                b.1,
                n2,
                b.0,
            ) && entry_stream(r.logs[a.1][n1]) == entry_stream(r.logs[a.1][n2]);
        lemma_logged_part(d, r, a.1, n1, a.0);
    } else if captured_wait(r.logs, a, b) {
        reveal(waits_named);
        reveal(captured_wait);
        let n = choose|n: int| #[trigger]
            logged(r.logs, a.1, n, a.0) && logged(r.logs, a.1, n, b.0) && entry_edges(
                r.logs[a.1][n],
            ).contains((a.0, b.0));
        assert(r.logs[a.1][n] is Replay) by {
            reveal(entry_has);
        }
        lemma_logged_part(d, r, a.1, n, a.0);
    } else {
        reveal(waits_named);
        reveal(device_wait);
        let n = choose|n: int| #[trigger]
            logged(r.logs, b.1, n, b.0) && entry_waits(r.logs[b.1][n]).contains(
                Wait::Device(a.0, a.1),
            );
        assert(entry_waits(r.logs[b.1][n]).contains(Wait::Device(a.0, a.1)));
    }
}

/// A wait of a device's own order: `device_waits_ran` gives the source's op.
proof fn lemma_device_wait_ran(
    d: Deployment,
    r: Run,
    e: EventRef,
    x: DeviceId,
    y: DeviceId,
    i2: int,
) -> (i: int)
    requires
        walk_ctx(d, r),
        0 <= i2 < r.trace.ops.len(),
        device_order_wait(r.logs, (e, x), (op_ref(r.trace.ops[i2]), y)),
        stream_wait(r.logs, (e, x), (op_ref(r.trace.ops[i2]), y)) ==> !is_host(d.devices, x),
    ensures
        0 <= i < i2,
        op_ref(r.trace.ops[i]) == e,
        parts(d, r, e).contains(x) && !r.trace.ops[i].unfinished.contains(x),
{
    lemma_device_wait_ends(d, r, (e, x), (op_ref(r.trace.ops[i2]), y));
    assert(device_waits_ran(d, r)) by {
        reveal(walk_ctx);
    }
    reveal(device_waits_ran);
    choose|i: int|
        0 <= i < i2 && #[trigger] op_ref(r.trace.ops[i]) == e
            && !r.trace.ops[i].unfinished.contains(x)
}

/// A wait for what the host saw: the entry held the source's completion (`waits_backed_by_tokens`),
/// so its op stands before.
proof fn lemma_seen_wait_ran(
    d: Deployment,
    r: Run,
    e: EventRef,
    x: DeviceId,
    y: DeviceId,
    i2: int,
) -> (i: int)
    requires
        walk_ctx(d, r),
        0 <= i2 < r.trace.ops.len(),
        host_seen_wait(r.logs, (e, x), (op_ref(r.trace.ops[i2]), y)),
    ensures
        0 <= i < i2,
        op_ref(r.trace.ops[i]) == e,
        exists|x: DeviceId| parts(d, r, e).contains(x) && !r.trace.ops[i].unfinished.contains(x),
{
    assert(waits_named(d, r) && waits_backed_by_tokens(d, r)) by {
        reveal(walk_ctx);
        lemma_submission_prefix_rules(d, r);
    }
    reveal(waits_backed_by_tokens);
    reveal(host_seen_wait);
    let b = (op_ref(r.trace.ops[i2]), y);
    let n = choose|n: int| #[trigger]
        logged(r.logs, b.1, n, b.0) && (entry_waits(r.logs[b.1][n]).contains(
            Wait::HostObserved(e, x),
        ) || exists|n0: int| 0 <= n0 < n && #[trigger] entry_saw(r.logs[b.1][n0]).contains(e));
    if entry_waits(r.logs[y][n]).contains(Wait::HostObserved(e, x)) {
        let w = Wait::HostObserved(e, x);
        assert(entry_waits(r.logs[y][n]).contains(w));
        assert(parts(d, r, e).contains(x)) by {
            reveal(waits_named);
        }
        if x != y {
            reveal(complete);
            assert(done_at(r, y, n).contains((r.sid, e, x)));
        }
        lemma_done_source_ran(d, r, y, n, (e, x), n, i2)
    } else {
        let n0 = choose|n0: int| 0 <= n0 < n && #[trigger] entry_saw(r.logs[y][n0]).contains(e);
        assert(complete(d, r, r.sid, done_at(r, y, n0), e));
        let l0 = event_of(d, r, e).launches[0];
        assert(done_at(r, y, n0).contains((r.sid, e, l0.device))) by {
            reveal(complete);
            assert(parts(d, r, e).contains(l0.device));
        }
        assert(parts(d, r, e).contains(l0.device)) by {
            reveal(complete);
        }
        lemma_done_source_ran(d, r, y, n0, (e, l0.device), n, i2)
    }
}

/// **One fence walks back**: the source of a fence into op `i2`'s occurrence has a trace op before
/// `i2`. A stream wait on a device, a replay edge and a device wait by `device_waits_ran`; a stream
/// wait on a host log by `host_waits_ran`; a host-seen wait by the completion its entry held
/// (`waits_backed_by_tokens`) and the existence clause of `completion_reports_truthful` (a device
/// part) or `host_order_ok` (a host part). A joint source is in the trace only once all its parts
/// started: the clause that gives it says so (for a device part, `device_waits_ran`'s vendor
/// sentence on joint events).
pub proof fn lemma_fence_source_ran(d: Deployment, r: Run, e: EventRef, i2: int) -> (i: int)
    requires
        walk_ctx(d, r),
        0 <= i2 < r.trace.ops.len(),
        run_fences(r).contains((e, op_ref(r.trace.ops[i2]))),
    ensures
        0 <= i < i2,
        op_ref(r.trace.ops[i]) == e,
        exists|x: DeviceId| parts(d, r, e).contains(x) && !r.trace.ops[i].unfinished.contains(x),
{
    reveal(run_fences);
    reveal(submitted_waits);
    let e2 = op_ref(r.trace.ops[i2]);
    let (x, y) = choose|x: DeviceId, y: DeviceId| #[trigger] waits_for(r.logs, (e, x), (e2, y));
    let (a, b) = ((e, x), (e2, y));
    assert(device_order_wait(r.logs, a, b) || host_seen_wait(r.logs, a, b)) by {
        reveal(waits_for);
        reveal(wait_kind);
    }
    if stream_wait(r.logs, a, b) && is_host(d.devices, x) {
        assert(x == y) by {
            reveal(stream_wait);
        }
        lemma_host_wait_ran(d, r, e, x, i2)
    } else if device_order_wait(r.logs, a, b) {
        lemma_device_wait_ran(d, r, e, x, y, i2)
    } else {
        lemma_seen_wait_ran(d, r, e, x, y, i2)
    }
}

/// **A chain of fences into op `i2` walks back to the trace**: its source has an op before `i2`,
/// joined to it by a fence path through trace ops. A chain of one occurrence is `i2`'s own.
pub proof fn lemma_chain_ran(d: Deployment, r: Run, p: Seq<EventRef>, i2: int) -> (i: int)
    requires
        walk_ctx(d, r),
        0 <= i2 < r.trace.ops.len(),
        p.len() >= 1,
        p.last() == op_ref(r.trace.ops[i2]),
        forall|k: int| 0 <= k < p.len() - 1 ==> #[trigger] run_fences(r).contains((p[k], p[k + 1])),
    ensures
        0 <= i <= i2,
        op_ref(r.trace.ops[i]) == p[0],
        i < i2 ==> fence_path(r, run_fences(r), i, i2),
        p.len() >= 2 ==> i < i2,
        p.len() == 1 ==> i == i2,
        p.len() >= 2 ==> exists|x: DeviceId|
            parts(d, r, p[0]).contains(x) && !r.trace.ops[i].unfinished.contains(x),
    decreases p.len(),
{
    if p.len() == 1 {
        i2
    } else {
        let q = p.drop_last();
        let e = p[p.len() - 2];
        let k0 = p.len() - 2;
        assert(run_fences(r).contains((p[k0], p[k0 + 1])));
        assert(p[k0] == e && p[k0 + 1] == p.last());
        let j = lemma_fence_source_ran(d, r, e, i2);
        assert(q.last() == op_ref(r.trace.ops[j]));
        assert forall|k: int| 0 <= k < q.len() - 1 implies #[trigger] run_fences(r).contains(
            (q[k], q[k + 1]),
        ) by {
            assert(run_fences(r).contains((p[k], p[k + 1])));
        }
        let i = lemma_chain_ran(d, r, q, j);
        assert(op_ref(r.trace.ops[i]) == p[0]);
        if q.len() == 1 {
            assert(i == j && e == p[0]);
        } else {
            assert(q[0] == p[0]);
        }
        reveal(fence_path);
        if i < j {
            let path = choose|path: Seq<int>|
                #![trigger path.len(), path[0]]
                path.len() >= 2 && path[0] == i && path.last() == j && (forall|k: int|
                    0 <= k < path.len() ==> 0 <= #[trigger] path[k] < r.trace.ops.len()) && (forall|
                    k: int,
                |
                    0 <= k < path.len() - 1 ==> #[trigger] fence_link(r, run_fences(r), path, k));
            let path2 = path.push(i2);
            assert(path2.len() >= 2 && path2[0] == i && path2.last() == i2);
            assert forall|k: int| 0 <= k < path2.len() implies 0 <= #[trigger] path2[k]
                < r.trace.ops.len() by {
                if k < path.len() {
                    assert(path2[k] == path[k]);
                }
            }
            assert forall|k: int| 0 <= k < path2.len() - 1 implies #[trigger] fence_link(
                r,
                run_fences(r),
                path2,
                k,
            ) by {
                if k < path.len() - 1 {
                    assert(fence_link(r, run_fences(r), path, k));
                    assert(path2[k] == path[k] && path2[k + 1] == path[k + 1]);
                } else {
                    assert(path2[k] == j && path2[k + 1] == i2);
                }
            }
            assert(fence_path(r, run_fences(r), i, i2));
        } else {
            assert(i == j);
            let path = seq![i, i2];
            assert(path[0] == i && path[1] == i2 && path.len() == 2 && path.last() == i2);
            assert(run_fences(r).contains((op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2]))));
            assert(fence_link(r, run_fences(r), path, 0));
            assert forall|k: int| 0 <= k < path.len() implies 0 <= #[trigger] path[k]
                < r.trace.ops.len() by {}
            assert forall|k: int| 0 <= k < path.len() - 1 implies #[trigger] fence_link(
                r,
                run_fences(r),
                path,
                k,
            ) by {}
            assert(fence_path(r, run_fences(r), i, i2));
        }
        i
    }
}

/// Every part of a trace op is logged: a GPU part by `device_ran_logged_calls`, a host part by
/// `host_parts_logged`.
proof fn lemma_op_fully_logged(d: Deployment, r: Run, i: int)
    requires
        walk_ctx(d, r),
        0 <= i < r.trace.ops.len(),
        op_in_plan(d, r.trace.ops[i]),
    ensures
        fully_logged(d, r, op_ref(r.trace.ops[i])),
{
    reveal(walk_ctx);
    lemma_submission_prefix_rules(d, r);
    reveal(host_parts_logged);
    reveal(fully_logged);
    let e = op_ref(r.trace.ops[i]);
    let q = r.invocations[e.step as int].plan as int;
    assert(r.trace.ops[i].step < r.invocations.len());
    assert(events_touch_own_devices(d));
    assert(contract_of(d, q as nat, e.unit as int).events[e.local as int].launches.len() > 0);
    assert forall|dev: DeviceId| #[trigger] parts(d, r, e).contains(dev) implies exists|n: int|
     #[trigger]
        logged(r.logs, dev, n, e) by {
        assert(parts(d, r, op_ref(r.trace.ops[i])).contains(dev));
    }
}

/// **A plan-before event of an op's own invocation has run**, in a live run too: `e1` to op `i2`'s
/// occurrence is a plan edge, and that occurrence is fully logged, so `plan_edges_logged` gives a
/// chain of fences into it, which walks back to an op of `e1` before `i2`, joined to it by a fence
/// path.
pub proof fn lemma_plan_edge_ran(d: Deployment, r: Run, e1: EventRef, i2: int) -> (i: int)
    requires
        walk_ctx(d, r),
        0 <= i2 < r.trace.ops.len(),
        op_in_plan(d, r.trace.ops[i2]),
        plan_edge(d, r, e1, op_ref(r.trace.ops[i2])),
    ensures
        0 <= i < i2,
        op_ref(r.trace.ops[i]) == e1,
        fence_path(r, run_fences(r), i, i2),
        exists|x: DeviceId| parts(d, r, e1).contains(x) && !r.trace.ops[i].unfinished.contains(x),
{
    let e2 = op_ref(r.trace.ops[i2]);
    lemma_op_fully_logged(d, r, i2);
    assert(plan_edges_logged(d, r)) by {
        reveal(walk_ctx);
        lemma_submission_prefix_rules(d, r);
    }
    assert(fence_chain(run_fences(r), e1, e2)) by {
        reveal(plan_edges_logged);
    }
    reveal(fence_chain);
    let p = choose|p: Seq<EventRef>|
        #![trigger p.len(), p[0]]
        p.len() >= 2 && p[0] == e1 && p.last() == e2 && forall|k: int|
            0 <= k < p.len() - 1 ==> #[trigger] run_fences(r).contains((p[k], p[k + 1]));
    lemma_chain_ran(d, r, p, i2)
}

/// One fence between two trace ops is a fence path.
proof fn lemma_fence_path_one(r: Run, f: Fences, i: int, i2: int)
    requires
        0 <= i < r.trace.ops.len(),
        0 <= i2 < r.trace.ops.len(),
        f.contains((op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2]))),
    ensures
        fence_path(r, f, i, i2),
{
    reveal(fence_path);
    let path = seq![i, i2];
    assert(path.len() == 2 && path[0] == i && path[1] == i2 && path.last() == i2);
    assert(fence_link(r, f, path, 0));
    assert forall|k: int| 0 <= k < path.len() implies 0 <= #[trigger] path[k]
        < r.trace.ops.len() by {}
    assert forall|k: int| 0 <= k < path.len() - 1 implies #[trigger] fence_link(r, f, path, k) by {}
}

/// One direct happens-before edge has a fence path: it is a fence, or a plan edge between the two
/// occurrences, which walks back to the earlier op (two trace ops never name one occurrence).
proof fn lemma_edge_closed(d: Deployment, r: Run, i: int, i2: int)
    requires
        walk_ctx(d, r),
        0 <= i < r.trace.ops.len(),
        0 <= i2 < r.trace.ops.len(),
        op_in_plan(d, r.trace.ops[i]),
        op_in_plan(d, r.trace.ops[i2]),
        hb_edge(d, run_fences(r), r.trace.ops[i], r.trace.ops[i2]),
    ensures
        fence_path(r, run_fences(r), i, i2),
{
    let (e1, e2) = (op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2]));
    if run_fences(r).contains((e1, e2)) {
        lemma_fence_path_one(r, run_fences(r), i, i2);
    } else {
        assert(submission_prefix_rules(d, r)) by {
            reveal(walk_ctx);
        }
        lemma_ops_name_events(d, r);
        assert(plan_edge(d, r, e1, e2));
        let j = lemma_plan_edge_ran(d, r, e1, i2);
        assert(op_ref(r.trace.ops[j]) == op_ref(r.trace.ops[i]));
        assert(j == i);
    }
}

/// **`plan_edges_in_closure` from the plan order at the level of the logs**: a plan edge between
/// two trace ops has a chain of fences in the logs (`plan_edges_logged`; the later op's occurrence
/// is fully logged, by `walk_ctx`); every link walks back to a trace op, and the chain's source is
/// the earlier op (two trace ops never name one occurrence).
pub proof fn lemma_plan_edges_closed(d: Deployment, r: Run)
    requires
        walk_ctx(d, r),
        forall|i: int| 0 <= i < r.trace.ops.len() ==> op_in_plan(d, #[trigger] r.trace.ops[i]),
    ensures
        plan_edges_in_closure(d, r, run_fences(r)),
{
    assert forall|i: int, i2: int|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && hb_edge(
            d,
            run_fences(r),
            #[trigger] r.trace.ops[i],
            #[trigger] r.trace.ops[i2],
        ) implies fence_path(r, run_fences(r), i, i2) by {
        lemma_edge_closed(d, r, i, i2);
    }
    reveal(plan_edges_in_closure);
}

// ---------------------------------------------------------------- The live run
/// Some fact that occurrence `e` needs reads a word of memory.
#[verifier::opaque]
pub open spec fn reads_a_fact(d: Deployment, r: Run, e: EventRef) -> bool {
    exists|m: Mem, f: int, x: Addr|
        0 <= f < event_of(d, r, e).int_pre.len() && #[trigger] footprint(
            m,
            r.invocations[e.step as int].args,
            event_of(d, r, e).int_pre[f],
        ).contains(x)
}

/// **Integer facts pass on one stream** (the runner's): of two entries of a GPU's log, if the one's
/// event states a fact at its end and the other's needs one that reads memory, both are on one
/// stream. So a copy that runs on the copy stream states no fact and needs none of memory.
#[verifier::opaque]
pub open spec fn facts_in_line(d: Deployment, r: Run) -> bool {
    forall|dev: DeviceId, n1: int, n2: int, e1: EventRef, e2: EventRef|
        !is_host(d.devices, dev) && #[trigger] logged(r.logs, dev, n1, e1) && #[trigger] logged(
            r.logs,
            dev,
            n2,
            e2,
        ) && event_of(d, r, e1).int_post.len() > 0 && reads_a_fact(d, r, e2) ==> entry_stream(
            r.logs[dev][n1],
        ) == entry_stream(r.logs[dev][n2])
}

/// What a run observed while invocations may be in flight gives in place of complete invocations,
/// beside the submission rules (which hold the plan's order in the logs, `plan_edges_logged`):
/// every invocation but the last logged on its devices (`invocations_logged`), and one launch for
/// an event that states integer facts at its end (`exit_facts_single_launch`).
#[verifier::opaque]
pub open spec fn live_ok(d: Deployment, r: Run) -> bool {
    &&& invocations_logged(d, r)
    &&& exit_facts_single_launch(d)
}

/// **An op whose event states integer facts at its end, and that finished on one of its parts,
/// finished**: the event has one launch (`exit_facts_single_launch`), so one part, and the op's
/// unfinished devices are among its parts (`unfinished_in_parts`).
pub proof fn lemma_post_op_finished(d: Deployment, r: Run, i: int, x: DeviceId)
    requires
        exit_facts_single_launch(d),
        plans_have_contracts(d),
        unfinished_in_parts(d, r),
        0 <= i < r.trace.ops.len(),
        is_event(d, r, op_ref(r.trace.ops[i])),
        event_of(d, r, op_ref(r.trace.ops[i])).int_post.len() > 0,
        parts(d, r, op_ref(r.trace.ops[i])).contains(x),
        !r.trace.ops[i].unfinished.contains(x),
    ensures
        finished(r.trace.ops[i]),
{
    reveal(unfinished_in_parts);
    reveal(exit_facts_single_launch);
    let o = r.trace.ops[i];
    let e = op_ref(o);
    let q = r.invocations[e.step as int].plan;
    let c = d.plans[q as int].units[e.unit as int].contract;
    assert(d.contracts.contains_key(c));
    let ev = event_of(d, r, e);
    assert(d.contracts[c].events[e.local as int] == ev);
    assert(ev.launches.len() == 1);
    lemma_one_launch_one_part(ev, x);
    assert(o.unfinished.subset_of(parts(d, r, e)));
    assert forall|y: DeviceId| !o.unfinished.contains(y) by {
        if o.unfinished.contains(y) {
            assert(parts(d, r, e).contains(y));
            lemma_one_launch_one_part(ev, y);
        }
    }
    assert(o.unfinished =~= ISet::<DeviceId>::empty());
}

/// The run's invocations all ran to the end, or the live facts hold, with what the walk back reads
/// and the assumption `device_trace_wf_ok`. (`walk_ctx` leaves that assumption out, since the order
/// of host buffers is shown from it.) The ownership induction asks this where complete invocations
/// alone would be too much to ask.
#[verifier::opaque]
pub open spec fn complete_or_live(d: Deployment, r: Run) -> bool {
    invocations_complete(d, r, r.invocations.len() - 1) || (walk_ctx(d, r) && live_ok(d, r)
        && device_trace_wf_ok(d, r))
}

} // verus!
