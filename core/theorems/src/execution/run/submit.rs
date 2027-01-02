//! Proofs about what `coral_spec::execution::run::submit` defines, and what only they name.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "spec and proof items, erased by plain cargo")
)]
use coral_spec::execution::run::submit::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::*;
use crate::execution::memory::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::host_buffers_have_one_use;
#[cfg(verus_keep_ghost)]
use crate::execution::run::plan_edges::{lemma_plan_edges_closed, walk_ctx};
use crate::execution::run::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

mod comm_order;
mod graph_controls;
mod kept_controls;
mod one_op_controls;
mod slots;
pub use comm_order::*;
pub use slots::*;

verus! {

/// Step `k` of `path` is a fence between the occurrences of its two trace ops. (A function of its
/// own, so the path's quantifier triggers on it and not on `path[k]`, which the step itself
/// mentions at `k + 1`.)
pub open spec fn fence_link(r: Run, f: Fences, path: Seq<int>, k: int) -> bool {
    f.contains((op_ref(r.trace.ops[path[k]]), op_ref(r.trace.ops[path[k + 1]])))
}

/// The occurrences of trace ops `i` and `i2` are joined by a chain of fences through trace ops.
#[verifier::opaque]
pub open spec fn fence_path(r: Run, f: Fences, i: int, i2: int) -> bool {
    exists|path: Seq<int>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == i && path.last() == i2 && (forall|k: int|
            0 <= k < path.len() ==> 0 <= #[trigger] path[k] < r.trace.ops.len()) && (forall|k: int|
            0 <= k < path.len() - 1 ==> #[trigger] fence_link(r, f, path, k))
}

/// Every direct happens-before edge between two trace ops (an event's predecessor, a plan sync
/// edge, a fence) is in the transitive closure of `f` through trace ops. Not a rule: it follows
/// from `plan_edges_logged` with the assumptions about what ran (`lemma_plan_edges_closed`), which
/// the proof of a rule may not use.
#[verifier::opaque]
pub open spec fn plan_edges_in_closure(d: Deployment, r: Run, f: Fences) -> bool {
    forall|i: int, i2: int|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && hb_edge(
            d,
            f,
            #[trigger] r.trace.ops[i],
            #[trigger] r.trace.ops[i2],
        ) ==> fence_path(r, f, i, i2)
}

/// A finished staged op did all a running one may (`staged_partial_ok`).
pub proof fn lemma_staged_partial(o: DeviceOp)
    requires
        staged_ok(o),
    ensures
        staged_partial_ok(o),
{
    reveal(staged_partial_ok);
    reveal(staged_ok);
}

/// A part some part waits on through the device was logged on its own device.
pub proof fn lemma_wait_logged(d: Deployment, r: Run, a: Part, b: Part) -> (n: int)
    requires
        waits_named(d, r),
        device_order_wait(r.logs, a, b),
    ensures
        logged(r.logs, a.1, n, a.0),
{
    reveal(stream_wait);
    reveal(captured_wait);
    reveal(device_wait);
    reveal(waits_named);
    if stream_wait(r.logs, a, b) {
        let (n1, n2) = choose|n1: int, n2: int|
            n1 < n2 && #[trigger] logged(r.logs, a.1, n1, a.0) && #[trigger] logged(
                r.logs,
                b.1,
                n2,
                b.0,
            ) && entry_stream(r.logs[a.1][n1]) == entry_stream(r.logs[a.1][n2]);
        n1
    } else if captured_wait(r.logs, a, b) {
        let n = choose|n: int| #[trigger]
            logged(r.logs, a.1, n, a.0) && logged(r.logs, a.1, n, b.0) && entry_edges(
                r.logs[a.1][n],
            ).contains((a.0, b.0));
        n
    } else {
        let n = choose|n: int| #[trigger]
            logged(r.logs, b.1, n, b.0) && entry_waits(r.logs[b.1][n]).contains(
                Wait::Device(a.0, a.1),
            );
        let w = Wait::Device(a.0, a.1);
        assert(entry_waits(r.logs[b.1][n]).contains(w));
        let n0 = choose|n0: int| #[trigger] logged(r.logs, wait_dev(w), n0, wait_ref(w));
        n0
    }
}

/// A logged occurrence is an occurrence of the run.
pub proof fn lemma_logged_event(d: Deployment, r: Run, dev: DeviceId, n: int, e: EventRef)
    requires
        submitted_launches_ok(d, r),
        logged(r.logs, dev, n, e),
    ensures
        is_event(d, r, e),
{
    reveal(entry_has);
    assert(r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len());
    let s = r.logs[dev][n];
    match s {
        Submission::Op { at, .. } => {
            assert(at == e);
        },
        Submission::Replay { launches: at, .. } => {
            let j = choose|j: int| 0 <= j < at.len() && (#[trigger] at[j]).0 == e;
            assert(is_event(d, r, at[j].0));
        },
        Submission::Saw { .. } => {},
    }
}

/// **On a complete run the existence clause follows from the order of pairs**: every part a device
/// wait names was logged, so it is an occurrence of the run that its device takes part in, and
/// every such occurrence of a complete run has a trace op.
pub proof fn lemma_device_waits_ran_complete(d: Deployment, r: Run)
    requires
        submission_prefix_rules(d, r),
        invocations_complete(d, r, r.invocations.len() - 1),
        forall|i: int, i2: int, d1: DeviceId, d2: DeviceId|
            0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && !is_host(d.devices, d1)
                && !is_host(d.devices, d2) && #[trigger] device_order_wait(
                r.logs,
                (op_ref(r.trace.ops[i]), d1),
                (op_ref(r.trace.ops[i2]), d2),
            ) ==> i < i2 && !r.trace.ops[i].unfinished.contains(d1),
    ensures
        device_waits_ran(d, r),
{
    reveal(device_waits_ran);
    lemma_submission_prefix_rules(d, r);
    assert forall|i2: int, e: EventRef, d1: DeviceId, d2: DeviceId|
        0 <= i2 < r.trace.ops.len() && !is_host(d.devices, d1) && !is_host(d.devices, d2)
            && #[trigger] device_order_wait(
            r.logs,
            (e, d1),
            (op_ref(r.trace.ops[i2]), d2),
        ) implies exists|i: int|
        0 <= i < i2 && #[trigger] op_ref(r.trace.ops[i]) == e
            && !r.trace.ops[i].unfinished.contains(d1) by {
        let n = lemma_wait_logged(d, r, (e, d1), (op_ref(r.trace.ops[i2]), d2));
        lemma_logged_event(d, r, d1, n, e);
        lemma_event_op(d, r, r.invocations.len() - 1, e.step as int, e.unit as int, e.local as int);
        let i = choose|i: int|
            0 <= i < r.trace.ops.len() && #[trigger] r.trace.ops[i].step == e.step
                && r.trace.ops[i].unit == e.unit && r.trace.ops[i].local == e.local;
        assert(op_ref(r.trace.ops[i]) == e);
        assert(device_order_wait(
            r.logs,
            (op_ref(r.trace.ops[i]), d1),
            (op_ref(r.trace.ops[i2]), d2),
        ));
    }
}

/// A launch whose terms read no word receives the same words at every memory.
pub proof fn lemma_received_no_words(l: Launch, args: Args, m0: Mem, m1: Mem)
    requires
        launch_terms_static(l),
    ensures
        received(l, args, m0) == received(l, args, m1),
{
    reveal(launch_terms_static);
    reveal(received);
    assert forall|i: int| 0 <= i < l.slots.len() implies #[trigger] received(l, args, m0)[i]
        == received(l, args, m1)[i] by {
        match l.slots[i] {
            ArgSlot::Ptr { offset, .. } => lemma_affine_no_words(
                m0,
                m1,
                args,
                Seq::empty(),
                offset,
            ),
            ArgSlot::Scalar { value, .. } => lemma_affine_no_words(
                m0,
                m1,
                args,
                Seq::empty(),
                value,
            ),
            ArgSlot::Null => {},
        }
    }
    assert(received(l, args, m0) =~= received(l, args, m1));
}

/// Occurrence `e`'s part sits at position `(n, j)` of device `dev`'s log: entry `n` is an `Op` at
/// `e` (`j == 0`), or a replay whose op `j` is at `e`. Replay ops are in capture order.
pub open spec fn logged_at(
    logs: IMap<DeviceId, SubmitLog>,
    dev: DeviceId,
    n: int,
    j: int,
    e: EventRef,
) -> bool {
    &&& logs.contains_key(dev) && 0 <= n < logs[dev].len()
    &&& match logs[dev][n] {
        Submission::Op { at, .. } => j == 0 && at == e,
        Submission::Replay { launches: at, .. } => 0 <= j < at.len() && at[j].0 == e,
        Submission::Saw { .. } => false,
    }
}

/// The submission rules, opened.
pub proof fn lemma_submission_prefix_rules(d: Deployment, r: Run)
    requires
        submission_prefix_rules(d, r),
    ensures
        submitted_launches_ok(d, r),
        submissions_at_most_once(r),
        logs_ordered(r),
        waits_named(d, r),
        replays_match(d, r),
        comm_ordered(d, r),
        uploads_staged(d, r),
        tokens_ok(r),
        slots_kept(d, r),
        host_order_ok(d, r),
        host_waits_ran(d, r),
        host_parts_logged(d, r),
        waits_cover_hb(d, r),
        waits_backed_by_tokens(d, r),
        fences_forward(r),
        forall|i: int|
            #![trigger r.trace.ops[i]]
            0 <= i < r.trace.ops.len() ==> r.trace.ops[i].step < r.invocations.len()
                && r.trace.ops[i].plan == r.invocations[r.trace.ops[i].step as int].plan
                && r.trace.ops[i].unit < r.invocations[r.trace.ops[i].step as int].units.len()
                && r.trace.ops[i].local
                < r.invocations[r.trace.ops[i].step as int].units[r.trace.ops[i].unit as int].events.len(),
        forall|i: int, i2: int|
            0 <= i < i2 < r.trace.ops.len() ==> (#[trigger] r.trace.ops[i]).step != (
            #[trigger] r.trace.ops[i2]).step || r.trace.ops[i].unit != r.trace.ops[i2].unit
                || r.trace.ops[i].local != r.trace.ops[i2].local,
{
    reveal(submission_prefix_rules);
    reveal(ops_name_events);
}

/// The device trace linearizes happens-before, from the device's order and the submitted waits. The
/// proof of `theorem_physical_safety` uses it.
pub proof fn lemma_device_trace_linearizes(d: Deployment, r: Run)
    requires
        invocations_args_ok(d, r),
        seal_physical(d),
        device_trace_ok(d, r),
        run_wf(d, r),
    ensures
        device_trace_linearizes_hb(d, r),
{
    lemma_device_trace_ops_wf(d, r);
    lemma_device_trace_linearizes_hb(d, r);
}

/// **Engine half, Obligation: every invocation but the last is logged on its devices**: for every
/// invocation before the last one, every event of it and every device in its parts that is not a
/// host, some entry of that device's log names the occurrence. The device half of
/// `invocations_complete`'s first clause, for all invocations but the last, with no word of the
/// trace: invocations are submitted one after the other and only the last may be partial (after an
/// `Err`). Host parts are left out: an invocation's host read is handed over after its copy back
/// lands, which may be after the next invocation. Not in `submission_prefix_rules`.
#[verifier::opaque]
pub open spec fn invocations_logged(d: Deployment, r: Run) -> bool {
    forall|k2: int, u: int, j: int, dev: DeviceId|
        0 <= k2 && k2 + 1 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len() && 0 <= j
            < r.invocations[k2].units[u].events.len() && #[trigger] parts(
            d,
            r,
            EventRef { step: k2 as nat, unit: u as nat, local: j as nat },
        ).contains(dev) && !is_host(d.devices, dev) ==> exists|n: int| #[trigger]
            logged(r.logs, dev, n, EventRef { step: k2 as nat, unit: u as nat, local: j as nat })
}

/// `invocations_complete`, opened: parts handed over, and every op of those invocations finished.
pub proof fn lemma_invocations_complete(d: Deployment, r: Run, k: int)
    requires
        invocations_complete(d, r, k),
    ensures
        forall|k2: int, u: int, j: int, dev: DeviceId|
            0 <= k2 <= k && k2 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len() && 0
                <= j < r.invocations[k2].units[u].events.len() && #[trigger] parts(
                d,
                r,
                EventRef { step: k2 as nat, unit: u as nat, local: j as nat },
            ).contains(dev) ==> exists|n: int| #[trigger]
                logged(
                    r.logs,
                    dev,
                    n,
                    EventRef { step: k2 as nat, unit: u as nat, local: j as nat },
                ),
        forall|i: int|
            0 <= i < r.trace.ops.len() && (#[trigger] r.trace.ops[i]).step <= k ==> finished(
                r.trace.ops[i],
            ),
{
    reveal(invocations_complete);
}

/// An event of an invocation that ran to the end has a trace op.
pub proof fn lemma_event_op(d: Deployment, r: Run, k: int, k2: int, u: int, j: int)
    requires
        invocations_complete(d, r, k),
        0 <= k2 <= k,
        k2 < r.invocations.len(),
        0 <= u < r.invocations[k2].units.len(),
        0 <= j < r.invocations[k2].units[u].events.len(),
    ensures
        exists|i: int|
            0 <= i < r.trace.ops.len() && #[trigger] r.trace.ops[i].step == k2
                && r.trace.ops[i].unit == u && r.trace.ops[i].local == j,
{
    reveal(invocations_complete);
    reveal(has_op);
    assert(has_op(r, k2, u, j));
}

/// **When every invocation ran to the end, two of the three facts about host work follow from the
/// third**: every occurrence a host log names has an op, which `host_order_ok` places, and every
/// part of every op is logged.
pub proof fn lemma_host_facts_complete(d: Deployment, r: Run)
    requires
        submitted_launches_ok(d, r),
        ops_name_events(r),
        host_order_ok(d, r),
        invocations_complete(d, r, r.invocations.len() - 1),
    ensures
        host_waits_ran(d, r),
        host_parts_logged(d, r),
{
    reveal(ops_name_events);
    assert(host_waits_ran(d, r)) by {
        reveal(host_waits_ran);
        reveal(host_order_ok);
        assert forall|h: DeviceId, n: int, n2: int, e: EventRef, i2: int|
            is_host(d.devices, h) && n < n2 && 0 <= i2 < r.trace.ops.len() && #[trigger] logged(
                r.logs,
                h,
                n,
                e,
            ) && #[trigger] logged(r.logs, h, n2, op_ref(r.trace.ops[i2])) implies exists|i: int|
            0 <= i < i2 && #[trigger] op_ref(r.trace.ops[i]) == e
                && !r.trace.ops[i].unfinished.contains(h) by {
            lemma_logged_event(d, r, h, n, e);
            lemma_event_op(
                d,
                r,
                r.invocations.len() - 1,
                e.step as int,
                e.unit as int,
                e.local as int,
            );
            let i = choose|i: int|
                0 <= i < r.trace.ops.len() && #[trigger] r.trace.ops[i].step == e.step
                    && r.trace.ops[i].unit == e.unit && r.trace.ops[i].local == e.local;
            assert(op_ref(r.trace.ops[i]) == e);
            assert(logged(r.logs, h, n, op_ref(r.trace.ops[i])));
        }
    }
    reveal(host_parts_logged);
    assert forall|i: int, dev: DeviceId|
        0 <= i < r.trace.ops.len() && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(dev)
            && is_host(d.devices, dev) implies exists|n: int| #[trigger]
        logged(r.logs, dev, n, op_ref(r.trace.ops[i])) by {
        let o = r.trace.ops[i];
        reveal(invocations_complete);
        let (k2, u, j) = (o.step as int, o.unit as int, o.local as int);
        assert(EventRef { step: k2 as nat, unit: u as nat, local: j as nat } == op_ref(o));
        assert(parts(d, r, EventRef { step: k2 as nat, unit: u as nat, local: j as nat }).contains(
            dev,
        ));
    }
}

/// `ops_name_events`, opened: every op names an event of its invocation, and no two ops name one.
pub proof fn lemma_ops_name_events(d: Deployment, r: Run)
    requires
        submission_prefix_rules(d, r),
    ensures
        forall|i: int|
            #![trigger r.trace.ops[i]]
            0 <= i < r.trace.ops.len() ==> r.trace.ops[i].step < r.invocations.len()
                && r.trace.ops[i].plan == r.invocations[r.trace.ops[i].step as int].plan
                && r.trace.ops[i].unit < r.invocations[r.trace.ops[i].step as int].units.len()
                && r.trace.ops[i].local
                < r.invocations[r.trace.ops[i].step as int].units[r.trace.ops[i].unit as int].events.len(),
        forall|i: int, i2: int|
            0 <= i < i2 < r.trace.ops.len() ==> (#[trigger] r.trace.ops[i]).step != (
            #[trigger] r.trace.ops[i2]).step || r.trace.ops[i].unit != r.trace.ops[i2].unit
                || r.trace.ops[i].local != r.trace.ops[i2].local,
{
    reveal(submission_prefix_rules);
    reveal(ops_name_events);
}

/// A logged occurrence is an event of the invocations, its unit's contract is the deployment's, and
/// its local event is in range.
proof fn lemma_logged_in_plan(d: Deployment, r: Run, x: DeviceId, n: int, e: EventRef)
    requires
        submitted_launches_ok(d, r),
        logged(r.logs, x, n, e),
    ensures
        is_event(d, r, e),
        d.contracts.contains_key(
            plan_unit(d, r.invocations[e.step as int].plan, e.unit as int).contract,
        ),
{
    reveal(entry_has);
    match r.logs[x][n] {
        Submission::Op { at, .. } => {},
        Submission::Replay { launches: at, .. } => {
            let j = choose|j: int| 0 <= j < at.len() && (#[trigger] at[j]).0 == e;
        },
        Submission::Saw { .. } => {},
    }
}

/// **The trace names events of its invocations**, from the logs: every op of the trace names an
/// event of its invocation and is in its plan (`op_in_plan`). For any run, the one still going
/// included.
pub proof fn lemma_ops_in_plan_by_logs(d: Deployment, r: Run)
    requires
        device_trace_logged(d, r),
        submitted_launches_ok(d, r),
    ensures
        forall|i: int|
            #![trigger r.trace.ops[i]]
            0 <= i < r.trace.ops.len() ==> r.trace.ops[i].step < r.invocations.len()
                && r.trace.ops[i].plan == r.invocations[r.trace.ops[i].step as int].plan
                && r.trace.ops[i].unit < r.invocations[r.trace.ops[i].step as int].units.len()
                && r.trace.ops[i].local
                < r.invocations[r.trace.ops[i].step as int].units[r.trace.ops[i].unit as int].events.len(),
        forall|i: int| 0 <= i < r.trace.ops.len() ==> op_in_plan(d, #[trigger] r.trace.ops[i]),
{
    reveal(device_trace_logged);
    reveal(op_logged);
    assert forall|i: int| #![trigger r.trace.ops[i]] 0 <= i < r.trace.ops.len() implies {
        &&& r.trace.ops[i].step < r.invocations.len() && r.trace.ops[i].plan
            == r.invocations[r.trace.ops[i].step as int].plan
        &&& r.trace.ops[i].unit < r.invocations[r.trace.ops[i].step as int].units.len()
        &&& r.trace.ops[i].local
            < r.invocations[r.trace.ops[i].step as int].units[r.trace.ops[i].unit as int].events.len()
        &&& op_in_plan(d, r.trace.ops[i])
    } by {
        let e = op_ref(r.trace.ops[i]);
        assert(op_logged(r, i));
        let (x, n) = choose|x: DeviceId, n: int| #[trigger] logged(r.logs, x, n, e);
        lemma_logged_in_plan(d, r, x, n, e);
    }
}

/// **The trace names events of its invocations, each once**, from the logs: every op of the trace
/// names an event of its invocation, no two the same (`ops_name_events`), and each is in its plan
/// (`op_in_plan`). For any run, the one still going included.
pub proof fn lemma_ops_named_by_logs(d: Deployment, r: Run)
    requires
        device_trace_logged(d, r),
        submissions_at_most_once(r),
        submitted_launches_ok(d, r),
        replays_match(d, r),
        comm_ordered(d, r),
        seal_physical(d),
        host_buffers_have_one_use(d),
    ensures
        ops_name_events(r),
        forall|i: int| 0 <= i < r.trace.ops.len() ==> op_in_plan(d, #[trigger] r.trace.ops[i]),
{
    lemma_ops_in_plan_by_logs(d, r);
    reveal(device_trace_logged);
    reveal(ops_name_events);
}

/// Device ops linearize happens-before: a direct edge orders them in the trace.
pub open spec fn device_trace_linearizes_hb(d: Deployment, r: Run) -> bool {
    forall|i: int, i2: int|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && hb_edge(
            d,
            run_fences(r),
            #[trigger] r.trace.ops[i],
            #[trigger] r.trace.ops[i2],
        ) ==> i < i2
}

/// The trace is well formed: the device half and our host half together. Both halves are trusted
/// only of a run with no data race in which every op met its entry facts, so whoever reads the
/// assumptions proves that first (`lemma_ownership_live`).
pub proof fn lemma_device_trace_wf(d: Deployment, r: Run)
    requires
        back_to_back(d, r),
        host_back_to_back(d, r),
    ensures
        device_trace_wf(r.trace),
{
    reveal(host_back_to_back);
    reveal(back_to_back);
    assert forall|i: int| 0 <= i < r.trace.ops.len() implies same_outside(
        #[trigger] r.trace.ops[i].event.m0,
        r.trace.ops[i].event.m1,
        r.trace.ops[i].event.stores,
    ) by {
        if op_on_host(d, r.trace.ops[i]) {
        } else {
        }
    }
}

/// Every op is in range and ops of one invocation share its plan: from the invocations' shape and
/// arguments, the sealed plans, and the submitter's one-to-one map from ops to record events.
pub proof fn lemma_device_trace_ops_wf(d: Deployment, r: Run)
    requires
        plans_have_contracts(d),
        run_wf(d, r),
        invocations_args_ok(d, r),
        submission_prefix_rules(d, r),
    ensures
        device_trace_ops_wf(d, r.trace),
{
    lemma_ops_name_events(d, r);
    assert(invocations_ok(d, r));
    assert forall|i: int| 0 <= i < r.trace.ops.len() implies op_in_plan(
        d,
        #[trigger] r.trace.ops[i],
    ) by {
        let o = r.trace.ops[i];
        let k = o.step as int;
        assert(invocation_shape_ok(d, r.invocations[k]));
        assert(invocation_args_ok(d, r.invocations[k]));
    }
}

/// A run fence between two trace ops orders them in the trace: a device-side wait by
/// `device_respects_waits`, a host-seen one by the tokens the waiting entry's call held
/// (`waits_backed_by_tokens`, `completion_reports_truthful`).
pub proof fn lemma_fence_step(d: Deployment, r: Run, i: int, i2: int)
    requires
        device_respects_waits(d, r),
        completion_reports_truthful(d, r),
        submission_prefix_rules(d, r),
        0 <= i < r.trace.ops.len(),
        0 <= i2 < r.trace.ops.len(),
        run_fences(r).contains((op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2]))),
        invocations_args_ok(d, r),
        seal_physical(d),
    ensures
        i < i2,
{
    reveal(wait_kind);
    reveal(run_fences);
    reveal(submitted_waits);
    let e1 = op_ref(r.trace.ops[i]);
    let e2 = op_ref(r.trace.ops[i2]);
    let (x, y) = choose|x: DeviceId, y: DeviceId| #[trigger] waits_for(r.logs, (e1, x), (e2, y));
    reveal(waits_for);
    if device_order_wait(r.logs, (e1, x), (e2, y)) {
        if !is_host(d.devices, x) && !is_host(d.devices, y) {
            assert(i < i2);
        } else {
            lemma_host_device_wait(d, r, i, i2, x, y);
        }
    } else {
        lemma_host_seen_step(d, r, i, i2, x, y);
    }
}

/// A device-kind wait with a host at one end orders its ops: two entries of a host log run in order
/// (ours); a host log holds no replay; and a device wait never names a host part nor sits in a host
/// entry (`waits_named`).
proof fn lemma_host_device_wait(d: Deployment, r: Run, i: int, i2: int, x: DeviceId, y: DeviceId)
    requires
        submission_prefix_rules(d, r),
        0 <= i < r.trace.ops.len(),
        0 <= i2 < r.trace.ops.len(),
        device_order_wait(r.logs, (op_ref(r.trace.ops[i]), x), (op_ref(r.trace.ops[i2]), y)),
        is_host(d.devices, x) || is_host(d.devices, y),
    ensures
        i < i2,
{
    let e1 = op_ref(r.trace.ops[i]);
    let e2 = op_ref(r.trace.ops[i2]);
    lemma_submission_prefix_rules(d, r);
    reveal(host_order_ok);
    reveal(waits_named);
    if stream_wait(r.logs, (e1, x), (e2, y)) {
        reveal(stream_wait);
        let (n1, n2) = choose|n1: int, n2: int|
            n1 < n2 && #[trigger] logged(r.logs, x, n1, e1) && #[trigger] logged(r.logs, y, n2, e2)
                && entry_stream(r.logs[x][n1]) == entry_stream(r.logs[x][n2]);
        assert(is_host(d.devices, x));
    } else if captured_wait(r.logs, (e1, x), (e2, y)) {
        reveal(captured_wait);
        let n = choose|n: int| #[trigger]
            logged(r.logs, x, n, e1) && logged(r.logs, x, n, e2) && entry_edges(
                r.logs[x][n],
            ).contains((e1, e2));
        assert(r.logs[x][n] is Replay);
        assert(!is_host(d.devices, x));
    } else {
        reveal(device_wait);
        let n = choose|n: int| #[trigger]
            logged(r.logs, y, n, e2) && entry_waits(r.logs[y][n]).contains(Wait::Device(e1, x));
        assert(wait_dev(Wait::Device(e1, x)) == x);
    }
}

/// A host-seen wait between two trace ops orders them: the waiting entry's call held `Done` for the
/// part (or for every part, for another device or a `Saw`), which `completion_reports_truthful`
/// turns into trace order.
proof fn lemma_host_seen_step(d: Deployment, r: Run, i: int, i2: int, x: DeviceId, y: DeviceId)
    requires
        invocations_args_ok(d, r),
        seal_physical(d),
        completion_reports_truthful(d, r),
        submission_prefix_rules(d, r),
        0 <= i < r.trace.ops.len(),
        0 <= i2 < r.trace.ops.len(),
        host_seen_wait(r.logs, (op_ref(r.trace.ops[i]), x), (op_ref(r.trace.ops[i2]), y)),
    ensures
        i < i2,
{
    reveal(host_seen_wait);
    reveal(waits_backed_by_tokens);
    reveal(complete);
    reveal(completion_reports_truthful);
    reveal(host_order_ok);
    let e1 = op_ref(r.trace.ops[i]);
    let e2 = op_ref(r.trace.ops[i2]);
    {
        lemma_submission_prefix_rules(d, r);
        let n = choose|n: int| #[trigger]
            logged(r.logs, y, n, e2) && (entry_waits(r.logs[y][n]).contains(
                Wait::HostObserved(e1, x),
            ) || exists|n0: int| 0 <= n0 < n && #[trigger] entry_saw(r.logs[y][n0]).contains(e1));
        if entry_waits(r.logs[y][n]).contains(Wait::HostObserved(e1, x)) {
            if x == y {
                assert(knew_done(r, y, n, e1, y));
            } else {
                assert(complete(d, r, r.sid, done_at(r, y, n), e1));
                let y0 = event_of(d, r, e1).launches[0].device;
                assert(parts(d, r, e1).contains(y0));
                assert(done_at(r, y, n).contains((r.sid, e1, y0)));
                assert(knew_done(r, y, n, e1, y0));
            }
        } else {
            let n0 = choose|n0: int|
                0 <= n0 < n && #[trigger] entry_saw(r.logs[y][n0]).contains(e1);
            assert(complete(d, r, r.sid, done_at(r, y, n0), e1));
            let y0 = event_of(d, r, e1).launches[0].device;
            assert(parts(d, r, e1).contains(y0));
            assert(done_at(r, y, n0).contains((r.sid, e1, y0)));
            assert(knew_done(r, y, n0, e1, y0));
        }
    }
}

/// A wait between two parts orders their ops in the trace.
pub proof fn lemma_part_link_order(d: Deployment, r: Run, a: Part, b: Part, i: int, j: int)
    requires
        invocations_args_ok(d, r),
        seal_physical(d),
        device_trace_ok(d, r),
        waits_for(r.logs, a, b),
        0 <= i < r.trace.ops.len(),
        0 <= j < r.trace.ops.len(),
        op_ref(r.trace.ops[i]) == a.0,
        op_ref(r.trace.ops[j]) == b.0,
    ensures
        i < j,
{
    reveal(run_fences);
    reveal(submitted_waits);
    let p = (op_ref(r.trace.ops[i]), op_ref(r.trace.ops[j]));
    assert(a == (p.0, a.1) && b == (p.1, b.1));
    assert(waits_for(r.logs, (p.0, a.1), (p.1, b.1)));
    assert(submitted_waits(r.logs).contains(p));
    lemma_fence_step(d, r, i, j);
}

/// The waiting part of a wait is in its device's log, so it is an occurrence of the run and has a
/// trace op.
pub proof fn lemma_waiter_op(d: Deployment, r: Run, a: Part, b: Part)
    requires
        device_trace_ok(d, r),
        waits_for(r.logs, a, b),
    ensures
        exists|j: int| 0 <= j < r.trace.ops.len() && #[trigger] op_ref(r.trace.ops[j]) == b.0,
{
    reveal(wait_kind);
    reveal(stream_wait);
    reveal(captured_wait);
    reveal(device_wait);
    reveal(host_seen_wait);
    reveal(entry_has);
    reveal(waits_for);
    lemma_submission_prefix_rules(d, r);
    let n = choose|n: int| #[trigger] logged(r.logs, b.1, n, b.0);
    assert(is_event(d, r, b.0)) by {
        match r.logs[b.1][n] {
            Submission::Op { .. } => {},
            Submission::Replay { launches: at, .. } => {
                let j = choose|j: int| 0 <= j < at.len() && (#[trigger] at[j]).0 == b.0;
                assert(is_event(d, r, at[j].0));
            },
            Submission::Saw { .. } => {},
        }
    }
    let e = b.0;
    let (k, u, l) = (e.step as int, e.unit as int, e.local as int);
    assert(0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() && 0 <= l
        < r.invocations[k].units[u].events.len());
    lemma_event_op(d, r, r.invocations.len() - 1, k, u, l);
    assert(exists|i: int|
        0 <= i < r.trace.ops.len() && #[trigger] r.trace.ops[i].step == k && r.trace.ops[i].unit
            == u && r.trace.ops[i].local == l);
    let j = choose|j: int|
        0 <= j < r.trace.ops.len() && #[trigger] r.trace.ops[j].step == k && r.trace.ops[j].unit
            == u && r.trace.ops[j].local == l;
    assert(op_ref(r.trace.ops[j]) == e);
}

/// A part path orders the ops of its ends in the trace.
pub proof fn lemma_part_path_order(d: Deployment, r: Run, path: Seq<Part>, m: int, i: int, j: int)
    requires
        invocations_args_ok(d, r),
        seal_physical(d),
        device_trace_ok(d, r),
        forall|k: int| 0 <= k < path.len() - 1 ==> #[trigger] part_link(r.logs, path, k),
        1 <= m < path.len(),
        0 <= i < r.trace.ops.len(),
        0 <= j < r.trace.ops.len(),
        op_ref(r.trace.ops[i]) == path[0].0,
        op_ref(r.trace.ops[j]) == path[m].0,
    ensures
        i < j,
    decreases m,
{
    assert(part_link(r.logs, path, m - 1));
    if m == 1 {
        lemma_part_link_order(d, r, path[0], path[1], i, j);
    } else {
        assert(part_link(r.logs, path, m - 2));
        lemma_waiter_op(d, r, path[m - 2], path[m - 1]);
        let j0 = choose|j0: int|
            0 <= j0 < r.trace.ops.len() && #[trigger] op_ref(r.trace.ops[j0]) == path[m - 1].0;
        lemma_part_path_order(d, r, path, m - 1, i, j0);
        lemma_part_link_order(d, r, path[m - 1], path[m], j0, j);
    }
}

/// `Done` covers what came before it: if the call of entry `held` held `Done` for part `b` (its own
/// device's part, or with `Done` for every part of `b`'s occurrence), every part `a` with a part
/// path to `b` has its effects before that entry and every later one of the log (`ops`: `a`'s op
/// and an op of entry `n2`). So one ticket per device and invocation, on its last entry, is enough.
/// A lemma from the trusted assumptions, not a new assumption.
pub proof fn lemma_done_covers(
    d: Deployment,
    r: Run,
    held: (DeviceId, int),
    n2: int,
    a: Part,
    b: Part,
    ops: (int, int),
)
    requires
        invocations_args_ok(d, r),
        seal_physical(d),
        device_trace_ok(d, r),
        knew_done(r, held.0, held.1, b.0, b.1),
        b.1 == held.0 || complete(d, r, r.sid, done_at(r, held.0, held.1), b.0),
        part_path(r.logs, a, b),
        held.1 <= n2,
        0 <= ops.0 < r.trace.ops.len(),
        0 <= ops.1 < r.trace.ops.len(),
        op_ref(r.trace.ops[ops.0]) == a.0,
        logged(r.logs, held.0, n2, op_ref(r.trace.ops[ops.1])),
    ensures
        ops.0 < ops.1,
{
    reveal(completion_reports_truthful);
    reveal(host_order_ok);
    let path = choose|path: Seq<Part>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == a && path.last() == b && forall|k: int|
            0 <= k < path.len() - 1 ==> #[trigger] part_link(r.logs, path, k);
    let m = path.len() - 1;
    assert(part_link(r.logs, path, m - 1));
    lemma_waiter_op(d, r, path[m - 1], path[m]);
    let i2 = choose|i2: int|
        0 <= i2 < r.trace.ops.len() && #[trigger] op_ref(r.trace.ops[i2]) == path[m].0;
    lemma_part_path_order(d, r, path, m, ops.0, i2);
    lemma_submission_prefix_rules(d, r);
    assert(op_ref(r.trace.ops[i2]) == b.0);
    assert(knew_done(r, held.0, held.1, b.0, b.1));
}

/// A fence path is increasing in the trace.
pub proof fn lemma_fence_path_order(d: Deployment, r: Run, path: Seq<int>, n: int)
    requires
        invocations_args_ok(d, r),
        seal_physical(d),
        device_respects_waits(d, r),
        completion_reports_truthful(d, r),
        submission_prefix_rules(d, r),
        2 <= n <= path.len(),
        forall|k: int| 0 <= k < path.len() ==> 0 <= #[trigger] path[k] < r.trace.ops.len(),
        forall|k: int| 0 <= k < path.len() - 1 ==> #[trigger] fence_link(r, run_fences(r), path, k),
    ensures
        path[0] < path[n - 1],
    decreases n,
{
    assert(0 <= path[n - 2] < r.trace.ops.len() && 0 <= path[n - 1] < r.trace.ops.len());
    assert(fence_link(r, run_fences(r), path, n - 2));
    lemma_fence_step(d, r, path[n - 2], path[n - 1]);
    if n > 2 {
        lemma_fence_path_order(d, r, path, n - 1);
    }
}

/// The device's order and the engine's waits give `device_trace_linearizes_hb`: a direct
/// happens-before edge orders its ops in the trace.
pub proof fn lemma_device_trace_linearizes_hb(d: Deployment, r: Run)
    requires
        invocations_args_ok(d, r),
        seal_physical(d),
        device_respects_waits(d, r),
        completion_reports_truthful(d, r),
        submission_prefix_rules(d, r),
        device_ran_logged_calls(d, r),
        forall|i: int| 0 <= i < r.trace.ops.len() ==> op_in_plan(d, #[trigger] r.trace.ops[i]),
    ensures
        device_trace_linearizes_hb(d, r),
{
    assert(walk_ctx(d, r)) by {
        reveal(walk_ctx);
    }
    lemma_submission_prefix_rules(d, r);
    lemma_plan_edges_closed(d, r);
    reveal(plan_edges_in_closure);
    reveal(fence_path);
    assert forall|i: int, i2: int|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && hb_edge(
            d,
            run_fences(r),
            #[trigger] r.trace.ops[i],
            #[trigger] r.trace.ops[i2],
        ) implies i < i2 by {
        assert(fence_path(r, run_fences(r), i, i2));
        let path = choose|path: Seq<int>|
            #![trigger path.len(), path[0]]
            path.len() >= 2 && path[0] == i && path.last() == i2 && (forall|k: int|
                0 <= k < path.len() ==> 0 <= #[trigger] path[k] < r.trace.ops.len()) && (forall|
                k: int,
            |
                0 <= k < path.len() - 1 ==> #[trigger] fence_link(r, run_fences(r), path, k));
        lemma_fence_path_order(d, r, path, path.len() as int);
    }
}

/// Along a non-host device dependency prefix `path`, if `path[m]` is in the trace at `im`, then
/// `path[0]` ran and finished good in the trace strictly before `im`. Does not require
/// `invocations_complete`.
proof fn lemma_device_prefix_ran(d: Deployment, r: Run, path: Seq<Part>, m: int, im: int) -> (i0:
    int)
    requires
        submission_prefix_rules(d, r),
        invocations_args_ok(d, r),
        seal_physical(d),
        device_respects_waits(d, r),
        1 <= m < path.len(),
        forall|k: int|
            0 <= k < path.len() - 1 ==> #[trigger] device_prefix_link(d, r.logs, path, k),
        0 <= im < r.trace.ops.len(),
        op_ref(r.trace.ops[im]) == path[m].0,
    ensures
        0 <= i0 < im,
        op_ref(r.trace.ops[i0]) == path[0].0,
        !r.trace.ops[i0].unfinished.contains(path[0].1),
    decreases m,
{
    reveal(device_waits_ran);
    assert(device_prefix_link(d, r.logs, path, m - 1));
    assert(device_order_wait(r.logs, path[m - 1], (op_ref(r.trace.ops[im]), path[m].1)));
    let prev = choose|i: int|
        0 <= i < im && #[trigger] op_ref(r.trace.ops[i]) == path[m - 1].0
            && !r.trace.ops[i].unfinished.contains(path[m - 1].1);
    if m == 1 {
        prev
    } else {
        lemma_device_prefix_ran(d, r, path, m - 1, prev)
    }
}

/// **The all-before-good completion duty** (`completion_prefix_good`) follows directly from
/// `completion_reports_truthful` and `device_respects_waits` on any prefix run, without assuming
/// `invocations_complete`. Whenever a device completion report (`Done`) is held for a device part
/// `b`, both `b` and every earlier device part `a` in `b`'s stream or dependency prefix ran and
/// finished good before `b` and before every later op logged on the holding device.
pub proof fn theorem_completion_prefix_good(d: Deployment, r: Run)
    requires
        completion_reports_truthful(d, r),
        device_respects_waits(d, r),
    ensures
        completion_prefix_good(d, r),
{
    reveal(completion_prefix_good);
    reveal(completion_reports_truthful);
    reveal(device_prefix_path);
    if submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d) {
        assert forall|dev: DeviceId, n: int, a: Part, b: Part| #[trigger]
            knew_done(r, dev, n, b.0, b.1) && !is_host(d.devices, b.1)
                && #[trigger] device_prefix_path(d, r.logs, a, b) implies exists|ia: int, ib: int|
            0 <= ia <= ib < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[ia]) == a.0
                && !r.trace.ops[ia].unfinished.contains(a.1) && op_ref(#[trigger] r.trace.ops[ib])
                == b.0 && !r.trace.ops[ib].unfinished.contains(b.1) && (a == b || ia < ib)
                && forall|n2: int, i2: int|
                (b.1 == dev || complete(d, r, r.sid, done_at(r, dev, n), b.0)) && n <= n2 && 0 <= i2
                    < r.trace.ops.len() && #[trigger] logged(
                    r.logs,
                    dev,
                    n2,
                    op_ref(r.trace.ops[i2]),
                ) ==> ib < i2 by {
            let ib = choose|i: int|
                0 <= i < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i]) == b.0
                    && !r.trace.ops[i].unfinished.contains(b.1);
            assert forall|n2: int, i2: int|
                (b.1 == dev || complete(d, r, r.sid, done_at(r, dev, n), b.0)) && n <= n2 && 0 <= i2
                    < r.trace.ops.len() && #[trigger] logged(
                    r.logs,
                    dev,
                    n2,
                    op_ref(r.trace.ops[i2]),
                ) implies ib < i2 by {
                assert(op_ref(r.trace.ops[ib]) == b.0);
                assert(knew_done(r, dev, n, b.0, b.1));
            }
            if a == b {
                assert(0 <= ib <= ib < r.trace.ops.len());
                assert(op_ref(r.trace.ops[ib]) == a.0 && op_ref(r.trace.ops[ib]) == b.0);
            } else {
                let path = choose|path: Seq<Part>|
                    #![trigger path.len(), path[0]]
                    path.len() >= 2 && path[0] == a && path.last() == b && forall|k: int|
                        0 <= k < path.len() - 1 ==> #[trigger] device_prefix_link(
                            d,
                            r.logs,
                            path,
                            k,
                        );
                let ia = lemma_device_prefix_ran(d, r, path, path.len() - 1, ib);
                assert(op_ref(r.trace.ops[ia]) == a.0 && op_ref(r.trace.ops[ib]) == b.0);
            }
        }
    }
}

} // verus!
