//! The runner's order across records, for any number of logs (one GPU, the filling host, the
//! reading host, more GPUs) and for logs that hold replayed graphs. Each log is on its queues
//! (`logs_on_streams`); the core's submission rules (`device_trace_submits_ok`) add that a log's
//! entries hold occurrences in increasing order (`logs_ordered`), that one entry holds one record's
//! occurrences, and that every part of every record is in its log.
//!
//! - `parts_ordered`: two trace ops that have a part on one queue of a log are joined by
//!   happens-before, the earlier occurrence's first: by the queue's order between two entries, by
//!   the replay's own edges inside one.
//! - `host_buffers_ordered`, the host chain rule over whole buffers, from the runner's host-buffer
//!   waits (`host_buffer_waits`): ops on one log are ordered by its stream, ops on two logs by a
//!   host-observed wait (or a `Saw`) between them.
//!
//! `host_buffers_ordered` speaks of ops of different records only; inside one record the plan
//! orders the ops that share a host buffer (`buffer_writers_ordered`). That a replay's edges are
//! the graph's is shown elsewhere (`replays_match`). The core turns the three into
//! `contracts_apart`; no permission token and no memory value is used.
//!
//! `parts_ordered` speaks of the live run: only ops already in the trace are compared, and each of
//! their parts is in its log, a GPU part by the vendor's trust assumption
//! (`device_ran_logged_calls`), a host part by the host (`host_thread_logged`'s second conjunct),
//! under the submission rules alone. `host_buffers_ordered` still takes `device_trace_submits_ok`,
//! which brings `invocations_complete`: every part of every record is in the logs, so it speaks of
//! a complete run; a record that faults half way ends the run before it. `logs_ordered` puts a duty
//! on the plans: in a served record the eager units lie wholly before or after the captured ones in
//! the unit order, or no log of it can be in order.
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::DevRange;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{host_thread_logged, HostWorkEntry};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{is_host, seal_physical, Deployment};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Addr, BufferId, DeviceId};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::plan_edges::{facts_in_line, walk_ctx};
#[cfg(verus_keep_ghost)]
use crate::runner::sides::{COPY_QUEUE, STEPS};
#[cfg(verus_keep_ghost)]
use super::host_live::lemma_path_hb;
#[cfg(verus_keep_ghost)]
use super::logs::{graphs_keep_plan, lemma_logged_order, lemma_one_log_path, logs_in_order};
#[cfg(verus_keep_ghost)]
use super::two_queues::{host_logs_ops, lemma_host_entry_one, lemma_host_owner_queue};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

mod controls;

verus! {

/// Entry `s` is a `Saw`, which starts nothing; or it is on the steps' queue, where a replay holds a
/// launch; or it is one call on the copies' queue, which a GPU has and a host has not.
// verus-lint: allow(no-new-open-spec): three cases of an entry, which the log's opaque word asks of each
pub open spec fn on_queues(s: Submission, gpu: bool) -> bool {
    ||| s is Saw
    ||| entry_stream(s) == Some(STEPS as nat) && (s is Replay ==> s->Replay_launches.len() > 0)
    ||| gpu && s is Op && entry_stream(s) == Some(COPY_QUEUE as nat)
}

/// **A log is on its queues**: every entry is. Waits and tokens are free; a `Saw` holds no part.
// verus-lint: allow(no-new-open-spec): opaque: the runner proves it per log; a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn log_on_queues(log: SubmitLog, gpu: bool) -> bool {
    forall|n: int| 0 <= n < log.len() ==> on_queues(#[trigger] log[n], gpu)
}

/// **Every log of the run is on its queues.**
// verus-lint: allow(no-new-open-spec): opaque: the runner proves it per log; a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn logs_on_streams(r: Run) -> bool {
    forall|dev: DeviceId| #[trigger] r.logs.contains_key(dev) ==> log_on_queues(r.logs[dev], true)
}

/// A wait between the occurrences of two trace ops is a fence, so the two are ordered by
/// happens-before.
proof fn lemma_wait_hb(d: Deployment, r: Run, i: int, i2: int, x: DeviceId, y: DeviceId)
    requires
        0 <= i < r.trace.ops.len(),
        0 <= i2 < r.trace.ops.len(),
        waits_for(r.logs, (op_ref(r.trace.ops[i]), x), (op_ref(r.trace.ops[i2]), y)),
    ensures
        hb(d, run_fences(r), r.trace, i, i2),
{
    let p = (op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2]));
    reveal(submitted_waits);
    assert(waits_for(r.logs, (p.0, x), (p.1, y)));
    assert(submitted_waits(r.logs).contains(p));
    reveal(run_fences);
    assert(run_fences(r).contains(p));
    assert(hb_edge(d, run_fences(r), r.trace.ops[i], r.trace.ops[i2]));
    let path = seq![i, i2];
    assert(path.len() >= 2 && path[0] == i && path.last() == i2);
    assert(forall|k: int| 0 <= k < path.len() ==> 0 <= #[trigger] path[k] < r.trace.ops.len());
    assert(forall|k: int|
        #![trigger path[k]]
        0 <= k < path.len() - 1 ==> hb_edge(
            d,
            run_fences(r),
            r.trace.ops[path[k]],
            r.trace.ops[path[k + 1]],
        ));
}

/// Two entries of one log on one stream, `n1` first, make the later part wait on the earlier: a
/// fence, so the two trace ops are ordered by happens-before.
proof fn lemma_stream_hb(d: Deployment, r: Run, i: int, i2: int, dev: DeviceId, n1: int, n2: int)
    requires
        0 <= i < r.trace.ops.len(),
        0 <= i2 < r.trace.ops.len(),
        n1 < n2,
        logged(r.logs, dev, n1, op_ref(r.trace.ops[i])),
        logged(r.logs, dev, n2, op_ref(r.trace.ops[i2])),
        entry_stream(r.logs[dev][n1]) == entry_stream(r.logs[dev][n2]),
    ensures
        hb(d, run_fences(r), r.trace, i, i2),
{
    let a = (op_ref(r.trace.ops[i]), dev);
    let b = (op_ref(r.trace.ops[i2]), dev);
    reveal(stream_wait);
    assert(n1 < n2 && logged(r.logs, a.1, n1, a.0) && logged(r.logs, b.1, n2, b.0) && entry_stream(
        r.logs[a.1][n1],
    ) == entry_stream(r.logs[a.1][n2]));
    assert(stream_wait(r.logs, a, b));
    reveal(wait_kind);
    reveal(waits_for);
    lemma_wait_hb(d, r, i, i2, dev, dev);
}

/// Happens-before is transitive.
proof fn lemma_hb_join(d: Deployment, f: Fences, t: DeviceTrace, i: int, j: int, k: int)
    requires
        hb(d, f, t, i, j),
        hb(d, f, t, j, k),
    ensures
        hb(d, f, t, i, k),
{
    // The join reads no edge: hiding hb_edge keeps its three cases out of the solver.
    hide(hb_edge);
    let p1 = choose|path: Seq<int>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == i && path.last() == j && (forall|k: int|
            0 <= k < path.len() ==> 0 <= #[trigger] path[k] < t.ops.len()) && (forall|k: int|
            #![trigger path[k]]
            0 <= k < path.len() - 1 ==> hb_edge(d, f, t.ops[path[k]], t.ops[path[k + 1]]));
    let p2 = choose|path: Seq<int>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == j && path.last() == k && (forall|k: int|
            0 <= k < path.len() ==> 0 <= #[trigger] path[k] < t.ops.len()) && (forall|k: int|
            #![trigger path[k]]
            0 <= k < path.len() - 1 ==> hb_edge(d, f, t.ops[path[k]], t.ops[path[k + 1]]));
    let p = p1 + p2.subrange(1, p2.len() as int);
    assert(p.len() == p1.len() + p2.len() - 1);
    assert forall|m: int| 0 <= m < p.len() implies 0 <= #[trigger] p[m] < t.ops.len() by {
        if m >= p1.len() {
            assert(p[m] == p2[m - p1.len() + 1]);
        }
    }
    assert forall|m: int| #![trigger p[m]] 0 <= m < p.len() - 1 implies hb_edge(
        d,
        f,
        t.ops[p[m]],
        t.ops[p[m + 1]],
    ) by {
        if m < p1.len() - 1 {
            assert(p[m] == p1[m] && p[m + 1] == p1[m + 1]);
        } else if m == p1.len() - 1 {
            assert(p[m] == p2[0] && p[m + 1] == p2[1]);
        } else {
            assert(p[m] == p2[m - p1.len() + 1] && p[m + 1] == p2[m - p1.len() + 2]);
        }
    }
    assert(p[0] == i && p.last() == p2.last());
}

/// An occurrence a log holds runs a trace op: the entry names an event of the records
/// (`submitted_launches_ok`), and every such event has an op (`invocations_complete`).
proof fn lemma_logged_op(d: Deployment, r: Run, dev: DeviceId, n: int, e: EventRef) -> (j: int)
    requires
        device_trace_submits_ok(d, r),
        logged(r.logs, dev, n, e),
    ensures
        0 <= j < r.trace.ops.len(),
        op_ref(r.trace.ops[j]) == e,
{
    lemma_submission_prefix_rules(d, r);
    reveal(entry_has);
    assert(r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len());
    match r.logs[dev][n] {
        Submission::Op { at, .. } => {
            assert(is_event(d, r, e));
        },
        Submission::Replay { launches: at, .. } => {
            let j0 = choose|j0: int| 0 <= j0 < at.len() && (#[trigger] at[j0]).0 == e;
            assert(is_event(d, r, at[j0].0));
        },
        Submission::Saw { .. } => {},
    }
    reveal(invocations_complete);
    assert(has_op(r, e.step as int, e.unit as int, e.local as int));
    reveal(has_op);
    let j = choose|j: int|
        0 <= j < r.trace.ops.len() && #[trigger] r.trace.ops[j].step == e.step as int
            && r.trace.ops[j].unit == e.unit as int && r.trace.ops[j].local == e.local as int;
    j
}

/// One entry holds occurrences of one record (`submitted_launches_ok`: an `Op` holds one
/// occurrence, a replay's launches are all of its first launch's record).
proof fn lemma_entry_one_record(
    d: Deployment,
    r: Run,
    dev: DeviceId,
    n: int,
    e1: EventRef,
    e2: EventRef,
)
    requires
        submission_prefix_rules(d, r),
        logged(r.logs, dev, n, e1),
        logged(r.logs, dev, n, e2),
    ensures
        e1.step == e2.step,
{
    lemma_submission_prefix_rules(d, r);
    reveal(entry_has);
    match r.logs[dev][n] {
        Submission::Op { at, .. } => {},
        Submission::Replay { launches: at, .. } => {
            let j1 = choose|j: int| 0 <= j < at.len() && (#[trigger] at[j]).0 == e1;
            let j2 = choose|j: int| 0 <= j < at.len() && (#[trigger] at[j]).0 == e2;
            assert(at[j1].0.step == at[0].0.step && at[j2].0.step == at[0].0.step);
        },
        Submission::Saw { .. } => {},
    }
}

/// The part of trace op `i` on a GPU is in its log, by the vendor's trust assumption
/// (`device_ran_logged_calls`) under the submission rules, the arguments and the seal. It asks
/// nothing of the host's work.
pub proof fn lemma_gpu_part_logged(d: Deployment, r: Run, i: int, dev: DeviceId) -> (n: int)
    requires
        device_ran_logged_calls(d, r) && submission_prefix_rules(d, r) && invocations_args_ok(d, r)
            && seal_physical(d),
        0 <= i < r.trace.ops.len() && !is_host(d.devices, dev),
        parts(d, r, op_ref(r.trace.ops[i])).contains(dev),
    ensures
        logged(r.logs, dev, n, op_ref(r.trace.ops[i])),
{
    let e = op_ref(r.trace.ops[i]);
    choose|n: int| #[trigger] logged(r.logs, dev, n, e) && entry_ran(d, r, dev, n, r.trace.ops[i])
}

/// The part of trace op `i` on `dev` is in `dev`'s log: a GPU part by the vendor's trust assumption
/// (`device_ran_logged_calls`, under the submission rules, the arguments and the seal), a host part
/// by the host (`host_thread_logged`, for the host work `ran` that `HostSide` names). No record
/// need have finished.
pub proof fn lemma_part_logged(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    i: int,
    dev: DeviceId,
) -> (n: int)
    requires
        device_ran_logged_calls(d, r),
        submission_prefix_rules(d, r),
        invocations_args_ok(d, r),
        seal_physical(d),
        host_thread_logged(d, r, ran),
        0 <= i < r.trace.ops.len(),
        parts(d, r, op_ref(r.trace.ops[i])).contains(dev),
    ensures
        logged(r.logs, dev, n, op_ref(r.trace.ops[i])),
{
    let e = op_ref(r.trace.ops[i]);
    if is_host(d.devices, dev) {
        reveal(host_thread_logged);
        choose|n: int| #[trigger] logged(r.logs, dev, n, e) && ran.contains_key((dev, n))
    } else {
        lemma_gpu_part_logged(d, r, i, dev)
    }
}

/// **Two ops of different records on one queue of a log are ordered by it**, the earlier record's
/// first.
proof fn lemma_one_log_hb(d: Deployment, r: Run, i: int, i2: int, dev: DeviceId, n1: int, n2: int)
    requires
        submission_prefix_rules(d, r),
        0 <= i < r.trace.ops.len(),
        0 <= i2 < r.trace.ops.len(),
        r.trace.ops[i].step < r.trace.ops[i2].step,
        logged(r.logs, dev, n1, op_ref(r.trace.ops[i])),
        logged(r.logs, dev, n2, op_ref(r.trace.ops[i2])),
        entry_stream(r.logs[dev][n1]) == entry_stream(r.logs[dev][n2]),
    ensures
        hb(d, run_fences(r), r.trace, i, i2),
{
    let (e1, e2) = (op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2]));
    if n1 == n2 {
        lemma_entry_one_record(d, r, dev, n1, e1, e2);
    }
    if n2 < n1 {
        lemma_submission_prefix_rules(d, r);
        reveal(logs_ordered);
        assert(ref_lt(e2, e1));
    }
    lemma_stream_hb(d, r, i, i2, dev, n1, n2);
}

/// **The runner orders the parts on one queue of a log** (`parts_ordered`), but for two that stand
/// side by side in one graph, of one record or of two, for any number of logs, over the live run:
/// every submitted record, the one still in flight included (it speaks only of ops already in the
/// trace). Two entries of a queue are ordered by it, and a host has one queue (`host_logs_ops`);
/// nothing is said of two entries on two queues of a GPU. Two occurrences of one replay that the
/// plan orders are ordered by the entry's own edges (`graphs_keep_plan`), and the path walks back
/// through trace ops (`lemma_path_hb`).
///
/// Of two occurrences of one replay that the plan leaves unordered nothing is said
/// (`side_by_side`): the plan's conflict check, in the core, tells their GPU bytes apart. `ran` is
/// the host work that `HostSide` names; only the half that says that every host part is logged is
/// used.
///
/// It reads the assumptions about the devices through `walk_ctx`, which hold under the submission
/// rules. So `parts_ordered` may feed the ownership and ordering proofs over the trace, never a
/// proof of a submission rule (`submission_prefix_rules`, `invocations_args_ok`).
pub proof fn lemma_parts_ordered(d: Deployment, r: Run, ran: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        logs_in_order(r) && host_logs_ops(d, r) && graphs_keep_plan(d, r),
        walk_ctx(d, r),
        host_thread_logged(d, r, ran),
    ensures
        parts_ordered(d, r),
{
    reveal(parts_ordered);
    assert forall|i: int, i2: int, dev: DeviceId|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && ref_lt(
            op_ref(r.trace.ops[i]),
            op_ref(r.trace.ops[i2]),
        ) && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(dev) && #[trigger] parts(
            d,
            r,
            op_ref(r.trace.ops[i2]),
        ).contains(dev) && !two_lines(d, r, i, i2, dev) && !side_by_side(
            d,
            r,
            dev,
            op_ref(r.trace.ops[i]),
            op_ref(r.trace.ops[i2]),
        ) implies hb(d, run_fences(r), r.trace, i, i2) by {
        reveal(walk_ctx);
        let n1 = lemma_part_logged(d, r, ran, i, dev);
        let n2 = lemma_part_logged(d, r, ran, i2, dev);
        let (a, b) = ((op_ref(r.trace.ops[i]), dev), (op_ref(r.trace.ops[i2]), dev));
        if is_host(d.devices, dev) {
            lemma_host_owner_queue(d, r, dev, (n1, n2), (a.0, b.0));
        } else {
            reveal(one_line);
            let (m1, m2) = choose|m1: int, m2: int| #[trigger]
                logged(r.logs, dev, m1, a.0) && #[trigger] logged(r.logs, dev, m2, b.0)
                    && entry_stream(r.logs[dev][m1]) == entry_stream(r.logs[dev][m2]);
            lemma_logged_order(r, dev, n1, m1, a.0, a.0);
            lemma_logged_order(r, dev, n2, m2, b.0, b.0);
        }
        if n1 == n2 {
            if is_host(d.devices, dev) {
                lemma_host_entry_one(d, r, dev, n1, (a.0, b.0));
            }
            lemma_entry_one_record(d, r, dev, n1, a.0, b.0);
            reveal(side_by_side);
        }
        lemma_one_log_path(d, r, dev, n1, n2, a.0, b.0);
        let p = choose|p: Seq<Part>|
            #![trigger p.len(), p[0]]
            p.len() >= 2 && p[0] == a && p.last() == b && forall|k: int|
                0 <= k < p.len() - 1 ==> #[trigger] part_link(r.logs, p, k);
        lemma_path_hb(d, r, i, i2, p);
    }
}

// ---------------------------------------------------------------- Host buffers
/// Log `c` has seen occurrence `o` of log `a` by its entry `nc`: an entry of `c` at or before `nc`,
/// on `nc`'s queue, waits on the host's observation of `o` on `a`, or a `Saw` of `c` before `nc`
/// holds `o`.
// verus-lint: allow(no-new-open-spec): opaque: the runner's wait; a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn occurrence_seen_by_log(
    logs: IMap<DeviceId, SubmitLog>,
    a: DeviceId,
    o: EventRef,
    c: DeviceId,
    nc: int,
) -> bool {
    ||| exists|mc: int|
        0 <= mc <= nc && entry_stream(logs[c][mc]) == entry_stream(logs[c][nc])
            && #[trigger] entry_waits(logs[c][mc]).contains(Wait::HostObserved(o, a))
    ||| exists|n0: int| 0 <= n0 < nc && #[trigger] entry_saw(logs[c][n0]).contains(o)
}

/// Ops `i` and `i2` are joined through the logs: one queue holds both, or log `a` holds `i` at `na`
/// and an occurrence `o` at `ma`, which is `i`'s own or in a later entry of its queue, log `c`
/// holds `i2` at `nc`, and `c` has seen `o` by `nc`.
// verus-lint: allow(no-new-open-spec): opaque: the two cases of host_buffer_waits; a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn joined_by_logs(r: Run, i: int, i2: int) -> bool {
    let e1 = op_ref(r.trace.ops[i]);
    let e2 = op_ref(r.trace.ops[i2]);
    ||| exists|dev: DeviceId, n1: int, n2: int| #[trigger]
        logged(r.logs, dev, n1, e1) && #[trigger] logged(r.logs, dev, n2, e2) && entry_stream(
            r.logs[dev][n1],
        ) == entry_stream(r.logs[dev][n2])
    ||| exists|a: DeviceId, na: int, ma: int, o: EventRef, c: DeviceId, nc: int| #[trigger]
        logged(r.logs, a, na, e1) && #[trigger] logged(r.logs, c, nc, e2) && #[trigger] logged(
            r.logs,
            a,
            ma,
            o,
        ) && ((na < ma && entry_stream(r.logs[a][na]) == entry_stream(r.logs[a][ma])) || o == e1)
            && #[trigger] occurrence_seen_by_log(r.logs, a, o, c, nc)
}

/// **The runner's host-buffer waits.** When trace ops `i` and `i2` of an earlier and a later record
/// touch, or state a fact about, host buffers whose ranges share a byte, one of them writing
/// (`op_host_buffer`, as in the core's rule), they are joined through the logs.
// verus-lint: allow(no-new-open-spec): opaque: the runner proves it; a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn host_buffer_waits(d: Deployment, r: Run) -> bool {
    forall|i: int, i2: int, b: BufferId, b2: BufferId, w: bool, w2: bool, x: Addr|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && r.trace.ops[i].step
            < r.trace.ops[i2].step && (w || w2) && #[trigger] op_host_buffer(d, r, i, b, w, x)
            && #[trigger] op_host_buffer(d, r, i2, b2, w2, x) ==> joined_by_logs(r, i, i2)
}

/// Trace ops `i` and `i2` clash on host buffers: an earlier and a later record's ops touch, or
/// state a fact about, host buffers whose ranges share a byte, one writing (the left side of
/// `host_buffer_waits`).
// verus-lint: allow(no-new-open-spec): opaque: host_buffer_waits's left side; a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn host_clash(d: Deployment, r: Run, i: int, i2: int) -> bool {
    &&& 0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && r.trace.ops[i].step
        < r.trace.ops[i2].step
    &&& exists|b: BufferId, b2: BufferId, w: bool, w2: bool, x: Addr|
        (w || w2) && #[trigger] op_host_buffer(d, r, i, b, w, x) && #[trigger] op_host_buffer(
            d,
            r,
            i2,
            b2,
            w2,
            x,
        )
}

/// **`host_buffer_waits` from its pairs**: every clashing pair is joined through the logs.
pub proof fn lemma_host_buffer_waits_intro(d: Deployment, r: Run)
    requires
        forall|i: int, i2: int| #[trigger] host_clash(d, r, i, i2) ==> joined_by_logs(r, i, i2),
    ensures
        host_buffer_waits(d, r),
{
    reveal(host_buffer_waits);
    assert forall|i: int, i2: int, b: BufferId, b2: BufferId, w: bool, w2: bool, x: Addr|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && r.trace.ops[i].step
            < r.trace.ops[i2].step && (w || w2) && #[trigger] op_host_buffer(d, r, i, b, w, x)
            && #[trigger] op_host_buffer(d, r, i2, b2, w2, x) implies joined_by_logs(r, i, i2) by {
        reveal(host_clash);
        assert(host_clash(d, r, i, i2));
    }
}

/// Op `i` on log `a` comes before (or is) the trace op of occurrence `o`, `i`'s own or in a later
/// entry of `a`.
proof fn lemma_up_to(
    d: Deployment,
    r: Run,
    i: int,
    a: DeviceId,
    na: int,
    ma: int,
    o: EventRef,
) -> (j: int)
    requires
        device_trace_submits_ok(d, r),
        0 <= i < r.trace.ops.len(),
        logged(r.logs, a, na, op_ref(r.trace.ops[i])),
        logged(r.logs, a, ma, o),
        (na < ma && entry_stream(r.logs[a][na]) == entry_stream(r.logs[a][ma])) || o == op_ref(
            r.trace.ops[i],
        ),
    ensures
        0 <= j < r.trace.ops.len(),
        op_ref(r.trace.ops[j]) == o,
        j == i || hb(d, run_fences(r), r.trace, i, j),
{
    if o == op_ref(r.trace.ops[i]) {
        i
    } else {
        let j = lemma_logged_op(d, r, a, ma, o);
        lemma_stream_hb(d, r, i, j, a, na, ma);
        j
    }
}

/// An entry that waits on something holds an occurrence.
proof fn lemma_waiting_entry(r: Run, c: DeviceId, mc: int, w: Wait) -> (f: EventRef)
    requires
        logs_on_streams(r),
        r.logs.contains_key(c),
        0 <= mc < r.logs[c].len(),
        entry_waits(r.logs[c][mc]).contains(w),
    ensures
        logged(r.logs, c, mc, f),
{
    reveal(logs_on_streams);
    reveal(log_on_queues);
    reveal(entry_has);
    assert(on_queues(r.logs[c][mc], true));
    match r.logs[c][mc] {
        Submission::Op { at, .. } => at,
        Submission::Replay { launches: at, .. } => {
            assert(at[0].0 == at[0].0);
            at[0].0
        },
        Submission::Saw { .. } => arbitrary(),
    }
}

/// Across two logs: from op `i` on `a` through a host-observed wait (or a `Saw`) on `c` to op `i2`.
proof fn lemma_two_logs_hb(
    d: Deployment,
    r: Run,
    i: int,
    i2: int,
    from: (DeviceId, int, int, EventRef),
    to: (DeviceId, int),
)
    requires
        logs_on_streams(r),
        device_trace_submits_ok(d, r),
        0 <= i < r.trace.ops.len(),
        0 <= i2 < r.trace.ops.len(),
        logged(r.logs, from.0, from.1, op_ref(r.trace.ops[i])),
        logged(r.logs, from.0, from.2, from.3),
        (from.1 < from.2 && entry_stream(r.logs[from.0][from.1]) == entry_stream(
            r.logs[from.0][from.2],
        )) || from.3 == op_ref(r.trace.ops[i]),
        logged(r.logs, to.0, to.1, op_ref(r.trace.ops[i2])),
        occurrence_seen_by_log(r.logs, from.0, from.3, to.0, to.1),
    ensures
        hb(d, run_fences(r), r.trace, i, i2),
{
    let (a, na, ma, o) = from;
    let (c, nc) = to;
    let e2 = op_ref(r.trace.ops[i2]);
    let j = lemma_up_to(d, r, i, a, na, ma, o);
    reveal(occurrence_seen_by_log);
    reveal(wait_kind);
    reveal(waits_for);
    reveal(host_seen_wait);
    let (pa, pb) = ((o, a), (e2, c));
    if exists|n0: int| 0 <= n0 < nc && #[trigger] entry_saw(r.logs[c][n0]).contains(o) {
        let n0 = choose|n0: int| 0 <= n0 < nc && #[trigger] entry_saw(r.logs[c][n0]).contains(o);
        assert(logged(r.logs, pb.1, nc, pb.0) && 0 <= n0 < nc && entry_saw(
            r.logs[pb.1][n0],
        ).contains(pa.0));
        assert(host_seen_wait(r.logs, pa, pb));
        lemma_wait_hb(d, r, j, i2, a, c);
        if j != i {
            lemma_hb_join(d, run_fences(r), r.trace, i, j, i2);
        }
    } else {
        let mc = choose|mc: int|
            0 <= mc <= nc && entry_stream(r.logs[c][mc]) == entry_stream(r.logs[c][nc])
                && #[trigger] entry_waits(r.logs[c][mc]).contains(Wait::HostObserved(o, a));
        if mc == nc {
            assert(logged(r.logs, pb.1, nc, pb.0) && entry_waits(r.logs[pb.1][nc]).contains(
                Wait::HostObserved(pa.0, pa.1),
            ));
            assert(host_seen_wait(r.logs, pa, pb));
            lemma_wait_hb(d, r, j, i2, a, c);
            if j != i {
                lemma_hb_join(d, run_fences(r), r.trace, i, j, i2);
            }
        } else {
            let f = lemma_waiting_entry(r, c, mc, Wait::HostObserved(o, a));
            let k = lemma_logged_op(d, r, c, mc, f);
            let pf = (f, c);
            assert(logged(r.logs, pf.1, mc, pf.0) && entry_waits(r.logs[pf.1][mc]).contains(
                Wait::HostObserved(pa.0, pa.1),
            ));
            assert(host_seen_wait(r.logs, pa, pf));
            lemma_wait_hb(d, r, j, k, a, c);
            if j != i {
                lemma_hb_join(d, run_fences(r), r.trace, i, j, k);
            }
            lemma_stream_hb(d, r, k, i2, c, mc, nc);
            lemma_hb_join(d, run_fences(r), r.trace, i, k, i2);
        }
    }
}

/// **The runner orders the ops of different records on overlapping host buffers**
/// (`host_buffers_ordered`), for any number of logs.
pub proof fn lemma_host_buffers_ordered(d: Deployment, r: Run)
    requires
        logs_on_streams(r),
        device_trace_submits_ok(d, r),
        host_buffer_waits(d, r),
    ensures
        host_buffers_ordered(d, r),
{
    reveal(host_buffers_ordered);
    reveal(host_buffer_waits);
    assert forall|i: int, i2: int, b: BufferId, b2: BufferId, w: bool, w2: bool, x: Addr|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && r.trace.ops[i].step
            < r.trace.ops[i2].step && (w || w2) && #[trigger] op_host_buffer(d, r, i, b, w, x)
            && #[trigger] op_host_buffer(d, r, i2, b2, w2, x) implies hb(
        d,
        run_fences(r),
        r.trace,
        i,
        i2,
    ) by {
        let (e1, e2) = (op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2]));
        assert(joined_by_logs(r, i, i2));
        reveal(joined_by_logs);
        if exists|dev: DeviceId, n1: int, n2: int| #[trigger]
            logged(r.logs, dev, n1, e1) && #[trigger] logged(r.logs, dev, n2, e2) && entry_stream(
                r.logs[dev][n1],
            ) == entry_stream(r.logs[dev][n2]) {
            let (dev, n1, n2) = choose|dev: DeviceId, n1: int, n2: int| #[trigger]
                logged(r.logs, dev, n1, e1) && #[trigger] logged(r.logs, dev, n2, e2)
                    && entry_stream(r.logs[dev][n1]) == entry_stream(r.logs[dev][n2]);
            lemma_one_log_hb(d, r, i, i2, dev, n1, n2);
        } else {
            let (a, na, ma, o, c, nc) = choose|
                a: DeviceId,
                na: int,
                ma: int,
                o: EventRef,
                c: DeviceId,
                nc: int,
            | #[trigger]
                logged(r.logs, a, na, e1) && #[trigger] logged(r.logs, c, nc, e2)
                    && #[trigger] logged(r.logs, a, ma, o) && ((na < ma && entry_stream(
                    r.logs[a][na],
                ) == entry_stream(r.logs[a][ma])) || o == e1) && #[trigger] occurrence_seen_by_log(
                    r.logs,
                    a,
                    o,
                    c,
                    nc,
                );
            lemma_two_logs_hb(d, r, i, i2, (a, na, ma, o), (c, nc));
        }
    }
}

} // verus!
