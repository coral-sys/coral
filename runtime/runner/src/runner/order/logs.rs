//! **The logs' order, for any number of logs, with replayed graphs** (`logs_in_order`): every entry
//! holds occurrences of the run (an `Op` one, a replay several), each log is on its queues, and its
//! entries hold occurrences in increasing order, whichever queue they are on. A replay's edges join
//! two of its own occurrences, the earlier first, and keep the plan's order of them
//! (`graphs_keep_plan`). Of two that the plan leaves unordered nothing is said: they may run side
//! by side. From the order of the entries alone come the submission rules that read only the logs'
//! order: `submissions_at_most_once` and `logs_ordered`; with every wait of an event before its
//! entry (`runner::held`), `fences_forward`. These speak of every submitted entry, so they hold of
//! a run that is still going.
//!
//! It builds the submitter's rules, so it reads only the logs and the session: it names none of the
//! six facts that rest on those rules (`device_respects_waits`, `completion_reports_truthful`,
//! `device_ran_logged_calls`, `device_trace_wf_ok`, `device_safe`, `device_ok`).
#[cfg(verus_keep_ghost)]
use crate::runner::held::waits_name_earlier;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::EventId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::plan_edges::{fence_chain, fully_logged, plan_edge, plan_edges_logged};
#[cfg(verus_keep_ghost)]
use crate::runner::order::parts::logs_on_streams;
#[cfg(verus_keep_ghost)]
use crate::runner::sides::Sides;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::Backend;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{plans_forward, Deployment};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// Occurrences `e1` and `e2` are joined by a path of `edges` (a captured graph keeps an order over
/// any number of steps, so two of them need not share an edge).
#[verifier::opaque]
pub open spec fn edge_path(edges: ISet<(EventRef, EventRef)>, e1: EventRef, e2: EventRef) -> bool {
    exists|p: Seq<EventRef>|
        #![trigger p.len(), p[0]]
        p.len() >= 2 && p[0] == e1 && p.last() == e2 && forall|k: int|
            0 <= k < p.len() - 1 ==> #[trigger] edges.contains((p[k], p[k + 1]))
}

/// **The logs are in order**: every log is on its queues; on one log an earlier entry holds, or as
/// a `Saw` lists, only occurrences before every occurrence of a later one, and what a `Saw` lists
/// is logged somewhere; in one entry every edge joins two of its occurrences, the earlier first.
/// Which of them have a path is the plan's to say (`graphs_keep_plan`).
#[verifier::opaque]
pub open spec fn logs_in_order(r: Run) -> bool {
    &&& logs_on_streams(r)
    &&& forall|x: DeviceId, n: int, n2: int, e: EventRef, e2: EventRef|
        r.logs.contains_key(x) && 0 <= n < n2 && #[trigger] entry_saw(r.logs[x][n]).contains(e)
            && #[trigger] logged(r.logs, x, n2, e2) ==> ref_lt(e, e2)
    &&& forall|x: DeviceId, n: int, e: EventRef|
        r.logs.contains_key(x) && 0 <= n < r.logs[x].len() && #[trigger] entry_saw(
            r.logs[x][n],
        ).contains(e) ==> exists|x2: DeviceId, n2: int| #[trigger] logged(r.logs, x2, n2, e)
    &&& forall|x: DeviceId, n1: int, n2: int, e1: EventRef, e2: EventRef|
        n1 < n2 && #[trigger] logged(r.logs, x, n1, e1) && #[trigger] logged(r.logs, x, n2, e2)
            ==> ref_lt(e1, e2)
    &&& forall|x: DeviceId, n: int, e1: EventRef, e2: EventRef|
        r.logs.contains_key(x) && 0 <= n < r.logs[x].len() && #[trigger] entry_edges(
            r.logs[x][n],
        ).contains((e1, e2)) ==> ref_lt(e1, e2) && logged(r.logs, x, n, e1) && logged(
            r.logs,
            x,
            n,
            e2,
        )
}

/// **A graph keeps the plan's order of its events**: two occurrences of one entry that the plan
/// orders are joined by a path of the entry's own edges, the earlier first.
// verus-lint: allow(no-new-open-spec): opaque: one quantifier over the logs; a proof reveals it
#[verifier::opaque]
pub open spec fn graphs_keep_plan(d: Deployment, r: Run) -> bool {
    forall|x: DeviceId, n: int, e1: EventRef, e2: EventRef| #[trigger]
        logged(r.logs, x, n, e1) && #[trigger] logged(r.logs, x, n, e2) && ref_lt(e1, e2)
            && plan_ordered(d, r, e1, e2) ==> edge_path(entry_edges(r.logs[x][n]), e1, e2)
}

/// Two entries of one log that hold occurrences: the earlier entry holds the earlier occurrence,
/// and one occurrence is in only one entry.
pub proof fn lemma_logged_order(r: Run, x: DeviceId, n1: int, n2: int, e1: EventRef, e2: EventRef)
    requires
        logs_in_order(r),
        logged(r.logs, x, n1, e1),
        logged(r.logs, x, n2, e2),
    ensures
        n1 < n2 ==> ref_lt(e1, e2),
        e1 == e2 ==> n1 == n2,
{
    reveal(logs_in_order);
    if e1 == e2 && n1 != n2 {
        if n1 < n2 {
            assert(ref_lt(e1, e2));
        } else {
            assert(ref_lt(e2, e1));
        }
    }
}

/// **No part is submitted twice.**
pub proof fn lemma_at_most_once(r: Run)
    requires
        logs_in_order(r),
    ensures
        submissions_at_most_once(r),
{
    reveal(submissions_at_most_once);
    assert forall|x: DeviceId, n: int, n2: int, e: EventRef| #[trigger]
        logged(r.logs, x, n, e) && #[trigger] logged(r.logs, x, n2, e) implies n == n2 by {
        lemma_logged_order(r, x, n, n2, e, e);
    }
}

/// **Each log lists its occurrences in order**; what a `Saw` lists is before what follows it and is
/// logged.
pub proof fn lemma_logs_ordered(r: Run)
    requires
        logs_in_order(r),
    ensures
        logs_ordered(r),
{
    reveal(logs_ordered);
    reveal(logs_in_order);
}

/// One wait is a part path.
proof fn lemma_one_link(logs: IMap<DeviceId, SubmitLog>, a: Part, b: Part)
    requires
        waits_for(logs, a, b),
    ensures
        part_path(logs, a, b),
{
    let p = seq![a, b];
    assert(part_link(logs, p, 0));
    assert forall|k: int| 0 <= k < p.len() - 1 implies #[trigger] part_link(logs, p, k) by {
        assert(k == 0);
    }
    assert(p.len() >= 2 && p[0] == a && p.last() == b);
}

/// One edge of a replay entry is a wait between the two parts on its device.
proof fn lemma_edge_wait(r: Run, x: DeviceId, n: int, e1: EventRef, e2: EventRef)
    requires
        logs_in_order(r),
        r.logs.contains_key(x),
        0 <= n < r.logs[x].len(),
        entry_edges(r.logs[x][n]).contains((e1, e2)),
    ensures
        waits_for(r.logs, (e1, x), (e2, x)),
{
    reveal(logs_in_order);
    reveal(waits_for);
    reveal(wait_kind);
    reveal(captured_wait);
    let (a, b) = ((e1, x), (e2, x));
    assert(logged(r.logs, a.1, n, a.0) && logged(r.logs, a.1, n, b.0) && entry_edges(
        r.logs[a.1][n],
    ).contains((a.0, b.0)));
    assert(captured_wait(r.logs, a, b));
    if stream_wait(r.logs, a, b) {
    }
}

/// A path of a replay entry's edges is a part path on its device.
proof fn lemma_edge_path(r: Run, x: DeviceId, n: int, e1: EventRef, e2: EventRef)
    requires
        logs_in_order(r),
        r.logs.contains_key(x),
        0 <= n < r.logs[x].len(),
        edge_path(entry_edges(r.logs[x][n]), e1, e2),
    ensures
        part_path(r.logs, (e1, x), (e2, x)),
{
    reveal(edge_path);
    let edges = entry_edges(r.logs[x][n]);
    let p = choose|p: Seq<EventRef>|
        #![trigger p.len(), p[0]]
        p.len() >= 2 && p[0] == e1 && p.last() == e2 && forall|k: int|
            0 <= k < p.len() - 1 ==> #[trigger] edges.contains((p[k], p[k + 1]));
    let pp = Seq::new(p.len(), |k: int| (p[k], x));
    assert forall|k: int| 0 <= k < pp.len() - 1 implies #[trigger] part_link(r.logs, pp, k) by {
        assert(edges.contains((p[k], p[k + 1])));
        lemma_edge_wait(r, x, n, p[k], p[k + 1]);
    }
    assert(pp.len() >= 2 && pp[0] == (e1, x) && pp.last() == (e2, x));
}

/// Two parts on one queue of a log, the earlier occurrence first, are joined by a part path: the
/// queue's own order between two entries, or, inside one, a path of the replay's edges where the
/// plan orders the two. Of two entries on two queues the log's order says nothing.
pub proof fn lemma_one_log_path(
    d: Deployment,
    r: Run,
    x: DeviceId,
    n1: int,
    n2: int,
    e1: EventRef,
    e2: EventRef,
)
    requires
        logs_in_order(r) && graphs_keep_plan(d, r),
        n1 != n2 || plan_ordered(d, r, e1, e2),
        logged(r.logs, x, n1, e1),
        logged(r.logs, x, n2, e2),
        entry_stream(r.logs[x][n1]) == entry_stream(r.logs[x][n2]),
        ref_lt(e1, e2),
    ensures
        part_path(r.logs, (e1, x), (e2, x)),
{
    reveal(logs_in_order);
    if n1 == n2 {
        reveal(graphs_keep_plan);
        lemma_edge_path(r, x, n1, e1, e2);
    } else {
        if n2 < n1 {
            assert(ref_lt(e2, e1));
        }
        lemma_queue_path(r.logs, x, (n1, n2), e1, e2);
    }
}

/// Two entries of one log on one queue join their parts, the earlier entry's first.
pub proof fn lemma_queue_path(
    logs: IMap<DeviceId, SubmitLog>,
    x: DeviceId,
    n: (int, int),
    e1: EventRef,
    e2: EventRef,
)
    requires
        n.0 < n.1,
        logged(logs, x, n.0, e1) && logged(logs, x, n.1, e2),
        entry_stream(logs[x][n.0]) == entry_stream(logs[x][n.1]),
    ensures
        part_path(logs, (e1, x), (e2, x)),
{
    let (a, b) = ((e1, x), (e2, x));
    reveal(waits_for);
    reveal(wait_kind);
    reveal(stream_wait);
    assert(logged(logs, a.1, n.0, a.0) && logged(logs, b.1, n.1, b.0) && entry_stream(
        logs[a.1][n.0],
    ) == entry_stream(logs[a.1][n.1]));
    assert(stream_wait(logs, a, b));
    lemma_one_link(logs, a, b);
}

/// One wait between two parts goes forward in occurrence order.
proof fn lemma_wait_forward(r: Run, a: Part, b: Part)
    requires
        logs_in_order(r),
        waits_name_earlier(r),
        waits_for(r.logs, a, b),
    ensures
        ref_lt(a.0, b.0),
{
    reveal(waits_for);
    reveal(wait_kind);
    reveal(waits_name_earlier);
    if stream_wait(r.logs, a, b) {
        reveal(stream_wait);
        let (n1, n2) = choose|n1: int, n2: int|
            n1 < n2 && #[trigger] logged(r.logs, a.1, n1, a.0) && #[trigger] logged(
                r.logs,
                b.1,
                n2,
                b.0,
            ) && entry_stream(r.logs[a.1][n1]) == entry_stream(r.logs[a.1][n2]);
        lemma_logged_order(r, a.1, n1, n2, a.0, b.0);
    } else if captured_wait(r.logs, a, b) {
        reveal(captured_wait);
        reveal(logs_in_order);
        let n = choose|n: int| #[trigger]
            logged(r.logs, a.1, n, a.0) && logged(r.logs, a.1, n, b.0) && entry_edges(
                r.logs[a.1][n],
            ).contains((a.0, b.0));
    } else if device_wait(r.logs, a, b) {
        reveal(device_wait);
        let n = choose|n: int| #[trigger]
            logged(r.logs, b.1, n, b.0) && entry_waits(r.logs[b.1][n]).contains(
                Wait::Device(a.0, a.1),
            );
        assert(wait_ref(Wait::Device(a.0, a.1)) == a.0);
    } else {
        reveal(host_seen_wait);
        reveal(logs_in_order);
        let n = choose|n: int| #[trigger]
            logged(r.logs, b.1, n, b.0) && (entry_waits(r.logs[b.1][n]).contains(
                Wait::HostObserved(a.0, a.1),
            ) || exists|n0: int|
                0 <= n0 < n && #[trigger] entry_saw(r.logs[b.1][n0]).contains(a.0));
        if !entry_waits(r.logs[b.1][n]).contains(Wait::HostObserved(a.0, a.1)) {
            let n0 = choose|n0: int|
                0 <= n0 < n && #[trigger] entry_saw(r.logs[b.1][n0]).contains(a.0);
            assert(ref_lt(a.0, b.0));
        }
        assert(wait_ref(Wait::HostObserved(a.0, a.1)) == a.0);
    }
}

/// **Every run fence points forward**, when every wait of every entry names an earlier occurrence.
pub proof fn lemma_fences_forward(r: Run)
    requires
        logs_in_order(r),
        waits_name_earlier(r),
    ensures
        fences_forward(r),
{
    reveal(run_fences);
    reveal(submitted_waits);
    assert forall|e: EventRef, e2: EventRef| #[trigger]
        run_fences(r).contains((e, e2)) implies ref_lt(e, e2) by {
        let (x, y) = choose|x: DeviceId, y: DeviceId| #[trigger] waits_for(r.logs, (e, x), (e2, y));
        lemma_wait_forward(r, (e, x), (e2, y));
    }
}

/// What a log's replays keep: each edge joins two of the entry's own occurrences, the earlier
/// first. An `Op` has no edges. Which two have a path is the plan's to say (`graphs_keep_plan`), so
/// the session's list says it, not the log. `Sides` has it in its invariant, for each log.
#[verifier::opaque]
pub open spec fn entries_wf(log: SubmitLog) -> bool {
    forall|n: int, e1: EventRef, e2: EventRef|
        0 <= n < log.len() && #[trigger] entry_edges(log[n]).contains((e1, e2)) ==> ref_lt(e1, e2)
            && entry_has(log[n], e1) && entry_has(log[n], e2)
}

/// No `Saw` lists an occurrence (a `Saw` of the session only records `Done`s it holds,
/// `Sides::saw`).
#[verifier::opaque]
pub open spec fn saws_list_nothing(logs: IMap<DeviceId, SubmitLog>) -> bool {
    forall|x: DeviceId, n: int|
        logs.contains_key(x) && 0 <= n < logs[x].len() ==> entry_saw(#[trigger] logs[x][n])
            == ISet::<EventRef>::empty()
}

/// Logs that are all empty keep it.
pub proof fn lemma_saws_list_nothing_fresh(logs: IMap<DeviceId, SubmitLog>)
    requires
        forall|x: DeviceId| #[trigger] logs.contains_key(x) ==> logs[x].len() == 0,
    ensures
        saws_list_nothing(logs),
{
    reveal(saws_list_nothing);
}

/// One more entry that lists nothing keeps it.
pub proof fn lemma_saws_list_nothing_one_more(
    logs0: IMap<DeviceId, SubmitLog>,
    dev: DeviceId,
    new: Submission,
)
    requires
        saws_list_nothing(logs0),
        logs0.contains_key(dev),
        entry_saw(new) == ISet::<EventRef>::empty(),
    ensures
        saws_list_nothing(logs0.insert(dev, logs0[dev].push(new))),
{
    reveal(saws_list_nothing);
    let logs1 = logs0.insert(dev, logs0[dev].push(new));
    assert forall|x: DeviceId, n: int|
        logs1.contains_key(x) && 0 <= n < logs1[x].len() implies entry_saw(#[trigger] logs1[x][n])
        == ISet::<EventRef>::empty() by {
        if x == dev && n == logs0[dev].len() {
            assert(logs1[x][n] == new);
        } else {
            assert(logs1[x][n] == logs0[x][n]);
        }
    }
}

/// Every occurrence a `Saw` lists is logged somewhere (over all logs; Sides names it in its
/// invariant).
#[verifier::opaque]
pub open spec fn saw_refs_logged(logs: IMap<DeviceId, SubmitLog>) -> bool {
    forall|x: DeviceId, n: int, e: EventRef|
        logs.contains_key(x) && 0 <= n < logs[x].len() && #[trigger] entry_saw(logs[x][n]).contains(
            e,
        ) ==> exists|x2: DeviceId, n2: int| #[trigger] logged(logs, x2, n2, e)
}

/// Logs that are all empty list no `Saw`.
pub proof fn lemma_saw_refs_fresh(logs: IMap<DeviceId, SubmitLog>)
    requires
        forall|x: DeviceId| #[trigger] logs.contains_key(x) ==> logs[x].len() == 0,
    ensures
        saw_refs_logged(logs),
{
    reveal(saw_refs_logged);
}

/// One more entry that sees nothing keeps every listed occurrence logged.
pub proof fn lemma_saw_refs_one_more(
    logs0: IMap<DeviceId, SubmitLog>,
    dev: DeviceId,
    new: Submission,
)
    requires
        saw_refs_logged(logs0),
        logs0.contains_key(dev),
        entry_saw(new) == ISet::<EventRef>::empty(),
    ensures
        saw_refs_logged(logs0.insert(dev, logs0[dev].push(new))),
{
    reveal(saw_refs_logged);
    let logs1 = logs0.insert(dev, logs0[dev].push(new));
    assert forall|x: DeviceId, n: int, e: EventRef|
        logs1.contains_key(x) && 0 <= n < logs1[x].len() && #[trigger] entry_saw(
            logs1[x][n],
        ).contains(e) implies exists|x2: DeviceId, n2: int| #[trigger] logged(logs1, x2, n2, e) by {
        if x == dev && n == logs0[dev].len() {
            assert(logs1[x][n] == new);
        } else {
            assert(logs1[x][n] == logs0[x][n]);
            assert(entry_saw(logs0[x][n]).contains(e));
            let (x2, n2) = choose|x2: DeviceId, n2: int| #[trigger] logged(logs0, x2, n2, e);
            if x2 == dev {
                assert(logs1[x2][n2] == logs0[x2][n2]);
            }
            assert(logged(logs1, x2, n2, e));
        }
    }
}

/// A `Saw`'s list is before every occurrence of a later entry of its log (the core's
/// `logs_ordered`, its `Saw` side; Sides' `ordered` says it once a `Saw` is made).
#[verifier::opaque]
pub open spec fn saws_before(logs: IMap<DeviceId, SubmitLog>) -> bool {
    forall|x: DeviceId, n: int, n2: int, e: EventRef, e2: EventRef|
        logs.contains_key(x) && 0 <= n < n2 && #[trigger] entry_saw(logs[x][n]).contains(e)
            && #[trigger] logged(logs, x, n2, e2) ==> ref_lt(e, e2)
}

/// **The session's logs are in order**: each on its queues, one log's entries in occurrence order
/// (`Sides::lemma_logs_ops`), and what its `Saw`s and replays keep (`Sides::lemma_shapes_ok`).
pub proof fn lemma_sides_in_order<B: Backend>(sides: &Sides<B>, r: Run)
    requires
        sides.inv(),
        sides.logs_are(r.logs),
    ensures
        logs_in_order(r),
{
    sides.lemma_logs_are_logs(r.logs);
    sides.lemma_shapes_ok();
    sides.lemma_logs_ops(r.logs);
    sides.lemma_logs_on_streams(r);
    reveal(logs_in_order);
    reveal(entries_wf);
    reveal(saw_refs_logged);
    reveal(saws_before);
    assert forall|x: DeviceId, n: int, e1: EventRef, e2: EventRef|
        r.logs.contains_key(x) && 0 <= n < r.logs[x].len() && #[trigger] entry_edges(
            r.logs[x][n],
        ).contains((e1, e2)) implies ref_lt(e1, e2) && logged(r.logs, x, n, e1) && logged(
        r.logs,
        x,
        n,
        e2,
    ) by {
        assert(entries_wf(r.logs[x]));
    }
    assert forall|x: DeviceId, n1: int, n2: int, e1: EventRef, e2: EventRef|
        n1 < n2 && #[trigger] logged(r.logs, x, n1, e1) && #[trigger] logged(
            r.logs,
            x,
            n2,
            e2,
        ) implies ref_lt(e1, e2) by {
        assert(entry_has(r.logs[x][n1], e1) && entry_has(r.logs[x][n2], e2));
    }
}

// ---------------------------------------------------------------- Plan edges, over occurrences
/// An edge of the plan is an order of the plan.
pub proof fn lemma_edge_planned(d: Deployment, r: Run, e1: EventRef, e2: EventRef)
    requires
        plans_forward(d),
        plan_edge(d, r, e1, e2),
    ensures
        plan_ordered(d, r, e1, e2),
{
    reveal(plan_ordered);
    let q = r.invocations[e2.step as int].plan as int;
    if !(e1.unit == e2.unit && event_of(d, r, e2).preds.contains(EventId(e1.local))) {
        assert(d.plans[q].sync.contains((e1.unit, e2.unit)));
        assert(e1.unit < e2.unit);
    }
}

/// One wait is a run fence.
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

/// A part path is a chain of run fences between its occurrences.
proof fn lemma_path_chain(r: Run, a: Part, b: Part)
    requires
        part_path(r.logs, a, b),
    ensures
        fence_chain(run_fences(r), a.0, b.0),
{
    reveal(fence_chain);
    let pp = choose|path: Seq<Part>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == a && path.last() == b && forall|k: int|
            0 <= k < path.len() - 1 ==> #[trigger] part_link(r.logs, path, k);
    let p = Seq::new(pp.len(), |k: int| pp[k].0);
    assert forall|k: int| 0 <= k < p.len() - 1 implies #[trigger] run_fences(r).contains(
        (p[k], p[k + 1]),
    ) by {
        assert(part_link(r.logs, pp, k));
        lemma_wait_fence(r, pp[k], pp[k + 1]);
    }
    assert(p.len() >= 2 && p[0] == a.0 && p.last() == b.0);
}

/// **Occurrence `e1` is joined to `e2` by waits**: a part path leads from a part of `e1` to a part
/// of `e2`. It says more than a chain of fences between the two (`lemma_joined_chain`): a chain may
/// enter an event of several parts at one and leave it from another, a part path may not.
// verus-lint: allow(no-new-open-spec): opaque: one quantifier; a proof reveals it
#[verifier::opaque]
pub open spec fn parts_joined(r: Run, e1: EventRef, e2: EventRef) -> bool {
    exists|x: DeviceId, y: DeviceId| #[trigger] part_path(r.logs, (e1, x), (e2, y))
}

/// **Every plan edge into an occurrence all of whose parts are logged is joined by waits**: the
/// core's `plan_edges_logged`, with the parts kept (`lemma_joined_edges_logged`).
// verus-lint: allow(no-new-open-spec): opaque: the producer's fact about the plan's order; a proof reveals it
#[verifier::opaque]
pub open spec fn plan_edges_joined(d: Deployment, r: Run) -> bool {
    forall|e1: EventRef, e2: EventRef| #[trigger]
        plan_edge(d, r, e1, e2) && fully_logged(d, r, e2) ==> parts_joined(r, e1, e2)
}

/// Joined occurrences have a chain of the run's fences between them.
proof fn lemma_joined_chain(r: Run, e1: EventRef, e2: EventRef)
    requires
        parts_joined(r, e1, e2),
    ensures
        fence_chain(run_fences(r), e1, e2),
{
    reveal(parts_joined);
    let (x, y) = choose|x: DeviceId, y: DeviceId| #[trigger] part_path(r.logs, (e1, x), (e2, y));
    lemma_path_chain(r, (e1, x), (e2, y));
}

/// **The core's `plan_edges_logged`** from plan edges joined by waits.
pub proof fn lemma_joined_edges_logged(d: Deployment, r: Run)
    requires
        plan_edges_joined(d, r),
    ensures
        plan_edges_logged(d, r),
{
    reveal(plan_edges_joined);
    reveal(plan_edges_logged);
    assert forall|e1: EventRef, e2: EventRef| #[trigger]
        plan_edge(d, r, e1, e2) && fully_logged(d, r, e2) implies fence_chain(
        run_fences(r),
        e1,
        e2,
    ) by {
        lemma_joined_chain(r, e1, e2);
    }
}

/// An entry that waits on part `a` joins it to the entry's own part of the occurrence it holds.
pub proof fn lemma_entry_wait_path(
    logs: IMap<DeviceId, SubmitLog>,
    y: DeviceId,
    n: int,
    a: Part,
    e2: EventRef,
)
    requires
        logged(logs, y, n, e2),
        entry_waits(logs[y][n]).contains(Wait::HostObserved(a.0, a.1)) || entry_waits(
            logs[y][n],
        ).contains(Wait::Device(a.0, a.1)),
    ensures
        part_path(logs, a, (e2, y)),
{
    reveal(waits_for);
    reveal(wait_kind);
    let b = (e2, y);
    if entry_waits(logs[y][n]).contains(Wait::HostObserved(a.0, a.1)) {
        reveal(host_seen_wait);
        assert(logged(logs, b.1, n, b.0) && entry_waits(logs[b.1][n]).contains(
            Wait::HostObserved(a.0, a.1),
        ));
        assert(host_seen_wait(logs, a, b));
    } else {
        reveal(device_wait);
        assert(logged(logs, b.1, n, b.0) && entry_waits(logs[b.1][n]).contains(
            Wait::Device(a.0, a.1),
        ));
        assert(device_wait(logs, a, b));
    }
    assert(waits_for(logs, a, b));
    lemma_one_link(logs, a, b);
}

/// **A plan edge on one queue of a log is joined by waits**: the later event's entry comes after
/// the earlier event's, or one replay holds both.
pub proof fn lemma_edge_chain(
    d: Deployment,
    r: Run,
    y: DeviceId,
    n: (int, int),
    e1: EventRef,
    e2: EventRef,
)
    requires
        logs_in_order(r) && graphs_keep_plan(d, r),
        logged(r.logs, y, n.0, e1) && logged(r.logs, y, n.1, e2),
        entry_stream(r.logs[y][n.0]) == entry_stream(r.logs[y][n.1]),
        ref_lt(e1, e2) && plan_ordered(d, r, e1, e2),
    ensures
        parts_joined(r, e1, e2),
{
    reveal(parts_joined);
    lemma_one_log_path(d, r, y, n.0, n.1, e1, e2);
}

/// **An event whose entry waits on a part of another is joined to it.**
pub proof fn lemma_wait_chain(r: Run, y: DeviceId, n: int, a: Part, e2: EventRef)
    requires
        logged(r.logs, y, n, e2),
        entry_waits(r.logs[y][n]).contains(Wait::HostObserved(a.0, a.1)) || entry_waits(
            r.logs[y][n],
        ).contains(Wait::Device(a.0, a.1)),
    ensures
        parts_joined(r, a.0, e2),
{
    reveal(parts_joined);
    lemma_entry_wait_path(r.logs, y, n, a, e2);
}

/// **A plan edge through a later entry of its source's log**: the later event's entry waits on
/// occurrence `e0` (a held `Done` or ticket), and `e0` is at or after `e1` on `e1`'s queue of its
/// log (the runner holds the host's latest `Done`, which covers every earlier fill through the host
/// log's one queue).
pub proof fn lemma_edge_chain_via(
    r: Run,
    y: DeviceId,
    n: int,
    e2: EventRef,
    src: (DeviceId, int, EventRef),
    via: (int, EventRef),
)
    requires
        logs_in_order(r),
        logged(r.logs, y, n, e2),
        logged(r.logs, src.0, src.1, src.2),
        logged(r.logs, src.0, via.0, via.1),
        src.2 == via.1 || src.1 < via.0,
        entry_stream(r.logs[src.0][src.1]) == entry_stream(r.logs[src.0][via.0]),
        ref_lt(via.1, e2),
        entry_waits(r.logs[y][n]).contains(Wait::HostObserved(via.1, src.0)) || entry_waits(
            r.logs[y][n],
        ).contains(Wait::Device(via.1, src.0)),
    ensures
        parts_joined(r, src.2, e2),
{
    reveal(parts_joined);
    let (y1, n1, e1, n0, e0) = (src.0, src.1, src.2, via.0, via.1);
    lemma_entry_wait_path(r.logs, y, n, (e0, y1), e2);
    if e1 != e0 {
        lemma_queue_path(r.logs, y1, (n1, n0), e1, e0);
        lemma_part_path_join(r.logs, (e1, y1), (e0, y1), (e2, y));
    }
}

/// A part path's chain, joined: one path after another is a path.
pub proof fn lemma_part_path_join(logs: IMap<DeviceId, SubmitLog>, a: Part, b: Part, c: Part)
    requires
        part_path(logs, a, b),
        part_path(logs, b, c),
    ensures
        part_path(logs, a, c),
{
    let p1 = choose|p: Seq<Part>|
        #![trigger p.len(), p[0]]
        p.len() >= 2 && p[0] == a && p.last() == b && forall|k: int|
            0 <= k < p.len() - 1 ==> #[trigger] part_link(logs, p, k);
    let p2 = choose|p: Seq<Part>|
        #![trigger p.len(), p[0]]
        p.len() >= 2 && p[0] == b && p.last() == c && forall|k: int|
            0 <= k < p.len() - 1 ==> #[trigger] part_link(logs, p, k);
    let p = p1 + p2.drop_first();
    assert forall|k: int| 0 <= k < p.len() - 1 implies #[trigger] part_link(logs, p, k) by {
        if k < p1.len() - 1 {
            assert(part_link(logs, p1, k));
            assert(p[k] == p1[k] && p[k + 1] == p1[k + 1]);
        } else if k == p1.len() - 1 {
            assert(part_link(logs, p2, 0));
            assert(p[k] == b && p2[0] == b && p[k + 1] == p2[1]);
        } else {
            let k2 = k - p1.len() + 1;
            assert(part_link(logs, p2, k2));
            assert(p[k] == p2[k2] && p[k + 1] == p2[k2 + 1]);
        }
    }
    assert(p.len() >= 2 && p[0] == a && p.last() == c);
}

} // verus!
