//! Controls of the form of a replay entry (`starts_entry`, `placed_ok`, `run_of_record`,
//! `replay_of`, `graph_of_run`): what it must count right, and what it must refuse.
use super::*;
#[cfg(verus_keep_ghost)]
use crate::runner::graph::{
    each_before_next, event_node, lemma_next_in, lemma_one_call_nodes, run_calls,
};
#[cfg(verus_keep_ghost)]
use crate::runner::order::logs::{parts_joined, plan_edges_joined};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::plan_edges::{fully_logged, plan_edge};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{
    captured_wait, device_wait, entry_edges, event_of, host_seen_wait, node_before, node_link,
    library_calls_in_line, nothing_beside_a_collective, part_link, part_path, replay_ok,
    replays_match, sent_matches, stream_wait, wait_kind, waits_for, Part, Run,
};

verus! {

/// Four launches, `[c0 on D0, c0 on D1, c1 on D0, c1 on D1]`, one replay a GPU: each GPU's log grew
/// by one entry, however the other's events lie between.
proof fn control_two_gpus_alternate(a: nat, b: nat)
    ensures
        ({
            let (d0, d1) = (LogOwner::Device(0), LogOwner::Device(1));
            let placed = seq![(d0, a), (d1, b), (d0, a), (d1, b)];
            &&& starts_entry(placed, 0) && starts_entry(placed, 1) && !starts_entry(placed, 2)
                && !starts_entry(placed, 3)
            &&& entries_started_on(placed, d0, 4) == 1 && entries_started_on(placed, d1, 4) == 1
        }),
{
    reveal(starts_entry);
    let placed = seq![
        (LogOwner::Device(0), a),
        (LogOwner::Device(1), b),
        (LogOwner::Device(0), a),
        (LogOwner::Device(1), b),
    ];
    reveal_with_fuel(prev_on, 4);
    reveal_with_fuel(entries_started_on, 5);
    assert(prev_on(placed, LogOwner::Device(0), 2) == 0);
    assert(prev_on(placed, LogOwner::Device(1), 3) == 1);
}

/// The same list with GPU 0's second launch in an entry of its own: its log grew by two, so it did
/// not go out as one replay.
proof fn control_second_entry_counted(a: nat, b: nat)
    ensures
        ({
            let (d0, d1) = (LogOwner::Device(0), LogOwner::Device(1));
            let placed = seq![(d0, a), (d1, b), (d0, a + 1), (d1, b)];
            entries_started_on(placed, d0, 4) == 2 && entries_started_on(placed, d1, 4) == 1
        }),
{
    reveal(starts_entry);
    let placed = seq![
        (LogOwner::Device(0), a),
        (LogOwner::Device(1), b),
        (LogOwner::Device(0), a + 1),
        (LogOwner::Device(1), b),
    ];
    reveal_with_fuel(prev_on, 4);
    reveal_with_fuel(entries_started_on, 5);
    assert(prev_on(placed, LogOwner::Device(0), 2) == 0);
    assert(prev_on(placed, LogOwner::Device(1), 3) == 1);
}

/// A graph in which no edge leads to the first call of an event that must come after another is not
/// the run's, on whichever GPU.
proof fn control_missing_link(
    c: RecordedGraph,
    run: Seq<RunEvent>,
    before: ISet<(int, int)>,
    q: int,
    q2: int,
)
    requires
        before.contains((q, q2)),
        0 <= q < run.len() && 0 <= q2 < run.len(),
        run[q].calls.len() > 0 && run[q2].calls.len() > 0,
        forall|a: nat| !#[trigger] c.edges.contains((a, event_node(run, q2, 0))),
    ensures
        !graph_of_run(c, run, before),
{
    reveal(graph_of_run);
    if graph_of_run(c, run, before) {
        let (a, b) = (event_node(run, q, 0), event_node(run, q2, 0));
        assert(node_before(c, a, b));
        reveal(node_before);
        let p = choose|p: Seq<nat>|
            #![trigger p.len(), p[0]]
            p.len() >= 2 && p[0] == a && p.last() == b && forall|k: int|
                0 <= k < p.len() - 1 ==> #[trigger] node_link(c, p, k);
        assert(node_link(c, p, p.len() - 2));
    }
}

/// **A graph that forks and joins is a run's, for the order it keeps, and for no more**: four
/// events of one call each, the second and third between the first and the last with no edge
/// between them, and none of them a collective or a library's call. It is not the graph of a run
/// that asks each event before the next.
proof fn control_fork(c: RecordedGraph, run: Seq<RunEvent>)
    requires
        run.len() == 4 && forall|q: int| 0 <= q < 4 ==> (#[trigger] run[q]).calls.len() == 1,
        c.nodes == run_calls(run, 4),
        forall|j: int| 0 <= j < 4 ==> (#[trigger] c.nodes[j]).comm is None,
        c.library == ISet::<nat>::empty(),
        forall|a: nat, b: nat| #[trigger]
            c.edges.contains((a, b)) <==> (a == 0 && (b == 1 || b == 2)) || ((a == 1 || a == 2) && b
                == 3),
    ensures
        graph_of_run(
            c,
            run,
            ISet::new(
                |q: (int, int)|
                    (q.0 == 0 && (q.1 == 1 || q.1 == 2)) || ((q.0 == 1 || q.0 == 2) && q.1 == 3),
            ),
        ),
        !graph_of_run(c, run, each_before_next(4)),
{
    let before = ISet::new(
        |q: (int, int)|
            (q.0 == 0 && (q.1 == 1 || q.1 == 2)) || ((q.0 == 1 || q.0 == 2) && q.1 == 3),
    );
    lemma_one_call_nodes(run);
    assert forall|q: int, q2: int, l: int, l2: int|
        #![trigger event_node(run, q, l), event_node(run, q2, l2)]
        before.contains((q, q2)) && 0 <= q < 4 && 0 <= q2 < 4 && 0 <= l < run[q].calls.len() && 0
            <= l2 < run[q2].calls.len() implies node_before(
        c,
        event_node(run, q, l),
        event_node(run, q2, l2),
    ) by {
        reveal(node_before);
        let p = seq![q as nat, q2 as nat];
        assert(c.edges.contains((p[0], p[1])));
        assert(node_link(c, p, 0));
        assert(p.len() >= 2 && p[0] == event_node(run, q, l) && p.last() == event_node(
            run,
            q2,
            l2,
        ));
    }
    reveal(graph_of_run);
    reveal(nothing_beside_a_collective);
    reveal(library_calls_in_line);
    if graph_of_run(c, run, each_before_next(4)) {
        lemma_next_in(4, 1);
        assert(node_before(c, event_node(run, 1, 0), event_node(run, 2, 0)));
        reveal(node_before);
        let p = choose|p: Seq<nat>|
            #![trigger p.len(), p[0]]
            p.len() >= 2 && p[0] == 1 && p.last() == 2 && forall|k: int|
                0 <= k < p.len() - 1 ==> #[trigger] node_link(c, p, k);
        assert(node_link(c, p, p.len() - 2));
        assert(p[p.len() - 2] == 0);
        assert(node_link(c, p, p.len() - 3));
    }
}

/// **A place that comes back is refused**: GPU 0's third event in its first entry, after another
/// entry on that log.
proof fn control_place_comes_back<B: Backend>(
    s: (Sides<B>, Sides<B>),
    k: nat,
    ws: Seq<EventWork>,
    a: nat,
)
    ensures
        ({
            let d0 = LogOwner::Device(0);
            !placed_ok(s, k, ws, seq![(d0, a), (d0, a + 1), (d0, a)], 3)
        }),
{
    reveal(starts_entry);
    let d0 = LogOwner::Device(0);
    let placed = seq![(d0, a), (d0, a + 1), (d0, a)];
    reveal_with_fuel(prev_on, 4);
    reveal_with_fuel(entries_started_on, 4);
    assert(prev_on(placed, d0, 0) == -1 && prev_on(placed, d0, 1) == 0 && prev_on(placed, d0, 2)
        == 1);
    if placed_ok(s, k, ws, placed, 3) {
        assert(placed[0].1 == log_of(s.0, d0).len());
        assert(entries_started_on(placed, d0, 2) == 2);
        assert(placed[2].1 == log_of(s.0, d0).len() + 2);
    }
}

/// **A half-placed run is refused**: a record that has evidence for part of a run has no entry that
/// replays the run.
proof fn control_half_placed(
    rec: (nat, InvocationFrame, Seq<EventWork>),
    fr: (int, Seq<RunEvent>, ISet<(int, int)>),
    s: Submission,
    caps: IMap<nat, RecordedGraph>,
    held: Seq<HeldSets>,
)
    requires
        held.len() < fr.0 + fr.1.len(),
    ensures
        !replay_of(rec, fr, s, caps, held),
{
    reveal(replay_of);
}

/// A run whose events hold different evidence is refused.
proof fn control_two_evidences(
    rec: (nat, InvocationFrame, Seq<EventWork>),
    fr: (int, Seq<RunEvent>, ISet<(int, int)>),
    s: Submission,
    caps: IMap<nat, RecordedGraph>,
    held: Seq<HeldSets>,
    q: int,
)
    requires
        fr.0 <= q < fr.0 + fr.1.len(),
        held[q] != held[fr.0],
    ensures
        !replay_of(rec, fr, s, caps, held),
{
    reveal(replay_of);
}

/// **A run does not pass over an event**: a slice with an event of another owner (a host unit, the
/// other GPU's readback) or one that is no launch is no run.
proof fn control_no_event_skipped(
    rec: (nat, InvocationFrame, Seq<EventWork>),
    first: int,
    run: Seq<RunEvent>,
    dev: DeviceId,
    e: int,
)
    requires
        first <= e < first + run.len(),
        rec.2[e].owner != rec.2[first].owner || !(rec.2[e].work is Launch),
    ensures
        !run_of_record(rec, first, run, dev),
{
    reveal(run_of_record);
    if run_of_record(rec, first, run, dev) {
        assert(run[e - first].ix == run[e - first].ix);
        assert(rec.2[first + (e - first)].owner == rec.2[first].owner);
    }
}

/// **A graph captured at other addresses is not the record's**: if one node's words are not what
/// its launch receives at the record's arguments, `replays_match` is false. So a record whose
/// buffers moved must not replay (`PackedLaunches::same_places`).
proof fn control_moved_buffer(d: Deployment, r: Run, x: DeviceId, n: int, j: int)
    requires
        r.logs.contains_key(x),
        0 <= n < r.logs[x].len(),
        r.logs[x][n] is Replay,
        0 <= j < r.logs[x][n]->Replay_launches.len(),
        ({
            let ent = r.logs[x][n];
            let (e, l) = ent->Replay_launches[j];
            let node = r.captured[(x, ent->Replay_graph)].nodes[ent->Replay_node_of[j] as int];
            node.words != coral_spec::execution::run::received(
                event_of(d, r, e).launches[l as int],
                r.invocations[e.step as int].args,
                r.invocations[e.step as int].units[e.unit as int].events[e.local as int].m0,
            )
        }),
    ensures
        !replays_match(d, r),
{
    reveal(replays_match);
    reveal(replay_ok);
    reveal(sent_matches);
    if replays_match(d, r) {
        let ent = r.logs[x][n];
        assert(ent->Replay_launches[j].0 == ent->Replay_launches[j].0);
    }
}

/// **A replay that claims no order joins nothing**: if the log of the one GPU is one replay that
/// names both ends of a plan edge and has no edges, `plan_edges_joined` is false. So the order must
/// come from the graph's edges, not from the capture's text.
proof fn control_unjoined_replay(
    d: Deployment,
    r: Run,
    x: DeviceId,
    s: Submission,
    e1: EventRef,
    e2: EventRef,
)
    requires
        r.logs == IMap::<DeviceId, SubmitLog>::empty().insert(x, seq![s]),
        s is Replay,
        entry_has(s, e2),
        entry_edges(s) == ISet::<(EventRef, EventRef)>::empty(),
        entry_waits(s) == ISet::<Wait>::empty(),
        plan_edge(d, r, e1, e2),
        fully_logged(d, r, e2),
    ensures
        !plan_edges_joined(d, r),
{
    reveal(plan_edges_joined);
    reveal(parts_joined);
    if plan_edges_joined(d, r) {
        let (y1, y2) = choose|y1: DeviceId, y2: DeviceId| #[trigger]
            part_path(r.logs, (e1, y1), (e2, y2));
        let (a, b) = ((e1, y1), (e2, y2));
        let path = choose|path: Seq<Part>|
            #![trigger path.len(), path[0]]
            path.len() >= 2 && path[0] == a && path.last() == b && forall|k: int|
                0 <= k < path.len() - 1 ==> #[trigger] part_link(r.logs, path, k);
        assert(part_link(r.logs, path, 0));
        reveal(waits_for);
        reveal(wait_kind);
        reveal(stream_wait);
        reveal(captured_wait);
        reveal(device_wait);
        reveal(host_seen_wait);
        assert(r.logs[x] == seq![s]);
    }
}

/// **A list with each GPU's launches together is in order**, though its occurrences go back once:
/// two collectives, each with an item a GPU, GPU 0's two first. An order of all occurrences would
/// refuse the list that two GPUs' replays need.
proof fn control_grouped_list(k: nat, ws: Seq<EventWork>)
    requires
        ws.len() == 4,
        ws[0].owner == LogOwner::Device(0) && ws[1].owner == LogOwner::Device(0) && ws[2].owner
            == LogOwner::Device(1) && ws[3].owner == LogOwner::Device(1),
        ws[0].unit == 0 && ws[1].unit == 1 && ws[2].unit == 0 && ws[3].unit == 1,
        forall|i: int| 0 <= i < 4 ==> (#[trigger] ws[i]).local == 0,
    ensures
        events_in_order(k, ws),
        !ref_lt(occurrence(k, ws[1]), occurrence(k, ws[2])) && occurrence(k, ws[1]) != occurrence(
            k,
            ws[2],
        ),
{
    let (o1, o2) = (occurrence(k, ws[1]), occurrence(k, ws[2]));
    assert(ws[1].local == 0 && ws[2].local == 0 && ws[0].local == 0 && ws[3].local == 0);
    assert(o1 != o2 && !ref_lt(o1, o2));
    assert forall|i: int, j: int| 0 <= i < j < ws.len() implies ref_lt(
        #[trigger] occurrence(k, ws[i]),
        #[trigger] occurrence(k, ws[j]),
    ) || (ws[i].owner is Device && ws[j].owner is Device && ws[i].owner != ws[j].owner) by {
        assert(ws[i].local == 0 && ws[j].local == 0);
    }
}

/// Two events of one GPU out of order are refused, and so is a GPU event moved across a host unit.
proof fn control_moved_over_host(k: nat, ws: Seq<EventWork>, i: int, j: int)
    requires
        0 <= i < j < ws.len(),
        ws[i].owner == ws[j].owner || ws[i].owner is Host || ws[j].owner is Host,
        ref_lt(occurrence(k, ws[j]), occurrence(k, ws[i])),
    ensures
        !events_in_order(k, ws),
{
}

} // verus!
