//! **The core's `comm_ordered`: every GPU makes its collective calls on a communicator in one order
//! and skips none**, from the session's list, in the last record too, however far that was
//! submitted.
//!
//! An entry that holds the later event was placed by an item of the list (`lemma_holder`). The
//! earlier event has an item on the same GPU (`lemma_part_listed`), either before it in the same
//! record (`events_in_order`), or in an earlier record, which ran to its end. A record places its
//! items in order, so the earlier one is placed and its entry is in the log (`submissions_logged`).
//! The log's own queue puts its call first (`logs_in_order`), or the replay's edges do, since the
//! plan orders the two (`joints_ordered`, `graphs_keep_plan`). The copies' queue holds no
//! collective (`copies_plain`).
//!
//! It reads only where the records' events went and what the plans say of them: it names no trust
//! assumption about what ran.
#[cfg(verus_keep_ghost)]
use super::edges_logged::{holder, lemma_holder, recs_in_order};
#[cfg(verus_keep_ghost)]
use super::kept::{
    lemma_submission_logged, submissions_logged, submissions_numbered, LoggedHostRead,
    InvocationSubmission,
};
#[cfg(verus_keep_ghost)]
use super::last_use::pairs::lemma_one_owner_id;
#[cfg(verus_keep_ghost)]
use super::listed::{lemma_listed_done, lemma_listed_entries, listed, subs_fit};
#[cfg(verus_keep_ghost)]
use super::logged_all::{
    exit_reads_on_hosts, lemma_part_listed, records_cover, records_done, steps_of_subs, ExitReads,
};
use super::*;
#[cfg(verus_keep_ghost)]
use crate::runner::order::logs::{edge_path, graphs_keep_plan, lemma_logged_order, logs_in_order};
#[cfg(verus_keep_ghost)]
use crate::runner::order::parts::logs_on_streams;
#[cfg(verus_keep_ghost)]
use crate::runner::order::two_queues::{
    off_step_stream, copies_plain, lemma_joints_planned, lemma_logged_event,
    lemma_one_off_step_stream,
};
#[cfg(verus_keep_ghost)]
use crate::runner::order::in_graph::earlier_logged;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::joints_ordered;
#[cfg(verus_keep_ghost)]
use crate::runner::plan_meet::read_of;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    contract_of, event_launches_ok, is_host, launched_on, launches_span_devices, plan_event,
    seal_physical, Deployment,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::SubmittedInvocation;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;

verus! {

/// Two events that one queue of a log holds: the queue's order, or, where the plan orders them, the
/// edges of the replay that holds both, put the earlier one's call first.
proof fn lemma_one_log_calls(
    d: Deployment,
    r: Run,
    y: DeviceId,
    n1: int,
    n2: int,
    e1: EventRef,
    e2: EventRef,
)
    requires
        logs_in_order(r),
        logged(r.logs, y, n1, e1),
        logged(r.logs, y, n2, e2),
        entry_stream(r.logs[y][n1]) == entry_stream(r.logs[y][n2]),
        ref_lt(e1, e2),
        graphs_keep_plan(d, r) && (n1 != n2 || plan_ordered(d, r, e1, e2)),
    ensures
        call_path(r.logs, (e1, y), (e2, y)),
{
    reveal(call_path);
    let (a, b) = ((e1, y), (e2, y));
    if n1 == n2 {
        let edges = entry_edges(r.logs[y][n1]);
        assert(edge_path(edges, e1, e2)) by {
            reveal(graphs_keep_plan);
        }
        reveal(edge_path);
        let p = choose|p: Seq<EventRef>|
            #![trigger p.len(), p[0]]
            p.len() >= 2 && p[0] == e1 && p.last() == e2 && forall|k: int|
                0 <= k < p.len() - 1 ==> #[trigger] edges.contains((p[k], p[k + 1]));
        let path = Seq::new(p.len(), |k: int| (p[k], y));
        assert forall|k: int| 0 <= k < path.len() - 1 implies #[trigger] call_link(
            r.logs,
            path,
            k,
        ) by {
            assert(edges.contains((p[k], p[k + 1])));
            let (u, v) = (path[k], path[k + 1]);
            assert(logged(r.logs, u.1, n1, u.0) && logged(r.logs, u.1, n1, v.0)) by {
                reveal(logs_in_order);
            }
            assert(captured_wait(r.logs, u, v)) by {
                reveal(captured_wait);
            }
        }
        assert(path.len() >= 2 && path[0] == a && path.last() == b);
    } else {
        lemma_logged_order(r, y, n2, n1, e2, e1);
        assert(n1 < n2);
        assert(stream_wait(r.logs, a, b)) by {
            assert(logged(r.logs, a.1, n1, a.0) && logged(r.logs, b.1, n2, b.0));
            reveal(stream_wait);
        }
        lemma_stream_calls(r.logs, a, b);
    }
}

/// The device whose log is the run's log at GPU `y`.
pub(super) proof fn lemma_gpu_owner<B: Backend>(
    d: Deployment,
    s: Sides<B>,
    logs: IMap<DeviceId, SubmitLog>,
    y: DeviceId,
) -> (owner: LogOwner)
    requires
        s.inv(),
        s.logs_are(logs),
        logs.contains_key(y),
        !is_host(d.devices, y),
        forall|j: int|
            0 <= j < s.hosts().len() ==> is_host(d.devices, (#[trigger] s.hosts()[j]).host()),
    ensures
        owner is Device,
        owner_in(s, owner) && owner_id(s, owner) == y && logs[y] == log_of(s, owner),
{
    s.lemma_owners_fit();
    reveal(Sides::logs_are);
    assert(exists|i: int|
        0 <= i < s.devices().len() && #[trigger] s.devices()[i].view().device == y);
    let i = choose|i: int|
        0 <= i < s.devices().len() && #[trigger] s.devices()[i].view().device == y;
    LogOwner::Device(i as usize)
}

/// **No earlier part is left out**: a GPU whose log holds a part of event `e2` holds its part of
/// every earlier event of the run that has one there.
pub proof fn lemma_earlier_part_logged<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    xs: ExitReads,
    d: Deployment,
    r: Run,
    at: (DeviceId, EventRef, EventRef),
)
    requires
        listed(k, s, l, d),
        s.inv() && s.logs_are(r.logs),
        logs_in_order(r),
        steps_of_subs(d, r, l.2),
        records_cover(d, s, xs, l.0, l.2),
        exit_reads_on_hosts(d, xs),
        forall|j: int|
            0 <= j < s.hosts().len() ==> is_host(d.devices, (#[trigger] s.hosts()[j]).host()),
        !is_host(d.devices, at.0),
        is_event(d, r, at.1) && is_event(d, r, at.2),
        ref_lt(at.1, at.2),
        parts(d, r, at.1).contains(at.0),
        part_logged(r.logs, (at.2, at.0)),
    ensures
        part_logged(r.logs, (at.1, at.0)),
{
    let (y, e1, e2) = at;
    let recs = l.0;
    let n = choose|n: int| #[trigger] logged(r.logs, y, n, e2);
    assert(logged(r.logs, y, n, e2)) by {
        reveal(part_logged);
    }
    let owner = lemma_gpu_owner(d, s, r.logs, y);
    assert(recs.len() == l.2.len() && submissions_numbered(recs)) by {
        reveal(listed);
        reveal(subs_fit);
    }
    assert(recs.len() == r.invocations.len()) by {
        reveal(steps_of_subs);
    }
    lemma_listed_done(k, s, l, d, r);
    assert(recs_in_order(recs)) by {
        lemma_listed_entries(k, s, l, d);
        reveal(recs_in_order);
    }
    // The later event's item, placed at the entry.
    let place = (owner, n, e2);
    assert(exists|q: int, i: int| #[trigger] holder(s, recs, place, (q, i))) by {
        reveal(listed);
        lemma_holder(k, s, recs, l.1, r, place);
    }
    let (q2, i2) = choose|q: int, i: int| #[trigger] holder(s, recs, place, (q, i));
    // The earlier event's item, on the same GPU.
    let q1 = e1.step as int;
    let p = r.invocations[q1].plan;
    assert(!read_of(xs(p as int), e1.unit as int)) by {
        reveal(exit_reads_on_hosts);
        assert(event_of(d, r, e1) == contract_of(d, p, e1.unit as int).events[e1.local as int]);
        assert(launched_on(contract_of(d, p, e1.unit as int).events[e1.local as int], y));
    }
    let i1 = lemma_part_listed(d, r, s, xs, (recs, l.2), e1, y);
    lemma_one_owner_id(s, recs[q1].ws[i1].owner, owner);
    assert(recs[q1].k == q1 && recs[q2].k == q2) by {
        reveal(submissions_numbered);
    }
    assert(q2 == e2.step);
    assert(i1 < recs[q1].placed.len()) by {
        if q1 < q2 {
            // An earlier record was submitted whole.
            reveal(records_done);
            assert(recs[q1].placed.len() == recs[q1].ws.len());
        } else {
            // One record: its items on one GPU are in order, and it placed them in order.
            assert(q1 == q2);
            assert(events_in_order(recs[q1].k, recs[q1].ws)) by {
                reveal(recs_in_order);
            }
            assert(occurrence(q1 as nat, recs[q1].ws[i1]) == e1 && occurrence(
                q1 as nat,
                recs[q1].ws[i2],
            ) == e2);
            assert(i1 < i2);
        }
    }
    assert(submissions_logged(s, recs)) by {
        reveal(listed);
    }
    lemma_submission_logged(s, recs, q1, i1);
    let n1 = recs[q1].placed[i1].1 as int;
    let part = (e1, y);
    assert(logged(r.logs, part.1, n1, part.0));
    reveal(part_logged);
}

/// Two events of one replay that name a communicator are ordered by the plan: each launches on
/// several GPUs (`event_launches_ok`), and any two such events that share one are ordered
/// (`joints_ordered`).
proof fn lemma_graph_calls_planned(
    d: Deployment,
    r: Run,
    y: DeviceId,
    n: int,
    e1: EventRef,
    e2: EventRef,
)
    requires
        seal_physical(d) && joints_ordered(d) && submitted_launches_ok(d, r),
        logged(r.logs, y, n, e1) && logged(r.logs, y, n, e2),
        e1 != e2 && comm_of(d, r, e1) is Some && comm_of(d, r, e2) is Some,
    ensures
        plan_ordered(d, r, e1, e2),
{
    lemma_logged_event(d, r, y, n, e1);
    lemma_logged_event(d, r, y, n, e2);
    assert(e1.step == e2.step) by {
        reveal(entry_has);
        match r.logs[y][n] {
            Submission::Replay { launches: at, .. } => {
                let j1 = choose|j: int| 0 <= j < at.len() && (#[trigger] at[j]).0 == e1;
                let j2 = choose|j: int| 0 <= j < at.len() && (#[trigger] at[j]).0 == e2;
                assert(at[j1].0.step == at[0].0.step && at[j2].0.step == at[0].0.step);
            },
            _ => {},
        }
    }
    lemma_comm_joint(d, r, e1);
    lemma_comm_joint(d, r, e2);
    lemma_joints_planned(d, r, e1, e2, y);
}

/// An event that names a communicator launches more than once.
proof fn lemma_comm_joint(d: Deployment, r: Run, e: EventRef)
    requires
        seal_physical(d),
        is_event(d, r, e),
        comm_of(d, r, e) is Some,
    ensures
        event_of(d, r, e).launches.len() > 1,
{
    let (q, u, j) = (r.invocations[e.step as int].plan, e.unit as int, e.local as int);
    let ev = contract_of(d, q, u).events[j];
    let qi = q as int;
    assert(contract_of(d, qi as nat, u).events[j] == ev && ev == event_of(d, r, e));
    assert(event_launches_ok(d.devices, d.plans[qi].frame, ev));
    reveal(event_launches_ok);
    if ev.launches.len() <= 1 {
        assert(!launches_span_devices(ev)) by {
            reveal(launches_span_devices);
        }
        assert(ev.launches[0].comm is None);
    }
}

/// **`earlier_logged` from the session's list.**
pub proof fn lemma_listed_earlier<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    xs: ExitReads,
    d: Deployment,
    r: Run,
)
    requires
        listed(k, s, l, d),
        s.inv() && s.logs_are(r.logs),
        logs_in_order(r),
        steps_of_subs(d, r, l.2),
        records_cover(d, s, xs, l.0, l.2),
        exit_reads_on_hosts(d, xs),
        forall|j: int|
            0 <= j < s.hosts().len() ==> is_host(d.devices, (#[trigger] s.hosts()[j]).host()),
    ensures
        earlier_logged(d, r),
{
    reveal(earlier_logged);
    assert forall|y: DeviceId, e1: EventRef, e2: EventRef|
        #![trigger parts(d, r, e1).contains(y), part_logged(r.logs, (e2, y))]
        !is_host(d.devices, y) && is_event(d, r, e1) && is_event(d, r, e2) && ref_lt(e1, e2)
            && parts(d, r, e1).contains(y) && part_logged(r.logs, (e2, y)) implies part_logged(
        r.logs,
        (e1, y),
    ) by {
        lemma_earlier_part_logged(k, s, l, xs, d, r, (y, e1, e2));
    }
}

/// **An entry on the copy stream holds no collective**: it is one launch, and only an event with
/// launches on several devices names a communicator.
proof fn lemma_off_step_stream_no_collective(
    d: Deployment,
    r: Run,
    y: DeviceId,
    n: int,
    e: EventRef,
)
    requires
        seal_physical(d) && copies_plain(d, r),
        !is_host(d.devices, y),
        logged(r.logs, y, n, e),
        off_step_stream(r.logs[y][n]),
    ensures
        comm_of(d, r, e) is None,
{
    reveal(copies_plain);
    reveal(entry_has);
    assert(may_use_copy_stream(d, r, y, r.logs[y][n]));
    let (q, u, j) = (r.invocations[e.step as int].plan, e.unit as int, e.local as int);
    let ev = contract_of(d, q, u).events[j];
    assert(plan_event(d, q, u, j) && ev == event_of(d, r, e));
    let qi = q as int;
    assert(contract_of(d, qi as nat, u).events[j] == ev);
    assert(event_launches_ok(d.devices, d.plans[qi].frame, ev));
    assert(!launches_span_devices(ev)) by {
        reveal(launches_span_devices);
    }
    reveal(event_launches_ok);
    assert(ev.launches[0].comm is None);
}

/// **Every GPU makes its collective calls on a communicator in one order and skips none**
/// (`comm_ordered`).
pub proof fn lemma_listed_comm_ordered<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    xs: ExitReads,
    d: Deployment,
    r: Run,
)
    requires
        listed(k, s, l, d),
        s.inv() && s.logs_are(r.logs),
        logs_in_order(r),
        steps_of_subs(d, r, l.2),
        records_cover(d, s, xs, l.0, l.2),
        exit_reads_on_hosts(d, xs),
        forall|j: int|
            0 <= j < s.hosts().len() ==> is_host(d.devices, (#[trigger] s.hosts()[j]).host()),
        seal_physical(d) && copies_plain(d, r),
        // The plan orders any two events of several launches that share a GPU, and a graph keeps
        // the plan's order.
        joints_ordered(d) && graphs_keep_plan(d, r) && submitted_launches_ok(d, r),
    ensures
        comm_ordered(d, r),
{
    reveal(comm_ordered);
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
        lemma_earlier_part_logged(k, s, l, xs, d, r, (y, e1, e2));
        let (n1, n2) = (
            choose|n: int| #[trigger] logged(r.logs, y, n, e1),
            choose|n: int| #[trigger] logged(r.logs, y, n, e2),
        );
        assert(logged(r.logs, y, n1, e1) && logged(r.logs, y, n2, e2)) by {
            reveal(part_logged);
        }
        if entry_stream(r.logs[y][n1]) != entry_stream(r.logs[y][n2]) {
            assert(logs_on_streams(r)) by {
                reveal(logs_in_order);
            }
            lemma_one_off_step_stream(r, y, n1, n2, e1, e2);
            if off_step_stream(r.logs[y][n1]) {
                lemma_off_step_stream_no_collective(d, r, y, n1, e1);
            } else {
                lemma_off_step_stream_no_collective(d, r, y, n2, e2);
            }
        }
        if n1 == n2 {
            lemma_graph_calls_planned(d, r, y, n1, e1, e2);
        }
        lemma_one_log_calls(d, r, y, n1, n2, e1, e2);
    }
}

} // verus!
