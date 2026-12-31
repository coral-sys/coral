//! **The two rules that involve replays, from the session's state**, for any number of GPUs.
//!
//! `replays_match` (`lemma_session_replays_match`) follows from the session's part `session_runs`
//! alone.
//!
//! `plan_edges_joined` (`lemma_session_edges_joined`) also takes `reads_waited`: the readback that
//! a host read waits on is the one its plan has for it. The session's list allows any readback of
//! the read's record. The running session gives the rest from what its startup listed
//! (`execution_state/needs_proof/replays.rs`).
//!
//! A replay entry in the session's logs is a slice of a listed record (`lemma_logged_replay`). Its
//! launches, nodes and edges are those of the slice, and its graph is one that the handle captured
//! from the slice's calls (`run_of_record`). `holds_run` ties that graph to the run's
//! (`captures_are`). The record's launches are the plan's at its arguments (`run_is_built`), so the
//! calls of the graph are what the slice's events expect.
//!
//! This file belongs to the submission rules, so it neither names nor uses a trusted premise about
//! devices.
#[cfg(verus_keep_ghost)]
use crate::session::control::built::{built, built_item};
#[cfg(verus_keep_ghost)]
use crate::session::control::planned::{
    exits_of, item_copies, lemma_exits_on_hosts, lemma_planned_at, lemma_planned_cover,
    lemma_planned_dones, lemma_planned_no_read, kept_by_kind, lemma_planned_one_queue,
    record_planned, runs_subs, works_planned,
};
#[cfg(verus_keep_ghost)]
use crate::session::opened_ok::lemma_opened_orders;
#[cfg(verus_keep_ghost)]
use crate::session::opened_plans::OpenedPlans;
#[cfg(verus_keep_ghost)]
use crate::session::producer::{captures_are, lemma_captured_at, lemma_holds_run, lemma_listed_steps};
#[cfg(verus_keep_ghost)]
use crate::session::session_run::{lemma_session_runs, session_runs, SessionParts};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::logs::{graphs_keep_plan, plan_edges_joined};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::in_graph::{earlier_logged, graphs_launch, graphs_unwatched};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{
    comm_calls::lemma_listed_earlier,
    listed::one_owner::{lemma_graphs_unwatched, lemma_replay_item},
    logged_all::steps_of_subs,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::two_queues::records_on_one;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::between::one_queue_each;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::edges_logged::{
    lemma_gpu_entry_item, lemma_plan_edges_joined, lemma_records_on_one, reads_wait_named,
    owners_match,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::kept::{
    lemma_logged_replay, LoggedHostRead, InvocationSubmission,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::edges::lemma_edges_ctx;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::{
    lemma_listed_entries, listed, owners::lemma_listed_number,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::replayed::{
    event_launches, lemma_event_launches, lemma_replay_matches, lemma_replay_run,
    lemma_slice_built, run_is_built,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{
    lemma_device_owner, lemma_host_owner, lemma_item_parts, log_of, occurrence, replay_of,
    run_of_record, LogOwner,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::sides::{run_log, Sides};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::LaunchData;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::verified;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    contract_of, event_launches_ok, is_host, plans_forward, seal_physical, Deployment, SemanticsEnv,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::copy_peers_host;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::two_queues::lemma_logged_event;
#[cfg(verus_keep_ghost)]
use super::graphs_keep::lemma_session_keeps_plan;
#[cfg(verus_keep_ghost)]
use super::uploads_staged::lemma_log_row;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::SubmittedInvocation;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// **Record `q` of the session's list was built from its plan** (`run_is_built`, of the whole
/// record): its arguments are its frame's, and each of its launch items has its event's launches.
proof fn lemma_record_built<'a, B: Backend, K: HostKernel<B>>(
    dr: (Deployment, Run),
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    o: OpenedPlans<K::Unit>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    q: int,
)
    requires
        works_planned(dr.0, s, host, o, (l.0, l.2)),
        listed(host, s, l, dr.0),
        runs_subs(dr.1, l.2),
        0 <= q < l.0.len(),
    ensures
        run_is_built(dr.0, dr.1, (l.0[q].k, l.0[q].frame, l.0[q].ws), 0, l.0[q].ws.len()),
{
    let (d, r) = dr;
    let rec = (l.0[q].k, l.0[q].frame, l.0[q].ws);
    lemma_planned_at(d, r, s, host, o, l, q);
    reveal(run_is_built);
    assert forall|e: int| 0 <= e < rec.2.len() && rec.2[e].work is Launch implies event_of(
        d,
        r,
        #[trigger] occurrence(rec.0, rec.2[e]),
    ).launches == event_launches(rec, e) by {
        assert(built_item::<B, K>(d, r, s, host, q as nat, rec.2, e)) by {
            reveal(built);
        }
        reveal(built_item);
        lemma_event_launches(rec, e);
        assert(event_launches(rec, e) =~= rec.2[e].work->Launch_0@.map_values(
            |x: LaunchData| x.den(),
        ));
    }
}

/// If entry `at.1` in the log of device `at.0` is a replay, it matches its graph as the vendor read
/// it back.
proof fn lemma_entry_replay_ok<'a, B: Backend, K: HostKernel<B>>(
    sides: Sides<B>,
    host: (K, Seq<K::Unit>),
    o: OpenedPlans<K::Unit>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    dr: (Deployment, Run),
    at: (DeviceId, int),
)
    requires
        sides.logs_are(dr.1.logs),
        captures_are(&sides, dr.1),
        listed(host, sides, l, dr.0),
        works_planned(dr.0, sides, host, o, (l.0, l.2)),
        runs_subs(dr.1, l.2),
        dr.1.logs.contains_key(at.0),
        0 <= at.1 < dr.1.logs[at.0].len(),
    ensures
        replay_ok(dr.0, dr.1, at.0, dr.1.logs[at.0][at.1]),
{
    let (d, r) = dr;
    let (dev, n) = at;
    let s = r.logs[dev][n];
    if !(s is Replay) {
        reveal(replay_ok);
        return;
    }
    reveal(Sides::logs_are);
    sides.lemma_counts();
    lemma_listed_entries(host, sides, l, d);
    let ds = sides.devices();
    let hs = sides.hosts();
    if exists|x: int| 0 <= x < ds.len() && #[trigger] ds[x].view().device == dev {
        let x = choose|x: int| 0 <= x < ds.len() && #[trigger] ds[x].view().device == dev;
        let owner = LogOwner::Device(x as usize);
        lemma_device_owner(sides, x as usize);
        assert(r.logs[dev] == run_log(ds[x].view()));
        assert(log_of(sides, owner) == r.logs[dev]);
        let qi = lemma_logged_replay(host, sides, l.0, l.1, owner, n);
        let q = qi.0;
        let rec = (l.0[q].k, l.0[q].frame, l.0[q].ws);
        let caps = ds[x].view().captured;
        let fr = lemma_replay_run(rec, qi.1, dev, s, caps, l.0[q].held);
        reveal(replay_of);
        lemma_captured_at(&sides, r, x, s->Replay_graph);
        lemma_record_built(dr, sides, host, o, l, q);
        assert(0 <= fr.0 && fr.0 + fr.1.len() <= rec.2.len()) by {
            reveal(run_of_record);
        }
        lemma_slice_built(d, r, rec, fr.0, fr.1.len());
        lemma_replay_matches((d, r), rec, fr, dev, s, caps, l.0[q].held);
    } else {
        let j = choose|j: int| 0 <= j < hs.len() && #[trigger] hs[j].host() == dev;
        let owner = LogOwner::Host(j as usize);
        lemma_host_owner(sides, j as usize);
        assert(r.logs[dev] == hs[j].log());
        assert(log_of(sides, owner) == r.logs[dev]);
        let qi = lemma_logged_replay(host, sides, l.0, l.1, owner, n);
        let q = qi.0;
        let rec = (l.0[q].k, l.0[q].frame, l.0[q].ws);
        let fr = lemma_replay_run(
            rec,
            qi.1,
            dev,
            s,
            IMap::<nat, RecordedGraph>::empty(),
            l.0[q].held,
        );
        reveal(replay_of);
    }
}

/// **The session's replay entries match their graphs as read back** (`replays_match`), whether
/// their record finished, is in flight or failed half way. It takes only what the session
/// submitted, and no premise about what a device did.
pub proof fn lemma_session_replays_match<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
)
    requires
        session_runs(h, pe, d, r),
    ensures
        replays_match(d, r),
{
    lemma_session_runs(h, pe, d, r);
    lemma_holds_run(&h.sides, &h.steps, d, r);
    assert forall|dev: DeviceId, n: int|
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() implies replay_ok(
        d,
        r,
        dev,
        #[trigger] r.logs[dev][n],
    ) by {
        lemma_entry_replay_ok(h.sides, h.host, h.opened.0, h.lists, (d, r), (dev, n));
    }
    reveal(replays_match);
}

/// **Each host read of session `h` waits on the readback that its plan has for it**
/// (`reads_wait_named`, over the plans' own reads of exit facts).
#[verifier::opaque]
pub closed spec fn reads_waited<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
) -> bool {
    reads_wait_named(h.opened.1.raw, r, h.lists.1, exits_of(h.opened.0))
}

/// `reads_waited`, from its definition, for a proof outside this module.
pub proof fn lemma_reads_waited<'a, B: Backend, K: HostKernel<B>>(h: SessionParts<'a, B, K>, r: Run)
    requires
        reads_wait_named(h.opened.1.raw, r, h.lists.1, exits_of(h.opened.0)),
    ensures
        reads_waited(h, r),
{
    reveal(reads_waited);
}

/// **No record of the session is on both queues of a GPU** (`records_on_one`): by the kind of its
/// plan, a record consists of copies only, or has none.
pub proof fn lemma_session_records_on_one<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
)
    requires
        session_runs(h, pe, d, r),
    ensures
        records_on_one(r),
{
    lemma_session_runs(h, pe, d, r);
    lemma_holds_run(&h.sides, &h.steps, d, r);
    assert forall|q: int| 0 <= q < h.lists.0.len() implies one_queue_each(
        (#[trigger] h.lists.0[q]).ws,
    ) by {
        lemma_planned_one_queue(d, h.sides, h.host, h.opened.0, (h.lists.0, h.lists.2), q);
    }
    lemma_records_on_one(h.host, h.sides, h.lists, d, r);
}

/// **Of two entries on the two queues of a GPU, one belongs to a record whose plan copies, and the
/// other does not.**
pub proof fn lemma_session_copies_alone<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
    dev: DeviceId,
    n: (int, int),
    e: (EventRef, EventRef),
)
    requires
        session_runs(h, pe, d, r),
        !is_host(d.devices, dev) && logged(r.logs, dev, n.0, e.0) && logged(r.logs, dev, n.1, e.1),
        entry_stream(r.logs[dev][n.0]) != entry_stream(r.logs[dev][n.1]),
    ensures
        e.0.step < h.lists.2.len() && e.1.step < h.lists.2.len(),
        (
        h.opened.0.spec_plans()[h.lists.2[e.0.step as int].plan as int].spec_plan_invocation_kind() is Copies)
            != (
        h.opened.0.spec_plans()[h.lists.2[e.1.step as int].plan as int].spec_plan_invocation_kind() is Copies),
{
    lemma_session_runs(h, pe, d, r);
    lemma_holds_run(&h.sides, &h.steps, d, r);
    // The two lists have one entry for each record.
    lemma_listed_number(h.host, h.sides, h.lists, d);
    let i = lemma_gpu_entry_item(h.host, h.sides, h.lists, d, r, (dev, n.0, e.0));
    let j = lemma_gpu_entry_item(h.host, h.sides, h.lists, d, r, (dev, n.1, e.1));
    lemma_kind_of_item(d, h.sides, h.host, h.opened.0, (h.lists.0, h.lists.2), e.0.step as int, i);
    lemma_kind_of_item(d, h.sides, h.host, h.opened.0, (h.lists.0, h.lists.2), e.1.step as int, j);
}

/// A device item copies to or from a host cache slot exactly if the plan of its record is one that
/// copies.
proof fn lemma_kind_of_item<'a, B: Backend, K: HostKernel<B>>(
    d: Deployment,
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    o: OpenedPlans<K::Unit>,
    l: (Seq<InvocationSubmission<'a>>, Seq<SubmittedInvocation>),
    q: int,
    i: int,
)
    requires
        works_planned(d, s, host, o, l),
        0 <= q < l.0.len() && 0 <= i < l.0[q].ws.len() && l.0[q].ws[i].owner is Device,
    ensures
        (l.0[q].ws[i].work is Keep || l.0[q].ws[i].work is RestoreCopy) == (
        o.spec_plans()[l.1[q].plan as int].spec_plan_invocation_kind() is Copies),
{
    reveal(works_planned);
    assert(record_planned(d, s, host, o, l.0[q].k, l.1[q], l.0[q].ws));
    reveal(record_planned);
    reveal(kept_by_kind);
    assert(kept_by_kind(o, l.1[q].plan, l.0[q].ws[i]));
}

/// **The session's logs respect the plan's order, with replays too** (`plan_edges_joined`). Besides
/// what the session submitted and what the plan verifier proved, it takes that each host read waits
/// on its plan's readback.
pub proof fn lemma_session_edges_joined<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
)
    requires
        session_runs(h, pe, d, r),
        verified(d, pe),
        input_bounds_ok(h.opened.1.raw),
        reads_waited(h, r),
    ensures
        plan_edges_joined(d, r) && graphs_keep_plan(d, r),
{
    lemma_session_runs(h, pe, d, r);
    lemma_holds_run(&h.sides, &h.steps, d, r);
    let (raw, xs) = (h.opened.1.raw, exits_of(h.opened.0));
    lemma_opened_orders::<B, K>(h.opened.0, h.opened.1, h.host.0, xs);
    lemma_planned_cover(d, h.sides, h.host, h.opened.0, (h.lists.0, h.lists.2));
    lemma_planned_no_read(d, h.sides, h.host, h.opened.0, (h.lists.0, h.lists.2));
    lemma_listed_steps(d, r, h.lists.2);
    assert(owners_match(d, h.sides)) by {
        reveal(owners_match);
    }
    reveal(reads_waited);
    lemma_session_keeps_plan(h, pe, d, r);
    lemma_edges_ctx(h.host, h.sides, h.lists, (d, r), (raw, xs));
    lemma_session_records_on_one(h, pe, d, r);
    lemma_plan_edges_joined(h.host, h.sides, (h.lists.0, h.lists.1), (d, r), (raw, xs));
}

/// **What the session's list says of the calls inside one graph** (`in_graph`), for `parts_waited`.
pub proof fn lemma_session_in_graph<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
)
    requires
        session_runs(h, pe, d, r),
        input_bounds_ok(h.opened.1.raw) && plans_forward(d),
        seal_physical(d) && copy_peers_host(d) && submitted_launches_ok(d, r),
    ensures
        graphs_keep_plan(d, r) && earlier_logged(d, r) && graphs_launch(d, r) && graphs_unwatched(
            d,
            r,
        ),
{
    lemma_session_runs(h, pe, d, r);
    lemma_holds_run(&h.sides, &h.steps, d, r);
    lemma_session_keeps_plan(h, pe, d, r);
    let xs = exits_of(h.opened.0);
    lemma_exits_on_hosts::<B, K>(h.opened.0, h.opened.1, h.host.0);
    lemma_planned_cover(d, h.sides, h.host, h.opened.0, (h.lists.0, h.lists.2));
    lemma_planned_dones(d, h.sides, h.host, h.opened.0, h.lists);
    lemma_listed_steps(d, r, h.lists.2);
    lemma_listed_earlier(h.host, h.sides, h.lists, xs, d, r);
    assert(owners_match(d, h.sides)) by {
        reveal(owners_match);
    }
    assert(r.invocations.len() == h.lists.2.len() && forall|q: int|
        0 <= q < h.lists.2.len() ==> (#[trigger] r.invocations[q]).plan == h.lists.2[q].plan) by {
        reveal(steps_of_subs);
    }
    lemma_graphs_unwatched(h.host, h.sides, h.lists, (d, xs), r);
    lemma_session_graphs_launch(h, pe, d, r);
}

/// What the list keeps of an item: it copies exactly where its event is a copy between a GPU and a
/// host.
proof fn lemma_item_copies_at<'a, B: Backend, K: HostKernel<B>>(
    d: Deployment,
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    o: OpenedPlans<K::Unit>,
    l: (Seq<InvocationSubmission<'a>>, Seq<SubmittedInvocation>),
    q: int,
    i: int,
)
    requires
        works_planned(d, s, host, o, l),
        0 <= q < l.0.len() && 0 <= i < l.0[q].ws.len(),
    ensures
        item_copies(d, l.1[q].plan, l.0[q].ws[i]),
{
    reveal(works_planned);
    assert(record_planned(d, s, host, o, l.0[q].k, l.1[q], l.0[q].ws));
    reveal(record_planned);
    assert(item_copies(d, l.1[q].plan, l.0[q].ws[i]));
}

/// A graph of the session holds launches and no copy: each occurrence in a replay is an item that
/// launches (`lemma_replay_item`), and such an item's event is no copy between a GPU and
/// a host (`item_copies`). An event of more launches names no host (`event_launches_ok`), and no
/// other peer is there (`copy_peers_host`).
proof fn lemma_session_graphs_launch<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
)
    requires
        session_runs(h, pe, d, r),
        seal_physical(d) && copy_peers_host(d) && submitted_launches_ok(d, r),
    ensures
        graphs_launch(d, r),
{
    lemma_session_runs(h, pe, d, r);
    lemma_holds_run(&h.sides, &h.steps, d, r);
    lemma_listed_steps(d, r, h.lists.2);
    reveal(graphs_launch);
    assert forall|x: DeviceId, n: int, e: EventRef, l: int|
        #![trigger logged(r.logs, x, n, e), event_of(d, r, e).launches[l]]
        logged(r.logs, x, n, e) && r.logs[x][n] is Replay && 0 <= l < event_of(
            d,
            r,
            e,
        ).launches.len() implies event_of(d, r, e).launches[l].peer is None by {
        lemma_logged_event(d, r, x, n, e);
        assert(!is_host(d.devices, x));
        let row = lemma_log_row(h.sides, r, x);
        let (q, i) = lemma_replay_item(h.host, h.sides, h.lists, d, row, n, e);
        let (ws, plan) = (h.lists.0[q].ws, h.lists.2[q].plan);
        assert(r.invocations[q].plan == plan) by {
            reveal(steps_of_subs);
        }
        lemma_item_copies_at(d, h.sides, h.host, h.opened.0, (h.lists.0, h.lists.2), q, i);
        reveal(item_copies);
        assert(e == occurrence(q as nat, ws[i]));
        lemma_item_parts(h.sides, q as nat, ws[i]);
        let (qi, u, j) = (plan as int, e.unit as int, e.local as int);
        let ev = contract_of(d, qi as nat, u).events[j];
        assert(ev == event_of(d, r, e));
        assert(event_launches_ok(d.devices, d.plans[qi].frame, ev));
        reveal(event_launches_ok);
        reveal(copy_peers_host);
        if ev.launches[l].peer is Some {
            assert(is_host(
                d.devices,
                contract_of(d, qi as nat, u).events[j].launches[l].peer->Some_0,
            ));
            assert(ev.launches.len() == 1 && l == 0);
            assert(ev.launches[0].device == x);
        }
    }
}

} // verus!
