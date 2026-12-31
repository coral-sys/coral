//! **What `groups::graphs_right` keeps over every call.** After verified startup nothing captures a
//! graph, destroys one or changes how a plan's records replay, and every call keeps the handles'
//! captures and live graphs. So the group still holds after a record, on Ok and on Err
//! (`lemma_graphs_sent`), and after a wait and a read (`lemma_graphs_later`).
//!
//! Verified startup establishes it once, from what the capture returned for each plan
//! (`plan_captured`, `lemma_graphs_made`): the plan's launches in slices, with a launch outside
//! them submitted by itself, or no slice at all.
#[cfg(verus_keep_ghost)]
use {
    crate::session::control::record_works::launches_kept,
    crate::session::homes::params_fit,
    crate::session::opened_plans::OpenedPlans,
    crate::session::path::groups::{
        captures_live, eager_unsliced, graphs_right, item_of, lemma_graphs_kept, list_grouped,
        lists_right, path_state, pieces_in, places_kept, places_once, plan_replays,
        collectives_captured, runs_grouped, slices_launch, slice_fits,
    },
    crate::session::path::prepare::goes_whole,
    crate::session::path::send::{
        ask_right, send_preserves_graphs, refused, runner_said, sent_one, sub_of,
        submitted_record_applied, SubmittedInvocationStep,
    },
    crate::session::path::view::{PathLists, PathView},
    crate::session::path::PlanRuns,
    coral_collections::nested_lists::NestedLists,
    coral_runtime_table_checks::staged_facts::table_open::no_collective,
    coral_runtime_runner::runner::{graph::RunEvent, run_order::keeps_plan},
    coral_runtime_runner::runner::packed::launch_denotations,
    coral_runtime_runner::host_units::PlanRead,
    coral_runtime_runner::runner::plan_events::{event_data, owner_device_id, PlanEvent},
    coral_runtime_runner::runner::record::between::{
        grew, lemma_grew_ended, lemma_replays_sent_grew,
    },
    coral_runtime_runner::runner::record::kept::InvocationSubmission,
    coral_runtime_runner::runner::record::runs_at::{slices_cover, RunAt},
    coral_runtime_runner::runner::record::{
        keeps_after, log_of, owner_in, run_of_record, Doing, EventWork, LogOwner,
    },
    coral_runtime_runner::runner::record::sent_replayed::{
        lemma_replay_sent, replays_sent, slices_within,
    },
    coral_runtime_runner::runner::sides::replay::RunGraph,
    coral_runtime_runner::runner::sides::Sides,
    coral_runtime_runner::runner::sides::teardown::{graphs_listed, graphs_owned},
    coral_plan_ir::data::{DeploymentData, LaunchData},
    coral_runtime_plugin::plugin::backend::{
        frame_args, packs, Backend, HostKernel, InvocationFrame,
    },
    coral_spec::execution::plan_verifier::Deployment,
    coral_spec::execution::memory::{DeviceId, Mem},
    coral_spec::execution::run::launches_on,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the records' slices went
// out as
/// **Record `x`, submitted whole with the plan's `runs`, was submitted with each of its slices as
/// one replay**, if it kept the places of the capture. If the plan's records may be submitted
/// launch by launch (`PlanRuns::loose`), this says nothing about a record with a buffer at another
/// place, or about a plan without a slice. If they may not, the record kept the places, the plan
/// has slices, and every launch lies in one.
#[verifier::opaque]
pub open(super) spec fn record_replayed<B: Backend>(
    sides: Sides<B>,
    x: InvocationSubmission,
    runs: PlanRuns,
) -> bool {
    &&& places_kept(runs.places@, x.frame.bases@) ==> replays_sent(sides, x.placed, runs.slices@)
        && slices_within(runs.slices@, x.placed.len() as int)
    &&& runs.loose || goes_whole(runs, x.frame) && slices_cover(x.ws, runs.slices@)
}

/// **If more than one submission may be in flight, a record with a collective launches nothing
/// outside a graph**: the log's entry of each launch of record `q` is a replay.
pub(super) proof fn lemma_collective_replayed<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    q: int,
)
    requires
        path_state(p, d) && p.depth > 1,
        0 <= q < p.next && p.lists.2[q].plan < p.replays.len(),
        !no_collective(p.opened.1.raw, p.lists.2[q].plan as int),
    ensures
        ({
            let x = p.lists.0[q];
            forall|i: int|
                0 <= i < x.ws.len() && (#[trigger] x.ws[i]).work is Launch ==> {
                    let (owner, n) = x.placed[i];
                    owner_in(p.sides, owner) && n < log_of(p.sides, owner).len() && log_of(
                        p.sides,
                        owner,
                    )[n as int] is Replay
                }
        }),
{
    reveal(path_state);
    reveal(collectives_captured);
    reveal(records_replayed);
    reveal(record_replayed);
    let (x, runs) = (p.lists.0[q], p.replays[p.lists.2[q].plan as int]);
    assert(!runs.loose);
    assert(record_replayed(p.sides, x, runs));
    assert forall|i: int| 0 <= i < x.ws.len() && (#[trigger] x.ws[i]).work is Launch implies {
        let (owner, n) = x.placed[i];
        owner_in(p.sides, owner) && n < log_of(p.sides, owner).len() && log_of(
            p.sides,
            owner,
        )[n as int] is Replay
    } by {
        reveal(slices_cover);
        reveal(slices_within);
        let n = choose|n: int|
            0 <= n < runs.slices@.len() && (#[trigger] runs.slices@[n]).lo <= i
                < runs.slices@[n].hi;
        lemma_replay_sent(p.sides, x.placed, runs.slices@, n, i);
    }
}

/// **Every record below `next` was submitted with its plan's slices as replays**
/// (`record_replayed`). For a plan whose records may be submitted launch by launch, this says
/// nothing about a record without a slice (`runs[..].at` is empty) or with other places. It never
/// says anything about a record that failed part way, which is listed at or above `next`. A proof
/// that needs a replay has to exclude these cases.
#[verifier::opaque]
pub open(super) spec fn records_replayed<B: Backend>(
    sides: Sides<B>,
    lists: PathLists,
    runs: Seq<PlanRuns>,
    next: nat,
) -> bool {
    &&& next <= lists.0.len() && lists.2.len() == lists.0.len()
    &&& forall|q: int|
        0 <= q < next ==> record_replayed(
            sides,
            #[trigger] lists.0[q],
            runs[lists.2[q].plan as int],
        )
}

// ---------------------------------------------------------------- Each call
/// **The graphs stay right after any call that only makes the logs grow**: `wait_oldest`,
/// `read_outbox`, and a record that reached the runner, on Ok and on Err.
pub(super) proof fn lemma_graphs_later<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
)
    requires
        graphs_right::<B, K>(
            p0.opened.1.raw,
            p0.sides.devices(),
            p0.graphs,
            p0.replays,
            p0.opened.0,
        ),
        grew(p0.sides, p1.sides),
        p1.opened == p0.opened && p1.graphs == p0.graphs && p1.replays == p0.replays,
    ensures
        graphs_right::<B, K>(
            p1.opened.1.raw,
            p1.sides.devices(),
            p1.graphs,
            p1.replays,
            p1.opened.0,
        ),
{
    lemma_graphs_kept::<B, K>(
        p0.opened.1.raw,
        (p0.sides, p1.sides),
        p0.graphs,
        p0.replays,
        p0.opened.0,
    );
}

/// After a record that reached the runner, however much of it was submitted.
proof fn lemma_graphs_out<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        graphs_right::<B, K>(
            p0.opened.1.raw,
            p0.sides.devices(),
            p0.graphs,
            p0.replays,
            p0.opened.0,
        ),
        submitted_record_applied(p0, p1, d, w),
    ensures
        graphs_right::<B, K>(
            p1.opened.1.raw,
            p1.sides.devices(),
            p1.graphs,
            p1.replays,
            p1.opened.0,
        ),
{
    reveal(submitted_record_applied);
    reveal(runner_said);
    lemma_graphs_later(p0, p1);
}

/// After a refusal before the runner, which leaves the handles unchanged.
proof fn lemma_graphs_refused<B: Backend, K: HostKernel<B>>(p0: PathView<B, K>, p1: PathView<B, K>)
    requires
        graphs_right::<B, K>(
            p0.opened.1.raw,
            p0.sides.devices(),
            p0.graphs,
            p0.replays,
            p0.opened.0,
        ),
        refused(p0, p1),
    ensures
        graphs_right::<B, K>(
            p1.opened.1.raw,
            p1.sides.devices(),
            p1.graphs,
            p1.replays,
            p1.opened.0,
        ),
{
    reveal(refused);
}

/// **`records_replayed` still holds** after a call that only makes the logs grow and puts no record
/// on the list.
pub(super) proof fn lemma_replayed_later<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
)
    requires
        records_replayed(p0.sides, p0.lists, p0.replays, p0.next),
        grew(p0.sides, p1.sides),
        p1.replays == p0.replays && p1.lists.0 == p0.lists.0 && p1.lists.2 == p0.lists.2 && p1.next
            == p0.next,
    ensures
        records_replayed(p1.sides, p1.lists, p1.replays, p1.next),
{
    reveal(records_replayed);
    assert forall|q: int| 0 <= q < p1.next implies record_replayed(
        p1.sides,
        #[trigger] p1.lists.0[q],
        p1.replays[p1.lists.2[q].plan as int],
    ) by {
        lemma_record_later(
            (p0.sides, p1.sides),
            p0.lists.0[q],
            p0.replays[p0.lists.2[q].plan as int],
        );
    }
}

/// `record_replayed` still holds for one record after the logs have grown.
proof fn lemma_record_later<B: Backend>(
    s: (Sides<B>, Sides<B>),
    x: InvocationSubmission,
    runs: PlanRuns,
)
    requires
        record_replayed(s.0, x, runs),
        grew(s.0, s.1),
    ensures
        record_replayed(s.1, x, runs),
{
    reveal(record_replayed);
    if places_kept(runs.places@, x.frame.bases@) {
        lemma_replays_sent_grew(s.0, s.1, x.placed, runs.slices@);
    }
}

/// After a record that reached the runner: it is on the list, with what the runner says about its
/// slices.
proof fn lemma_replayed_out<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        path_state(p0, d) && submitted_record_applied(p0, p1, d, w),
    ensures
        records_replayed(p1.sides, p1.lists, p1.replays, p1.next),
{
    assert(grew(p0.sides, p1.sides)) by {
        reveal(submitted_record_applied);
        reveal(runner_said);
    }
    // The path is live, so every record on its list counts, and the new one is record `next`.
    assert(records_replayed(p0.sides, p0.lists, p0.replays, p0.next) && p0.next == p0.lists.0.len()
        && w.request.plan >= 0) by {
        reveal(submitted_record_applied);
        reveal(ask_right);
        reveal(path_state);
        reveal(lists_right);
    }
    reveal(submitted_record_applied);
    reveal(records_replayed);
    assert forall|q: int| 0 <= q < p1.next implies record_replayed(
        p1.sides,
        #[trigger] p1.lists.0[q],
        p1.replays[p1.lists.2[q].plan as int],
    ) by {
        if q < p0.next {
            assert(p1.lists.0[q] == p0.lists.0[q] && p1.lists.2[q] == p0.lists.2[q]);
            lemma_record_later(
                (p0.sides, p1.sides),
                p0.lists.0[q],
                p0.replays[p0.lists.2[q].plan as int],
            );
        } else {
            assert(q == p0.next && p1.lists.0[q] == w.runner_call.record && p1.lists.2[q] == sub_of(
                w.request,
                w.runner_call.record.frame,
            ));
            assert(p1.lists.2[q].plan as int == w.request.plan && p1.replays == p0.replays);
        }
    }
}

/// After a refusal before the runner: the logs and the list are unchanged.
proof fn lemma_replayed_refused<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
)
    requires
        records_replayed(p0.sides, p0.lists, p0.replays, p0.next),
        refused(p0, p1),
    ensures
        records_replayed(p1.sides, p1.lists, p1.replays, p1.next),
{
    assert(grew(p0.sides, p1.sides)) by {
        reveal(refused);
        lemma_grew_ended(p0.sides, p1.sides);
    }
    assert(p1.replays == p0.replays && p1.lists == p0.lists && p1.next == p0.next) by {
        reveal(refused);
    }
    lemma_replayed_later(p0, p1);
}

/// **`graphs_right` still holds after a record**, whether it was submitted whole, submitted in part
/// or refused, and so does `records_replayed`.
pub(super) proof fn lemma_graphs_sent<B: Backend, K: HostKernel<B>>()
    ensures
        send_preserves_graphs::<B, K>(),
{
    reveal(send_preserves_graphs);
    assert forall|
        p0: PathView<B, K>,
        p1: PathView<B, K>,
        d: Deployment,
        w: Option<SubmittedInvocationStep<B, K>>,
    |
        path_state(p0, d) && #[trigger] sent_one(p0, p1, d, w) implies graphs_right::<B, K>(
        p1.opened.1.raw,
        p1.sides.devices(),
        p1.graphs,
        p1.replays,
        p1.opened.0,
    ) && records_replayed(p1.sides, p1.lists, p1.replays, p1.next) by {
        assert(graphs_right::<B, K>(
            p0.opened.1.raw,
            p0.sides.devices(),
            p0.graphs,
            p0.replays,
            p0.opened.0,
        ) && records_replayed(p0.sides, p0.lists, p0.replays, p0.next)) by {
            reveal(path_state);
        }
        reveal(sent_one);
        match w {
            Some(w) => {
                lemma_graphs_out(p0, p1, d, w);
                lemma_replayed_out(p0, p1, d, w);
            },
            None => {
                lemma_graphs_refused(p0, p1);
                lemma_replayed_refused(p0, p1);
            },
        }
    }
}

// ---------------------------------------------------------------- The group at open
/// Entry `p` of a plan's list is on the row of GPU `dev`.
#[verifier::opaque]
pub(super) open spec fn on_gpu(p: PlanEvent, dev: DeviceId) -> bool {
    p.owner is Device && DeviceId(owner_device_id(p.owner) as nat) == dev
}

/// For each entry of plan `q`'s list `pe` from `lo` on, `run` has its launches on `dev` and their
/// calls. The calls are right for every record that has the buffers of `places` there and integers
/// that the plan admits, whatever its memory holds.
#[verifier::opaque]
pub(super) open spec fn calls_packed(
    raw: DeploymentData,
    q: int,
    pe: Seq<PlanEvent>,
    places: Seq<(u64, u64, u64)>,
    lo: int,
    run: Seq<RunEvent>,
    dev: DeviceId,
) -> bool {
    forall|j: int|
        0 <= j < run.len() ==> {
            let ls = launch_denotations(
                event_data(raw, q, pe[lo + j].unit as int, pe[lo + j].local as int).launches@,
            );
            &&& (#[trigger] run[j]).ix == launches_on(ls, dev)
            &&& forall|f: InvocationFrame, m: Mem|
                places_kept(places, f.bases@) && params_fit(raw.plans@[q].frame, frame_args(f))
                    ==> #[trigger] packs(ls, dev, frame_args(f), m, run[j].calls)
        }
}

/// **What the capture returns for one slice**: its entries are launches on one GPU, that GPU's
/// handle captured its graph of the same launches, the graph keeps every order that the plan has
/// between two of them, and `last` says that nothing after the slice in the plan's list is on that
/// GPU.
#[verifier::opaque]
pub(super) open spec fn slice_made<B: Backend>(
    raw: DeploymentData,
    q: int,
    devs: Seq<B>,
    graphs: NestedLists<RunGraph<B>>,
    x: PlanRuns,
    a: RunAt,
) -> bool {
    let (pe, g, v) = (
        x.events.events@,
        graphs@[a.dev as int][a.graph as int],
        devs[a.dev as int].view(),
    );
    &&& a.dev < devs.len() && a.dev < graphs@.len() && a.graph < graphs@[a.dev as int].len()
    &&& a.lo < a.hi <= pe.len() && g.run().len() == a.hi - a.lo && g.of(v)
    &&& forall|i: int|
        a.lo <= i < a.hi ==> (#[trigger] pe[i]).doing is Launch && on_gpu(pe[i], v.device)
    &&& calls_packed(raw, q, pe, x.places@, a.lo as int, g.run(), v.device)
    &&& keeps_plan(raw, q, pe, a.lo as int, g.run().len(), g.before())
    &&& a.last == forall|i: int| a.hi <= i < pe.len() ==> !on_gpu(#[trigger] pe[i], v.device)
}

/// The slices are in order, and every launch of the list `pe`, on any GPU, lies in one.
#[verifier::opaque]
pub(super) open spec fn launches_in(pe: Seq<PlanEvent>, at: Seq<RunAt>) -> bool {
    &&& forall|n: int| 0 <= n && n + 1 < at.len() ==> (#[trigger] at[n]).hi <= at[n + 1].lo
    &&& forall|i: int|
        0 <= i < pe.len() && (#[trigger] pe[i]).doing is Launch ==> exists|n: int|
            0 <= n < at.len() && (#[trigger] at[n]).lo <= i < at[n].hi
}

/// **What the capture returns for plan `q`: its launches in slices, which may be submitted as
/// pieces of the grouped list (`pieces_in`), or no slice.** `own` are the plan's reads of exit
/// facts and its own list. The launches that a record's work list reads are kept with it. If a
/// record may not be submitted launch by launch (`PlanRuns::loose`), all launches lie in slices. An
/// eager plan, one whose `captured` is `None`, has an empty `at`: its records launch event by
/// event, by `own`.
#[verifier::opaque]
pub(super) open spec fn plan_captured<B: Backend>(
    raw: DeploymentData,
    q: int,
    devs: Seq<B>,
    graphs: NestedLists<RunGraph<B>>,
    x: PlanRuns,
    own: (Seq<PlanRead>, Seq<PlanEvent>),
) -> bool {
    &&& eager_unsliced(raw, q, x)
    &&& x.slices@.len() > 0 ==> {
        &&& list_grouped(raw, q, own.0, own.1, x.events.events@)
        &&& launches_kept(raw, q, x.events.events@, x.launches@)
        &&& pieces_in(raw, q, x.events.events@, x.slices@) && (x.loose || launches_in(
            x.events.events@,
            x.slices@,
        )) && places_once(x.places@)
        &&& forall|n: int|
            0 <= n < x.slices@.len() ==> slice_made(
                raw,
                q,
                devs,
                graphs,
                x,
                #[trigger] x.slices@[n],
            )
    }
}

/// The capture of a later plan: every handle keeps its identity and its captures, and every row of
/// graphs only grew.
#[verifier::opaque]
pub(super) open spec fn captured_more<B: Backend>(
    devs: (Seq<B>, Seq<B>),
    graphs: (NestedLists<RunGraph<B>>, NestedLists<RunGraph<B>>),
) -> bool {
    &&& devs.1.len() == devs.0.len() && graphs.1@.len() == graphs.0@.len()
    &&& forall|d: int|
        #![trigger devs.0[d]]
        #![trigger devs.1[d]]
        0 <= d < devs.0.len() ==> {
            let (v0, v1) = (devs.0[d].view(), devs.1[d].view());
            &&& v1.sid == v0.sid && v1.device == v0.device && v1.number == v0.number
            &&& forall|id: nat| #[trigger]
                v0.captured.contains_key(id) ==> v1.captured.contains_key(id) && v1.captured[id]
                    == v0.captured[id]
        }
    &&& forall|d: int|
        0 <= d < graphs.0@.len() ==> (#[trigger] graphs.0@[d]).is_prefix_of(graphs.1@[d])
}

/// **What the capture returned for a plan still holds after later plans are captured.**
pub(super) proof fn lemma_plan_made_kept<B: Backend>(
    raw: DeploymentData,
    q: int,
    devs: (Seq<B>, Seq<B>),
    graphs: (NestedLists<RunGraph<B>>, NestedLists<RunGraph<B>>),
    x: PlanRuns,
    own: (Seq<PlanRead>, Seq<PlanEvent>),
)
    requires
        plan_captured(raw, q, devs.0, graphs.0, x, own),
        captured_more(devs, graphs),
    ensures
        plan_captured(raw, q, devs.1, graphs.1, x, own),
{
    reveal(plan_captured);
    reveal(captured_more);
    if x.slices@.len() > 0 {
        assert forall|n: int| 0 <= n < x.slices@.len() implies slice_made(
            raw,
            q,
            devs.1,
            graphs.1,
            x,
            #[trigger] x.slices@[n],
        ) by {
            let a = x.slices@[n];
            let d = a.dev as int;
            assert(slice_made(raw, q, devs.0, graphs.0, x, a));
            reveal(slice_made);
            assert(graphs.0@[d].is_prefix_of(graphs.1@[d]));
            assert(graphs.1@[d][a.graph as int] == graphs.0@[d][a.graph as int]);
            graphs.0@[d][a.graph as int].lemma_kept(devs.0[d].view(), devs.1[d].view());
        }
    }
}

/// An item of a record is on side `d` exactly if its event is on that side's GPU.
proof fn lemma_item_row<B: Backend>(
    raw: DeploymentData,
    q: int,
    devs: Seq<B>,
    p: PlanEvent,
    w: EventWork,
    d: usize,
)
    requires
        item_of(raw, q, devs, p, w),
        d < devs.len(),
        forall|d1: int, d2: int|
            0 <= d1 < d2 < devs.len() ==> (#[trigger] devs[d1]).view().device != (
            #[trigger] devs[d2]).view().device,
    ensures
        w.owner == LogOwner::Device(d) <==> on_gpu(p, devs[d as int].view().device),
{
    reveal(on_gpu);
    reveal(item_of);
    if w.owner is Device {
        let e = w.owner->Device_0;
        assert(devs[e as int].view().device == DeviceId(owner_device_id(p.owner) as nat));
        if e < d {
            assert(devs[e as int].view().device != devs[d as int].view().device);
        } else if d < e {
            assert(devs[d as int].view().device != devs[e as int].view().device);
        }
    }
}

/// A captured slice fits every record that runs the list with the capture's buffers in place.
proof fn lemma_slice_fits<B: Backend>(
    raw: DeploymentData,
    q: int,
    devs: Seq<B>,
    graphs: NestedLists<RunGraph<B>>,
    x: PlanRuns,
    rec: (nat, InvocationFrame, Seq<EventWork>),
    a: RunAt,
)
    requires
        slice_made(raw, q, devs, graphs, x, a),
        runs_grouped(raw, q, devs, x, rec),
        forall|d1: int, d2: int|
            0 <= d1 < d2 < devs.len() ==> (#[trigger] devs[d1]).view().device != (
            #[trigger] devs[d2]).view().device,
    ensures
        slice_fits(devs, graphs, rec, a),
{
    let (pe, ws, dev) = (x.events.events@, rec.2, devs[a.dev as int].view().device);
    let g = graphs@[a.dev as int][a.graph as int];
    let run = g.run();
    reveal(slice_made);
    assert(places_kept(x.places@, rec.1.bases@) && params_fit(
        raw.plans@[q].frame,
        frame_args(rec.1),
    ) && ws.len() == pe.len()) by {
        reveal(runs_grouped);
    }
    assert forall|i: int| 0 <= i < ws.len() implies item_of(raw, q, devs, pe[i], #[trigger] ws[i])
        && (ws[i].owner == LogOwner::Device(a.dev) <==> on_gpu(pe[i], dev)) by {
        reveal(runs_grouped);
        lemma_item_row(raw, q, devs, pe[i], ws[i], a.dev);
    }
    g.lemma_of(devs[a.dev as int].view());
    assert(run_of_record(rec, a.lo as int, run, dev)) by {
        reveal(run_of_record);
        reveal(calls_packed);
        reveal(item_of);
        assert forall|j: int| 0 <= j < run.len() implies {
            let w = ws[a.lo + j];
            &&& w.owner == ws[a.lo as int].owner && w.owner is Device
            &&& w.work matches Doing::Launch(ls) && {
                let lds = ls@.map_values(|l: LaunchData| l.den());
                (#[trigger] run[j]).ix == launches_on(lds, dev) && forall|m: Mem| #[trigger]
                    packs(lds, dev, frame_args(rec.1), m, run[j].calls)
            }
        } by {
            assert(pe[a.lo + j].doing is Launch && pe[a.lo as int].doing is Launch);
            let ls = event_data(
                raw,
                q,
                pe[a.lo + j].unit as int,
                pe[a.lo + j].local as int,
            ).launches@;
            assert(item_of(raw, q, devs, pe[a.lo + j], ws[a.lo + j]));
            assert(ws[a.lo + j].work->Launch_0@.map_values(|l: LaunchData| l.den())
                =~= launch_denotations(ls));
        }
    }
    assert(a.last == forall|i: int|
        a.hi <= i < ws.len() ==> (#[trigger] ws[i]).owner != LogOwner::Device(a.dev)) by {
        if forall|i: int|
            a.hi <= i < ws.len() ==> (#[trigger] ws[i]).owner != LogOwner::Device(a.dev) {
            assert forall|i: int| a.hi <= i < pe.len() implies !on_gpu(#[trigger] pe[i], dev) by {
                assert(ws[i].owner != LogOwner::Device(a.dev));
            }
        }
    }
    assert(ws[a.lo as int].owner == LogOwner::Device(a.dev)) by {
        assert(on_gpu(pe[a.lo as int], dev));
    }
    assert(keeps_after(ws, a.lo as int, run.len(), g.before())) by {
        reveal(keeps_plan);
        reveal(keeps_after);
        reveal(item_of);
    }
    reveal(slice_fits);
}

/// A plan's slices replay every such record: its list may be submitted in them, and each fits the
/// record.
proof fn lemma_plan_replays<B: Backend>(
    raw: DeploymentData,
    q: int,
    devs: Seq<B>,
    graphs: NestedLists<RunGraph<B>>,
    x: PlanRuns,
    own: (Seq<PlanRead>, Seq<PlanEvent>),
)
    requires
        plan_captured(raw, q, devs, graphs, x, own),
        forall|d1: int, d2: int|
            0 <= d1 < d2 < devs.len() ==> (#[trigger] devs[d1]).view().device != (
            #[trigger] devs[d2]).view().device,
    ensures
        plan_replays(raw, q, devs, graphs, x),
{
    reveal(plan_captured);
    reveal(plan_replays);
    if x.slices@.len() > 0 {
        assert forall|rec: (nat, InvocationFrame, Seq<EventWork>)| #[trigger]
            runs_grouped(raw, q, devs, x, rec) implies (x.loose || slices_cover(rec.2, x.slices@))
            && forall|n: int|
            0 <= n < x.slices@.len() ==> slice_fits(devs, graphs, rec, #[trigger] x.slices@[n]) by {
            if !x.loose {
                assert(slices_cover(rec.2, x.slices@)) by {
                    reveal(launches_in);
                    reveal(slices_cover);
                    reveal(runs_grouped);
                    assert forall|i: int|
                        0 <= i < rec.2.len() && (#[trigger] rec.2[i]).work is Launch implies exists|
                        n: int,
                    |
                        0 <= n < x.slices@.len() && (#[trigger] x.slices@[n]).lo <= i
                            < x.slices@[n].hi by {
                        assert(item_of(raw, q, devs, x.events.events@[i], rec.2[i]));
                        reveal(item_of);
                        assert(x.events.events@[i].doing is Launch);
                    }
                }
            }
            assert forall|n: int| 0 <= n < x.slices@.len() implies slice_fits(
                devs,
                graphs,
                rec,
                #[trigger] x.slices@[n],
            ) by {
                lemma_slice_fits(raw, q, devs, graphs, x, rec, x.slices@[n]);
            }
        }
    }
}

/// **`graphs_right` for a session that was just opened**, from what the capture returned for each
/// plan. `capture_plans` uses it after the last plan. The handles belong to distinct GPUs, as
/// `Sides::inv` says.
pub(super) proof fn lemma_graphs_made<B: Backend, K: HostKernel<B>>(
    raw: DeploymentData,
    devs: Seq<B>,
    graphs: NestedLists<RunGraph<B>>,
    runs: Seq<PlanRuns>,
    opened: OpenedPlans<K::Unit>,
)
    requires
        graphs_owned(graphs, devs) && captures_live(devs),
        forall|d1: int, d2: int|
            0 <= d1 < d2 < devs.len() ==> (#[trigger] devs[d1]).view().device != (
            #[trigger] devs[d2]).view().device,
        runs.len() == raw.plans@.len(),
        forall|q: int|
            0 <= q < runs.len() ==> plan_captured(
                raw,
                q,
                devs,
                graphs,
                #[trigger] runs[q],
                (
                    opened.spec_plans()[q].spec_plan_host_reads(),
                    opened.spec_plans()[q].spec_events().events@,
                ),
            ),
    ensures
        graphs_right::<B, K>(raw, devs, graphs, runs, opened),
{
    reveal(graphs_right);
    assert forall|q: int| 0 <= q < runs.len() implies plan_replays(
        raw,
        q,
        devs,
        graphs,
        #[trigger] runs[q],
    ) && eager_unsliced(raw, q, runs[q]) && (runs[q].slices@.len() > 0 ==> list_grouped(
        raw,
        q,
        opened.spec_plans()[q].spec_plan_host_reads(),
        opened.spec_plans()[q].spec_events().events@,
        runs[q].events.events@,
    ) && launches_kept(raw, q, runs[q].events.events@, runs[q].launches@) && slices_launch(
        devs,
        runs[q].events.events@,
        runs[q].slices@,
    ) && places_once(runs[q].places@)) by {
        let x = runs[q];
        lemma_plan_replays(
            raw,
            q,
            devs,
            graphs,
            x,
            (
                opened.spec_plans()[q].spec_plan_host_reads(),
                opened.spec_plans()[q].spec_events().events@,
            ),
        );
        reveal(plan_captured);
        if x.slices@.len() > 0 {
            reveal(slices_launch);
            reveal(pieces_in);
            reveal(slice_made);
            reveal(on_gpu);
            assert forall|n: int, i: int|
                0 <= n < x.slices@.len() && x.slices@[n].lo <= i < x.slices@[n].hi implies (
            #[trigger] x.events.events@[i]).doing is Launch && x.events.events@[i].owner is Device
                && devs[(#[trigger] x.slices@[n]).dev as int].view().device == DeviceId(
                owner_device_id(x.events.events@[i].owner) as nat,
            ) by {
                assert(slice_made(raw, q, devs, graphs, x, x.slices@[n]));
                assert(on_gpu(x.events.events@[i], devs[x.slices@[n].dev as int].view().device));
            }
        }
    }
}

// ---------------------------------------------------------------- What the group refuses
/// A live graph of handle `d` that is not in the path's row of that handle is refused: the close
/// would end the handle and leave the graph.
proof fn lemma_lost_graph_refused<B: Backend, K: HostKernel<B>>(
    raw: DeploymentData,
    devs: Seq<B>,
    graphs: NestedLists<RunGraph<B>>,
    runs: Seq<PlanRuns>,
    opened: OpenedPlans<K::Unit>,
    d: int,
    id: nat,
)
    requires
        0 <= d < devs.len() && devs[d].view().graph_comms.contains_key(id),
        forall|i: int|
            0 <= i < graphs@[d].len() ==> B::graph_id(&(#[trigger] graphs@[d][i]).graph()) != id,
    ensures
        !graphs_right::<B, K>(raw, devs, graphs, runs, opened),
{
    reveal(graphs_right);
    reveal(graphs_owned);
    reveal(graphs_listed);
    if graphs_right::<B, K>(raw, devs, graphs, runs, opened) {
        assert(graphs_listed(graphs@[d], devs[d].view()));
    }
}

/// A captured graph that is not in the path's row of its handle is refused, also if the graph is no
/// longer live: otherwise an empty list would not mean that nothing was captured.
proof fn lemma_ended_capture_refused<B: Backend, K: HostKernel<B>>(
    raw: DeploymentData,
    devs: Seq<B>,
    graphs: NestedLists<RunGraph<B>>,
    runs: Seq<PlanRuns>,
    opened: OpenedPlans<K::Unit>,
    d: int,
    id: nat,
)
    requires
        0 <= d < devs.len() && devs[d].view().captured.contains_key(id),
        forall|i: int|
            0 <= i < graphs@[d].len() ==> B::graph_id(&(#[trigger] graphs@[d][i]).graph()) != id,
    ensures
        !graphs_right::<B, K>(raw, devs, graphs, runs, opened),
{
    if graphs_right::<B, K>(raw, devs, graphs, runs, opened) {
        reveal(graphs_right);
        reveal(captures_live);
        assert(devs[d].view().graph_comms.contains_key(id));
        lemma_lost_graph_refused::<B, K>(raw, devs, graphs, runs, opened, d, id);
    }
}

/// A plan with slices is refused if its grouped list differs from the plan's own list at a fill, an
/// upload or a readback.
proof fn lemma_moved_fill_refused<B: Backend, K: HostKernel<B>>(
    raw: DeploymentData,
    devs: Seq<B>,
    graphs: NestedLists<RunGraph<B>>,
    runs: Seq<PlanRuns>,
    opened: OpenedPlans<K::Unit>,
    q: int,
    i: int,
)
    requires
        0 <= q < runs.len() && runs[q].slices@.len() > 0,
        0 <= i < opened.spec_plans()[q].spec_events().events@.len() && !(
        opened.spec_plans()[q].spec_events().events@[i].doing is Launch),
        runs[q].events.events@[i] != opened.spec_plans()[q].spec_events().events@[i],
    ensures
        !graphs_right::<B, K>(raw, devs, graphs, runs, opened),
{
    reveal(graphs_right);
    reveal(list_grouped);
}

/// An eager plan with a slice is refused: its records would replay a graph that the plan did not
/// ask for.
proof fn lemma_eager_slice_refused<B: Backend, K: HostKernel<B>>(
    raw: DeploymentData,
    devs: Seq<B>,
    graphs: NestedLists<RunGraph<B>>,
    runs: Seq<PlanRuns>,
    opened: OpenedPlans<K::Unit>,
    q: int,
)
    requires
        0 <= q < runs.len() && raw.plans@[q].captured is None && runs[q].slices@.len() > 0,
    ensures
        !graphs_right::<B, K>(raw, devs, graphs, runs, opened),
{
    reveal(graphs_right);
    if graphs_right::<B, K>(raw, devs, graphs, runs, opened) {
        assert(eager_unsliced(raw, q, runs[q]));
        reveal(eager_unsliced);
    }
}

/// A record with a GPU's launch on a host does not run the grouped list, so no slice has to
/// fit it.
proof fn lemma_launch_on_host_refused<B: Backend>(
    raw: DeploymentData,
    q: int,
    devs: Seq<B>,
    x: PlanRuns,
    rec: (nat, InvocationFrame, Seq<EventWork>),
    i: int,
)
    requires
        0 <= i < rec.2.len() && i < x.events.events@.len(),
        x.events.events@[i].owner is Device && rec.2[i].owner is Host,
    ensures
        !runs_grouped(raw, q, devs, x, rec),
{
    reveal(runs_grouped);
    reveal(item_of);
    if runs_grouped(raw, q, devs, x, rec) {
        assert(item_of(raw, q, devs, x.events.events@[i], rec.2[i]));
    }
}

/// A plan with slices whose records may not be submitted launch by launch is refused if one launch
/// lies in no slice, for example the only one of the second GPU.
proof fn lemma_part_captured_refused<B: Backend>(
    raw: DeploymentData,
    q: int,
    devs: Seq<B>,
    graphs: NestedLists<RunGraph<B>>,
    x: PlanRuns,
    own: (Seq<PlanRead>, Seq<PlanEvent>),
    i: int,
)
    requires
        x.slices@.len() > 0 && !x.loose && 0 <= i < x.events.events@.len()
            && x.events.events@[i].doing is Launch,
        forall|n: int|
            0 <= n < x.slices@.len() ==> !((#[trigger] x.slices@[n]).lo <= i < x.slices@[n].hi),
    ensures
        !plan_captured(raw, q, devs, graphs, x, own),
{
    reveal(plan_captured);
    reveal(launches_in);
}

} // verus!
