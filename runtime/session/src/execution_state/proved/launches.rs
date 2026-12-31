//! **Each log entry is its plan's launch** (`lemma_submitted_launches_match_plans`): the entry of a
//! launch, the replay entry, and the proof of the whole lemma. `launches_host` has the entries of
//! uploads, readbacks, host units and host reads.
//!
//! An entry is one of three kinds (`lemma_logged_entry`): an item of a listed record, a host read,
//! or a `Saw` that lists nothing. For an item, the list has what its call received
//! (`entry_matches_event`) and the path has that the item is an event of the record's plan
//! (`built_item`), both at every memory. So what the core asks, at the memory that the event
//! started from, is one case of them.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::steps::lines::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::launches_host::{
    lemma_host_read_right, lemma_host_unit_right, lemma_moved_right, lemma_unit_on_host,
    lemma_upload_right,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::built::{built, built_item};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::planned::{
    lemma_planned_at, runs_subs, unit_named, works_planned,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_record_facts::record_physical_facts;
use coral_runtime_execution::session::opened_ok::OpenCtx;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_ok::opened_ok;
use coral_runtime_execution::session::opened_plans::OpenedPlans;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_path, lemma_state};
use coral_runtime_execution::session::path::view::PathLists;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::{lemma_steps_shape, steps_written};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::lemma_records_are;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::entries::lemma_packs_sents;
use coral_runtime_runner::runner::graph::RunEvent;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::graph::lemma_launches_on_all;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::between::lemma_runs_on;
use coral_runtime_runner::runner::record::kept::InvocationSubmission;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::kept::{lemma_logged_entry, lemma_logged_replay};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::{lemma_listed_entries, lemma_log_of_owners, listed};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::reads_planned::lemma_reads_planned_at;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::replayed::{
    event_launches, lemma_replay_lists, lemma_replay_lists_all, lemma_replay_lists_on,
    lemma_replay_lists_order, lemma_run_refs_ordered,
};
use coral_runtime_runner::runner::record::{Doing, EventWork, LogOwner, HeldSets, SlotBytesLeft};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{
    captures_of, entry_matches_event, events_in_order, lemma_item_parts, log_of, occurrence,
    replay_covers_event, owner_id, owner_in, run_of_record,
};
use coral_runtime_runner::runner::sides::Sides;
use coral_plan_ir::data::LaunchData;
use coral_runtime_plugin::plugin::backend::InvocationFrame;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{frame_args, packs};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::read_sent;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::{entry_right, lemma_entries_right};
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{contract_of, is_host, launched_on, plan_unit};
use coral_spec::execution::kernel_contract::Launch;
use coral_spec::execution::memory::{Args, DeviceId, Mem};
use coral_spec::execution::run::{EventRef, RecordedGraph, Run, SessionId, Submission};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{
    entry_has, entry_saw, event_of, is_event, is_upload, launches_on, parts, ref_lt,
    calls_match_launches, submitted_launches_ok,
};
use vstd::prelude::*;

verus! {

/// Entry `s` of `dev`'s log, an `Op`, is right: what `submitted_launches_ok` asks of it.
#[verifier::opaque]
pub(super) open spec fn op_right(d: Deployment, r: Run, dev: DeviceId, s: Submission) -> bool {
    let at = s->Op_at;
    &&& is_event(d, r, at) && d.contracts.contains_key(
        plan_unit(d, r.invocations[at.step as int].plan, at.unit as int).contract,
    )
    &&& parts(d, r, at).contains(dev) && calls_match_launches(d, r, at, dev, s->Op_sent)
    &&& s->Op_staged is Some ==> is_upload(d, r, at)
}

/// Entry `s`, an `Op`, is the one that item `i` of the listed record `x` placed, and `x` is a
/// record of `r`, built from its plan.
#[verifier::opaque]
pub(super) open spec fn entry_of_item<'a, B: Backend, K: HostKernel<B>>(
    at: (Deployment, Run, Sides<B>),
    host: (K, Seq<K::Unit>),
    x: InvocationSubmission<'a>,
    i: int,
    s: Submission,
) -> bool {
    let (d, r, sides) = at;
    &&& s is Op && 0 <= i < x.ws.len() && i < x.held.len()
    &&& steps_written(d, r) && r.invocations[x.k as int].args == frame_args(x.frame) && built::<
        B,
        K,
    >(d, r, sides, host, x.k, x.ws)
    &&& entry_matches_event::<B, K>(
        host,
        (x.k, x.frame, x.ws),
        i,
        (sides.sid(), owner_id(sides, x.ws[i].owner), sides.uses_copy_stream()),
        s,
        x.held[i],
        x.left,
    )
}

/// The item copies from the host to a GPU: out of a slot that the host filled in its record, or out
/// of a host cache slot. The engine's `to_host` is the other direction.
pub(super) open spec fn from_host(w: Doing) -> bool {
    w is Upload || w is RestoreCopy
}

/// **Item `i` of a work list that was built from its plan is an event of the run and of the plan**,
/// its device has a part in it, and it is an upload exactly when the item is one of the two copies
/// from the host.
pub(super) proof fn lemma_built_event<B: Backend, K: HostKernel<B>>(
    at: (Deployment, Run, Sides<B>),
    host: (K, Seq<K::Unit>),
    k: nat,
    ws: Seq<EventWork>,
    i: int,
)
    requires
        steps_written(at.0, at.1),
        built::<B, K>(at.0, at.1, at.2, host, k, ws),
        0 <= i < ws.len(),
    ensures
        occurrence(k, ws[i]).step == k && k < at.1.invocations.len()
            && at.1.invocations[k as int].plan < at.0.plans.len(),
        is_event(at.0, at.1, occurrence(k, ws[i])),
        at.0.contracts.contains_key(
            plan_unit(
                at.0,
                at.1.invocations[k as int].plan,
                occurrence(k, ws[i]).unit as int,
            ).contract,
        ),
        parts(at.0, at.1, occurrence(k, ws[i])).contains(owner_id(at.2, ws[i].owner)),
        is_upload(at.0, at.1, occurrence(k, ws[i])) == from_host(ws[i].work),
        built_item::<B, K>(at.0, at.1, at.2, host, k, ws, i),
{
    let (d, r, sides) = at;
    let e = occurrence(k, ws[i]);
    let st = r.invocations[k as int];
    assert(k < r.invocations.len() && st.plan < d.plans.len() && built_item::<B, K>(
        d,
        r,
        sides,
        host,
        k,
        ws,
        i,
    )) by {
        reveal(built);
    }
    lemma_item_parts(sides, k, ws[i]);
    lemma_steps_shape(d, r);
    reveal(built_item);
    assert(st.units.len() == d.plans[st.plan as int].units.len());
    assert(st.units[e.unit as int].events.len() == contract_of(
        d,
        st.plan,
        e.unit as int,
    ).events.len());
}

/// **The event of an item's entry**: it is one of the run and of the plan, its device has a part in
/// it, and it is an upload exactly when the item is. What remains to be shown of the entry is its
/// call.
pub(super) proof fn lemma_item_event<'a, B: Backend, K: HostKernel<B>>(
    at: (Deployment, Run, Sides<B>),
    host: (K, Seq<K::Unit>),
    x: InvocationSubmission<'a>,
    i: int,
    s: Submission,
)
    requires
        entry_of_item(at, host, x, i, s),
    ensures
        s is Op && 0 <= i < x.ws.len() && i < x.held.len(),
        s->Op_at == occurrence(x.k, x.ws[i]) && s->Op_at.step == x.k,
        is_event(at.0, at.1, s->Op_at),
        at.0.contracts.contains_key(
            plan_unit(
                at.0,
                at.1.invocations[s->Op_at.step as int].plan,
                s->Op_at.unit as int,
            ).contract,
        ),
        parts(at.0, at.1, s->Op_at).contains(owner_id(at.2, x.ws[i].owner)),
        is_upload(at.0, at.1, s->Op_at) == from_host(x.ws[i].work),
        at.1.invocations[x.k as int].args == frame_args(x.frame),
        built_item::<B, K>(at.0, at.1, at.2, host, x.k, x.ws, i),
        entry_matches_event::<B, K>(
            host,
            (x.k, x.frame, x.ws),
            i,
            (at.2.sid(), owner_id(at.2, x.ws[i].owner), at.2.uses_copy_stream()),
            s,
            x.held[i],
            x.left,
        ),
{
    reveal(entry_of_item);
    lemma_built_event(at, host, x.k, x.ws, i);
    assert(s->Op_at == occurrence(x.k, x.ws[i])) by {
        reveal(entry_matches_event);
        reveal(entry_has);
    }
}

/// **A call that the event's launches pack at every memory makes the entry right.**
pub(super) proof fn lemma_packed_right(d: Deployment, r: Run, dev: DeviceId, s: Submission)
    requires
        s is Op && is_event(d, r, s->Op_at),
        d.contracts.contains_key(
            plan_unit(d, r.invocations[s->Op_at.step as int].plan, s->Op_at.unit as int).contract,
        ),
        parts(d, r, s->Op_at).contains(dev),
        s->Op_staged is Some ==> is_upload(d, r, s->Op_at),
        forall|m: Mem| #[trigger]
            packs(
                event_of(d, r, s->Op_at).launches,
                dev,
                r.invocations[s->Op_at.step as int].args,
                m,
                s->Op_sent,
            ),
    ensures
        op_right(d, r, dev, s),
{
    let e = s->Op_at;
    let m = r.invocations[e.step as int].units[e.unit as int].events[e.local as int].m0;
    assert(packs(
        event_of(d, r, e).launches,
        dev,
        r.invocations[e.step as int].args,
        m,
        s->Op_sent,
    ));
    lemma_packs_sents(d, r, e, dev, s->Op_sent);
    reveal(op_right);
}

/// What `entry_matches_event` has of a launch: the call packs the item's launches at the record's
/// arguments, whatever the memory, and stages nothing. `kept` is what the item's call held and what
/// the record's events left. `to` is the item's launches, the device and the arguments, each by a
/// name of its own, so a caller's quantifier meets this one.
proof fn lemma_launch_said<B: Backend, K: HostKernel<B>>(
    host: (K, Seq<K::Unit>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    i: int,
    who: (SessionId, DeviceId, bool),
    s: Submission,
    kept: (HeldSets, SlotBytesLeft),
    to: (Seq<Launch>, DeviceId, Args),
)
    requires
        entry_matches_event::<B, K>(host, rec, i, who, s, kept.0, kept.1),
        s is Op,
        rec.2[i].work matches Doing::Launch(x) && x@.map_values(|l: LaunchData| l.den()) == to.0,
        to.1 == who.1 && to.2 == frame_args(rec.1),
    ensures
        s->Op_staged is None,
        forall|m: Mem| #[trigger] packs(to.0, to.1, to.2, m, s->Op_sent),
{
    reveal(entry_matches_event);
    let (ls, dev, args) = to;
    let w = rec.2[i];
    match w.work {
        Doing::Launch(x) => {
            let lds = x@.map_values(|l: LaunchData| l.den());
            assert(s->Op_staged is None && forall|m: Mem| #[trigger]
                packs(lds, who.1, frame_args(rec.1), m, s->Op_sent));
            assert(lds == ls);
            assert forall|m: Mem| #[trigger] packs(ls, dev, args, m, s->Op_sent) by {
                assert(packs(lds, who.1, frame_args(rec.1), m, s->Op_sent));
            }
        },
        _ => {},
    }
}

/// The entry of a launch.
proof fn lemma_launch_right<'a, B: Backend, K: HostKernel<B>>(
    at: (Deployment, Run, Sides<B>),
    host: (K, Seq<K::Unit>),
    x: InvocationSubmission<'a>,
    i: int,
    s: Submission,
)
    requires
        entry_of_item(at, host, x, i, s),
        x.ws[i].work is Launch,
    ensures
        op_right(at.0, at.1, owner_id(at.2, x.ws[i].owner), s),
{
    let (d, r, sides) = at;
    lemma_item_event(at, host, x, i, s);
    let dev = owner_id(sides, x.ws[i].owner);
    let ls = event_of(d, r, s->Op_at).launches;
    assert(x.ws[i].work->Launch_0@.map_values(|l: LaunchData| l.den()) =~= ls) by {
        reveal(built_item);
    }
    lemma_launch_said(
        host,
        (x.k, x.frame, x.ws),
        i,
        (sides.sid(), dev, sides.uses_copy_stream()),
        s,
        (x.held[i], x.left),
        (ls, dev, r.invocations[s->Op_at.step as int].args),
    );
    lemma_packed_right(d, r, dev, s);
}

// ---------------------------------------------------------------- A replay
/// Item `e` of a run of a record's launches is a launch, and its launches on the run's device are
/// its event's: the run's index list of the item is that of both.
proof fn lemma_run_launch<B: Backend, K: HostKernel<B>>(
    at: (Deployment, Run, Sides<B>),
    host: (K, Seq<K::Unit>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    fr: (int, Seq<RunEvent>),
    dev: DeviceId,
    e: int,
    x: int,
)
    requires
        events_in_order(rec.0, rec.2),
        run_of_record(rec, fr.0, fr.1, dev),
        fr.0 <= e < fr.0 + fr.1.len(),
        built_item::<B, K>(at.0, at.1, at.2, host, rec.0, rec.2, e),
    ensures
        0 <= e < rec.2.len(),
        (0 <= x < event_launches(rec, e).len() && event_launches(rec, e)[x].device == dev) <==> (0
            <= x < event_of(at.0, at.1, occurrence(rec.0, rec.2[e])).launches.len() && event_of(
            at.0,
            at.1,
            occurrence(rec.0, rec.2[e]),
        ).launches[x].device == dev),
{
    let (first, run) = fr;
    let q = e - first;
    let (a, b) = (
        event_launches(rec, e),
        event_of(at.0, at.1, occurrence(rec.0, rec.2[e])).launches,
    );
    lemma_run_refs_ordered(rec, first, run, dev);
    assert(run[q].ix == launches_on(a, dev)) by {
        reveal(coral_runtime_runner::runner::graph::run_launches_on);
        assert(first + q == e);
    }
    assert(0 <= e < rec.2.len() && run[q].ix == launches_on(b, dev)) by {
        reveal(run_of_record);
        reveal(built_item);
        assert(rec.2[first + q] == rec.2[e]);
    }
    lemma_launches_on_all(a, dev);
    lemma_launches_on_all(b, dev);
    let ix = run[q].ix;
    if 0 <= x < a.len() && a[x].device == dev {
        assert(ix.contains(x));
        let t = choose|t: int| 0 <= t < ix.len() && ix[t] == x;
        assert(launches_on(b, dev)[t] == x);
    }
    if 0 <= x < b.len() && b[x].device == dev {
        assert(ix.contains(x));
        let t = choose|t: int| 0 <= t < ix.len() && ix[t] == x;
        assert(launches_on(a, dev)[t] == x);
    }
}

/// **A replay entry is right**: it lists a run of its record's launches on its device, each of
/// them, in order.
proof fn lemma_replay_right<'a, B: Backend, K: HostKernel<B>>(
    at: (Deployment, Run, Sides<B>),
    host: (K, Seq<K::Unit>),
    x: InvocationSubmission<'a>,
    i: int,
    dev: DeviceId,
    s: Submission,
    caps: IMap<nat, RecordedGraph>,
)
    requires
        steps_written(at.0, at.1) && built::<B, K>(at.0, at.1, at.2, host, x.k, x.ws),
        events_in_order(x.k, x.ws),
        replay_covers_event((x.k, x.frame, x.ws), i, dev, s, caps, x.held),
        !is_host(at.0.devices, dev),
    ensures
        s is Replay,
        entry_right(at.0, at.1, dev, s),
{
    let (d, r, _) = at;
    let rec = (x.k, x.frame, x.ws);
    let (first, run) = lemma_replay_lists(rec, i, dev, s, caps, x.held);
    let l = s->Replay_launches;
    assert(0 <= first && first + run.len() <= x.ws.len()) by {
        reveal(run_of_record);
    }
    assert forall|j: int| 0 <= j < l.len() implies is_event(d, r, (#[trigger] l[j]).0)
        && l[j].0.step == x.k && d.contracts.contains_key(
        plan_unit(d, r.invocations[l[j].0.step as int].plan, l[j].0.unit as int).contract,
    ) && l[j].1 < event_of(d, r, l[j].0).launches.len() && event_of(
        d,
        r,
        l[j].0,
    ).launches[l[j].1 as int].device == dev by {
        let e = lemma_replay_lists_on(rec, first, run, dev, s, j);
        lemma_built_event(at, host, x.k, x.ws, e);
        lemma_run_launch(at, host, rec, (first, run), dev, e, l[j].1 as int);
    }
    assert forall|j: int, u: int|
        0 <= j < l.len() && 0 <= u < event_of(d, r, l[j].0).launches.len() && #[trigger] event_of(
            d,
            r,
            l[j].0,
        ).launches[u].device == dev implies exists|j2: int|
        0 <= j2 < l.len() && #[trigger] l[j2] == (l[j].0, u as nat) by {
        let e = lemma_replay_lists_on(rec, first, run, dev, s, j);
        lemma_built_event(at, host, x.k, x.ws, e);
        lemma_run_launch(at, host, rec, (first, run), dev, e, u);
        let j2 = lemma_replay_lists_all(rec, first, run, dev, s, e, u);
        assert(l[j2] == (l[j].0, u as nat));
    }
    lemma_replay_lists_order(rec, first, run, dev, s);
    reveal(entry_right);
}

// ---------------------------------------------------------------- Any entry
/// What the path has of its run: the lists against the logs, each record built from its plan, and
/// the opened plans.
#[verifier::opaque]
spec fn run_listed<B: Backend, K: HostKernel<B>>(
    at: (Deployment, Run, Sides<B>),
    host: (K, Seq<K::Unit>),
    o: (OpenedPlans<K::Unit>, OpenCtx),
    l: PathLists,
) -> bool {
    let (d, r, sides) = at;
    &&& sides.inv() && listed(host, sides, l, d) && works_planned(d, sides, host, o.0, (l.0, l.2))
        && runs_subs(r, l.2) && steps_written(d, r)
    &&& opened_ok::<B, K>(o.0, o.1, host.0) && o.1.deployment == d
    &&& forall|i: int|
        0 <= i < sides.devices().len() ==> !is_host(
            d.devices,
            (#[trigger] sides.devices()[i]).view().device,
        )
}

/// The log owner `owner` is one of the session's, by its place (`owner_in`, in open terms).
spec fn row_here<B: Backend>(s: Sides<B>, owner: LogOwner) -> bool {
    match owner {
        LogOwner::Device(d) => d < s.devices().len(),
        LogOwner::Host(j) => j < s.hosts().len(),
    }
}

/// The entry of an item, an `Op`, of any kind. An entry in a host's log staged nothing, which that
/// log says (`Sides::lemma_logs_kept`).
proof fn lemma_item_right<B: Backend, K: HostKernel<B>>(
    at: (Deployment, Run, Sides<B>),
    host: (K, Seq<K::Unit>),
    o: (OpenedPlans<K::Unit>, OpenCtx),
    l: PathLists,
    qi: (int, int),
    s: Submission,
)
    requires
        run_listed(at, host, o, l),
        0 <= qi.0 < l.0.len() && 0 <= qi.1 < l.0[qi.0].ws.len() && qi.1 < l.0[qi.0].held.len(),
        s is Op,
        row_here(at.2, l.0[qi.0].ws[qi.1].owner),
        entry_matches_event::<B, K>(
            host,
            (l.0[qi.0].k, l.0[qi.0].frame, l.0[qi.0].ws),
            qi.1,
            (at.2.sid(), owner_id(at.2, l.0[qi.0].ws[qi.1].owner), at.2.uses_copy_stream()),
            s,
            l.0[qi.0].held[qi.1],
            l.0[qi.0].left,
        ),
        l.0[qi.0].ws[qi.1].owner is Host ==> s->Op_staged is None,
    ensures
        op_right(at.0, at.1, owner_id(at.2, l.0[qi.0].ws[qi.1].owner), s),
{
    let (d, r, sides) = at;
    let (x, i) = (l.0[qi.0], qi.1);
    let w = x.ws[i];
    reveal(run_listed);
    lemma_planned_at(d, r, sides, host, o.0, l, qi.0);
    assert(entry_of_item(at, host, x, i, s)) by {
        reveal(entry_of_item);
    }
    match w.work {
        Doing::Launch(_) => lemma_launch_right(at, host, x, i, s),
        Doing::Upload { .. } => lemma_upload_right(at, host, x, i, s),
        Doing::Read { .. } | Doing::Keep { .. } | Doing::RestoreCopy { .. } => lemma_moved_right(
            at,
            host,
            x,
            i,
            s,
        ),
        Doing::Host { .. } => {
            let dev = owner_id(sides, w.owner);
            lemma_item_event(at, host, x, i, s);
            lemma_item_parts(sides, x.k, w);
            let p = r.invocations[x.k as int].plan;
            assert(launched_on(event_of(d, r, s->Op_at), dev));
            assert(unit_named(o.0, host.1, p, w));
            lemma_unit_on_host::<B, K>(d, o, host, p, w, dev);
            assert(w.owner is Host) by {
                lemma_log_of_owners(sides);
                if let LogOwner::Device(y) = w.owner {
                    assert(owner_in(sides, LogOwner::Device(y)));
                    assert(!is_host(d.devices, sides.devices()[y as int].view().device));
                }
            }
            lemma_host_unit_right(at, host, x, i, s);
        },
    }
}

/// **Every entry of every device's log is right.**
proof fn lemma_entry_right<B: Backend, K: HostKernel<B>>(
    at: (Deployment, Run, Sides<B>),
    host: (K, Seq<K::Unit>),
    o: (OpenedPlans<K::Unit>, OpenCtx),
    l: PathLists,
    owner: LogOwner,
    n: int,
)
    requires
        run_listed(at, host, o, l),
        row_here(at.2, owner),
        0 <= n < log_of(at.2, owner).len(),
    ensures
        entry_right(at.0, at.1, owner_id(at.2, owner), log_of(at.2, owner)[n]),
{
    let (d, r, sides) = at;
    let s = log_of(sides, owner)[n];
    let dev = owner_id(sides, owner);
    assert(sides.inv() && listed(host, sides, l, d)) by {
        reveal(run_listed);
    }
    lemma_listed_entries(host, sides, l, d);
    lemma_log_of_owners(sides);
    assert(owner_in(sides, owner)) by {
        match owner {
            LogOwner::Device(y) => assert(owner_in(sides, LogOwner::Device(y))),
            LogOwner::Host(j) => assert(owner_in(sides, LogOwner::Host(j))),
        }
    }
    // A host's log takes no replay, and its entries stage nothing.
    assert(owner is Host ==> (s is Op && s->Op_staged is None) || s is Saw) by {
        if let LogOwner::Host(j) = owner {
            assert(owner_in(sides, LogOwner::Host(j)));
            sides.lemma_logs_kept();
            assert(sides.hosts()[j as int].log()[n] == s);
        }
    }
    if s is Replay {
        let (q, i) = lemma_logged_replay(host, sides, l.0, l.1, owner, n);
        reveal(run_listed);
        lemma_planned_at(d, r, sides, host, o.0, l, q);
        assert(!is_host(d.devices, dev)) by {
            if let LogOwner::Device(y) = owner {
                assert(owner_in(sides, LogOwner::Device(y)));
                assert(!is_host(d.devices, sides.devices()[y as int].view().device));
            }
        }
        lemma_replay_right(at, host, l.0[q], i, dev, s, captures_of(sides, owner));
    } else {
        lemma_logged_entry(host, sides, l.0, l.1, owner, n);
        if s is Op {
            assert(op_right(d, r, dev, s) ==> entry_right(d, r, dev, s)) by {
                reveal(op_right);
                reveal(entry_right);
            }
            if exists|q: int|
                #![trigger l.1[q]]
                0 <= q < l.1.len() && owner == LogOwner::Host(l.1[q].j) && n == l.1[q].n && s->Op_at
                    == l.1[q].at && s->Op_sent == read_sent(l.1[q].code) {
                let q = choose|q: int|
                    #![trigger l.1[q]]
                    0 <= q < l.1.len() && owner == LogOwner::Host(l.1[q].j) && n == l.1[q].n
                        && s->Op_at == l.1[q].at && s->Op_sent == read_sent(l.1[q].code);
                reveal(run_listed);
                reveal(listed);
                lemma_reads_planned_at(d, sides, l.2, l.1, q);
                assert(owner_in(sides, LogOwner::Host(l.1[q].j)));
                lemma_host_read_right(at, l.2, l.1[q], s);
                assert(op_right(d, r, dev, s));
            } else {
                let (q, i) = choose|q: int, i: int|
                    #![trigger l.0[q].placed[i]]
                    0 <= q < l.0.len() && 0 <= i < l.0[q].placed.len() && i < l.0[q].held.len() && i
                        < l.0[q].ws.len() && l.0[q].placed[i] == (owner, n as nat)
                        && l.0[q].ws[i].owner == owner && entry_matches_event(
                        host,
                        (l.0[q].k, l.0[q].frame, l.0[q].ws),
                        i,
                        (sides.sid(), owner_id(sides, owner), sides.uses_copy_stream()),
                        s,
                        l.0[q].held[i],
                        l.0[q].left,
                    );
                lemma_item_right(at, host, o, l, (q, i), s);
                assert(op_right(d, r, dev, s));
            }
        } else {
            // No item placed it, since a `Saw` holds no occurrence.
            assert(forall|e: EventRef| !(#[trigger] entry_saw(s).contains(e))) by {
                reveal(entry_matches_event);
                reveal(entry_has);
            }
            assert(entry_saw(s) == s->Saw_refs);
            reveal(entry_right);
        }
    }
}

/// **Every log entry is its plan's launch**, for a run whose logs are the ones that the session
/// keeps.
proof fn lemma_submitted_right<B: Backend, K: HostKernel<B>>(
    at: (Deployment, Run, Sides<B>),
    host: (K, Seq<K::Unit>),
    o: (OpenedPlans<K::Unit>, OpenCtx),
    l: PathLists,
)
    requires
        run_listed(at, host, o, l),
        at.2.logs_are(at.1.logs),
    ensures
        submitted_launches_ok(at.0, at.1),
{
    let (d, r, sides) = at;
    let (ds, hs) = (sides.devices(), sides.hosts());
    lemma_log_of_owners(sides);
    assert(ds.len() <= usize::MAX && hs.len() <= usize::MAX) by {
        sides.lemma_counts();
    }
    assert forall|dev: DeviceId, n: int|
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() implies entry_right(
        d,
        r,
        dev,
        #[trigger] r.logs[dev][n],
    ) by {
        reveal(Sides::logs_are);
        if exists|i: int| 0 <= i < ds.len() && #[trigger] ds[i].view().device == dev {
            let i = choose|i: int| 0 <= i < ds.len() && #[trigger] ds[i].view().device == dev;
            assert(owner_in(sides, LogOwner::Device(i as usize)));
            lemma_entry_right(at, host, o, l, LogOwner::Device(i as usize), n);
        } else {
            let j = choose|j: int| 0 <= j < hs.len() && #[trigger] hs[j].host() == dev;
            assert(owner_in(sides, LogOwner::Host(j as usize)));
            lemma_entry_right(at, host, o, l, LogOwner::Host(j as usize), n);
        }
    }
    lemma_entries_right(d, r);
}

/// `records_right`; that each log entry is its plan's launch, from the path's lists, which say the
/// words of a call at every memory (`submitted_launches_ok`); and where the buffers are, from the
/// path's homes.
pub(in crate::execution_state) proof fn lemma_submitted_launches_match_plans<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat)
    requires
        read_at(s, w, k),
    ensures
        record_physical_facts(s.session(), w.d, w.r),
{
    let p = s.path.view();
    let (d, r) = (w.d, w.r);
    assert(s.run_holds(w));
    assert(path_holds(p, d, r) && records_right(w)) by {
        reveal(ExecutionState::run_holds);
    }
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_runs_on(p.sides, d);
    lemma_records_are(p.lists.2, r);
    assert(runs_subs(r, p.lists.2)) by {
        reveal(runs_subs);
    }
    let at = (d, r, p.sides);
    assert(run_listed(at, p.host, p.opened, p.lists)) by {
        reveal(run_listed);
    }
    lemma_submitted_right(at, p.host, p.opened, p.lists);
    reveal(records_right);
    reveal(record_physical_facts);
}

} // verus!
