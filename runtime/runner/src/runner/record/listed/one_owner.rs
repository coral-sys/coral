//! **If a call knows of a completion on another device id than its own, that completion is of an
//! occurrence with one part** (`lemma_known_one_owner`). The session's list (`listed`) says that a
//! record's call holds the `Done` only of a listed event or a host read, and a host read the `Done`
//! of one readback. An event that is no launch runs on one device id (`dones_single`). A launch is
//! named only where the sides have one device. There every part of its event has an item on a
//! device id of the sides (`records_cover`), so the event has only that one part
//! (`lemma_lone_part`). On two devices a `Saw` does know the `Done` of a launch, which may be one
//! part of a collective, but only on its own device id.
//!
//! `dones_single` is no further fact to keep, since the list's items are their plans'. For a
//! record's item it follows from the list of the plan's events and the builder of work lists
//! (`lemma_item_single`), for a host read from the check of the plan's host reads at open
//! (`lemma_read_single`).
//!
//! It names none of the six facts that rest on the submitter's rules.
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::replayed::lemma_replay_lists_on;
#[cfg(verus_keep_ghost)]
use crate::host_units::PlanRead;
#[cfg(verus_keep_ghost)]
use crate::runner::event_work::{maps_owner, work_right, SessionInput, SideIndices};
#[cfg(verus_keep_ghost)]
use crate::runner::plan_events::{
    event_data, events_match, lemma_event_parts,
    listed::{lemma_listed_event, lemma_listed_work},
    owner_device_id, Doing as PlanDoing, PlanEvent,
};
#[cfg(verus_keep_ghost)]
use crate::runner::side_indices::{device_ids, host_ids, ids_mapped, indices_right};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use crate::runner::held::waits_backed;
#[cfg(verus_keep_ghost)]
use crate::runner::order::{
    in_graph::{graphs_unwatched, lone_parts},
    logs::{lemma_logged_order, logs_in_order},
};
#[cfg(verus_keep_ghost)]
use super::super::{edges_logged::lemma_owner_named, owner_order::lemma_owner_log};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{entry_waits, is_event, knew, logged, parts, wait_dev, wait_ref, Run};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::{lemma_event_den, lemma_launch_den};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::host_reads::host_read_unit;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::is_device;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{contract_of, is_host, launched_on};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View as ExitView;
#[cfg(verus_keep_ghost)]
use super::super::edges_logged::owners_match;
#[cfg(verus_keep_ghost)]
use crate::runner::plan_meet::read_of;
#[cfg(verus_keep_ghost)]
use super::super::logged_all::{
    covers_parts, exit_reads_on_hosts, has_item_on_device, records_cover, ExitReads,
};

verus! {

// ---------------------------------------------------------------- The statement
/// Event `local` of unit `unit` of plan `plan` launches on `x` only.
// verus-lint: allow(no-new-open-spec): opaque: one quantifier over the event's launches; a proof reveals it
#[verifier::opaque]
pub open spec fn one_owner(d: Deployment, plan: nat, unit: nat, local: nat, x: DeviceId) -> bool {
    forall|y: DeviceId| #[trigger]
        launched_on(contract_of(d, plan, unit as int).events[local as int], y) ==> y == x
}

/// Item `w` of a work list of plan `plan`, on device id `x`, runs only there, unless it is a launch
/// (one part of a collective).
// verus-lint: allow(no-new-open-spec): one implication, read as is by the giver
pub open spec fn item_single(d: Deployment, plan: nat, w: EventWork, x: DeviceId) -> bool {
    let known = !(w.work is Launch);
    known ==> one_owner(d, plan, w.unit as nat, w.local as nat, x)
}

/// Every item of every listed record that is no launch runs only on its own device id.
// verus-lint: allow(no-new-open-spec): opaque: one quantifier; a proof reveals it
#[verifier::opaque]
pub open spec fn works_single<'a, B: Backend>(
    d: Deployment,
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    subs: Seq<SubmittedInvocation>,
) -> bool {
    forall|q: int, i: int|
        0 <= q < recs.len() && 0 <= i < recs[q].ws.len() ==> item_single(
            d,
            subs[q].plan,
            #[trigger] recs[q].ws[i],
            owner_id(s, recs[q].ws[i].owner),
        )
}

/// Host read `x` runs only on its own host.
// verus-lint: allow(no-new-open-spec): one application of one_row, read as is by its giver
pub open spec fn read_single<B: Backend>(
    d: Deployment,
    s: Sides<B>,
    x: LoggedHostRead,
    subs: Seq<SubmittedInvocation>,
) -> bool {
    one_owner(d, subs[x.at.step as int].plan, x.at.unit, x.at.local, s.hosts()[x.j as int].host())
}

/// Event `e` is one of plan `plan`, and one of its launches is on `x`.
// verus-lint: allow(no-new-open-spec): what a named wait says of its part, in the words of the plan; its giver reads it as is
pub open spec fn part_of_plan(d: Deployment, plan: nat, e: EventRef, x: DeviceId) -> bool {
    &&& plan < d.plans.len() && e.unit < d.plans[plan as int].units.len() && e.local < contract_of(
        d,
        plan,
        e.unit as int,
    ).events.len()
    &&& launched_on(contract_of(d, plan, e.unit as int).events[e.local as int], x)
}

/// **What the plans say of the list's items** besides `dones_single`. Each part of each event has
/// an item on its device id, except for the units `xs`, whose host reads run on hosts. The sides'
/// devices are no hosts.
// verus-lint: allow(no-new-open-spec): three facts that the session has, read by one name; its giver reads it as is
pub open spec fn parts_covered<'a, B: Backend>(
    d: Deployment,
    s: Sides<B>,
    xs: ExitReads,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
) -> bool {
    records_cover(d, s, xs, l.0, l.2) && exit_reads_on_hosts(d, xs) && owners_match(d, s)
}

/// **Every event of the list whose `Done` a later call may hold runs on one device id**: the
/// records' items that are no launch, and the host reads. For a launch, see `lemma_lone_part`. `l`
/// is the session's list, as `listed` takes it.
// verus-lint: allow(no-new-open-spec): opaque: what row 13 reads of the list's items; a proof reveals it
#[verifier::opaque]
pub open spec fn dones_single<'a, B: Backend>(
    d: Deployment,
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
) -> bool {
    &&& works_single(d, s, l.0, l.2)
    &&& forall|q: int| 0 <= q < l.1.len() ==> read_single(d, s, #[trigger] l.1[q], l.2)
}

// ---------------------------------------------------------------- What a logged entry is
/// If two items of one record are the same occurrence on the same device id, they are the same
/// item.
pub proof fn lemma_same_item(k: nat, ws: Seq<EventWork>, i: int, j: int)
    requires
        events_in_order(k, ws),
        0 <= i < ws.len(),
        0 <= j < ws.len(),
        occurrence(k, ws[i]) == occurrence(k, ws[j]),
        ws[i].owner == ws[j].owner,
    ensures
        i == j,
{
    if i < j {
        assert(ref_lt(occurrence(k, ws[i]), occurrence(k, ws[j])) || ws[i].owner != ws[j].owner);
    } else if j < i {
        assert(ref_lt(occurrence(k, ws[j]), occurrence(k, ws[i])) || ws[i].owner != ws[j].owner);
    }
}

/// **An occurrence of a replay's entry is a launch of one record on that device id**: item `qi.1`
/// of record `qi.0`, one that was placed.
pub proof fn lemma_replay_item<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    owner: LogOwner,
    n: int,
    o: EventRef,
) -> (qi: (int, int))
    requires
        listed(k, s, l, d),
        owner_in(s, owner),
        0 <= n < log_of(s, owner).len(),
        log_of(s, owner)[n] is Replay && entry_has(log_of(s, owner)[n], o),
    ensures
        0 <= qi.0 < l.0.len() && 0 <= qi.1 < l.0[qi.0].placed.len() && qi.1 < l.0[qi.0].ws.len(),
        l.0[qi.0].ws[qi.1].owner == owner && l.0[qi.0].ws[qi.1].work is Launch,
        o == occurrence(qi.0 as nat, l.0[qi.0].ws[qi.1]),
        forall|o2: EventRef| #[trigger] entry_has(log_of(s, owner)[n], o2) ==> o2.step == qi.0,
{
    let (recs, reads) = (l.0, l.1);
    let ent = log_of(s, owner)[n];
    reveal(listed);
    let (q, m) = lemma_logged_replay(k, s, recs, reads, owner, n);
    assert(recs[q].k == q) by {
        reveal(submissions_numbered);
    }
    lemma_submission_held(s, recs, q);
    assert(events_in_order(recs[q].k, recs[q].ws));
    let rec = (recs[q].k, recs[q].frame, recs[q].ws);
    reveal(replay_covers_event);
    let fr = choose|fr: (int, Seq<RunEvent>, ISet<(int, int)>)|
        run_of_record(rec, fr.0, fr.1, owner_id(s, owner)) && fr.0 <= m < fr.0 + fr.1.len()
            && #[trigger] replay_of(rec, fr, ent, captures_of(s, owner), recs[q].held);
    let (first, run) = (fr.0, fr.1);
    reveal(replay_of);
    reveal(coral_spec::execution::run::entry_has);
    let j = choose|j: int|
        0 <= j < ent->Replay_launches.len() && (#[trigger] ent->Replay_launches[j]).0 == o;
    let e = lemma_replay_lists_on(rec, first, run, owner_id(s, owner), ent, j);
    assert forall|o2: EventRef| #[trigger] entry_has(ent, o2) implies o2.step == q by {
        let j2 = choose|j2: int|
            0 <= j2 < ent->Replay_launches.len() && (#[trigger] ent->Replay_launches[j2]).0 == o2;
        let e2 = lemma_replay_lists_on(rec, first, run, owner_id(s, owner), ent, j2);
        assert(o2 == occurrence(q as nat, recs[q].ws[e2]));
    }
    reveal(run_of_record);
    assert(run[m - first].ix == run[m - first].ix);
    assert(run[e - first].ix == run[e - first].ix);
    assert(recs[q].ws[first + (m - first)].owner == recs[q].ws[first].owner);
    assert(recs[q].ws[first + (e - first)].owner == recs[q].ws[first].owner);
    assert(recs[q].ws[first + (e - first)].work is Launch);
    (q, e)
}

/// Entry `n` of log `owner` holds occurrence `occurrence(recs[p].k, recs[p].ws[i])` of an item on
/// that log that is no launch. Then the entry is no replay, since the occurrences that a replay
/// holds are of its record's launches there.
proof fn lemma_item_no_replay<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    pi: (int, int),
    n: int,
)
    requires
        listed(k, s, l, d),
        0 <= pi.0 < l.0.len(),
        0 <= pi.1 < l.0[pi.0].ws.len(),
        !(l.0[pi.0].ws[pi.1].work is Launch),
        owner_in(s, l.0[pi.0].ws[pi.1].owner),
        0 <= n < log_of(s, l.0[pi.0].ws[pi.1].owner).len(),
        entry_has(
            log_of(s, l.0[pi.0].ws[pi.1].owner)[n],
            occurrence(l.0[pi.0].k, l.0[pi.0].ws[pi.1]),
        ),
    ensures
        !(log_of(s, l.0[pi.0].ws[pi.1].owner)[n] is Replay),
{
    let (p, i) = pi;
    let (recs, reads) = (l.0, l.1);
    let owner = recs[p].ws[i].owner;
    let ent = log_of(s, owner)[n];
    let o = occurrence(recs[p].k, recs[p].ws[i]);
    if ent is Replay {
        let (q, e) = lemma_replay_item(k, s, l, d, owner, n, o);
        assert(recs[p].k == p && events_in_order(recs[p].k, recs[p].ws)) by {
            reveal(listed);
            reveal(submissions_numbered);
        }
        assert(q == p);
        lemma_same_item(recs[p].k, recs[p].ws, i, e);
        assert(false);
    }
}

/// **An occurrence of the entry of a listed item that is no launch runs only on that item's device
/// id.**
proof fn lemma_item_known<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    pi: (int, int),
    e: EventRef,
)
    requires
        listed(k, s, l, d),
        dones_single(d, s, l),
        0 <= pi.0 < l.0.len(),
        0 <= pi.1 < l.0[pi.0].placed.len(),
        !(l.0[pi.0].ws[pi.1].work is Launch),
        entry_has(log_of(s, l.0[pi.0].ws[pi.1].owner)[l.0[pi.0].placed[pi.1].1 as int], e),
    ensures
        e.step < l.2.len(),
        one_owner(
            d,
            l.2[e.step as int].plan,
            e.unit,
            e.local,
            owner_id(s, l.0[pi.0].ws[pi.1].owner),
        ),
{
    let (p, i) = pi;
    let rec = l.0[p];
    let owner = rec.ws[i].owner;
    let n = rec.placed[i].1 as int;
    assert(submissions_logged(s, l.0) && submissions_numbered(l.0) && l.2.len() == l.0.len()) by {
        reveal(listed);
        reveal(subs_fit);
    }
    lemma_submission_logged(s, l.0, p, i);
    lemma_item_no_replay(k, s, l, d, pi, n);
    reveal(coral_spec::execution::run::entry_has);
    assert(e == occurrence(rec.k, rec.ws[i]));
    assert(rec.k == p) by {
        reveal(submissions_numbered);
    }
    reveal(dones_single);
    reveal(works_single);
    assert(item_single(d, l.2[p].plan, l.0[p].ws[i], owner_id(s, owner)));
}

/// **An occurrence of a host's entry runs only on that host**: the entry is a host unit's or a host
/// read's.
proof fn lemma_host_known<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    j: usize,
    n: int,
    e: EventRef,
)
    requires
        listed(k, s, l, d),
        dones_single(d, s, l),
        j < s.hosts().len(),
        0 <= n < s.hosts()[j as int].log().len(),
        entry_has(s.hosts()[j as int].log()[n], e),
    ensures
        e.step < l.2.len(),
        one_owner(d, l.2[e.step as int].plan, e.unit, e.local, s.hosts()[j as int].host()),
{
    let owner = LogOwner::Host(j);
    let (recs, reads) = (l.0, l.1);
    assert(owner_in(s, owner) && log_of(s, owner) == s.hosts()[j as int].log() && owner_id(s, owner)
        == s.hosts()[j as int].host());
    assert(entries_placed(k, s, recs, reads) && submissions_numbered(recs) && l.2.len()
        == recs.len() && reads_named(s, recs, reads) && records_fit(recs, k.1.len() as nat, s)) by {
        reveal(listed);
        reveal(subs_fit);
    }
    lemma_logged_entry(k, s, recs, reads, owner, n);
    if exists|q: int, i: int|
        #![trigger recs[q].placed[i]]
        0 <= q < recs.len() && 0 <= i < recs[q].placed.len() && i < recs[q].ws.len()
            && recs[q].placed[i] == (owner, n as nat) && recs[q].ws[i].owner == owner {
        let (q, i) = choose|q: int, i: int|
            #![trigger recs[q].placed[i]]
            0 <= q < recs.len() && 0 <= i < recs[q].placed.len() && i < recs[q].ws.len()
                && recs[q].placed[i] == (owner, n as nat) && recs[q].ws[i].owner == owner;
        assert(works_fit(recs[q].ws, k.1.len() as nat, s));
        assert(recs[q].ws[i].work is Host);
        lemma_item_known(k, s, l, d, (q, i), e);
    } else if log_of(s, owner)[n] is Saw {
        reveal(coral_spec::execution::run::entry_has);
    } else {
        let q = choose|q: int|
            #![trigger reads[q]]
            0 <= q < reads.len() && owner == LogOwner::Host(reads[q].j) && n == reads[q].n
                && log_of(s, owner)[n] is Op && log_of(s, owner)[n]->Op_at == reads[q].at;
        reveal(coral_spec::execution::run::entry_has);
        assert(e == reads[q].at);
        lemma_reads_named_at(s, recs, reads, q);
        let (p, i) = lemma_read_listed_terms(s, recs, reads[q]);
        assert(recs[p].k == p) by {
            reveal(submissions_numbered);
        }
        reveal(dones_single);
        assert(read_single(d, s, l.1[q], l.2));
    }
}

/// **An occurrence of a launch's entry is of the launch's record.** A replay's entry also holds
/// other launches than the item's own, all of that one record.
proof fn lemma_launch_step<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    pi: (int, int),
    e: EventRef,
)
    requires
        listed(k, s, l, d),
        0 <= pi.0 < l.0.len(),
        0 <= pi.1 < l.0[pi.0].placed.len(),
        l.0[pi.0].ws[pi.1].work is Launch,
        entry_has(log_of(s, l.0[pi.0].ws[pi.1].owner)[l.0[pi.0].placed[pi.1].1 as int], e),
    ensures
        e.step == pi.0,
        l.0[pi.0].ws[pi.1].owner is Device && owner_in(s, l.0[pi.0].ws[pi.1].owner),
{
    let (p, i) = pi;
    let (recs, reads) = (l.0, l.1);
    let owner = recs[p].ws[i].owner;
    let n = recs[p].placed[i].1 as int;
    assert(submissions_logged(s, recs) && submissions_numbered(recs) && entries_placed(
        k,
        s,
        recs,
        reads,
    ) && records_fit(recs, k.1.len() as nat, s)) by {
        reveal(listed);
    }
    reveal(submissions_numbered);
    lemma_submission_logged(s, recs, p, i);
    assert(works_fit(recs[p].ws, k.1.len() as nat, s));
    let ent = log_of(s, owner)[n];
    let o = occurrence(recs[p].k, recs[p].ws[i]);
    assert(entry_has(ent, o));
    reveal(coral_spec::execution::run::entry_has);
    if ent is Replay {
        let qi = lemma_replay_item(k, s, l, d, owner, n, o);
        assert(o.step == qi.0 && e.step == qi.0);
    }
}

/// **Where the sides have one device, an event with a part there has only that part.** Every part
/// of the event has an item on a device id of the sides: on that one device, or on a host, and host
/// work runs only on its own host.
proof fn lemma_lone_part<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    xs: ExitReads,
    e: EventRef,
    x: DeviceId,
)
    requires
        listed(k, s, l, d),
        dones_single(d, s, l),
        parts_covered(d, s, xs, l),
        s.devices().len() == 1,
        x == s.devices()[0].view().device,
        e.step < l.2.len(),
        part_of_plan(d, l.2[e.step as int].plan, e, x),
    ensures
        one_owner(d, l.2[e.step as int].plan, e.unit, e.local, x),
{
    let q = e.step as int;
    let (ws, plan) = (l.0[q].ws, l.2[q].plan);
    let ev = contract_of(d, plan, e.unit as int).events[e.local as int];
    assert(l.0.len() == l.2.len() && works_fit(ws, k.1.len() as nat, s)) by {
        reveal(listed);
        reveal(subs_fit);
    }
    assert(covers_parts(d, s, plan, xs(plan as int), ws)) by {
        reveal(records_cover);
        assert(l.0[q].ws == ws);
    }
    reveal(one_owner);
    assert forall|y: DeviceId| #[trigger] launched_on(ev, y) implies y == x by {
        if read_of(xs(plan as int), e.unit as int) {
            reveal(exit_reads_on_hosts);
            reveal(owners_match);
            assert(is_host(d.devices, x));
            assert(false);
        }
        reveal(covers_parts);
        assert(has_item_on_device(s, ws, e.unit as int, e.local as int, y));
        reveal(has_item_on_device);
        let i = choose|i: int|
            0 <= i < ws.len() && (#[trigger] ws[i]).unit == e.unit && ws[i].local == e.local
                && owner_in(s, ws[i].owner) && owner_id(s, ws[i].owner) == y;
        if ws[i].owner is Host {
            assert(ws[i].work is Host);
            reveal(dones_single);
            reveal(works_single);
            assert(item_single(d, plan, l.0[q].ws[i], owner_id(s, l.0[q].ws[i].owner)));
            assert(one_owner(d, plan, e.unit, e.local, y));
            assert(launched_on(ev, x));
        }
    }
}

/// A `Done` in a set that the list names is of an occurrence that runs only on the `Done`'s device
/// id.
proof fn lemma_held_known<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    xs: ExitReads,
    ts: ISet<Know>,
    dn: (SessionId, nat, EventRef, DeviceId),
)
    requires
        listed(k, s, l, d),
        dones_single(d, s, l),
        parts_covered(d, s, xs, l),
        done_listed(s, l.0, l.1, ts),
        ts.contains(Know::Done(dn.0, dn.1, dn.2, dn.3)),
        dn.2.step < l.2.len(),
        part_of_plan(d, l.2[dn.2.step as int].plan, dn.2, dn.3),
    ensures
        one_owner(d, l.2[dn.2.step as int].plan, dn.2.unit, dn.2.local, dn.3),
{
    let (recs, reads) = (l.0, l.1);
    reveal(done_listed);
    reveal(entry_dones);
    if exists|p: int, i: int|
        0 <= p < recs.len() && 0 <= i < recs[p].placed.len() && #[trigger] done_of_event(
            s,
            recs[p],
            i,
            ts,
        ) {
        let (p, i) = choose|p: int, i: int|
            0 <= p < recs.len() && 0 <= i < recs[p].placed.len() && #[trigger] done_of_event(
                s,
                recs[p],
                i,
                ts,
            );
        if recs[p].ws[i].work is Launch {
            lemma_launch_step(k, s, l, d, (p, i), dn.2);
            lemma_lone_part(k, s, l, d, xs, dn.2, dn.3);
        } else {
            lemma_item_known(k, s, l, d, (p, i), dn.2);
        }
    } else {
        let q = choose|q: int| 0 <= q < reads.len() && #[trigger] is_done_of_read(s, reads[q], ts);
        assert(reads_named(s, recs, reads)) by {
            reveal(listed);
        }
        lemma_reads_named_at(s, recs, reads, q);
        let pi = lemma_read_listed_terms(s, recs, reads[q]);
        lemma_host_known(k, s, l, d, reads[q].j, reads[q].n as int, dn.2);
    }
}

/// **What an entry knows done on another device id ran only there.** Entry `n` of log `owner` knows
/// a `Done` of a part on `dn.3`, which is not the log's own device id, and the occurrence is an
/// event of its record's plan with a part there. Then the event has only that part. (On its own
/// device id a `Saw` knows the last call's `Done`, which may be one part of a collective.)
pub proof fn lemma_known_one_owner<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    dx: (Deployment, ExitReads),
    owner: LogOwner,
    n: int,
    dn: (SessionId, nat, EventRef, DeviceId),
)
    requires
        listed(k, s, l, dx.0),
        dones_single(dx.0, s, l),
        parts_covered(dx.0, s, dx.1, l),
        owner_in(s, owner),
        0 <= n < log_of(s, owner).len(),
        entry_known(log_of(s, owner)[n]).contains(Know::Done(dn.0, dn.1, dn.2, dn.3)),
        dn.3 != owner_id(s, owner),
        dn.2.step < l.2.len(),
        part_of_plan(dx.0, l.2[dn.2.step as int].plan, dn.2, dn.3),
    ensures
        one_owner(dx.0, l.2[dn.2.step as int].plan, dn.2.unit, dn.2.local, dn.3),
{
    let (d, xs) = dx;
    let (recs, reads) = (l.0, l.1);
    let kn = Know::Done(dn.0, dn.1, dn.2, dn.3);
    let ent = log_of(s, owner)[n];
    assert(entries_placed(k, s, recs, reads) && reads_named(s, recs, reads) && held_named(
        s,
        recs,
        reads,
    )) by {
        reveal(listed);
    }
    lemma_logged_entry(k, s, recs, reads, owner, n);
    if exists|q: int, i: int|
        #![trigger recs[q].placed[i]]
        0 <= q < recs.len() && 0 <= i < recs[q].placed.len() && i < recs[q].held.len()
            && recs[q].placed[i] == (owner, n as nat) && entry_matches_event(
            k,
            (recs[q].k, recs[q].frame, recs[q].ws),
            i,
            (s.sid(), owner_id(s, owner), s.uses_copy_stream()),
            ent,
            recs[q].held[i],
            recs[q].left,
        ) {
        let (q, i) = choose|q: int, i: int|
            #![trigger recs[q].placed[i]]
            0 <= q < recs.len() && 0 <= i < recs[q].placed.len() && i < recs[q].held.len()
                && recs[q].placed[i] == (owner, n as nat) && entry_matches_event(
                k,
                (recs[q].k, recs[q].frame, recs[q].ws),
                i,
                (s.sid(), owner_id(s, owner), s.uses_copy_stream()),
                ent,
                recs[q].held[i],
                recs[q].left,
            );
        let h = recs[q].held[i];
        assert(entry_known(ent) == known_of(h.0, h.1)) by {
            reveal(entry_matches_event);
        }
        assert(held_listed(s, recs, reads, recs[q])) by {
            reveal(held_named);
        }
        reveal(held_listed);
        assert(recs[q].held[i].0.len() == 0);
        reveal(known_of);
        let t = choose|t: int| 0 <= t < h.1.len() && (#[trigger] h.1[t]).contains(kn);
        assert(done_listed(s, recs, reads, recs[q].held[i].1[t]));
        lemma_held_known(k, s, l, d, xs, h.1[t], dn);
    } else if ent is Saw {
        let m = choose|m: int|
            0 <= m < n && #[trigger] entry_dones(
                s.sid(),
                owner_id(s, owner),
                log_of(s, owner)[m],
            ).contains(kn);
        reveal(entry_dones);
        assert(false);
    } else {
        let q = choose|q: int|
            #![trigger reads[q]]
            0 <= q < reads.len() && owner == LogOwner::Host(reads[q].j) && n == reads[q].n;
        lemma_reads_named_at(s, recs, reads, q);
        let (p, i) = lemma_read_listed_terms(s, recs, reads[q]);
        assert(log_of(s, owner) == s.hosts()[reads[q].j as int].log());
        reveal(entry_dones);
        lemma_item_known(k, s, l, d, (p, i), dn.2);
    }
}

/// **What an entry knows done of another owner's part is in no replay, unless the sides have one
/// device**: a record's call holds the `Done` of a launch only there, no ticket, and a host read
/// the `Done` of a readback. A `Saw` knows its own owner's.
proof fn lemma_known_no_graph<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    owner: LogOwner,
    m: int,
    kn: Know,
) -> (at: (LogOwner, int))
    requires
        s.inv() && listed(k, s, l, d),
        owner_in(s, owner),
        0 <= m < log_of(s, owner).len(),
        entry_known(log_of(s, owner)[m]).contains(kn),
        match kn {
            Know::Done(_, _, _, x) => x != owner_id(s, owner),
            Know::Submitted(_, _, _, _) => true,
        },
    ensures
        kn matches Know::Done(_, _, e, x) && owner_in(s, at.0) && owner_id(s, at.0) == x && 0
            <= at.1 < log_of(s, at.0).len() && entry_has(log_of(s, at.0)[at.1], e),
        s.devices().len() == 1 || !(log_of(s, at.0)[at.1] is Replay),
{
    let (recs, reads) = (l.0, l.1);
    let ent = log_of(s, owner)[m];
    assert(entries_placed(k, s, recs, reads) && reads_named(s, recs, reads) && held_named(
        s,
        recs,
        reads,
    ) && submissions_logged(s, recs) && host_reads_logged(s, reads)) by {
        reveal(listed);
    }
    lemma_logged_entry(k, s, recs, reads, owner, m);
    reveal(entry_dones);
    if exists|q: int, i: int|
        #![trigger recs[q].placed[i]]
        0 <= q < recs.len() && 0 <= i < recs[q].placed.len() && i < recs[q].held.len()
            && recs[q].placed[i] == (owner, m as nat) && entry_matches_event(
            k,
            (recs[q].k, recs[q].frame, recs[q].ws),
            i,
            (s.sid(), owner_id(s, owner), s.uses_copy_stream()),
            ent,
            recs[q].held[i],
            recs[q].left,
        ) {
        let (q, i) = choose|q: int, i: int|
            #![trigger recs[q].placed[i]]
            0 <= q < recs.len() && 0 <= i < recs[q].placed.len() && i < recs[q].held.len()
                && recs[q].placed[i] == (owner, m as nat) && entry_matches_event(
                k,
                (recs[q].k, recs[q].frame, recs[q].ws),
                i,
                (s.sid(), owner_id(s, owner), s.uses_copy_stream()),
                ent,
                recs[q].held[i],
                recs[q].left,
            );
        let h = recs[q].held[i];
        assert(entry_known(ent) == known_of(h.0, h.1)) by {
            reveal(entry_matches_event);
        }
        assert(held_listed(s, recs, reads, recs[q])) by {
            reveal(held_named);
        }
        reveal(held_listed);
        assert(recs[q].held[i].0.len() == 0);
        reveal(known_of);
        let t = choose|t: int| 0 <= t < h.1.len() && (#[trigger] h.1[t]).contains(kn);
        assert(done_listed(s, recs, reads, recs[q].held[i].1[t]));
        reveal(done_listed);
        if exists|p: int, i2: int|
            0 <= p < recs.len() && 0 <= i2 < recs[p].placed.len() && #[trigger] done_of_event(
                s,
                recs[p],
                i2,
                h.1[t],
            ) {
            let (p, i2) = choose|p: int, i2: int|
                0 <= p < recs.len() && 0 <= i2 < recs[p].placed.len() && #[trigger] done_of_event(
                    s,
                    recs[p],
                    i2,
                    h.1[t],
                );
            lemma_known_event(k, s, l, d, p, i2)
        } else {
            let q2 = choose|q2: int|
                0 <= q2 < reads.len() && #[trigger] is_done_of_read(s, reads[q2], h.1[t]);
            reveal(host_reads_logged);
            assert(reads[q2].j < s.hosts().len());
            (LogOwner::Host(reads[q2].j), reads[q2].n as int)
        }
    } else if ent is Saw {
        let m2 = choose|m2: int|
            0 <= m2 < m && #[trigger] entry_dones(
                s.sid(),
                owner_id(s, owner),
                log_of(s, owner)[m2],
            ).contains(kn);
        assert(false);
        (owner, m)
    } else {
        let q = choose|q: int|
            #![trigger reads[q]]
            0 <= q < reads.len() && owner == LogOwner::Host(reads[q].j) && m == reads[q].n;
        lemma_reads_named_at(s, recs, reads, q);
        let (p, i) = lemma_read_listed_terms(s, recs, reads[q]);
        assert(log_of(s, owner) == s.hosts()[reads[q].j as int].log());
        lemma_known_event(k, s, l, d, p, i)
    }
}

/// Where the entry of a listed item stands; it is a replay only if the item launches.
proof fn lemma_known_event<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    p: int,
    i: int,
) -> (at: (LogOwner, int))
    requires
        listed(k, s, l, d),
        0 <= p < l.0.len() && 0 <= i < l.0[p].placed.len(),
    ensures
        at == (l.0[p].ws[i].owner, l.0[p].placed[i].1 as int),
        owner_in(s, at.0) && 0 <= at.1 < log_of(s, at.0).len(),
        log_of(s, at.0)[at.1] is Replay ==> l.0[p].ws[i].work is Launch,
{
    let (owner, n) = (l.0[p].ws[i].owner, l.0[p].placed[i].1 as int);
    assert(submissions_logged(s, l.0) && submissions_held(s, l.0)) by {
        reveal(listed);
    }
    lemma_submission_logged(s, l.0, p, i);
    lemma_submission_held(s, l.0, p);
    if !(l.0[p].ws[i].work is Launch) {
        lemma_item_no_replay(k, s, l, d, (p, i), n);
    }
    (owner, n)
}

/// **Where the sides have one device each event with a part on a GPU has that one part**
/// (`lemma_lone_part`).
proof fn lemma_lone_parts<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    dx: (Deployment, ExitReads),
    r: Run,
)
    requires
        listed(k, s, l, dx.0),
        dones_single(dx.0, s, l),
        parts_covered(dx.0, s, dx.1, l),
        s.devices().len() == 1,
        r.invocations.len() == l.2.len(),
        forall|q: int| 0 <= q < l.2.len() ==> (#[trigger] r.invocations[q]).plan == l.2[q].plan,
    ensures
        lone_parts(dx.0, r),
{
    let (d, xs) = dx;
    let x0 = s.devices()[0].view().device;
    reveal(lone_parts);
    assert forall|e: EventRef, y: DeviceId, z: DeviceId|
        #![trigger parts(d, r, e).contains(y), parts(d, r, e).contains(z)]
        is_event(d, r, e) && !is_host(d.devices, y) && parts(d, r, e).contains(y) && parts(
            d,
            r,
            e,
        ).contains(z) implies z == y by {
        let q = e.step as int;
        let (ws, plan) = (l.0[q].ws, l.2[q].plan);
        assert(r.invocations[q].plan == plan);
        let ev = contract_of(d, plan, e.unit as int).events[e.local as int];
        assert(launched_on(ev, y) && launched_on(ev, z));
        assert(l.0.len() == l.2.len()) by {
            reveal(listed);
            reveal(subs_fit);
        }
        assert(!read_of(xs(plan as int), e.unit as int)) by {
            reveal(exit_reads_on_hosts);
        }
        assert(covers_parts(d, s, plan, xs(plan as int), ws)) by {
            reveal(records_cover);
            assert(l.0[q].ws == ws);
        }
        reveal(covers_parts);
        assert(has_item_on_device(s, ws, e.unit as int, e.local as int, y));
        reveal(has_item_on_device);
        let i = choose|i: int|
            0 <= i < ws.len() && (#[trigger] ws[i]).unit == e.unit && ws[i].local == e.local
                && owner_in(s, ws[i].owner) && owner_id(s, ws[i].owner) == y;
        assert(ws[i].owner is Device) by {
            reveal(owners_match);
            if let LogOwner::Host(j) = ws[i].owner {
                assert(is_host(d.devices, s.hosts()[j as int].host()));
            }
        }
        assert(y == x0);
        assert(part_of_plan(d, plan, e, x0));
        lemma_lone_part(k, s, l, d, xs, e, x0);
        reveal(one_owner);
    }
}

/// **Nobody waits from another owner for a call inside a graph** (`graphs_unwatched`), from the
/// session's list: a call holds the `Done` of a launch only where the sides have one device
/// (`done_of_event`), and no ticket; a host read holds the `Done` of a readback, which is in no
/// replay.
pub proof fn lemma_graphs_unwatched<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    dx: (Deployment, ExitReads),
    r: Run,
)
    requires
        listed(k, s, l, dx.0),
        dones_single(dx.0, s, l),
        parts_covered(dx.0, s, dx.1, l),
        waits_backed(r) && logs_in_order(r),
        s.inv() && s.logs_are(r.logs),
        r.invocations.len() == l.2.len(),
        forall|q: int| 0 <= q < l.2.len() ==> (#[trigger] r.invocations[q]).plan == l.2[q].plan,
    ensures
        graphs_unwatched(dx.0, r),
{
    let (d, xs) = dx;
    reveal(graphs_unwatched);
    assert forall|y: DeviceId, m: int, w: Wait, n: int|
        #![trigger entry_waits(r.logs[y][m]).contains(w), logged(r.logs, wait_dev(w), n, wait_ref(w))]
        r.logs.contains_key(y) && 0 <= m < r.logs[y].len() && entry_waits(r.logs[y][m]).contains(w)
            && wait_dev(w) != y && logged(r.logs, wait_dev(w), n, wait_ref(w)) && r.logs[wait_dev(
            w,
        )][n] is Replay implies lone_parts(d, r) by {
        reveal(waits_backed);
        let (e, x) = (wait_ref(w), wait_dev(w));
        let kn = match w {
            Wait::Device(_, _) => {
                let num = choose|num: nat| #[trigger]
                    knew(r, y, m, Know::Submitted(r.sid, num, e, x));
                Know::Submitted(r.sid, num, e, x)
            },
            Wait::HostObserved(_, _) => {
                let num = choose|num: nat| #[trigger] knew(r, y, m, Know::Done(r.sid, num, e, x));
                Know::Done(r.sid, num, e, x)
            },
        };
        assert(knew(r, y, m, kn));
        let owner = lemma_owner_named(s, r.logs, y);
        let at = lemma_known_no_graph(k, s, l, d, owner, m, kn);
        // The entry that the `Done` is of holds the occurrence, and a log holds it once.
        lemma_owner_log(s, at.0, r.logs);
        assert(logged(r.logs, x, at.1, e));
        lemma_logged_order(r, x, at.1, n, e, e);
        lemma_lone_parts(k, s, l, dx, r);
    }
}

// ---------------------------------------------------------------- Who gives it
/// Entry `i` of plan `q`'s list, if it is no launch, is an event whose launches are all on the
/// entry's own device id: a host unit has every launch on its host, and an upload or a readback is
/// one copy (`lemma_listed_work`).
proof fn lemma_entry_one_owner(
    d: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    out: Seq<PlanEvent>,
    i: int,
    y: DeviceId,
)
    requires
        0 <= q < d.plans@.len(),
        events_match(d, q, xs, out),
        0 <= i < out.len(),
        !(out[i].doing is Launch),
        launched_on(
            contract_of(d.den(), q as nat, out[i].unit as int).events[out[i].local as int],
            y,
        ),
    ensures
        y == DeviceId(owner_device_id(out[i].owner) as nat),
        owner_device_id(out[i].owner) < d.devices@.len(),
{
    let p = out[i];
    lemma_listed_event(d, q, xs, out, i);
    lemma_listed_work(d, q, xs, out, i);
    let e = event_data(d, q, p.unit as int, p.local as int);
    lemma_event_den(e);
    let l = choose|l: int|
        0 <= l < e.den().launches.len() && (#[trigger] e.den().launches[l]).device == y;
    lemma_launch_den(e.launches@[l]);
    assert(e.launches@[l].device == owner_device_id(p.owner));
}

/// **An item that the builder made of the plan's list runs only on its own device id, unless it is
/// a launch.** The plan's list says it of the plan's device id (`events_match`; `plan` has the
/// units that read exit facts, and the list), and the map says which of the sides' that is.
pub proof fn lemma_item_single<B: Backend>(
    d: DeploymentData,
    q: int,
    plan: (Seq<PlanRead>, Seq<PlanEvent>),
    i: int,
    x: (InvocationFrame, SideIndices, SessionInput),
    s: Sides<B>,
    w: EventWork,
)
    requires
        0 <= q < d.plans@.len(),
        events_match(d, q, plan.0, plan.1),
        0 <= i < plan.1.len(),
        work_right(d, q, plan.1, i, x, w),
        indices_right(x.1, s),
        forall|j: int|
            0 <= j < s.devices().len() ==> is_device(
                d.den(),
                (#[trigger] s.devices()[j]).view().device,
            ),
        forall|j: int|
            0 <= j < s.hosts().len() ==> is_host(d.den().devices, (#[trigger] s.hosts()[j]).host()),
    ensures
        item_single(d.den(), q as nat, w, owner_id(s, w.owner)),
{
    let (xs, pe) = plan;
    let p = pe[i];
    let dd = d.den();
    reveal(work_right);
    if !(w.work is Launch) {
        assert(!(p.doing is Launch));
        lemma_event_parts(d, q, p.unit as int, p.local as int, p.owner);
        reveal(one_owner);
        assert forall|y: DeviceId| #[trigger]
            launched_on(
                contract_of(dd, q as nat, w.unit as int).events[w.local as int],
                y,
            ) implies y == owner_id(s, w.owner) by {
            lemma_entry_one_owner(d, q, xs, pe, i, y);
            let v = owner_device_id(p.owner);
            assert(dd.devices.len() == d.devices@.len() && d.devices@.len() == d.devices.len());
            reveal(maps_owner);
            reveal(indices_right);
            reveal(ids_mapped);
            match w.owner {
                LogOwner::Device(t) => {
                    assert(x.1.devices@[v as int] == Some(t));
                    assert(device_ids(s)[t as int] == v);
                    assert(is_device(dd, s.devices()[t as int].view().device));
                },
                LogOwner::Host(t) => {
                    assert(x.1.hosts@[v as int] == Some(t));
                    assert(host_ids(s)[t as int] == v);
                    assert(is_host(dd.devices, s.hosts()[t as int].host()));
                },
            }
        }
    }
}

/// **A host read of a plan's exit fact runs only on its host**: the check of the plans' host reads
/// at open (`check_host_reads`) made sure that it is one event with one launch there.
pub proof fn lemma_read_single<B: Backend>(
    d: Deployment,
    s: Sides<B>,
    x: LoggedHostRead,
    subs: Seq<SubmittedInvocation>,
    v: ExitView,
)
    requires
        host_read_unit(
            d,
            subs[x.at.step as int].plan,
            x.at.unit as int,
            s.hosts()[x.j as int].host(),
            v,
        ),
        x.at.local == 0,
    ensures
        read_single(d, s, x, subs),
{
    reveal(host_read_unit);
    reveal(one_owner);
}

} // verus!
