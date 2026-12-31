//! **Row 31, from the session's list** (`plan_edges_joined`, which gives the core's
//! `plan_edges_logged`): every plan edge into an occurrence all of whose parts are logged is joined
//! by a part path of waits. The runner orders a plan edge in one of three ways (`check_meet_cases`
//! at open, and `check_preds_share` for two events of one unit):
//!
//! - case 1, here: both events are on one device or host, where a record is on one queue
//!   (`records_on_one`);
//! - case 2 (`lemma_listed_fill_chain`): a host unit, then a GPU copy that holds the host's latest
//!   `Done`;
//! - case 3 (`lemma_host_read_chain`): a readback, then the host read that waits on it.
//!
//! A device entry may be a replay. Whatever it is, the list has an item for each occurrence it
//! holds, placed there with the waits that the entry has (`lemma_holder`), so no case reads an
//! entry's kind. Two occurrences of one replay are joined by the graph's edges (`logs_in_order`).
use super::*;
#[cfg(verus_keep_ghost)]
use super::kept::{
    entries_placed, lemma_logged_entry, lemma_logged_replay, lemma_submission_held,
    lemma_submission_logged, submissions_held, submissions_logged, submissions_numbered,
    LoggedHostRead, InvocationSubmission,
};
#[cfg(verus_keep_ghost)]
use super::owner_order::{lemma_host_read_chain, lemma_listed_fill_chain, sets_named};
#[cfg(verus_keep_ghost)]
use super::listed::{
    lemma_listed_entries, lemma_listed_logged, lemma_read_listed_terms, lemma_reads_named_at,
    listed, host_reads_logged, reads_named,
};
#[cfg(verus_keep_ghost)]
use crate::host_units::PlanRead;
#[cfg(verus_keep_ghost)]
use crate::runner::held::waits_name_earlier;
#[cfg(verus_keep_ghost)]
use crate::runner::order::two_queues::{lemma_record_queue, records_on_one};
#[cfg(verus_keep_ghost)]
use crate::runner::sides::{copies_queue, STEPS};
#[cfg(verus_keep_ghost)]
use super::between::{lemma_one_queue_at, one_queue_each};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::read_sent;
#[cfg(verus_keep_ghost)]
use super::replayed::{lemma_replay_run, lemma_run_refs_ordered};
#[cfg(verus_keep_ghost)]
use super::owner_order::lemma_submitted_owner_chain;
#[cfg(verus_keep_ghost)]
use crate::runner::graph::lemma_run_holds;
#[cfg(verus_keep_ghost)]
use crate::runner::order::logs::{
    graphs_keep_plan, lemma_edge_chain, lemma_edge_planned, lemma_logged_order,
    lemma_sides_in_order, logs_in_order, parts_joined, plan_edges_joined,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::meet_proof::lemma_meet_shares_card;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::plan_edges::fully_logged;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{entry_has, is_event, logged, parts, plan_ordered, Run};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    contract_of, events_meet, share_card, is_host, launched_on, may_touch, plans_forward,
    plans_have_contracts, Deployment,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::plan_edges::plan_edge;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::plan_edges::lemma_plan_edge_forward;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::EventId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::event_of;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::SubmittedInvocation;
#[cfg(verus_keep_ghost)]
use crate::runner::plan_meet::{
    event_at, events_in, gpu_copy, device_is_host, host_only, names, read_of, writes_read,
    lemma_host_only_all, lemma_host_only_first, lemma_launch_of, lemma_meet_case_kinds,
    lemma_meet_cases_at, lemma_meet_intro, lemma_runs_on_launch, lemma_preds_share_at, meet,
    meet_case, meet_cases, preds_share, runs_on, touches,
};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::hb::lemma_plan_hb_data;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::{lemma_event_den, lemma_launch_den};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::ordered;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{DeploymentData, EventData};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::devices::{lemma_contract_den, lemma_plan_den, lemma_unit_contract};

verus! {

/// Every entry of every host of `s` is an `Op` or a `Saw` (a host takes no replay). Nothing is said
/// of a device's log.
// verus-lint: allow(no-new-open-spec): opaque: the session's fact; a proof reveals it
#[verifier::opaque]
pub open spec fn host_ops<B: Backend>(s: Sides<B>) -> bool {
    forall|owner: LogOwner, n: int|
        owner is Host && owner_in(s, owner) && 0 <= n < log_of(s, owner).len()
            ==> #[trigger] log_of(s, owner)[n] is Op || log_of(s, owner)[n] is Saw
}

/// Every held set of every placed event names a token (`held_named`: each is a listed entry's
/// `Done`).
// verus-lint: allow(no-new-open-spec): opaque: the list's fact the fill chain reads; a proof reveals it
#[verifier::opaque]
pub open spec fn held_nonempty<'a>(recs: Seq<InvocationSubmission<'a>>) -> bool {
    forall|q: int, i: int|
        0 <= q < recs.len() && 0 <= i < recs[q].placed.len() ==> #[trigger] sets_named(
            recs[q].held[i].1,
        )
}

/// Every record's work list is in order (`events_in_order`); each GPU's launches may come together.
// verus-lint: allow(no-new-open-spec): opaque: each record's fact; a proof reveals it
#[verifier::opaque]
pub open spec fn recs_in_order<'a>(recs: Seq<InvocationSubmission<'a>>) -> bool {
    forall|q: int| 0 <= q < recs.len() ==> events_in_order((#[trigger] recs[q]).k, recs[q].ws)
}

/// No host read of `reads` is of occurrence `e`.
pub closed spec fn no_read_of(reads: Seq<LoggedHostRead>, e: EventRef) -> bool {
    forall|q: int| 0 <= q < reads.len() ==> (#[trigger] reads[q]).at != e
}

/// Item `qi.1` of record `recs[qi.0]` is occurrence `at.2`, placed at entry `at.1` of `at.0`'s log.
/// The entry has the item's waits and is on the item's queue.
// verus-lint: allow(no-new-open-spec): one item against one entry, read by the cases
pub open spec fn holder<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    at: (LogOwner, int, EventRef),
    qi: (int, int),
) -> bool {
    let (owner, n, e) = at;
    &&& 0 <= qi.0 < recs.len() && 0 <= qi.1 < recs[qi.0].placed.len() && qi.1 < recs[qi.0].ws.len()
        && qi.1 < recs[qi.0].held.len()
    &&& recs[qi.0].ws[qi.1].owner == owner && recs[qi.0].placed[qi.1].1 == n && occurrence(
        recs[qi.0].k,
        recs[qi.0].ws[qi.1],
    ) == e && entry_waits(log_of(s, owner)[n]) == waits_of(
        s.sid(),
        recs[qi.0].held[qi.1].0,
        recs[qi.0].held[qi.1].1,
    )
    &&& entry_stream(log_of(s, owner)[n]) == Some(
        queue_of(s.uses_copy_stream(), recs[qi.0].ws[qi.1].work),
    )
}

/// **An entry that is a replay**: each occurrence it holds is an item of its record, placed at this
/// entry, with its waits. The run's items are all placed (`replay_of`: each has evidence), an
/// occurrence is in one entry of a log (`logs_in_order`), and every item of the run holds the
/// evidence of the first.
proof fn lemma_replay_holder<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
    r: Run,
    at: (LogOwner, int, EventRef),
) -> (qi: (int, int))
    requires
        entries_placed(k, s, recs, reads),
        submissions_logged(s, recs),
        submissions_held(s, recs),
        recs_in_order(recs),
        s.logs_are(r.logs),
        logs_in_order(r),
        owner_in(s, at.0),
        0 <= at.1 < log_of(s, at.0).len(),
        log_of(s, at.0)[at.1] is Replay,
        entry_has(log_of(s, at.0)[at.1], at.2),
    ensures
        holder(s, recs, at, qi),
{
    let (owner, n, e) = at;
    let ent = log_of(s, owner)[n];
    let (q, i) = lemma_logged_replay(k, s, recs, reads, owner, n);
    let rec = (recs[q].k, recs[q].frame, recs[q].ws);
    let (first, run, _before) = lemma_replay_run(
        rec,
        i,
        owner_id(s, owner),
        ent,
        captures_of(s, owner),
        recs[q].held,
    );
    assert(events_in_order(rec.0, rec.2)) by {
        reveal(recs_in_order);
    }
    lemma_run_refs_ordered(rec, first, run, owner_id(s, owner));
    let refs = run_refs(rec, first, run.len());
    lemma_run_holds(ent, refs, run);
    let t = choose|t: int| 0 <= t < refs.len() && #[trigger] refs[t] == e;
    let i2 = first + t;
    lemma_submission_held(s, recs, q);
    assert(first + run.len() <= recs[q].held.len() && recs[q].held[i2] == recs[q].held[first]
        && recs[q].held[i] == recs[q].held[first]) by {
        reveal(replay_of);
    }
    assert(0 <= first && rec.2[i2].owner == owner) by {
        reveal(run_of_record);
        assert(run[t].ix == run[t].ix && run[i - first].ix == run[i - first].ix);
    }
    lemma_submission_logged(s, recs, q, i2);
    lemma_owner_log_at(s, owner, r.logs);
    let x = owner_id(s, owner);
    assert(logged(r.logs, x, n, e) && logged(r.logs, x, recs[q].placed[i2].1 as int, e));
    lemma_logged_order(r, x, n, recs[q].placed[i2].1 as int, e, e);
    reveal(entry_matches_event);
    (q, i2)
}

/// **An entry holds only what the list placed there**: an occurrence `at.2` that entry `at.1` of
/// `at.0`'s log holds is an item of a record, placed at that entry, with the entry's waits; or it
/// is a host read's.
pub(super) proof fn lemma_holder<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
    r: Run,
    at: (LogOwner, int, EventRef),
)
    requires
        entries_placed(k, s, recs, reads),
        submissions_logged(s, recs),
        submissions_held(s, recs),
        recs_in_order(recs),
        s.logs_are(r.logs),
        logs_in_order(r),
        owner_in(s, at.0),
        0 <= at.1 < log_of(s, at.0).len(),
        entry_has(log_of(s, at.0)[at.1], at.2),
    ensures
        (exists|q: int, i: int| #[trigger] holder(s, recs, at, (q, i))) || (exists|q: int|
            0 <= q < reads.len() && at.0 == LogOwner::Host(reads[q].j) && (#[trigger] reads[q]).at
                == at.2),
{
    let (owner, n, e) = at;
    let ent = log_of(s, owner)[n];
    if ent is Replay {
        let qi = lemma_replay_holder(k, s, recs, reads, r, at);
        assert(holder(s, recs, at, (qi.0, qi.1)));
    } else {
        reveal(coral_spec::execution::run::entry_has);
        reveal(entry_matches_event);
        assert(ent is Op && ent->Op_at == e);
        lemma_logged_entry(k, s, recs, reads, owner, n);
        if exists|q: int|
            #![trigger reads[q]]
            0 <= q < reads.len() && owner == LogOwner::Host(reads[q].j) && n == reads[q].n
                && log_of(s, owner)[n] is Op && log_of(s, owner)[n]->Op_at == reads[q].at && log_of(
                s,
                owner,
            )[n]->Op_sent == read_sent(reads[q].code) {
        } else {
            let (q, i) = choose|q: int, i: int|
                #![trigger recs[q].placed[i]]
                0 <= q < recs.len() && 0 <= i < recs[q].placed.len() && i < recs[q].held.len() && i
                    < recs[q].ws.len() && recs[q].placed[i] == (owner, n as nat)
                    && recs[q].ws[i].owner == owner && entry_matches_event(
                    k,
                    (recs[q].k, recs[q].frame, recs[q].ws),
                    i,
                    (s.sid(), owner_id(s, owner), s.uses_copy_stream()),
                    log_of(s, owner)[n],
                    recs[q].held[i],
                    recs[q].left,
                );
            assert(holder(s, recs, at, (q, i)));
        }
    }
}

/// **Case 1 for an entry that the list placed**: entry `at.1` of `at.0`'s log holds `at.2`, an
/// occurrence of record `qi.0` that is no host read's. Event `qi.1` of the record, on the same
/// device or host and before it in the plan's order, is joined to it by a part path of waits.
pub proof fn lemma_same_owner_placed<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
    at: (LogOwner, int, EventRef),
    qi: (int, int),
    dr: (Deployment, Run),
)
    requires
        entries_placed(k, s, recs, reads),
        submissions_logged(s, recs),
        submissions_held(s, recs),
        submissions_numbered(recs),
        recs_in_order(recs),
        s.logs_are(dr.1.logs),
        logs_in_order(dr.1) && graphs_keep_plan(dr.0, dr.1),
        owner_in(s, at.0),
        0 <= at.1 < log_of(s, at.0).len(),
        entry_has(log_of(s, at.0)[at.1], at.2),
        no_read_of(reads, at.2),
        0 <= qi.0 < recs.len(),
        0 <= qi.1 < recs[qi.0].ws.len(),
        recs[qi.0].ws[qi.1].owner == at.0,
        at.2.step == qi.0,
        ref_lt(occurrence(recs[qi.0].k, recs[qi.0].ws[qi.1]), at.2),
        plan_ordered(dr.0, dr.1, occurrence(recs[qi.0].k, recs[qi.0].ws[qi.1]), at.2),
        records_on_one(dr.1),
    ensures
        parts_joined(dr.1, occurrence(recs[qi.0].k, recs[qi.0].ws[qi.1]), at.2),
{
    let r = dr.1;
    let (q, i1) = qi;
    lemma_holder(k, s, recs, reads, r, at);
    let (r2, i2) = choose|r2: int, i2: int| #[trigger] holder(s, recs, at, (r2, i2));
    reveal(submissions_numbered);
    assert(recs[r2].k == r2 && recs[q].k == q);
    assert(r2 == q);
    reveal(recs_in_order);
    assert(events_in_order(recs[q].k, recs[q].ws));
    if i2 < i1 {
        assert(ref_lt(
            occurrence(recs[q].k, recs[q].ws[i2]),
            occurrence(recs[q].k, recs[q].ws[i1]),
        ));
    }
    assert(i1 < i2);
    lemma_submitted_owner_chain(s, recs, q, (i1, i2), dr);
}

/// Every record's work list has an item for every part of every event of its record, on that part's
/// device or host, but for the host reads of exit facts (units that `xs` lists, which `events_of`
/// leaves to the host reads). This holds of the last record too, and of host parts: in case 1 the
/// earlier event must be where the later one is.
// verus-lint: allow(no-new-open-spec): opaque: the plan's event list at the session's records; a proof reveals it
#[verifier::opaque]
pub open spec fn works_cover_all<'a, B: Backend>(
    d: Deployment,
    r: Run,
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    xs: spec_fn(int) -> Seq<PlanRead>,
) -> bool {
    forall|e: EventRef, x: DeviceId|
        e.step < recs.len() && is_event(d, r, e) && !read_of(
            xs(r.invocations[e.step as int].plan as int),
            e.unit as int,
        ) && #[trigger] parts(d, r, e).contains(x) ==> exists|i: int|
            0 <= i < recs[e.step as int].ws.len() && #[trigger] occurrence(
                e.step,
                recs[e.step as int].ws[i],
            ) == e && owner_in(s, recs[e.step as int].ws[i].owner) && owner_id(
                s,
                recs[e.step as int].ws[i].owner,
            ) == x
}

/// **A host read of an exit fact has its host to itself**: its unit has one event, on one host, and
/// no other unit of the plan has an event on that host (`check_reads_alone`, once a plan at open).
// verus-lint: allow(no-new-open-spec): opaque: the plan's fact about its reads; a proof reveals it
#[verifier::opaque]
pub open spec fn reads_own_owner(dx: DeploymentData, xs: spec_fn(int) -> Seq<PlanRead>) -> bool {
    forall|q: int, u: int|
        #![trigger read_of(xs(q), u), dx.plans@[q]]
        0 <= q < dx.plans@.len() && 0 <= u < dx.plans@[q].units@.len() && read_of(xs(q), u) ==> {
            &&& events_in(dx, q, u) == 1
            &&& exists|h: u64| #[trigger]
                host_only(dx, event_at(dx, q, u, 0), h) && forall|w: int, c: int|
                    #![trigger runs_on(event_at(dx, q, w, c), h)]
                    0 <= w < dx.plans@[q].units@.len() && w != u && 0 <= c < events_in(dx, q, w)
                        ==> !runs_on(event_at(dx, q, w, c), h)
        }
}

/// The log that `owner` names is the run's log at the id of that device or host.
proof fn lemma_owner_log_at<B: Backend>(
    s: Sides<B>,
    owner: LogOwner,
    logs: IMap<DeviceId, SubmitLog>,
)
    requires
        owner_in(s, owner),
        s.logs_are(logs),
    ensures
        logs.contains_key(owner_id(s, owner)) && logs[owner_id(s, owner)] == log_of(s, owner),
{
    reveal(Sides::logs_are);
    match owner {
        LogOwner::Device(d) => assert(s.devices()[d as int].view().device == owner_id(s, owner)),
        LogOwner::Host(j) => assert(s.hosts()[j as int].host() == owner_id(s, owner)),
    }
}

/// **Case 1, in the run's terms**: two occurrences of one record have a common part `x`, the first
/// is earlier in the plan's order, and the second is fully logged and no host read. A part path of
/// waits joins them: the first is listed on `x`, the second's entry there is the record's, and both
/// are on one queue.
pub proof fn lemma_same_owner_edge<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
    dr: (Deployment, Run),
    ex: (EventRef, EventRef, DeviceId),
    xs: spec_fn(int) -> Seq<PlanRead>,
)
    requires
        entries_placed(k, s, recs, reads),
        submissions_logged(s, recs),
        submissions_held(s, recs),
        submissions_numbered(recs),
        recs_in_order(recs),
        s.logs_are(dr.1.logs),
        logs_in_order(dr.1) && records_on_one(dr.1),
        works_cover_all(dr.0, dr.1, s, recs, xs),
        !read_of(xs(dr.1.invocations[ex.0.step as int].plan as int), ex.0.unit as int),
        ex.0.step == ex.1.step,
        ex.1.step < recs.len(),
        is_event(dr.0, dr.1, ex.0),
        ref_lt(ex.0, ex.1) && plan_ordered(dr.0, dr.1, ex.0, ex.1) && graphs_keep_plan(dr.0, dr.1),
        parts(dr.0, dr.1, ex.0).contains(ex.2),
        parts(dr.0, dr.1, ex.1).contains(ex.2),
        fully_logged(dr.0, dr.1, ex.1),
        no_read_of(reads, ex.1),
    ensures
        parts_joined(dr.1, ex.0, ex.1),
{
    let (d, r) = dr;
    let (e1, e2, x) = ex;
    let q = e1.step as int;
    reveal(fully_logged);
    reveal(works_cover_all);
    reveal(submissions_numbered);
    let n2 = choose|n: int| #[trigger] logged(r.logs, x, n, e2);
    let i1 = choose|i: int|
        0 <= i < recs[q].ws.len() && #[trigger] occurrence(e1.step, recs[q].ws[i]) == e1
            && owner_in(s, recs[q].ws[i].owner) && owner_id(s, recs[q].ws[i].owner) == x;
    let owner = recs[q].ws[i1].owner;
    lemma_owner_log_at(s, owner, r.logs);
    assert(recs[q].k == q);
    lemma_same_owner_placed(k, s, recs, reads, (owner, n2, e2), (q, i1), dr);
}

/// Occurrence `e`'s contract event is the plan data's event `(e.unit, e.local)` of its record's
/// plan.
pub proof fn lemma_event_data(dx: DeploymentData, r: Run, e: EventRef)
    requires
        input_bounds_ok(dx),
        is_event(dx.den(), r, e),
    ensures
        r.invocations[e.step as int].plan < dx.plans@.len(),
        e.unit < dx.plans@[r.invocations[e.step as int].plan as int].units@.len(),
        e.local < events_in(dx, r.invocations[e.step as int].plan as int, e.unit as int),
        event_of(dx.den(), r, e) == event_at(
            dx,
            r.invocations[e.step as int].plan as int,
            e.unit as int,
            e.local as int,
        ).den(),
{
    let q = r.invocations[e.step as int].plan as int;
    let u = e.unit as int;
    let p = dx.plans@[q];
    assert(dx.den().plans[q] == p.den());
    lemma_plan_den(p);
    lemma_bounds_unit(dx, q, u);
    lemma_unit_contract(dx, q, u);
    let k = dx.contracts@[p.units@[u].contract.0 as int];
    lemma_contract_den(k);
}

/// A launch of the plan data's event on `x` is a part of the occurrence on device `x`.
pub proof fn lemma_runs_on_part(dx: DeploymentData, r: Run, e: EventRef, x: u64)
    requires
        input_bounds_ok(dx),
        is_event(dx.den(), r, e),
        runs_on(
            event_at(dx, r.invocations[e.step as int].plan as int, e.unit as int, e.local as int),
            x,
        ),
    ensures
        parts(dx.den(), r, e).contains(DeviceId(x as nat)),
{
    lemma_event_data(dx, r, e);
    let ev = event_at(dx, r.invocations[e.step as int].plan as int, e.unit as int, e.local as int);
    let l = lemma_launch_of(ev, x);
    lemma_event_den(ev);
    lemma_launch_den(ev.launches@[l]);
    assert(ev.den().launches[l].device == DeviceId(x as nat));
    assert(launched_on(event_of(dx.den(), r, e), DeviceId(x as nat)));
}

/// **The edge from a declared predecessor is one of case 1**: if occurrence `e1` is a declared
/// predecessor of `e2` in one unit and the two share a device, the plan's `preds_share` gives a
/// device or host on which both have a part.
pub proof fn lemma_predecessor_part(dx: DeploymentData, r: Run, ex: (EventRef, EventRef)) -> (x:
    DeviceId)
    requires
        input_bounds_ok(dx),
        is_event(dx.den(), r, ex.0),
        is_event(dx.den(), r, ex.1),
        ex.0.step == ex.1.step && ex.0.unit == ex.1.unit,
        event_of(dx.den(), r, ex.1).preds.contains(EventId(ex.0.local)),
        share_card(event_of(dx.den(), r, ex.0), event_of(dx.den(), r, ex.1)),
        preds_share(dx, r.invocations[ex.1.step as int].plan as int),
    ensures
        parts(dx.den(), r, ex.0).contains(x),
        parts(dx.den(), r, ex.1).contains(x),
{
    let (e1, e2) = ex;
    let q = r.invocations[e2.step as int].plan as int;
    let u = e2.unit as int;
    lemma_event_data(dx, r, e1);
    lemma_event_data(dx, r, e2);
    let ec = event_at(dx, q, u, e2.local as int);
    lemma_event_den(ec);
    reveal(EventData::den);
    let ps = event_of(dx.den(), r, e2).preds;
    let p = choose|p: int| 0 <= p < ps.len() && ps[p] == EventId(e1.local);
    assert(ps == ec.preds@.map_values(|w: u64| EventId(w as nat)));
    assert(ec.preds@[p] as nat == e1.local);
    lemma_meet_data(event_at(dx, q, u, e1.local as int), ec);
    lemma_preds_share_at(dx, q, u, e2.local as int, p);
    let x = choose|x: u64| #[trigger]
        runs_on(event_at(dx, q, u, e1.local as int), x) && runs_on(
            event_at(dx, q, u, e2.local as int),
            x,
        );
    lemma_runs_on_part(dx, r, e1, x);
    lemma_runs_on_part(dx, r, e2, x);
    DeviceId(x as nat)
}

/// Two plan-data events that share a device in the core's words `meet` in the plan's.
pub proof fn lemma_meet_data(ea: EventData, ec: EventData)
    requires
        share_card(ea.den(), ec.den()),
    ensures
        meet(ea, ec),
{
    reveal(share_card);
    lemma_event_den(ea);
    lemma_event_den(ec);
    let (a, c) = (ea.den(), ec.den());
    let xd = choose|xd: DeviceId|
        (launched_on(a, xd) && may_touch(c, xd)) || (launched_on(c, xd) && may_touch(a, xd));
    // Device `xd` names a launch of one of them, so it is a u64 device of the data.
    if launched_on(a, xd) && may_touch(c, xd) {
        let l = choose|l: int| 0 <= l < a.launches.len() && (#[trigger] a.launches[l]).device == xd;
        lemma_launch_den(ea.launches@[l]);
        let x = ea.launches@[l].device;
        lemma_runs_on_launch(ea, l);
        if launched_on(c, xd) {
            let l2 = choose|l2: int|
                0 <= l2 < c.launches.len() && (#[trigger] c.launches[l2]).device == xd;
            lemma_launch_den(ec.launches@[l2]);
            assert(ec.launches@[l2].device == x);
            lemma_runs_on_launch(ec, l2);
        } else {
            lemma_launch_den(ec.launches@[0]);
            assert(ec.launches@[0].peer == Some(x));
        }
        assert(runs_on(ea, x) && touches(ec, x));
        lemma_meet_intro(ea, ec, x);
    } else {
        let l = choose|l: int| 0 <= l < c.launches.len() && (#[trigger] c.launches[l]).device == xd;
        lemma_launch_den(ec.launches@[l]);
        let x = ec.launches@[l].device;
        lemma_runs_on_launch(ec, l);
        if launched_on(a, xd) {
            let l2 = choose|l2: int|
                0 <= l2 < a.launches.len() && (#[trigger] a.launches[l2]).device == xd;
            lemma_launch_den(ea.launches@[l2]);
            assert(ea.launches@[l2].device == x);
            lemma_runs_on_launch(ea, l2);
        } else {
            lemma_launch_den(ea.launches@[0]);
            assert(ea.launches@[0].peer == Some(x));
        }
        assert(runs_on(ec, x) && touches(ea, x));
        // The witness term `meet`'s trigger asks for.
        assert(runs_on(ec, x) && touches(ea, x));
        lemma_meet_intro(ea, ec, x);
    }
}

/// **A sync edge between two events that meet is one of `meet_cases`'s pairs**: the units are
/// ordered in the plan data (`lemma_plan_hb_data`), the events meet, and the plan passed
/// `check_meet_cases`.
pub proof fn lemma_sync_case(
    dx: DeploymentData,
    r: Run,
    xs: Seq<PlanRead>,
    ex: (EventRef, EventRef),
)
    requires
        input_bounds_ok(dx),
        plans_forward(dx.den()),
        is_event(dx.den(), r, ex.0),
        is_event(dx.den(), r, ex.1),
        ex.0.step == ex.1.step,
        dx.den().plans[r.invocations[ex.1.step as int].plan as int].sync.contains(
            (ex.0.unit, ex.1.unit),
        ),
        events_meet(
            dx.den().plans[r.invocations[ex.1.step as int].plan as int].frame,
            event_of(dx.den(), r, ex.0),
            event_of(dx.den(), r, ex.1),
        ),
        meet_cases(dx, r.invocations[ex.1.step as int].plan as int, xs),
    ensures
        ordered(
            dx.plans@[r.invocations[ex.1.step as int].plan as int].units@,
            ex.0.unit,
            ex.1.unit,
        ),
        meet_case(
            dx,
            r.invocations[ex.1.step as int].plan as int,
            xs,
            (ex.0.unit as int, ex.0.local as int),
            (ex.1.unit as int, ex.1.local as int),
        ),
{
    let (e1, e2) = ex;
    let q = r.invocations[e2.step as int].plan as int;
    let (u1, j1, u2, j2) = (e1.unit as int, e1.local as int, e2.unit as int, e2.local as int);
    lemma_event_data(dx, r, e1);
    lemma_event_data(dx, r, e2);
    reveal(plans_forward);
    assert(u1 < u2);
    lemma_bounds_unit(dx, q, u2);
    lemma_plan_hb_data(dx, q, u1, j1, u2, j2);
    assert(ordered(dx.plans@[q].units@, u1 as nat, u2 as nat));
    lemma_meet_shares_card(
        dx.den().plans[q].frame,
        event_of(dx.den(), r, e1),
        event_of(dx.den(), r, e2),
    );
    lemma_meet_data(event_at(dx, q, u1, j1), event_at(dx, q, u2, j2));
    lemma_meet_cases_at(dx, q, xs, (u1, j1), (u2, j2));
}

/// The id of each of the sides' devices is no host of the deployment, and the id of each of their
/// hosts is one.
// verus-lint: allow(no-new-open-spec): opaque: the session's owners against the device table; a proof reveals it
#[verifier::opaque]
pub open spec fn owners_match<B: Backend>(d: Deployment, s: Sides<B>) -> bool {
    &&& forall|i: int|
        0 <= i < s.devices().len() ==> !is_host(
            d.devices,
            (#[trigger] s.devices()[i]).view().device,
        )
    &&& forall|j: int|
        0 <= j < s.hosts().len() ==> is_host(d.devices, (#[trigger] s.hosts()[j]).host())
}

/// In every record, an item is host work exactly when it is on a host, and all host work is on one
/// host (`works_fit`).
// verus-lint: allow(no-new-open-spec): opaque: each record's works_fit, as the cases read it; a proof reveals it
#[verifier::opaque]
pub open spec fn recs_owners_fit<'a>(recs: Seq<InvocationSubmission<'a>>) -> bool {
    &&& forall|q: int, i: int|
        0 <= q < recs.len() && 0 <= i < recs[q].ws.len() ==> ((
        #[trigger] recs[q].ws[i]).work is Host <==> recs[q].ws[i].owner is Host)
    &&& forall|q: int, i1: int, i2: int|
        0 <= q < recs.len() && 0 <= i1 < recs[q].ws.len() && 0 <= i2 < recs[q].ws.len() && (
        #[trigger] recs[q].ws[i1]).work is Host && (#[trigger] recs[q].ws[i2]).work is Host
            ==> recs[q].ws[i1].owner == recs[q].ws[i2].owner
}

/// `owner` is a host of the sides exactly when its id is a host's.
proof fn lemma_owner_kind<B: Backend>(d: Deployment, s: Sides<B>, owner: LogOwner)
    requires
        owners_match(d, s),
        owner_in(s, owner),
    ensures
        owner is Host <==> is_host(d.devices, owner_id(s, owner)),
{
    reveal(owners_match);
    match owner {
        LogOwner::Device(i) => assert(!is_host(d.devices, s.devices()[i as int].view().device)),
        LogOwner::Host(j) => assert(is_host(d.devices, s.hosts()[j as int].host())),
    }
}

/// An item on a host is host work (`recs_owners_fit`).
proof fn lemma_host_work<'a>(recs: Seq<InvocationSubmission<'a>>, q: int, i: int)
    requires
        recs_owners_fit(recs),
        0 <= q < recs.len(),
        0 <= i < recs[q].ws.len(),
        recs[q].ws[i].owner is Host,
    ensures
        recs[q].ws[i].work is Host,
{
    reveal(recs_owners_fit);
}

/// The fill chain at two items of record `q`: the list's facts give its premises about the filling
/// host and the held sets.
proof fn lemma_fill_at<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    q: int,
    ix: (int, int),
    r: Run,
)
    requires
        s.inv() && submissions_logged(s, recs),
        submissions_held(s, recs),
        held_nonempty(recs),
        host_ops(s),
        recs_in_order(recs),
        recs_owners_fit(recs),
        0 <= q < recs.len(),
        0 <= ix.0 < ix.1 < recs[q].placed.len(),
        recs[q].ws[ix.0].work is Host,
        recs[q].ws[ix.1].owner is Device,
        entry_waits(log_of(s, recs[q].ws[ix.1].owner)[recs[q].placed[ix.1].1 as int]) == waits_of(
            s.sid(),
            recs[q].held[ix.1].0,
            recs[q].held[ix.1].1,
        ),
        s.logs_are(r.logs),
        logs_in_order(r),
        waits_name_earlier(r),
    ensures
        parts_joined(
            r,
            occurrence(recs[q].k, recs[q].ws[ix.0]),
            occurrence(recs[q].k, recs[q].ws[ix.1]),
        ),
{
    lemma_submission_held(s, recs, q);
    lemma_submission_logged(s, recs, q, ix.0);
    let owner = recs[q].ws[ix.0].owner;
    assert forall|j: int|
        0 <= j < recs[q].placed.len() && (
        #[trigger] recs[q].ws[j]).work is Host implies recs[q].ws[j].owner == owner by {
        reveal(recs_owners_fit);
    }
    assert forall|n: int| 0 <= n < log_of(s, owner).len() implies (#[trigger] log_of(
        s,
        owner,
    )[n]) is Op || log_of(s, owner)[n] is Saw by {
        reveal(host_ops);
        reveal(recs_owners_fit);
    }
    assert(sets_named(recs[q].held[ix.1].1)) by {
        reveal(held_nonempty);
    }
    assert(owner is Host) by {
        reveal(recs_owners_fit);
    }
    reveal(recs_in_order);
    lemma_listed_fill_chain(s, recs, q, ix, r);
}

/// **Case 2, in the run's terms**: a host unit `e1` on host `h`, then a GPU copy `e2` whose peer is
/// `h`, of one record, `e2` fully logged: a part path of waits joins them (the copy's entry holds
/// the host's latest `Done` at or after the unit's).
pub proof fn lemma_fill_edge<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
    dr: (Deployment, Run),
    dxs: (DeploymentData, spec_fn(int) -> Seq<PlanRead>),
    ex: (EventRef, EventRef, u64),
)
    requires
        s.inv() && entries_placed(k, s, recs, reads),
        submissions_logged(s, recs),
        submissions_numbered(recs),
        submissions_held(s, recs),
        held_nonempty(recs),
        host_ops(s),
        recs_in_order(recs),
        recs_owners_fit(recs),
        owners_match(dr.0, s),
        s.logs_are(dr.1.logs),
        logs_in_order(dr.1),
        waits_name_earlier(dr.1),
        works_cover_all(dr.0, dr.1, s, recs, dxs.1),
        !read_of(dxs.1(dr.1.invocations[ex.0.step as int].plan as int), ex.0.unit as int),
        !read_of(dxs.1(dr.1.invocations[ex.1.step as int].plan as int), ex.1.unit as int),
        input_bounds_ok(dxs.0),
        dr.0 == dxs.0.den(),
        ex.0.step == ex.1.step,
        ex.1.step < recs.len(),
        is_event(dr.0, dr.1, ex.0),
        is_event(dr.0, dr.1, ex.1),
        ref_lt(ex.0, ex.1),
        fully_logged(dr.0, dr.1, ex.1),
        host_only(
            dxs.0,
            event_at(
                dxs.0,
                dr.1.invocations[ex.1.step as int].plan as int,
                ex.0.unit as int,
                ex.0.local as int,
            ),
            ex.2,
        ),
        gpu_copy(
            dxs.0,
            event_at(
                dxs.0,
                dr.1.invocations[ex.1.step as int].plan as int,
                ex.1.unit as int,
                ex.1.local as int,
            ),
            ex.2,
        ),
    ensures
        parts_joined(dr.1, ex.0, ex.1),
{
    let (d, r) = dr;
    let dx = dxs.0;
    let (e1, e2, h) = ex;
    let q = e1.step as int;
    let p = r.invocations[e2.step as int].plan as int;
    let ea = event_at(dxs.0, p, e1.unit as int, e1.local as int);
    let ec = event_at(dxs.0, p, e2.unit as int, e2.local as int);
    reveal(fully_logged);
    reveal(works_cover_all);
    reveal(recs_in_order);
    reveal(submissions_numbered);
    lemma_submission_held(s, recs, q);
    assert(recs[q].k == q);
    // The host unit's item: its id is host `h`'s, so it is on a host, so it is host work.
    lemma_host_only_first(dxs.0, ea, h);
    lemma_runs_on_launch(ea, 0);
    assert(ea.launches@[0].device == h);
    assert(runs_on(ea, h));
    lemma_runs_on_part(dxs.0, r, e1, h);
    assert(is_host(d.devices, DeviceId(h as nat)));
    let i1 = choose|i: int|
        0 <= i < recs[q].ws.len() && #[trigger] occurrence(e1.step, recs[q].ws[i]) == e1
            && owner_in(s, recs[q].ws[i].owner) && owner_id(s, recs[q].ws[i].owner) == DeviceId(
            h as nat,
        );
    let owner1 = recs[q].ws[i1].owner;
    lemma_owner_kind(d, s, owner1);
    lemma_host_work(recs, q, i1);
    // The copy's entry: its device `g` is no host, so it is on a device; the list placed it.
    let g = ec.launches@[0].device;
    lemma_runs_on_launch(ec, 0);
    assert(runs_on(ec, g));
    lemma_runs_on_part(dxs.0, r, e2, g);
    assert(!is_host(d.devices, DeviceId(g as nat)));
    let n2 = choose|n: int| #[trigger] logged(r.logs, DeviceId(g as nat), n, e2);
    let i0 = choose|i: int|
        0 <= i < recs[q].ws.len() && #[trigger] occurrence(e2.step, recs[q].ws[i]) == e2
            && owner_in(s, recs[q].ws[i].owner) && owner_id(s, recs[q].ws[i].owner) == DeviceId(
            g as nat,
        );
    let owner2 = recs[q].ws[i0].owner;
    lemma_owner_kind(d, s, owner2);
    assert(owner2 is Device);
    lemma_owner_log_at(s, owner2, r.logs);
    let at = (owner2, n2, e2);
    lemma_holder(k, s, recs, reads, r, at);
    let (r2, i2) = choose|r2: int, i2: int| #[trigger] holder(s, recs, at, (r2, i2));
    assert(recs[r2].k == r2);
    assert(r2 == q);
    // In order: the unit's item comes before the copy's.
    if i2 <= i1 {
        assert(occurrence(recs[q].k, recs[q].ws[i1]) != occurrence(recs[q].k, recs[q].ws[i2]));
        assert(ref_lt(e2, e1) || e2 == e1);
    }
    assert(i1 < i2);
    lemma_fill_at(s, recs, q, (i1, i2), r);
}

/// **Case 1 into a host read**: two occurrences of one record with a common part `x`, the first
/// earlier, the second a host read of `reads` and fully logged: a part path of waits joins them.
/// The read's record placed all its events (`read_listed`), so the first is in `x`'s log too, and
/// earlier there (`logs_in_order`).
pub proof fn lemma_same_owner_read<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
    dr: (Deployment, Run),
    ex: (EventRef, EventRef, DeviceId),
    q2: int,
    xs: spec_fn(int) -> Seq<PlanRead>,
)
    requires
        reads_named(s, recs, reads),
        submissions_logged(s, recs),
        submissions_numbered(recs),
        s.logs_are(dr.1.logs),
        logs_in_order(dr.1) && records_on_one(dr.1),
        works_cover_all(dr.0, dr.1, s, recs, xs),
        !read_of(xs(dr.1.invocations[ex.0.step as int].plan as int), ex.0.unit as int),
        ex.0.step == ex.1.step,
        is_event(dr.0, dr.1, ex.0),
        ref_lt(ex.0, ex.1) && plan_ordered(dr.0, dr.1, ex.0, ex.1) && graphs_keep_plan(dr.0, dr.1),
        parts(dr.0, dr.1, ex.0).contains(ex.2),
        parts(dr.0, dr.1, ex.1).contains(ex.2),
        fully_logged(dr.0, dr.1, ex.1),
        0 <= q2 < reads.len(),
        reads[q2].at == ex.1,
    ensures
        parts_joined(dr.1, ex.0, ex.1),
{
    let (d, r) = dr;
    let (e1, e2, x) = ex;
    reveal(fully_logged);
    reveal(works_cover_all);
    reveal(submissions_numbered);
    lemma_reads_named_at(s, recs, reads, q2);
    let pi = lemma_read_listed_terms(s, recs, reads[q2]);
    let q = pi.0;
    assert(recs[q].k == q && q == e2.step);
    let n2 = choose|n: int| #[trigger] logged(r.logs, x, n, e2);
    let i1 = choose|i: int|
        0 <= i < recs[q].ws.len() && #[trigger] occurrence(e1.step, recs[q].ws[i]) == e1
            && owner_in(s, recs[q].ws[i].owner) && owner_id(s, recs[q].ws[i].owner) == x;
    let owner1 = recs[q].ws[i1].owner;
    lemma_submission_logged(s, recs, q, i1);
    lemma_owner_log_at(s, owner1, r.logs);
    let p1 = recs[q].placed[i1].1 as int;
    assert(logged(r.logs, x, p1, e1));
    lemma_record_queue(r, x, (p1, n2), (e1, e2));
    lemma_edge_chain(d, r, x, (p1, n2), e1, e2);
}

/// The plan's third case between two plan-data events: a readback `ea` on a GPU with host `h` as
/// its peer, then a host read `ec` on `h` that reads what `ea` writes, in a unit listed as a read
/// that names `ea`'s unit in its waits.
// verus-lint: allow(no-new-open-spec): meet_case's third disjunct, one host named
pub open spec fn read_case(
    dx: DeploymentData,
    p: int,
    xs: Seq<PlanRead>,
    ua: (int, int),
    wc: (int, int),
    h: u64,
) -> bool {
    let ea = event_at(dx, p, ua.0, ua.1);
    let ec = event_at(dx, p, wc.0, wc.1);
    gpu_copy(dx, ea, h) && host_only(dx, ec, h) && writes_read(ea, ec) && read_of(xs, wc.0)
        && names(dx.plans@[p].units@, wc.0, ua.0)
}

/// A logged occurrence of a unit listed as a read of an exit fact is a host read of `reads`.
// verus-lint: allow(no-new-open-spec): opaque: the session's reads against the plan; a proof reveals it
#[verifier::opaque]
pub open spec fn read_units_listed(
    dx: DeploymentData,
    r: Run,
    reads: Seq<LoggedHostRead>,
    xs: spec_fn(int) -> Seq<PlanRead>,
) -> bool {
    forall|e: EventRef, x: DeviceId, n: int|
        is_event(dx.den(), r, e) && read_of(
            xs(r.invocations[e.step as int].plan as int),
            e.unit as int,
        ) && #[trigger] logged(r.logs, x, n, e) ==> exists|q: int|
            0 <= q < reads.len() && (#[trigger] reads[q]).at == e
}

/// **The host reads wait on the plan's readbacks**: the readback that a host read waits on is every
/// readback of the plan's third case into it. So it asks that the plan has one readback for the
/// read, and that the session gave the read that one's outbox.
// verus-lint: allow(no-new-open-spec): opaque: the session's reads against the plan; a proof reveals it
#[verifier::opaque]
pub open spec fn reads_wait_named(
    dx: DeploymentData,
    r: Run,
    reads: Seq<LoggedHostRead>,
    xs: spec_fn(int) -> Seq<PlanRead>,
) -> bool {
    forall|q: int, e1: EventRef, h: u64|
        0 <= q < reads.len() && is_event(dx.den(), r, e1) && e1.step == reads[q].at.step
            && #[trigger] read_case(
            dx,
            r.invocations[e1.step as int].plan as int,
            xs(r.invocations[e1.step as int].plan as int),
            (e1.unit as int, e1.local as int),
            (reads[q].at.unit as int, reads[q].at.local as int),
            h,
        ) ==> (#[trigger] reads[q]).rb.0 == e1
}

/// **Case 3, in the run's terms**: a readback `e1`, then the host read `e2` of the plan's third
/// case, `e2` fully logged: the read's entry waits on the readback's observation, one wait.
pub proof fn lemma_read_edge<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
    dr: (Deployment, Run),
    dx: (DeploymentData, spec_fn(int) -> Seq<PlanRead>),
    ex: (EventRef, EventRef, u64),
)
    requires
        reads_named(s, recs, reads),
        host_reads_logged(s, reads),
        read_units_listed(dx.0, dr.1, reads, dx.1),
        reads_wait_named(dx.0, dr.1, reads, dx.1),
        s.logs_are(dr.1.logs),
        logs_in_order(dr.1),
        waits_name_earlier(dr.1),
        input_bounds_ok(dx.0),
        dr.0 == dx.0.den(),
        ex.0.step == ex.1.step,
        is_event(dr.0, dr.1, ex.0),
        is_event(dr.0, dr.1, ex.1),
        fully_logged(dr.0, dr.1, ex.1),
        read_case(
            dx.0,
            dr.1.invocations[ex.1.step as int].plan as int,
            dx.1(dr.1.invocations[ex.1.step as int].plan as int),
            (ex.0.unit as int, ex.0.local as int),
            (ex.1.unit as int, ex.1.local as int),
            ex.2,
        ),
    ensures
        parts_joined(dr.1, ex.0, ex.1),
{
    let (d, r) = dr;
    let (e1, e2, h) = ex;
    let p = r.invocations[e2.step as int].plan as int;
    let ec = event_at(dx.0, p, e2.unit as int, e2.local as int);
    reveal(fully_logged);
    reveal(read_units_listed);
    reveal(reads_wait_named);
    reveal(host_reads_logged);
    lemma_host_only_first(dx.0, ec, h);
    lemma_runs_on_launch(ec, 0);
    assert(ec.launches@[0].device == h);
    assert(runs_on(ec, h));
    lemma_runs_on_part(dx.0, r, e2, h);
    let n2 = choose|n: int| #[trigger] logged(r.logs, DeviceId(h as nat), n, e2);
    let q2 = choose|q: int| 0 <= q < reads.len() && (#[trigger] reads[q]).at == e2;
    let x = reads[q2];
    assert(x.rb.0 == e1);
    lemma_reads_named_at(s, recs, reads, q2);
    let _pi = lemma_read_listed_terms(s, recs, x);
    assert(s.hosts()[x.j as int].log()[x.n as int]->Op_at == e2);
    lemma_host_read_chain(s, x.j, x.n as int, (e1, x.rb.1), r);
}

/// Occurrence `e` logged at place `n` of device `x`'s log: it is an item of its record, which is
/// listed, or it is a host read of `reads`, on a host of id `x`.
pub proof fn lemma_entry_listed<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
    r: Run,
    at: (DeviceId, int, EventRef),
)
    requires
        s.inv(),
        entries_placed(k, s, recs, reads),
        submissions_logged(s, recs),
        submissions_held(s, recs),
        submissions_numbered(recs),
        recs_in_order(recs),
        s.logs_are(r.logs),
        logs_in_order(r),
        logged(r.logs, at.0, at.1, at.2),
    ensures
        (at.2.step < recs.len() && exists|i: int|
            0 <= i < recs[at.2.step as int].ws.len() && #[trigger] occurrence(
                at.2.step,
                recs[at.2.step as int].ws[i],
            ) == at.2) || exists|q: int|
            0 <= q < reads.len() && (#[trigger] reads[q]).at == at.2
                && s.hosts()[reads[q].j as int].host() == at.0,
{
    let (x, n, e) = at;
    let owner = lemma_owner_named(s, r.logs, x);
    let at2 = (owner, n, e);
    lemma_holder(k, s, recs, reads, r, at2);
    if exists|r2: int, i2: int| #[trigger] holder(s, recs, at2, (r2, i2)) {
        let (r2, i2) = choose|r2: int, i2: int| #[trigger] holder(s, recs, at2, (r2, i2));
        reveal(submissions_numbered);
        assert(recs[r2].k == r2);
        assert(occurrence(e.step, recs[e.step as int].ws[i2]) == e);
    }
}

/// The device or host whose log is the run's log at `x`.
pub(super) proof fn lemma_owner_named<B: Backend>(
    s: Sides<B>,
    logs: IMap<DeviceId, SubmitLog>,
    x: DeviceId,
) -> (owner: LogOwner)
    requires
        s.inv() && s.logs_are(logs),
        logs.contains_key(x),
    ensures
        owner_in(s, owner) && owner_id(s, owner) == x && logs[x] == log_of(s, owner),
{
    s.lemma_owners_fit();
    reveal(Sides::logs_are);
    let owner = if exists|i: int|
        0 <= i < s.devices().len() && #[trigger] s.devices()[i].view().device == x {
        let i = choose|i: int|
            0 <= i < s.devices().len() && #[trigger] s.devices()[i].view().device == x;
        LogOwner::Device(i as usize)
    } else {
        let j = choose|j: int| 0 <= j < s.hosts().len() && #[trigger] s.hosts()[j].host() == x;
        LogOwner::Host(j as usize)
    };
    assert(owner_in(s, owner) && owner_id(s, owner) == x);
    lemma_owner_log_at(s, owner, logs);
    owner
}

/// The queue of an entry of a GPU's log is that of the item which the list has for it.
proof fn lemma_entry_queue<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    r: Run,
    at: (LogOwner, int, EventRef),
) -> (i: int)
    requires
        s.inv() && listed(k, s, l, d),
        s.logs_are(r.logs),
        at.0 is Device && owner_in(s, at.0),
        0 <= at.1 < log_of(s, at.0).len(),
        entry_has(log_of(s, at.0)[at.1], at.2),
    ensures
        at.2.step < l.0.len() && 0 <= i < l.0[at.2.step as int].ws.len(),
        l.0[at.2.step as int].ws[i].owner == at.0,
        entry_stream(log_of(s, at.0)[at.1]) == Some(
            queue_of(s.uses_copy_stream(), l.0[at.2.step as int].ws[i].work),
        ),
{
    lemma_listed_entries(k, s, l, d);
    lemma_listed_logged(k, s, l, d);
    assert(submissions_held(s, l.0)) by {
        reveal(listed);
    }
    assert(recs_in_order(l.0)) by {
        reveal(recs_in_order);
    }
    lemma_sides_in_order(&s, r);
    lemma_holder(k, s, l.0, l.1, r, at);
    let (q, i) = choose|q: int, i: int| #[trigger] holder(s, l.0, at, (q, i));
    assert(l.0[q].k == q) by {
        reveal(submissions_numbered);
    }
    i
}

/// **The item that an entry of a GPU's log belongs to**: it is an item of its record on that GPU.
/// The entry is on the queue of the session's copies exactly where the item is a copy of a host
/// cache slot, else on the steps' queue.
pub proof fn lemma_gpu_entry_item<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    r: Run,
    at: (DeviceId, int, EventRef),
) -> (i: int)
    requires
        s.inv() && listed(k, s, l, d),
        s.logs_are(r.logs),
        forall|j: int|
            0 <= j < s.hosts().len() ==> is_host(d.devices, (#[trigger] s.hosts()[j]).host()),
        !is_host(d.devices, at.0) && logged(r.logs, at.0, at.1, at.2),
    ensures
        at.2.step < l.0.len() && 0 <= i < l.0[at.2.step as int].ws.len(),
        l.0[at.2.step as int].ws[i].owner is Device,
        entry_stream(r.logs[at.0][at.1]) == Some(
            if l.0[at.2.step as int].ws[i].work is Keep
                || l.0[at.2.step as int].ws[i].work is RestoreCopy {
                copies_queue(s.uses_copy_stream())
            } else {
                STEPS as nat
            },
        ),
{
    let (dev, n, e) = at;
    let owner = lemma_owner_named(s, r.logs, dev);
    if owner is Host {
        assert(is_host(d.devices, s.hosts()[owner->Host_0 as int].host()));
    }
    let i = lemma_entry_queue(k, s, l, d, r, (owner, n, e));
    assert(is_host_cache_copy(l.0[e.step as int].ws[i].work) == (
    l.0[e.step as int].ws[i].work is Keep || l.0[e.step as int].ws[i].work is RestoreCopy));
    i
}

/// **No record is on both queues of a GPU** (`records_on_one`), from the session's list: an entry
/// is on the queue of its item, and a record's items on a GPU are all copies or none is
/// (`one_queue_each`). A host has one queue.
pub proof fn lemma_records_on_one<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    r: Run,
)
    requires
        s.inv() && listed(k, s, l, d),
        s.logs_are(r.logs),
        forall|q: int| 0 <= q < l.0.len() ==> one_queue_each((#[trigger] l.0[q]).ws),
    ensures
        records_on_one(r),
{
    reveal(records_on_one);
    assert forall|dev: DeviceId, n1: int, n2: int, e1: EventRef, e2: EventRef| #[trigger]
        logged(r.logs, dev, n1, e1) && #[trigger] logged(r.logs, dev, n2, e2) && e1.step
            == e2.step implies entry_stream(r.logs[dev][n1]) == entry_stream(r.logs[dev][n2]) by {
        let owner = lemma_owner_named(s, r.logs, dev);
        if owner is Host {
            s.lemma_logs_kept();
            reveal(coral_spec::execution::run::entry_has);
            let log = s.hosts()[owner->Host_0 as int].log();
            assert(log[n1] is Op || log[n1] is Saw);
            assert(log[n2] is Op || log[n2] is Saw);
            s.lemma_host_queue(owner->Host_0 as int, n1);
            s.lemma_host_queue(owner->Host_0 as int, n2);
        } else {
            let i1 = lemma_entry_queue(k, s, l, d, r, (owner, n1, e1));
            let i2 = lemma_entry_queue(k, s, l, d, r, (owner, n2, e2));
            lemma_one_queue_at(s.uses_copy_stream(), l.0[e1.step as int].ws, i1, i2);
        }
    }
}

/// The facts that the assembly reads: the session's list against the logs, the devices and hosts
/// against the device table, that every entry of a host is an `Op` or a `Saw`, the plans' checks at
/// open, and the host reads against the plan.
// verus-lint: allow(no-new-open-spec): opaque: the assembly's premises in one name; a proof reveals it
#[verifier::opaque]
pub open spec fn edges_ctx<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    dr: (Deployment, Run),
    dx: (DeploymentData, spec_fn(int) -> Seq<PlanRead>),
) -> bool {
    let (recs, reads) = l;
    let (d, r) = dr;
    &&& s.inv() && entries_placed(k, s, recs, reads) && reads_named(s, recs, reads)
        && host_reads_logged(s, reads)
    &&& submissions_logged(s, recs) && submissions_numbered(recs) && submissions_held(s, recs)
        && held_nonempty(recs)
    &&& host_ops(s) && recs_in_order(recs) && recs_owners_fit(recs) && owners_match(d, s)
        && works_cover_all(d, r, s, recs, dx.1)
    &&& s.logs_are(r.logs) && logs_in_order(r) && waits_name_earlier(r) && graphs_keep_plan(d, r)
    &&& input_bounds_ok(dx.0) && d == dx.0.den() && plans_forward(d) && plans_have_contracts(d)
    &&& forall|q: int|
        #![trigger dx.0.plans@[q]]
        0 <= q < dx.0.plans@.len() ==> meet_cases(dx.0, q, dx.1(q)) && preds_share(dx.0, q)
    &&& read_units_listed(dx.0, r, reads, dx.1) && reads_wait_named(dx.0, r, reads, dx.1)
        && reads_own_owner(dx.0, dx.1)
}

/// A unit with two events, or with an event on a device or host where another unit has one, is no
/// host read of an exit fact (`reads_own_owner`).
proof fn lemma_not_read(
    dx: (DeploymentData, spec_fn(int) -> Seq<PlanRead>),
    p: int,
    ua: (int, int),
    other: Option<(int, int, u64)>,
)
    requires
        reads_own_owner(dx.0, dx.1),
        0 <= p < dx.0.plans@.len(),
        0 <= ua.0 < dx.0.plans@[p].units@.len(),
        0 <= ua.1 < events_in(dx.0, p, ua.0),
        match other {
            None => events_in(dx.0, p, ua.0) > 1,
            Some(wcx) => 0 <= wcx.0 < dx.0.plans@[p].units@.len() && wcx.0 != ua.0 && 0 <= wcx.1
                < events_in(dx.0, p, wcx.0) && runs_on(event_at(dx.0, p, ua.0, ua.1), wcx.2)
                && runs_on(event_at(dx.0, p, wcx.0, wcx.1), wcx.2),
        },
    ensures
        !read_of(dx.1(p), ua.0),
{
    reveal(reads_own_owner);
    if read_of(dx.1(p), ua.0) {
        assert(dx.0.plans@[p] == dx.0.plans@[p]);
        if let Some(wcx) = other {
            let (w, c, x) = wcx;
            assert(ua.1 == 0);
            let h = choose|h: u64| #[trigger]
                host_only(dx.0, event_at(dx.0, p, ua.0, 0), h) && forall|w2: int, c2: int|
                    #![trigger runs_on(event_at(dx.0, p, w2, c2), h)]
                    0 <= w2 < dx.0.plans@[p].units@.len() && w2 != ua.0 && 0 <= c2 < events_in(
                        dx.0,
                        p,
                        w2,
                    ) ==> !runs_on(event_at(dx.0, p, w2, c2), h);
            let l = lemma_launch_of(event_at(dx.0, p, ua.0, 0), x);
            lemma_host_only_first(dx.0, event_at(dx.0, p, ua.0, 0), h);
            lemma_host_only_all(dx.0, event_at(dx.0, p, ua.0, 0), h, l);
            assert(x == h);
            assert(!runs_on(event_at(dx.0, p, w, c), h));
        }
    }
}

/// A GPU copy is no host read of an exit fact: a read's one event is on hosts only
/// (`reads_own_owner`).
proof fn lemma_copy_not_read(
    dx: (DeploymentData, spec_fn(int) -> Seq<PlanRead>),
    p: int,
    wc: (int, int),
    h: u64,
)
    requires
        reads_own_owner(dx.0, dx.1),
        0 <= p < dx.0.plans@.len(),
        0 <= wc.0 < dx.0.plans@[p].units@.len(),
        0 <= wc.1 < events_in(dx.0, p, wc.0),
        gpu_copy(dx.0, event_at(dx.0, p, wc.0, wc.1), h),
    ensures
        !read_of(dx.1(p), wc.0),
{
    reveal(reads_own_owner);
    if read_of(dx.1(p), wc.0) {
        assert(dx.0.plans@[p] == dx.0.plans@[p]);
        assert(wc.1 == 0);
        let h2 = choose|h2: u64| #[trigger] host_only(dx.0, event_at(dx.0, p, wc.0, 0), h2);
        lemma_host_only_first(dx.0, event_at(dx.0, p, wc.0, 0), h2);
    }
}

/// One edge of the plan into a fully logged occurrence whose two occurrences share a part `x`: case
/// 1 (into an entry the list placed, or into a host read).
proof fn lemma_shared_part_edge<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    dr: (Deployment, Run),
    dx: (DeploymentData, spec_fn(int) -> Seq<PlanRead>),
    ex: (EventRef, EventRef, DeviceId),
)
    requires
        edges_ctx(k, s, l, dr, dx) && records_on_one(dr.1),
        ex.0.step == ex.1.step,
        is_event(dr.0, dr.1, ex.0),
        ref_lt(ex.0, ex.1) && plan_ordered(dr.0, dr.1, ex.0, ex.1),
        parts(dr.0, dr.1, ex.0).contains(ex.2),
        parts(dr.0, dr.1, ex.1).contains(ex.2),
        fully_logged(dr.0, dr.1, ex.1),
        !read_of(dx.1(dr.1.invocations[ex.0.step as int].plan as int), ex.0.unit as int),
    ensures
        parts_joined(dr.1, ex.0, ex.1),
{
    let (recs, reads) = l;
    let (d, r) = dr;
    let (e1, e2, x) = ex;
    reveal(edges_ctx);
    reveal(fully_logged);
    let n2 = choose|n: int| #[trigger] logged(r.logs, x, n, e2);
    lemma_entry_listed(k, s, recs, reads, r, (x, n2, e2));
    if exists|q: int| 0 <= q < reads.len() && (#[trigger] reads[q]).at == e2 {
        let q = choose|q: int| 0 <= q < reads.len() && (#[trigger] reads[q]).at == e2;
        lemma_same_owner_read(s, recs, reads, dr, ex, q, dx.1);
    } else {
        lemma_same_owner_edge(k, s, recs, reads, dr, ex, dx.1);
    }
}

/// **One plan edge into a fully logged occurrence is joined by a part path of waits**: a
/// predecessor edge or a sync edge's first case is a shared part; the second is a fill, then its
/// copy; the third a readback, then its host read.
proof fn lemma_edge_logged<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    dr: (Deployment, Run),
    dx: (DeploymentData, spec_fn(int) -> Seq<PlanRead>),
    ex: (EventRef, EventRef),
)
    requires
        edges_ctx(k, s, l, dr, dx) && records_on_one(dr.1),
        plan_edge(dr.0, dr.1, ex.0, ex.1),
        fully_logged(dr.0, dr.1, ex.1),
    ensures
        parts_joined(dr.1, ex.0, ex.1),
{
    let (recs, reads) = l;
    let (d, r) = dr;
    let (e1, e2) = ex;
    reveal(edges_ctx);
    lemma_plan_edge_forward(d, r, e1, e2);
    lemma_edge_planned(d, r, e1, e2);
    lemma_event_data(dx.0, r, e1);
    lemma_event_data(dx.0, r, e2);
    let p = r.invocations[e2.step as int].plan as int;
    assert(dx.0.plans@[p] == dx.0.plans@[p]);
    assert(meet_cases(dx.0, p, dx.1(p)) && preds_share(dx.0, p));
    lemma_meet_shares_card(d.plans[p].frame, event_of(d, r, e1), event_of(d, r, e2));
    if e1.unit == e2.unit && event_of(d, r, e2).preds.contains(EventId(e1.local)) {
        let x = lemma_predecessor_part(dx.0, r, (e1, e2));
        lemma_not_read(dx, p, (e1.unit as int, e1.local as int), None);
        lemma_shared_part_edge(k, s, l, dr, dx, (e1, e2, x));
    } else {
        lemma_sync_case(dx.0, r, dx.1(p), (e1, e2));
        let (ua, wc) = ((e1.unit as int, e1.local as int), (e2.unit as int, e2.local as int));
        lemma_meet_case_kinds(dx.0, p, dx.1(p), ua, wc);
        let (ea, ec) = (event_at(dx.0, p, ua.0, ua.1), event_at(dx.0, p, wc.0, wc.1));
        if exists|x: u64| #[trigger] runs_on(ea, x) && runs_on(ec, x) {
            let x = choose|x: u64| #[trigger] runs_on(ea, x) && runs_on(ec, x);
            lemma_runs_on_part(dx.0, r, e1, x);
            lemma_runs_on_part(dx.0, r, e2, x);
            lemma_not_read(
                dx,
                p,
                (e1.unit as int, e1.local as int),
                Some((e2.unit as int, e2.local as int, x)),
            );
            lemma_shared_part_edge(k, s, l, dr, dx, (e1, e2, DeviceId(x as nat)));
        } else if exists|h: u64| #[trigger]
            host_only(dx.0, ea, h) && !read_of(dx.1(p), ua.0) && gpu_copy(dx.0, ec, h) {
            let h = choose|h: u64| #[trigger]
                host_only(dx.0, ea, h) && !read_of(dx.1(p), ua.0) && gpu_copy(dx.0, ec, h);
            // The copy is listed: its entry is on its GPU, no host.
            let g = ec.launches@[0].device;
            lemma_runs_on_launch(ec, 0);
            assert(runs_on(ec, g));
            lemma_runs_on_part(dx.0, r, e2, g);
            reveal(fully_logged);
            let n2 = choose|n: int| #[trigger] logged(r.logs, DeviceId(g as nat), n, e2);
            lemma_entry_listed(k, s, recs, reads, r, (DeviceId(g as nat), n2, e2));
            if exists|q: int|
                0 <= q < reads.len() && (#[trigger] reads[q]).at == e2
                    && s.hosts()[reads[q].j as int].host() == DeviceId(g as nat) {
                let q = choose|q: int|
                    0 <= q < reads.len() && (#[trigger] reads[q]).at == e2
                        && s.hosts()[reads[q].j as int].host() == DeviceId(g as nat);
                reveal(owners_match);
                reveal(host_reads_logged);
                assert(is_host(d.devices, s.hosts()[reads[q].j as int].host()));
            }
            lemma_copy_not_read(dx, p, (e2.unit as int, e2.local as int), h);
            lemma_fill_edge(k, s, recs, reads, dr, dx, (e1, e2, h));
        } else {
            let h = choose|h: u64| #[trigger]
                gpu_copy(dx.0, ea, h) && host_only(dx.0, ec, h) && writes_read(ea, ec) && read_of(
                    dx.1(p),
                    wc.0,
                ) && names(dx.0.plans@[p].units@, wc.0, ua.0);
            assert(read_case(dx.0, p, dx.1(p), ua, wc, h));
            lemma_read_edge(s, recs, reads, dr, dx, (e1, e2, h));
        }
    }
}

/// **Row 31 from the session's list**: every plan edge into an occurrence all of whose parts are
/// logged is joined by a part path of waits (`plan_edges_joined`; `lemma_joined_edges_logged` gives
/// the core's `plan_edges_logged`).
pub proof fn lemma_plan_edges_joined<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    dr: (Deployment, Run),
    dx: (DeploymentData, spec_fn(int) -> Seq<PlanRead>),
)
    requires
        edges_ctx(k, s, l, dr, dx) && records_on_one(dr.1),
    ensures
        plan_edges_joined(dr.0, dr.1),
{
    reveal(plan_edges_joined);
    assert forall|e1: EventRef, e2: EventRef| #[trigger]
        plan_edge(dr.0, dr.1, e1, e2) && fully_logged(dr.0, dr.1, e2) implies parts_joined(
        dr.1,
        e1,
        e2,
    ) by {
        lemma_edge_logged(k, s, l, dr, dx, (e1, e2));
    }
}

} // verus!
