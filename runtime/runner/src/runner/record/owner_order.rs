//! **One owner's entries are in record order**: two events of one record on one owner are placed in
//! order, the earlier one's entry at or before the later one's. The plan's order between two events
//! that both run on one owner then comes from that owner's log alone
//! (`lemma_submitted_owner_chain`): a record's entries there are on one queue, in order.
//!
//! It builds the submitter's rules' side of the plan order, so it reads only where a record's
//! events went: it names none of the six facts that rest on those rules (`device_respects_waits`,
//! `completion_reports_truthful`, `device_ran_logged_calls`, `device_trace_wf_ok`, `device_safe`,
//! `device_ok`).
use super::*;
#[cfg(verus_keep_ghost)]
use crate::runner::order::logs::{
    graphs_keep_plan, lemma_edge_chain, lemma_edge_chain_via, lemma_wait_chain, logs_in_order,
    parts_joined,
};
#[cfg(verus_keep_ghost)]
use crate::runner::held::waits_name_earlier;
#[cfg(verus_keep_ghost)]
use crate::runner::order::two_queues::{lemma_record_queue, records_on_one};
#[cfg(verus_keep_ghost)]
use super::kept::{
    lemma_submission_held, lemma_submission_logged, submissions_held, submissions_logged,
    InvocationSubmission,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{entry_num, logged, plan_ordered, Run};

verus! {

/// The run's log at the id of `owner` is the log of `owner`.
pub proof fn lemma_owner_log<B: Backend>(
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

/// **An owner of `s` has its number in the list of `s`'s GPUs, or of its hosts**: `owner_in`, for
/// callers outside the record module.
pub proof fn lemma_owner_number<B: Backend>(s: Sides<B>, owner: LogOwner)
    requires
        owner_in(s, owner),
    ensures
        owner matches LogOwner::Device(d) ==> d < s.devices().len(),
        owner matches LogOwner::Host(j) ==> j < s.hosts().len(),
{
}

/// **The plan's order on one owner, over the session's whole list**: events `ix.0` and `ix.1` of
/// submission `recs[q]`, both placed and on one owner, the first's occurrence before the second's
/// in the plan's order, are joined by a part path of waits. Both stay at their places
/// (`submissions_logged`), one log's entries are in occurrence order, and a record's entries on an
/// owner are on one queue (`records_on_one`). Of two records it would be false: a copy and a step
/// are on two queues, and their waits alone order them.
pub proof fn lemma_submitted_owner_chain<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    q: int,
    ix: (int, int),
    dr: (Deployment, Run),
)
    requires
        submissions_logged(s, recs),
        0 <= q < recs.len(),
        0 <= ix.0 < recs[q].placed.len() && 0 <= ix.1 < recs[q].placed.len(),
        recs[q].ws[ix.0].owner == recs[q].ws[ix.1].owner,
        ref_lt(occurrence(recs[q].k, recs[q].ws[ix.0]), occurrence(recs[q].k, recs[q].ws[ix.1])),
        plan_ordered(
            dr.0,
            dr.1,
            occurrence(recs[q].k, recs[q].ws[ix.0]),
            occurrence(recs[q].k, recs[q].ws[ix.1]),
        ),
        s.logs_are(dr.1.logs),
        logs_in_order(dr.1) && records_on_one(dr.1) && graphs_keep_plan(dr.0, dr.1),
    ensures
        parts_joined(
            dr.1,
            occurrence(recs[q].k, recs[q].ws[ix.0]),
            occurrence(recs[q].k, recs[q].ws[ix.1]),
        ),
{
    let r = dr.1;
    let x = recs[q];
    let (i1, i2) = ix;
    let (e1, e2) = (occurrence(x.k, x.ws[i1]), occurrence(x.k, x.ws[i2]));
    let owner = x.ws[i2].owner;
    let y = owner_id(s, owner);
    lemma_submission_logged(s, recs, q, i1);
    lemma_submission_logged(s, recs, q, i2);
    lemma_owner_log(s, owner, r.logs);
    let (p1, p2) = (x.placed[i1].1 as int, x.placed[i2].1 as int);
    assert(logged(r.logs, y, p1, e1) && logged(r.logs, y, p2, e2));
    lemma_record_queue(r, y, (p1, p2), (e1, e2));
    lemma_edge_chain(dr.0, r, y, (p1, p2), e1, e2);
}

/// The latest host unit before event `i2`, at or after the host unit `i1`: no host unit lies
/// between it and `i2`.
proof fn lemma_latest_host(ws: Seq<EventWork>, i1: int, i2: int) -> (j: int)
    requires
        0 <= i1 < i2 <= ws.len(),
        ws[i1].work is Host,
    ensures
        i1 <= j < i2,
        ws[j].work is Host,
        forall|j2: int| j < j2 < i2 ==> !(#[trigger] ws[j2].work is Host),
    decreases i2 - i1,
{
    if ws[i2 - 1].work is Host {
        i2 - 1
    } else {
        let j = lemma_latest_host(ws, i1, i2 - 1);
        assert forall|j2: int| j < j2 < i2 implies !(#[trigger] ws[j2].work is Host) by {}
        j
    }
}

/// The `Done` of an `Op` entry holds that entry's occurrence.
proof fn lemma_done_of_op(sid: SessionId, h: DeviceId, ent: Submission)
    requires
        ent is Op,
    ensures
        entry_dones(sid, h, ent).contains(Know::Done(sid, entry_num(ent), ent->Op_at, h)),
{
    reveal(coral_spec::execution::run::entry_has);
    reveal(entry_dones);
    assert(entry_has(ent, ent->Op_at));
}

/// A `Saw` holds no occurrence, so its `Done` set is empty.
proof fn lemma_saw_dones_empty(sid: SessionId, h: DeviceId, ent: Submission, k: Know)
    requires
        ent is Saw,
    ensures
        !entry_dones(sid, h, ent).contains(k),
{
    reveal(coral_spec::execution::run::entry_has);
    reveal(entry_dones);
}

/// Two places of one log, the first earlier: their occurrences are in that order.
pub proof fn lemma_log_order(r: Run, h: DeviceId, a: (int, EventRef), b: (int, EventRef))
    requires
        logs_in_order(r),
        a.0 < b.0,
        logged(r.logs, h, a.0, a.1),
        logged(r.logs, h, b.0, b.1),
    ensures
        ref_lt(a.1, b.1),
{
    reveal(logs_in_order);
}

/// Two occurrences of one log, the first's place at or before the second's and the second's entry
/// an `Op`: the first is at or before the second.
proof fn lemma_log_at_or_after(r: Run, h: DeviceId, a: (int, EventRef), b: (int, EventRef))
    requires
        logs_in_order(r),
        a.0 <= b.0,
        logged(r.logs, h, a.0, a.1),
        logged(r.logs, h, b.0, b.1),
        r.logs[h][b.0] is Op,
    ensures
        a.1 == b.1 || ref_lt(a.1, b.1),
{
    if a.0 < b.0 {
        lemma_log_order(r, h, a, b);
    } else {
        reveal(coral_spec::execution::run::entry_has);
    }
}

/// A wait of a logged entry points back from its occurrence.
proof fn lemma_wait_names_earlier(r: Run, y: DeviceId, n: int, w: Wait, e: EventRef)
    requires
        waits_name_earlier(r),
        entry_waits(r.logs[y][n]).contains(w),
        logged(r.logs, y, n, e),
    ensures
        ref_lt(coral_spec::execution::run::wait_ref(w), e),
{
    reveal(waits_name_earlier);
}

/// The set holds a token.
// verus-lint: allow(no-new-open-spec): opaque: one existential; a prover outside this module reveals it to name the token
#[verifier::opaque]
pub open spec fn holds_token(s: ISet<Know>) -> bool {
    exists|k: Know| #[trigger] s.contains(k)
}

/// Every set of `ts` holds a token (a held `Done` set names the entry it is of).
pub closed spec fn sets_named(ts: Seq<ISet<Know>>) -> bool {
    forall|t: int| 0 <= t < ts.len() ==> holds_token(#[trigger] ts[t])
}

/// `sets_named`, for a prover outside this module.
pub proof fn lemma_sets_named(ts: Seq<ISet<Know>>)
    requires
        forall|t: int| 0 <= t < ts.len() ==> holds_token(#[trigger] ts[t]),
    ensures
        sets_named(ts),
{
}

/// **The plan's order from a fill to a later device event, for entries that the session's list
/// placed**: `ix.0` is a host unit of submission `recs[q]`, whose host units are all on one owner,
/// and `ix.1` is a device event after it in the work list. The device event's entry waits on the
/// entry of the latest host unit, or on a later entry of that owner (`host_done_held`). That entry
/// is at or after the fill's, which gives a part path of waits. The log of the filling owner has
/// `Op`s and `Saw`s. The entry waited on is an `Op`: each set that the device event holds is the
/// `Done` of a placed event (`held_named`) and is not empty, while that of a `Saw` is empty.
pub proof fn lemma_listed_fill_chain<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    q: int,
    ix: (int, int),
    r: Run,
)
    requires
        s.inv() && submissions_logged(s, recs),
        submissions_held(s, recs),
        0 <= q < recs.len(),
        0 <= ix.0 < ix.1 < recs[q].placed.len(),
        recs[q].placed.len() <= recs[q].ws.len(),
        recs[q].ws[ix.0].work is Host && recs[q].ws[ix.0].owner is Host,
        recs[q].ws[ix.1].owner is Device,
        forall|j: int|
            0 <= j < recs[q].placed.len() && (#[trigger] recs[q].ws[j]).work is Host
                ==> recs[q].ws[j].owner == recs[q].ws[ix.0].owner,
        events_in_order(recs[q].k, recs[q].ws),
        entry_waits(log_of(s, recs[q].ws[ix.1].owner)[recs[q].placed[ix.1].1 as int]) == waits_of(
            s.sid(),
            recs[q].held[ix.1].0,
            recs[q].held[ix.1].1,
        ),
        forall|n: int|
            0 <= n < log_of(s, recs[q].ws[ix.0].owner).len() ==> (#[trigger] log_of(
                s,
                recs[q].ws[ix.0].owner,
            )[n]) is Op || log_of(s, recs[q].ws[ix.0].owner)[n] is Saw,
        sets_named(recs[q].held[ix.1].1),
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
    let x = recs[q];
    let i1 = ix.0;
    let i2 = ix.1;
    let e1 = occurrence(x.k, x.ws[i1]);
    let e2 = occurrence(x.k, x.ws[i2]);
    let home_owner = x.ws[i1].owner;
    let device_owner = x.ws[i2].owner;
    lemma_submission_logged(s, recs, q, i1);
    lemma_submission_logged(s, recs, q, i2);
    lemma_submission_held(s, recs, q);
    lemma_owner_log(s, home_owner, r.logs);
    lemma_owner_log(s, device_owner, r.logs);
    let h = owner_id(s, home_owner);
    let y = owner_id(s, device_owner);
    let p1 = x.placed[i1].1 as int;
    let p2 = x.placed[i2].1 as int;
    assert(logged(r.logs, h, p1, e1) && logged(r.logs, y, p2, e2));
    // The latest host unit before i2, on the filling owner.
    let j = lemma_latest_host(x.ws, i1, i2);
    assert(x.ws[j].owner == home_owner);
    lemma_submission_logged(s, recs, q, j);
    assert(x.held[i2] == x.held[i2] && x.ws[j] == x.ws[j]);
    let (t, n) = choose|t: int, n: int|
        #![trigger x.held[i2].1[t], log_of(s, x.ws[j].owner)[n]]
        0 <= t < x.held[i2].1.len() && x.placed[j].1 <= n < log_of(s, x.ws[j].owner).len()
            && x.held[i2].1[t] == entry_dones(
            s.sid(),
            owner_id(s, x.ws[j].owner),
            log_of(s, x.ws[j].owner)[n],
        );
    let ent = log_of(s, home_owner)[n];
    // A `Done` set that is held is not empty, and that of a `Saw` is empty, so the entry is an
    // `Op`.
    if ent is Saw {
        assert(holds_token(x.held[i2].1[t]));
        reveal(holds_token);
        let k = choose|k: Know| x.held[i2].1[t].contains(k);
        lemma_saw_dones_empty(s.sid(), h, ent, k);
    }
    assert(ent is Op);
    let e0 = ent->Op_at;
    lemma_done_of_op(s.sid(), h, ent);
    assert(entry_waits(r.logs[y][p2]).contains(Wait::HostObserved(e0, h))) by {
        reveal(waits_of);
        assert(x.held[i2].1[t].contains(Know::Done(s.sid(), entry_num(ent), e0, h)));
    }
    assert(logged(r.logs, h, n, e0)) by {
        reveal(coral_spec::execution::run::entry_has);
    }
    lemma_wait_names_earlier(r, y, p2, Wait::HostObserved(e0, h), e2);
    // The fill's entry is at or before the latest host unit's, so at or before n.
    let ej = occurrence(x.k, x.ws[j]);
    let pj = x.placed[j].1 as int;
    assert(logged(r.logs, h, pj, ej));
    if i1 < j {
        assert(ref_lt(e1, ej) || e1 == ej);
        if pj < p1 {
            lemma_log_order(r, h, (pj, ej), (p1, e1));
        }
    }
    assert(p1 <= n);
    lemma_log_at_or_after(r, h, (p1, e1), (n, e0));
    // Both are on the one queue that a host has: the fill as a host unit, the later entry as an
    // `Op` of that owner.
    s.lemma_host_queue(home_owner->Host_0 as int, n);
    assert(entry_stream(r.logs[h][p1]) == entry_stream(r.logs[h][n]));
    // The held entry is an `Op`, so it holds one occurrence: the fill's, or the fill stands in an
    // earlier entry.
    assert(e1 == e0 || p1 < n) by {
        reveal(coral_spec::execution::run::entry_has);
    }
    lemma_edge_chain_via(r, y, p2, e2, (h, p1, e1), (n, e0));
}

/// **The plan's order from a readback to the host read of its bytes**: entry `n` of host `j` is an
/// `Op` that waits on the `HostObserved` of occurrence `e0` on device `y0` (the readback whose
/// `Done` the read holds, `reads_named`). That wait alone joins `e0` to the entry's occurrence.
pub proof fn lemma_host_read_chain<B: Backend>(
    s: Sides<B>,
    j: usize,
    n: int,
    src: (EventRef, DeviceId),
    r: Run,
)
    requires
        j < s.hosts().len(),
        0 <= n < s.hosts()[j as int].log().len(),
        s.hosts()[j as int].log()[n] is Op,
        entry_waits(s.hosts()[j as int].log()[n]).contains(Wait::HostObserved(src.0, src.1)),
        s.logs_are(r.logs),
        logs_in_order(r),
        waits_name_earlier(r),
    ensures
        parts_joined(r, src.0, s.hosts()[j as int].log()[n]->Op_at),
{
    let e0 = src.0;
    let y0 = src.1;
    let owner = LogOwner::Host(j);
    lemma_owner_log(s, owner, r.logs);
    let h = owner_id(s, owner);
    let ent = s.hosts()[j as int].log()[n];
    let e2 = ent->Op_at;
    assert(r.logs[h][n] == ent);
    reveal(coral_spec::execution::run::entry_has);
    assert(entry_has(ent, e2));
    assert(logged(r.logs, h, n, e2));
    assert(entry_waits(r.logs[h][n]).contains(Wait::HostObserved(e0, y0)));
    lemma_wait_names_earlier(r, h, n, Wait::HostObserved(e0, y0), e2);
    lemma_wait_chain(r, h, n, (e0, y0), e2);
}

} // verus!
