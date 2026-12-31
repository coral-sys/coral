//! **Row 32, the core's `invocations_logged`: every part on a device of every record but the last
//! is in that device's log.** The session keeps every record that it submitted
//! (`InvocationSubmission`, numbered by record) and every placed event stays at its place
//! (`submissions_logged`). A record that was submitted whole placed every event of its work list,
//! and the list has an item for every part of every event of its plan, but for the units that read
//! an exit fact (`covers_parts`, from the plan's event list: `events_of` covers every launch). So
//! each part on a device of a whole record is on that device's log (`lemma_whole_record_logged`).
//! Every record but the last is whole (`records_done`), which gives row 32. A host part is not
//! asked: a record's host read may come after the next record's work.
//!
//! The builder of work lists gives `covers_parts` once, when it makes the list
//! (`session/rules/invocations_logged.rs`), and a later call keeps it, since the devices and hosts
//! stay the same (`lemma_covers_kept`).
//!
//! It reads only where the records' events went: it names none of the six facts that rest on the
//! submitter's rules (`device_respects_waits`, `completion_reports_truthful`,
//! `device_ran_logged_calls`, `device_trace_wf_ok`, `device_safe`, `device_ok`).
use super::*;
#[cfg(verus_keep_ghost)]
use super::kept::{
    lemma_submission_logged, submissions_logged, submissions_numbered, LoggedHostRead,
    InvocationSubmission,
};
#[cfg(verus_keep_ghost)]
use super::listed::{lemma_listed_done, listed, subs_fit};
use crate::host_units::PlanRead;
#[cfg(verus_keep_ghost)]
use crate::runner::plan_meet::read_of;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::same_handle;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    contract_of, is_host, launched_on, invocation_shape_ok, Deployment,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::{BodyValues, SubmittedInvocation, plans_run, written};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::written::lemma_written_shape;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{Run, event_of, is_event, logged, parts};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::invocations_logged;

verus! {

/// Every record of `recs` but the last of `r` ran to its end: every event of its work list was
/// placed.
// verus-lint: allow(no-new-open-spec): opaque: the session's list's fact; a proof reveals it
#[verifier::opaque]
pub open spec fn records_done<'a>(r: Run, recs: Seq<InvocationSubmission<'a>>) -> bool {
    &&& recs.len() + 1 >= r.invocations.len()
    &&& forall|k: int|
        0 <= k && k + 1 < r.invocations.len() ==> (#[trigger] recs[k]).placed.len()
            == recs[k].ws.len()
}

/// The log that `owner` names is the run's log at the id of that device or host.
proof fn lemma_owner_is_log<B: Backend>(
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

// ---------------------------------------------------------------- What the builder of work lists
// gives
/// The host reads, by plan: `events_of` leaves them out of a record's events.
pub type ExitReads = spec_fn(int) -> Seq<PlanRead>;

/// Work list `ws` has an item for event `j` of unit `u` on device or host `x`.
// verus-lint: allow(no-new-open-spec): opaque: one existential; the builder's lemma shows it and lemma_part_listed reads it
#[verifier::opaque]
pub open spec fn has_item_on_device<'a, B: Backend>(
    s: Sides<B>,
    ws: Seq<EventWork<'a>>,
    u: int,
    j: int,
    x: DeviceId,
) -> bool {
    exists|i: int|
        0 <= i < ws.len() && (#[trigger] ws[i]).unit == u && ws[i].local == j && owner_in(
            s,
            ws[i].owner,
        ) && owner_id(s, ws[i].owner) == x
}

/// **One record's work list covers its plan** `p`: every part of every event has an item on its
/// device or host, but for the units `xs`, whose host reads come after the record.
// verus-lint: allow(no-new-open-spec): opaque: one quantifier, one fact a record; the builder gives it
#[verifier::opaque]
pub open spec fn covers_parts<'a, B: Backend>(
    d: Deployment,
    s: Sides<B>,
    p: nat,
    xs: Seq<PlanRead>,
    ws: Seq<EventWork<'a>>,
) -> bool {
    forall|u: int, j: int, x: DeviceId|
        0 <= u < d.plans[p as int].units.len() && 0 <= j < contract_of(d, p, u).events.len()
            && #[trigger] launched_on(contract_of(d, p, u).events[j], x) && !read_of(xs, u)
            ==> has_item_on_device(s, ws, u, j, x)
}

/// Every record of the session's list covers its plan.
// verus-lint: allow(no-new-open-spec): opaque: covers_parts of each listed record; the session keeps it beside its list
#[verifier::opaque]
pub open spec fn records_cover<'a, B: Backend>(
    d: Deployment,
    s: Sides<B>,
    xs: ExitReads,
    recs: Seq<InvocationSubmission<'a>>,
    subs: Seq<SubmittedInvocation>,
) -> bool {
    forall|q: int|
        0 <= q < recs.len() ==> covers_parts(
            d,
            s,
            subs[q].plan,
            xs(subs[q].plan as int),
            (#[trigger] recs[q]).ws,
        )
}

/// The units that read an exit fact run on hosts only.
// verus-lint: allow(no-new-open-spec): opaque: one quantifier over the plans' units; verified startup gives it
#[verifier::opaque]
pub open spec fn exit_reads_on_hosts(d: Deployment, xs: ExitReads) -> bool {
    forall|p: nat, u: int, j: int, x: DeviceId|
        p < d.plans.len() && 0 <= u < d.plans[p as int].units.len() && 0 <= j < contract_of(
            d,
            p,
            u,
        ).events.len() && #[trigger] launched_on(contract_of(d, p, u).events[j], x) && read_of(
            xs(p as int),
            u,
        ) ==> is_host(d.devices, x)
}

/// A record still covers its plan when the devices and hosts stay the same.
proof fn lemma_covers_owners<'a, B: Backend>(
    d: Deployment,
    s: (Sides<B>, Sides<B>),
    p: nat,
    xs: Seq<PlanRead>,
    ws: Seq<EventWork<'a>>,
)
    requires
        same_owners(s.0, s.1),
        covers_parts(d, s.0, p, xs, ws),
    ensures
        covers_parts(d, s.1, p, xs, ws),
{
    reveal(covers_parts);
    reveal(has_item_on_device);
    assert forall|u: int, j: int, x: DeviceId|
        0 <= u < d.plans[p as int].units.len() && 0 <= j < contract_of(d, p, u).events.len()
            && #[trigger] launched_on(contract_of(d, p, u).events[j], x) && !read_of(
            xs,
            u,
        ) implies has_item_on_device(s.1, ws, u, j, x) by {
        assert(has_item_on_device(s.0, ws, u, j, x));
        let i = choose|i: int|
            0 <= i < ws.len() && (#[trigger] ws[i]).unit == u && ws[i].local == j && owner_in(
                s.0,
                ws[i].owner,
            ) && owner_id(s.0, ws[i].owner) == x;
        assert(owner_in(s.1, ws[i].owner) && owner_id(s.1, ws[i].owner) == x) by {
            match ws[i].owner {
                LogOwner::Device(t) => {
                    reveal(same_handle);
                    assert(same_handle(
                        s.0.devices()[t as int].view(),
                        s.1.devices()[t as int].view(),
                    ));
                },
                LogOwner::Host(t) => assert(s.1.hosts()[t as int].host()
                    == s.0.hosts()[t as int].host()),
            }
        }
    }
}

/// **A call that keeps the devices and hosts keeps what the listed records cover**, and one that
/// lists one more record needs it of that record: `more` is the list's new tail, one record or
/// none.
pub proof fn lemma_covers_kept<'a, B: Backend>(
    d: Deployment,
    s: (Sides<B>, Sides<B>),
    xs: ExitReads,
    l: (Seq<InvocationSubmission<'a>>, Seq<SubmittedInvocation>),
    more: Option<(InvocationSubmission<'a>, SubmittedInvocation)>,
)
    requires
        records_cover(d, s.0, xs, l.0, l.1),
        l.0.len() == l.1.len(),
        same_owners(s.0, s.1),
        more matches Some(m) ==> covers_parts(d, s.0, m.1.plan, xs(m.1.plan as int), m.0.ws),
    ensures
        match more {
            Some(m) => records_cover(d, s.1, xs, l.0.push(m.0), l.1.push(m.1)),
            None => records_cover(d, s.1, xs, l.0, l.1),
        },
{
    reveal(records_cover);
    assert forall|q: int| 0 <= q < l.0.len() implies covers_parts(
        d,
        s.1,
        l.1[q].plan,
        xs(l.1[q].plan as int),
        (#[trigger] l.0[q]).ws,
    ) by {
        lemma_covers_owners(d, s, l.1[q].plan, xs(l.1[q].plan as int), l.0[q].ws);
    }
    if let Some(m) = more {
        lemma_covers_owners(d, s, m.1.plan, xs(m.1.plan as int), m.0.ws);
        let (recs, subs) = (l.0.push(m.0), l.1.push(m.1));
        assert forall|q: int| 0 <= q < recs.len() implies covers_parts(
            d,
            s.1,
            subs[q].plan,
            xs(subs[q].plan as int),
            (#[trigger] recs[q]).ws,
        ) by {
            if q < l.0.len() {
                assert(recs[q] == l.0[q] && subs[q] == l.1[q]);
            }
        }
    }
}

/// The plan invocations of `r` are those of the submitted records `subs`: one each, of the same
/// plan, with the plan's units and events.
// verus-lint: allow(no-new-open-spec): opaque: the records' shape as lemma_written_shape gives it; the proof here reveals it
#[verifier::opaque]
pub open spec fn steps_of_subs(d: Deployment, r: Run, subs: Seq<SubmittedInvocation>) -> bool {
    &&& r.invocations.len() == subs.len()
    &&& forall|q: int|
        0 <= q < subs.len() ==> {
            let st = #[trigger] r.invocations[q];
            &&& st.plan == subs[q].plan && st.plan < d.plans.len() && st.units.len()
                == d.plans[st.plan as int].units.len()
            &&& forall|u: int|
                0 <= u < st.units.len() ==> (#[trigger] st.units[u]).events.len() == contract_of(
                    d,
                    st.plan,
                    u,
                ).events.len()
        }
}

/// The plan invocations written from the submitted records are those of these records.
pub proof fn lemma_steps_of_subs(
    d: Deployment,
    r: Run,
    subs: Seq<SubmittedInvocation>,
    bodies: BodyValues,
)
    requires
        plans_run(d, subs),
        r.invocations == written(d, subs, r.trace, bodies),
    ensures
        steps_of_subs(d, r, subs),
{
    lemma_written_shape(d, subs, r.trace, bodies);
    reveal(steps_of_subs);
    assert forall|q: int| 0 <= q < subs.len() implies {
        let st = #[trigger] r.invocations[q];
        &&& st.plan == subs[q].plan && st.plan < d.plans.len() && st.units.len()
            == d.plans[st.plan as int].units.len()
        &&& forall|u: int|
            0 <= u < st.units.len() ==> (#[trigger] st.units[u]).events.len() == contract_of(
                d,
                st.plan,
                u,
            ).events.len()
    } by {
        assert(invocation_shape_ok(d, written(d, subs, r.trace, bodies)[q]));
    }
}

/// **Every part of every event of a listed record has an item on its device or host**, in the last
/// record too, but for the host reads of exit facts (`read_of`), which the list keeps apart
/// (`LoggedHostRead`). Rows 31 and 32 read it.
pub proof fn lemma_part_listed<'a, B: Backend>(
    d: Deployment,
    r: Run,
    s: Sides<B>,
    xs: ExitReads,
    l: (Seq<InvocationSubmission<'a>>, Seq<SubmittedInvocation>),
    e: EventRef,
    x: DeviceId,
) -> (i: int)
    requires
        steps_of_subs(d, r, l.1),
        l.0.len() == l.1.len(),
        records_cover(d, s, xs, l.0, l.1),
        is_event(d, r, e),
        parts(d, r, e).contains(x),
        !read_of(xs(r.invocations[e.step as int].plan as int), e.unit as int),
    ensures
        0 <= i < l.0[e.step as int].ws.len(),
        occurrence(e.step, l.0[e.step as int].ws[i]) == e,
        owner_in(s, l.0[e.step as int].ws[i].owner),
        owner_id(s, l.0[e.step as int].ws[i].owner) == x,
{
    let (recs, subs) = l;
    let (q, u, j) = (e.step as int, e.unit as int, e.local as int);
    let p = subs[q].plan;
    let ws = recs[q].ws;
    assert(q < subs.len() && r.invocations[q].plan == p) by {
        reveal(steps_of_subs);
    }
    assert(covers_parts(d, s, p, xs(p as int), ws)) by {
        reveal(records_cover);
        assert(covers_parts(d, s, subs[q].plan, xs(subs[q].plan as int), recs[q].ws));
    }
    assert(launched_on(contract_of(d, p, u).events[j], x)) by {
        assert(event_of(d, r, e) == contract_of(d, p, u).events[j]);
    }
    assert(has_item_on_device(s, ws, u, j, x)) by {
        reveal(covers_parts);
    }
    reveal(has_item_on_device);
    let i = choose|i: int|
        0 <= i < ws.len() && (#[trigger] ws[i]).unit == u && ws[i].local == j && owner_in(
            s,
            ws[i].owner,
        ) && owner_id(s, ws[i].owner) == x;
    assert(occurrence(e.step, ws[i]) == e);
    i
}

/// **A record that was submitted whole is on its GPUs' logs**: each part `at.1` on a device of each
/// event `at.0` of its plan is an entry of that device's log. A unit that reads an exit fact has no
/// part on a device. It holds of any record of the list, the last one too. Whole means that each
/// part was handed over, not that each call succeeded: the entry of a last call that failed is on
/// the log too.
pub proof fn lemma_whole_record_logged<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    xs: ExitReads,
    d: Deployment,
    r: Run,
    at: (EventRef, DeviceId),
)
    requires
        listed(k, s, l, d),
        s.logs_are(r.logs),
        steps_of_subs(d, r, l.2),
        records_cover(d, s, xs, l.0, l.2),
        exit_reads_on_hosts(d, xs),
        is_event(d, r, at.0) && parts(d, r, at.0).contains(at.1) && !is_host(d.devices, at.1),
        // Each event of its work list has its place: it was handed over whole. The last call may
        // still have failed.
        l.0[at.0.step as int].placed.len() == l.0[at.0.step as int].ws.len(),
    ensures
        exists|n: int| #[trigger] logged(r.logs, at.1, n, at.0),
{
    let (e, x) = at;
    let (recs, q) = (l.0, e.step as int);
    assert(recs.len() == l.2.len() && submissions_numbered(recs) && submissions_logged(s, recs))
        by {
        reveal(listed);
        reveal(subs_fit);
    }
    assert(q < recs.len()) by {
        reveal(steps_of_subs);
    }
    assert(!read_of(xs(r.invocations[q].plan as int), e.unit as int)) by {
        reveal(exit_reads_on_hosts);
        assert(launched_on(
            contract_of(d, r.invocations[q].plan, e.unit as int).events[e.local as int],
            x,
        )) by {
            assert(event_of(d, r, e) == contract_of(
                d,
                r.invocations[q].plan,
                e.unit as int,
            ).events[e.local as int]);
        }
    }
    let i = lemma_part_listed(d, r, s, xs, (recs, l.2), e, x);
    assert(recs[q].k == q) by {
        reveal(submissions_numbered);
    }
    lemma_submission_logged(s, recs, q, i);
    lemma_owner_is_log(s, recs[q].ws[i].owner, r.logs);
    assert(logged(r.logs, x, recs[q].placed[i].1 as int, e));
}

/// **Row 32 of the session's run**, from its list, its logs, its plan invocations, and that each
/// listed record covers its plan. A record in flight, or one that stopped half way, is the list's
/// last, of which row 32 asks nothing.
pub proof fn lemma_listed_records_logged<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    xs: ExitReads,
    d: Deployment,
    r: Run,
)
    requires
        listed(k, s, l, d),
        s.logs_are(r.logs),
        steps_of_subs(d, r, l.2),
        records_cover(d, s, xs, l.0, l.2),
        exit_reads_on_hosts(d, xs),
    ensures
        invocations_logged(d, r),
{
    assert(l.0.len() == l.2.len()) by {
        reveal(listed);
        reveal(subs_fit);
    }
    assert(l.0.len() == r.invocations.len()) by {
        reveal(steps_of_subs);
    }
    lemma_listed_done(k, s, l, d, r);
    reveal(records_done);
    reveal(invocations_logged);
    assert forall|q: int, u: int, j: int, x: DeviceId|
        0 <= q && q + 1 < r.invocations.len() && 0 <= u < r.invocations[q].units.len() && 0 <= j
            < r.invocations[q].units[u].events.len() && #[trigger] parts(
            d,
            r,
            EventRef { step: q as nat, unit: u as nat, local: j as nat },
        ).contains(x) && !is_host(d.devices, x) implies exists|n: int| #[trigger]
        logged(r.logs, x, n, EventRef { step: q as nat, unit: u as nat, local: j as nat }) by {
        let e = EventRef { step: q as nat, unit: u as nat, local: j as nat };
        assert(is_event(d, r, e)) by {
            reveal(steps_of_subs);
            assert(r.invocations[q].units[u].events.len() == contract_of(
                d,
                r.invocations[q].plan,
                u,
            ).events.len());
        }
        assert(l.0[q].placed.len() == l.0[q].ws.len());
        lemma_whole_record_logged(k, s, l, xs, d, r, (e, x));
    }
}

} // verus!
