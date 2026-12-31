//! **What the session saw finished** (`groups::seen_right`) stays seen: longer logs and longer
//! lists undo nothing. After a record this is all that has to be shown (`lemma_seen_sent`).
#[cfg(verus_keep_ghost)]
use {
    crate::session::path::groups::*,
    crate::session::path::lists::lemma_plans_sent,
    crate::session::path::send::{
        SubmittedInvocationStep, in_flight_extended, refused, runner_said,
        send_preserves_finished_records, sent_one, submitted_record_applied, works_give,
    },
    crate::session::path::view::{PathLists, PathView},
    crate::session::path::InFlightSubmission,
    crate::session::records_seen::{entry_seen, seen_upto},
    coral_runtime_runner::runner::held::logs_extended,
    coral_runtime_runner::runner::record::between::{
        DeviceTickets, grew, lemma_grew_facts, lemma_owner_grew,
    },
    coral_runtime_runner::runner::record::kept::{
        LoggedHostRead, InvocationSubmission, lemma_submission_logged, submissions_logged,
    },
    coral_runtime_runner::runner::record::listed::{
        lemma_listed_logged, lemma_log_of_owners, lemma_read_listed_terms, lemma_reads_named_at,
        listed, reads_named, subs_fit,
    },
    coral_runtime_runner::runner::record::{LogOwner, owner_id, owner_in},
    coral_runtime_runner::runner::sides::Sides,
    coral_runtime_plugin::plugin::backend::{Backend, HostKernel},
    coral_spec::execution::plan_verifier::{Deployment, invocation_shape_ok},
    coral_spec::execution::memory::DeviceId,
    coral_spec::execution::run::written::{BodyValues, SubmittedInvocation, plans_run},
    coral_spec::execution::run::{EventRef, Run, entry_stream, knew, knew_done, logged, parts},
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::written::lemma_written_shape;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What was seen stays seen
/// The first `n` records of the two runs have the same plans, with as many units and events.
#[verifier::opaque]
pub(in crate::session::path) open spec fn same_upto(r0: Run, r1: Run, n: nat) -> bool {
    &&& n <= r0.invocations.len() && n <= r1.invocations.len()
    &&& forall|k: int|
        #![trigger r1.invocations[k]]
        0 <= k < n ==> r1.invocations[k].plan == r0.invocations[k].plan
            && r1.invocations[k].units.len() == r0.invocations[k].units.len() && forall|u: int|
            0 <= u < r1.invocations[k].units.len() ==> (
            #[trigger] r1.invocations[k].units[u]).events.len()
                == r0.invocations[k].units[u].events.len()
}

/// An entry that was seen is seen in longer logs.
proof fn lemma_entry_seen_grew(r0: Run, r1: Run, dev: DeviceId, m: int)
    requires
        logs_extended(r0.logs, r1.logs) && r1.sid == r0.sid,
        entry_seen(r0, dev, m),
    ensures
        entry_seen(r1, dev, m),
{
    reveal(entry_seen);
    reveal(logs_extended);
    let e0 = choose|e: EventRef| #[trigger] logged(r0.logs, dev, m, e);
    let (l0, l1) = (r0.logs[dev], r1.logs[dev]);
    assert(l1.subrange(0, l0.len() as int)[m] == l1[m]);
    assert(logged(r1.logs, dev, m, e0));
    assert forall|e: EventRef| #[trigger] logged(r1.logs, dev, m, e) implies exists|
        x: DeviceId,
        n: int,
    | #[trigger]
        knew_done(r1, x, n, e, dev) by {
        assert(logged(r0.logs, dev, m, e));
        let (x, n) = choose|x: DeviceId, n: int| #[trigger] knew_done(r0, x, n, e, dev);
        assert(knew_done(r1, x, n, e, dev)) by {
            reveal(knew_done);
            let num = choose|num: nat| #[trigger]
                knew(r0, x, n, coral_spec::execution::run::Know::Done(r0.sid, num, e, dev));
            assert(r1.logs[x].subrange(0, r0.logs[x].len() as int)[n] == r1.logs[x][n]);
            assert(knew(r1, x, n, coral_spec::execution::run::Know::Done(r1.sid, num, e, dev)));
        }
    }
}

/// An entry at or before a seen one is the same in longer logs, and so is its stream.
proof fn lemma_streams_grew(r0: Run, r1: Run, dev: DeviceId, at: (int, int))
    requires
        logs_extended(r0.logs, r1.logs),
        0 <= at.0 <= at.1 && entry_seen(r0, dev, at.1),
    ensures
        r1.logs[dev][at.0] == r0.logs[dev][at.0] && r1.logs[dev][at.1] == r0.logs[dev][at.1],
{
    reveal(logs_extended);
    assert(r0.logs.contains_key(dev) && at.1 < r0.logs[dev].len()) by {
        reveal(entry_seen);
        let e = choose|e: EventRef| #[trigger] logged(r0.logs, dev, at.1, e);
        assert(logged(r0.logs, dev, at.1, e));
    }
    let l = r1.logs[dev].subrange(0, r0.logs[dev].len() as int);
    assert(l[at.0] == r1.logs[dev][at.0] && l[at.1] == r1.logs[dev][at.1]);
}

/// If row `dev` has a seen entry at or after `n` on the stream of entry `n`, it still has one in
/// longer logs.
proof fn lemma_seen_from_grew(r0: Run, r1: Run, dev: DeviceId, n: int)
    requires
        logs_extended(r0.logs, r1.logs) && r1.sid == r0.sid,
        seen_from_on(r0, dev, n),
    ensures
        seen_from_on(r1, dev, n),
{
    reveal(seen_from_on);
    let m = choose|m: int|
        0 <= n <= m && entry_stream(r0.logs[dev][m]) == entry_stream(r0.logs[dev][n])
            && #[trigger] entry_seen(r0, dev, m);
    lemma_entry_seen_grew(r0, r1, dev, m);
    lemma_streams_grew(r0, r1, dev, (n, m));
}

/// **Records `0..=k` stay seen** in longer logs and after more records.
pub(in crate::session::path) proof fn lemma_seen_upto_grew(d: Deployment, r0: Run, r1: Run, k: nat)
    requires
        seen_upto(d, r0, k),
        logs_extended(r0.logs, r1.logs) && r1.sid == r0.sid,
        same_upto(r0, r1, k + 1),
    ensures
        seen_upto(d, r1, k),
{
    broadcast use vstd::iset::group_iset_lemmas;

    reveal(seen_upto);
    reveal(same_upto);
    assert forall|k2: int, u: int, j: int, dev: DeviceId|
        0 <= k2 <= k && k2 < r1.invocations.len() && 0 <= u < r1.invocations[k2].units.len() && 0
            <= j < r1.invocations[k2].units[u].events.len() && #[trigger] parts(
            d,
            r1,
            EventRef { step: k2 as nat, unit: u as nat, local: j as nat },
        ).contains(dev) implies exists|m: int, m2: int|
        #![trigger logged(r1.logs, dev, m, EventRef { step: k2 as nat, unit: u as nat, local: j as nat }), entry_seen(r1, dev, m2)]
        logged(r1.logs, dev, m, EventRef { step: k2 as nat, unit: u as nat, local: j as nat }) && m
            <= m2 && entry_stream(r1.logs[dev][m2]) == entry_stream(r1.logs[dev][m]) && entry_seen(
            r1,
            dev,
            m2,
        ) by {
        let e = EventRef { step: k2 as nat, unit: u as nat, local: j as nat };
        assert(r1.invocations[k2].plan == r0.invocations[k2].plan);
        assert(parts(d, r0, e).contains(dev));
        let (m, m2) = choose|m: int, m2: int|
            #![trigger logged(r0.logs, dev, m, e), entry_seen(r0, dev, m2)]
            logged(r0.logs, dev, m, e) && m <= m2 && entry_stream(r0.logs[dev][m2]) == entry_stream(
                r0.logs[dev][m],
            ) && entry_seen(r0, dev, m2);
        lemma_entry_seen_grew(r0, r1, dev, m2);
        lemma_streams_grew(r0, r1, dev, (m, m2));
        assert(logged(r1.logs, dev, m, e)) by {
            reveal(logs_extended);
            assert(r1.logs[dev].subrange(0, r0.logs[dev].len() as int)[m] == r1.logs[dev][m]);
        }
    }
}

/// The runs of a path before and after more records agree on the old ones.
proof fn lemma_steps_upto<B: Backend>(
    d: Deployment,
    s: (Sides<B>, Sides<B>),
    l0: Seq<SubmittedInvocation>,
    l1: Seq<SubmittedInvocation>,
)
    requires
        plans_run(d, l0) && plans_run(d, l1),
        l0.is_prefix_of(l1),
    ensures
        same_upto(run_of(d, s.0, l0), run_of(d, s.1, l1), l0.len()),
{
    reveal(same_upto);
    let (r0, r1) = (run_of(d, s.0, l0), run_of(d, s.1, l1));
    lemma_written_shape(d, l0, r0.trace, arbitrary::<BodyValues>());
    lemma_written_shape(d, l1, r1.trace, arbitrary::<BodyValues>());
    assert forall|k: int|
        #![trigger r1.invocations[k]]
        0 <= k < l0.len() implies r1.invocations[k].plan == r0.invocations[k].plan
        && r1.invocations[k].units.len() == r0.invocations[k].units.len() && forall|u: int|
        0 <= u < r1.invocations[k].units.len() ==> (
        #[trigger] r1.invocations[k].units[u]).events.len()
            == r0.invocations[k].units[u].events.len() by {
        assert(l1.subrange(0, l0.len() as int)[k] == l1[k]);
        assert(invocation_shape_ok(d, r0.invocations[k]) && invocation_shape_ok(
            d,
            r1.invocations[k],
        ));
    }
}

/// A record whose entries were all seen stays seen.
proof fn lemma_record_seen_grew<B: Backend>(
    r0: Run,
    r1: Run,
    s: (Sides<B>, Sides<B>),
    recs: Seq<InvocationSubmission>,
    q: int,
)
    requires
        logs_extended(r0.logs, r1.logs) && r1.sid == r0.sid,
        grew(s.0, s.1),
        submissions_logged(s.0, recs),
        0 <= q < recs.len() && record_seen(r0, s.0, recs[q]),
    ensures
        record_seen(r1, s.1, recs[q]),
{
    reveal(record_seen);
    let x = recs[q];
    assert forall|i: int| 0 <= i < x.placed.len() implies seen_from_on(
        r1,
        owner_id(s.1, (#[trigger] x.placed[i]).0),
        x.placed[i].1 as int,
    ) by {
        lemma_submission_logged(s.0, recs, q, i);
        lemma_owner_grew(s.0, s.1, x.placed[i].0);
        lemma_seen_from_grew(r0, r1, owner_id(s.0, x.placed[i].0), x.placed[i].1 as int);
    }
}

/// Every host read stays seen.
proof fn lemma_reads_seen_grew<B: Backend>(
    r0: Run,
    r1: Run,
    s: (Sides<B>, Sides<B>),
    recs: Seq<InvocationSubmission>,
    reads: Seq<LoggedHostRead>,
)
    requires
        logs_extended(r0.logs, r1.logs) && r1.sid == r0.sid,
        grew(s.0, s.1),
        reads_named(s.0, recs, reads),
        forall|q: int|
            0 <= q < reads.len() ==> seen_from_on(
                r0,
                owner_id(s.0, LogOwner::Host((#[trigger] reads[q]).j)),
                reads[q].n as int,
            ),
    ensures
        forall|q: int|
            0 <= q < reads.len() ==> seen_from_on(
                r1,
                owner_id(s.1, LogOwner::Host((#[trigger] reads[q]).j)),
                reads[q].n as int,
            ),
{
    assert forall|q: int| 0 <= q < reads.len() implies seen_from_on(
        r1,
        owner_id(s.1, LogOwner::Host((#[trigger] reads[q]).j)),
        reads[q].n as int,
    ) by {
        let owner = LogOwner::Host(reads[q].j);
        lemma_reads_named_at(s.0, recs, reads, q);
        let _pi = lemma_read_listed_terms(s.0, recs, reads[q]);
        lemma_log_of_owners(s.0);
        assert(owner_in(s.0, owner));
        lemma_owner_grew(s.0, s.1, owner);
        lemma_seen_from_grew(r0, r1, owner_id(s.0, owner), reads[q].n as int);
    }
}

/// **A call that only makes the logs longer preserves `seen_right`**, with the same records on the
/// list or more. `at`: the number of records seen, and the next record before and after; `wait` is
/// unchanged.
pub(in crate::session::path) proof fn lemma_seen_kept<B: Backend, K: HostKernel<B>>(
    d: Deployment,
    host: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (PathLists, PathLists),
    at: (nat, (nat, nat)),
    wait: (nat, nat),
)
    requires
        seen_right(d, s.0, l.0, (at.0, at.1.0), wait),
        grew(s.0, s.1) && s.0.live(),
        listed(host, s.0, l.0, d),
        plans_run(d, l.0.2) && plans_run(d, l.1.2),
        l.0.0.is_prefix_of(l.1.0) && l.1.1 == l.0.1 && l.0.2.is_prefix_of(l.1.2),
        at.1.0 <= l.0.0.len() && at.1.0 <= at.1.1,
        forall|q: int|
            l.0.0.len() <= q < l.1.0.len() ==> host_units_have_uploads((#[trigger] l.1.0[q]).ws),
    ensures
        seen_right(d, s.1, l.1, (at.0, at.1.1), wait),
{
    let (l0, l1) = l;
    let (r0, r1) = (run_of(d, s.0, l0.2), run_of(d, s.1, l1.2));
    reveal(seen_right);
    lemma_grew_facts(s.0, s.1);
    assert(l0.2.len() == l0.0.len() && reads_named(s.0, l0.0, l0.1)) by {
        reveal(listed);
        reveal(subs_fit);
    }
    lemma_listed_logged(host, s.0, l0, d);
    if at.0 >= 1 {
        lemma_steps_upto(d, s, l0.2, l1.2);
        assert(same_upto(r0, r1, (at.0 - 1) as nat + 1)) by {
            reveal(same_upto);
        }
        lemma_seen_upto_grew(d, r0, r1, (at.0 - 1) as nat);
    }
    assert forall|q: int| at.0 <= q < wait.1 implies record_seen(r1, s.1, #[trigger] l1.0[q]) by {
        assert(l1.0.subrange(0, l0.0.len() as int)[q] == l1.0[q]);
        assert(record_seen(r0, s.0, l0.0[q]));
        lemma_record_seen_grew(r0, r1, s, l0.0, q);
    }
    lemma_reads_seen_grew(r0, r1, s, l0.0, l0.1);
    assert forall|q: int| 0 <= q < l1.0.len() implies host_units_have_uploads(
        (#[trigger] l1.0[q]).ws,
    ) by {
        if q < l0.0.len() {
            assert(l1.0.subrange(0, l0.0.len() as int)[q] == l1.0[q]);
        }
    }
}

// ---------------------------------------------------------------- After a record
/// Submitting one more record does not change which record is the first that nobody waited for.
pub(in crate::session::path) proof fn lemma_first_stays<B: Backend>(
    o0: Seq<InFlightSubmission<B>>,
    o1: Seq<InFlightSubmission<B>>,
    first: bool,
    k: nat,
    f: DeviceTickets<B>,
)
    requires
        out_in_order(o0, k),
        in_flight_extended(o0, o1, first, k, f),
    ensures
        first_waiting(o1, k + 1) == first_waiting(o0, k),
{
    reveal(out_in_order);
    reveal(in_flight_extended);
    if first {
        assert(o1.drop_last().len() == o0.len());
        if o0.len() > 0 {
            assert(o1[0] == o1.drop_last()[0]);
        }
    } else {
        assert(o1.drop_last().len() == o0.drop_last().len());
        if o0.len() > 1 {
            assert(o1[0] == o1.drop_last()[0] && o0[0] == o0.drop_last()[0]);
        }
    }
}

/// `seen_right` after a record that reached the runner.
proof fn lemma_seen_after_submitted_record<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        path_state(p0, d),
        submitted_record_applied(p0, p1, d, w),
        plans_run(d, p1.lists.2),
    ensures
        seen_right(
            d,
            p1.sides,
            p1.lists,
            (p1.finished_records, p1.next),
            (p1.landed.len(), first_waiting(p1.in_flight, p1.next)),
        ),
{
    lemma_state(p0, d);
    let wait = (p0.landed.len(), first_waiting(p0.in_flight, p0.next));
    reveal(submitted_record_applied);
    assert(p0.sides.live()) by {
        reveal(crate::session::path::send::ask_right);
    }
    assert(grew(p0.sides, p1.sides) && p1.sides.live() == (w.runner_call.tickets is Some)) by {
        reveal(runner_said);
    }
    assert(seen_right(d, p0.sides, p0.lists, (p0.finished_records, p0.next), wait)) by {
        reveal(path_state);
    }
    assert(p0.lists.0.is_prefix_of(p1.lists.0) && p0.lists.2.is_prefix_of(p1.lists.2)) by {
        assert(p1.lists.0.subrange(0, p0.lists.0.len() as int) =~= p0.lists.0);
        assert(p1.lists.2.subrange(0, p0.lists.2.len() as int) =~= p0.lists.2);
    }
    assert(host_units_have_uploads(w.runner_call.record.ws)) by {
        reveal(works_give);
    }
    lemma_seen_kept(
        d,
        p0.host,
        (p0.sides, p1.sides),
        (p0.lists, p1.lists),
        (p0.finished_records, (p0.next, p1.next)),
        wait,
    );
    if let Some(t) = w.runner_call.tickets {
        assert(out_in_order(p0.in_flight, p0.next)) by {
            reveal(path_state);
            reveal(slots_right);
        }
        lemma_first_stays(p0.in_flight, p1.in_flight, w.request.starts_submission, p0.next, t.1);
    }
}

/// `seen_right` after a record that was refused before the runner: the logs are unchanged.
proof fn lemma_seen_refused<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
)
    requires
        path_state(p0, d),
        refused(p0, p1),
    ensures
        seen_right(
            d,
            p1.sides,
            p1.lists,
            (p1.finished_records, p1.next),
            (p1.landed.len(), first_waiting(p1.in_flight, p1.next)),
        ),
{
    lemma_state(p0, d);
    reveal(refused);
    let (s0, s1) = (p0.sides, p1.sides);
    assert(s1.logs() == s0.logs()) by {
        s0.lemma_logs_are_logs(s0.logs());
        reveal(Sides::logs_are);
        assert(s1.logs_are(s0.logs()));
        s1.lemma_logs_are_logs(s0.logs());
    }
    let (r0, r1) = (run_of(d, s0, p0.lists.2), run_of(d, s1, p1.lists.2));
    assert(p0.lists.2.len() == p0.lists.0.len()) by {
        reveal(listed);
        reveal(subs_fit);
    }
    assert(seen_right(
        d,
        s0,
        p0.lists,
        (p0.finished_records, p0.next),
        (p0.landed.len(), first_waiting(p0.in_flight, p0.next)),
    )) by {
        reveal(path_state);
    }
    reveal(seen_right);
    if p0.finished_records >= 1 {
        assert(p0.lists.2.is_prefix_of(p0.lists.2)) by {
            assert(p0.lists.2.subrange(0, p0.lists.2.len() as int) =~= p0.lists.2);
        }
        lemma_steps_upto(d, (s0, s1), p0.lists.2, p1.lists.2);
        assert(same_upto(r0, r1, (p0.finished_records - 1) as nat + 1)) by {
            reveal(same_upto);
        }
        assert(logs_extended(r0.logs, r1.logs)) by {
            reveal(logs_extended);
            assert forall|x: DeviceId| #[trigger]
                r0.logs.contains_key(x) implies r0.logs[x].is_prefix_of(r1.logs[x]) by {
                assert(r0.logs[x].subrange(0, r0.logs[x].len() as int) =~= r0.logs[x]);
            }
        }
        lemma_seen_upto_grew(d, r0, r1, (p0.finished_records - 1) as nat);
    }
}

/// **`seen_right` is preserved by every record**, whether submitted completely, submitted in part
/// or refused.
pub(in crate::session::path) proof fn lemma_seen_sent<B: Backend, K: HostKernel<B>>()
    ensures
        send_preserves_finished_records::<B, K>(),
{
    reveal(send_preserves_finished_records);
    assert forall|
        p0: PathView<B, K>,
        p1: PathView<B, K>,
        d: Deployment,
        w: Option<SubmittedInvocationStep<B, K>>,
    |
        path_state(p0, d) && #[trigger] sent_one(p0, p1, d, w) implies seen_right(
        d,
        p1.sides,
        p1.lists,
        (p1.finished_records, p1.next),
        (p1.landed.len(), first_waiting(p1.in_flight, p1.next)),
    ) by {
        lemma_plans_sent(p0, p1, d, w);
        reveal(sent_one);
        match w {
            Some(w) => lemma_seen_after_submitted_record(p0, p1, d, w),
            None => lemma_seen_refused(p0, p1, d),
        }
    }
}

} // verus!
