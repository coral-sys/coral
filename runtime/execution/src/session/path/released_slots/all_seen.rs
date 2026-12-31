//! **A finished record counts as seen.** Once each of its tickets was noted, every entry of the
//! record has an entry at or after it on its own queue that was seen to finish (`record_done`).
//! Once its outboxes were read too, `seen_upto` includes the record (`lemma_seen_all`).
#[cfg(verus_keep_ghost)]
use super::stands::stands;
#[cfg(verus_keep_ghost)]
use crate::session::control::planned::{exits_of, lemma_planned_cover, works_planned};
#[cfg(verus_keep_ghost)]
use crate::session::opened_ok::{lemma_opened_keys, lemma_opened_orders, opened_ok};
#[cfg(verus_keep_ghost)]
use crate::session::path::groups::*;
#[cfg(verus_keep_ghost)]
use crate::session::path::view::{PathLists, PathView};
#[cfg(verus_keep_ghost)]
use crate::session::records_seen::{entry_seen, seen_upto};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::host_units::PlanRead;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::plan_meet::{lemma_read_of_at, read_of as read_unit};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::between::{
    all_tickets_seen, finished_from, grew, lemma_device_entry_finished, lemma_finished_grew,
    lemma_finished_in_run, one_queue_each, lemma_reads_listed, lemma_work_owners, listed_events,
    DeviceTickets,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::kept::{
    lemma_submission_logged, submissions_numbered, InvocationSubmission,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::last_use::fills_seen::lemma_host_entry_finished;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::last_use::{lemma_read_place, slot_uses_knew_earlier};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::{
    lemma_listed_logged, lemma_log_of_owners, lemma_read_listed_terms, lemma_reads_named_at,
    listed, reads_named, subs_fit,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::logged_all::{
    lemma_part_listed, lemma_steps_of_subs, steps_of_subs,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::reads_planned::{
    lemma_read_planned_terms, lemma_reads_planned_at, reads_planned,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{
    lemma_item_parts, occurrence, owner_id, owner_in, LogOwner, TransferSlots,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::sides::Sides;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{contract_of, launched_on, Deployment};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::{plans_run, BodyValues};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{entry_stream, event_of, is_event, logged, parts, EventRef, Run};
use vstd::prelude::*;

verus! {

/// Every entry of record `x` has an entry at or after it on its own queue that was seen to finish.
/// So a copy is over only when its own queue was seen that far, not when the end of a later step
/// was seen (`records_seen::lemma_other_queue_refused`).
#[verifier::opaque]
pub(super) open spec fn record_done<B: Backend>(s: Sides<B>, x: InvocationSubmission) -> bool {
    forall|i: int|
        0 <= i < x.placed.len() ==> finished_from(
            s,
            (#[trigger] x.placed[i]).0,
            x.placed[i].1 as int,
        )
}

/// `record_done` still holds in longer logs.
pub(super) proof fn lemma_done_grew<B: Backend>(s0: Sides<B>, s1: Sides<B>, x: InvocationSubmission)
    requires
        record_done(s0, x),
        grew(s0, s1),
    ensures
        record_done(s1, x),
{
    reveal(record_done);
    assert forall|i: int| 0 <= i < x.placed.len() implies finished_from(
        s1,
        (#[trigger] x.placed[i]).0,
        x.placed[i].1 as int,
    ) by {
        lemma_finished_grew(s0, s1, x.placed[i].0, x.placed[i].1 as int);
    }
}

/// **A record is done once all its tickets were noted.** An entry of a GPU is covered by the ticket
/// of the record's last event there, which is on the same queue. An entry of a host unit is covered
/// by the upload after it.
pub(super) proof fn lemma_record_done<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    s: Sides<B>,
    k: int,
    f: DeviceTickets<B>,
)
    requires
        stands(p, d, s, p.free) && s.inv(),
        0 <= k < p.lists.0.len() && record_tickets_current(s, p.lists.0, k, f) && all_tickets_seen(
            s,
            f,
        ),
        host_units_have_uploads(p.lists.0[k].ws) && one_queue_each(p.lists.0[k].ws),
    ensures
        record_done(s, p.lists.0[k]),
{
    reveal(stands);
    reveal(record_tickets_current);
    reveal(record_done);
    let x = p.lists.0[k];
    lemma_work_owners(p.host, s, p.lists, d, k);
    assert forall|i: int| 0 <= i < x.placed.len() implies finished_from(
        s,
        (#[trigger] x.placed[i]).0,
        x.placed[i].1 as int,
    ) by {
        if x.ws[i].work is Host {
            reveal(host_units_have_uploads);
            let up = choose|up: int| i < up < x.ws.len() && (#[trigger] x.ws[up]).work is Upload;
            lemma_host_entry_finished(p.host, s, p.lists, d, k, i, up);
        } else {
            assert(x.ws[i].owner is Device);
            lemma_device_entry_finished(p.host, s, p.lists, d, k, f, i);
        }
    }
}

/// `finished_from` in terms of the path's run.
pub(super) proof fn lemma_from_run<B: Backend>(
    d: Deployment,
    s: Sides<B>,
    l: PathLists,
    owner: LogOwner,
    n: int,
)
    requires
        s.inv() && finished_from(s, owner, n),
    ensures
        seen_from_on(run_of(d, s, l.2), owner_id(s, owner), n),
{
    let r = run_of(d, s, l.2);
    let m = lemma_finished_in_run(s, r, owner, n);
    assert(entry_seen(r, owner_id(s, owner), m)) by {
        reveal(entry_seen);
    }
    reveal(seen_from_on);
}

/// `record_done` in terms of the path's run: the record is seen.
pub(super) proof fn lemma_done_seen<B: Backend>(
    d: Deployment,
    s: Sides<B>,
    l: PathLists,
    x: InvocationSubmission,
)
    requires
        s.inv() && record_done(s, x),
    ensures
        record_seen(run_of(d, s, l.2), s, x),
{
    reveal(record_done);
    reveal(record_seen);
    assert forall|i: int| 0 <= i < x.placed.len() implies seen_from_on(
        run_of(d, s, l.2),
        owner_id(s, (#[trigger] x.placed[i]).0),
        x.placed[i].1 as int,
    ) by {
        lemma_from_run(d, s, l, x.placed[i].0, x.placed[i].1 as int);
    }
}

// ---------------------------------------------------------------- Every part of a record
/// What `seen_upto` asks for one part.
spec fn part_seen(r: Run, dev: DeviceId, e: EventRef) -> bool {
    exists|m: int, m2: int|
        #![trigger logged(r.logs, dev, m, e), entry_seen(r, dev, m2)]
        logged(r.logs, dev, m, e) && m <= m2 && entry_stream(r.logs[dev][m2]) == entry_stream(
            r.logs[dev][m],
        ) && entry_seen(r, dev, m2)
}

/// A part is seen if an entry of `owner` holds its event `e`, and an entry at or after that one was
/// seen to finish.
proof fn lemma_part_at<B: Backend>(s: Sides<B>, r: Run, owner: LogOwner, n: int, e: EventRef)
    requires
        s.inv() && owner_in(s, owner) && r.logs == s.logs(),
        0 <= n < coral_runtime_runner::runner::record::log_of(s, owner).len(),
        coral_spec::execution::run::entry_has(
            coral_runtime_runner::runner::record::log_of(s, owner)[n],
            e,
        ),
        seen_from_on(r, owner_id(s, owner), n),
    ensures
        part_seen(r, owner_id(s, owner), e),
{
    coral_runtime_runner::runner::record::between::lemma_owner_log(s, owner);
    reveal(seen_from_on);
    let dev = owner_id(s, owner);
    let m2 = choose|m2: int|
        0 <= n <= m2 && entry_stream(r.logs[dev][m2]) == entry_stream(r.logs[dev][n])
            && #[trigger] entry_seen(r, dev, m2);
    assert(logged(r.logs, owner_id(s, owner), n, e));
}

/// **What the path must know to count the records below `first` as seen**: that they were submitted
/// whole and seen to finish, and that each of their outboxes was read.
#[verifier::opaque]
pub(super) open spec fn all_read<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    s: Sides<B>,
    first: nat,
) -> bool {
    let (r, xs) = (run_of(d, s, p.lists.2), exits_of(p.opened.0));
    &&& s.inv() && listed(p.host, s, p.lists, d) && plans_run(d, p.lists.2)
        && slot_uses_knew_earlier(s, (p.lists.0, p.lists.1))
    &&& opened_ok::<B, K>(p.opened.0, p.opened.1, p.host.0) && p.opened.1.deployment == d
        && works_planned(d, s, p.host, p.opened.0, (p.lists.0, p.lists.2))
    &&& first <= p.lists.0.len() && p.finished_records <= first && (p.finished_records >= 1
        ==> seen_upto(d, r, (p.finished_records - 1) as nat))
    &&& forall|q: int|
        p.finished_records <= q < first ==> #[trigger] sent_whole(p.lists.0, q) && record_seen(
            r,
            s,
            p.lists.0[q],
        )
    &&& forall|q: int|
        0 <= q < p.lists.1.len() ==> seen_from_on(
            r,
            owner_id(s, LogOwner::Host((#[trigger] p.lists.1[q]).j)),
            p.lists.1[q].n as int,
        )
    // Each readback was read. `host_reads_right` says how many a plan has, and that each listed
    // read is of a unit that verified startup listed.
    &&& host_reads_right(p.opened.0, s, p.lists)
    &&& forall|k: int, i: int|
        #![trigger p.lists.0[k].ws[i]]
        0 <= k < first && 0 <= i < p.lists.0[k].ws.len() && p.lists.0[k].ws[i].work is Read
            ==> exists|q: int| #[trigger] read_of(p.lists, k, i, q)
}

/// One part of a record is seen: by its item's entry, or, for the unit that reads an exit fact, by
/// the entry of the host read.
proof fn lemma_one_part<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    s: Sides<B>,
    first: nat,
    e: EventRef,
    dev: DeviceId,
)
    requires
        all_read(p, d, s, first),
        p.finished_records <= e.step < first,
        is_event(d, run_of(d, s, p.lists.2), e) && parts(d, run_of(d, s, p.lists.2), e).contains(
            dev,
        ),
        steps_of_subs(d, run_of(d, s, p.lists.2), p.lists.2),
    ensures
        part_seen(run_of(d, s, p.lists.2), dev, e),
{
    let (r, l, k, xs) = (run_of(d, s, p.lists.2), p.lists, e.step as int, exits_of(p.opened.0));
    reveal(all_read);
    let plan = l.2[k].plan as int;
    assert(l.0.len() == l.2.len() && reads_named(s, l.0, l.1) && reads_planned(d, s, l.2, l.1)
        && submissions_numbered(l.0)) by {
        reveal(listed);
        reveal(subs_fit);
    }
    assert(r.invocations[k].plan == plan) by {
        reveal(steps_of_subs);
    }
    assert(sent_whole(l.0, k));
    if !read_unit(xs(plan), e.unit as int) {
        lemma_planned_cover(d, s, p.host, p.opened.0, (l.0, l.2));
        let i = lemma_part_listed(d, r, s, xs, (l.0, l.2), e, dev);
        lemma_listed_logged(p.host, s, l, d);
        lemma_submission_logged(s, l.0, k, i);
        assert(l.0[k].k == k) by {
            reveal(submissions_numbered);
        }
        assert(seen_from_on(r, owner_id(s, l.0[k].placed[i].0), l.0[k].placed[i].1 as int)) by {
            reveal(record_seen);
        }
        lemma_part_at(s, r, l.0[k].placed[i].0, l.0[k].placed[i].1 as int, e);
    } else {
        lemma_read_part(p, d, s, first, e, dev);
    }
}

/// The part of the unit that reads the exit fact is seen.
proof fn lemma_read_part<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    s: Sides<B>,
    first: nat,
    e: EventRef,
    dev: DeviceId,
)
    requires
        all_read(p, d, s, first),
        p.finished_records <= e.step < first,
        is_event(d, run_of(d, s, p.lists.2), e) && parts(d, run_of(d, s, p.lists.2), e).contains(
            dev,
        ),
        steps_of_subs(d, run_of(d, s, p.lists.2), p.lists.2),
        read_unit(exits_of(p.opened.0)(p.lists.2[e.step as int].plan as int), e.unit as int),
    ensures
        part_seen(run_of(d, s, p.lists.2), dev, e),
{
    broadcast use vstd::iset::group_iset_lemmas;

    let (r, l, k, xs) = (run_of(d, s, p.lists.2), p.lists, e.step as int, exits_of(p.opened.0));
    let plan = l.2[k].plan;
    reveal(all_read);
    assert(l.0.len() == l.2.len() && reads_named(s, l.0, l.1) && reads_planned(d, s, l.2, l.1)
        && submissions_numbered(l.0)) by {
        reveal(listed);
        reveal(subs_fit);
    }
    assert(r.invocations[k].plan == plan && plan < d.plans.len()) by {
        reveal(steps_of_subs);
    }
    lemma_one_read(p, plan as int);
    assert(xs(plan as int).len() > 0) by {
        lemma_read_of_at(xs(plan as int), e.unit as int);
    }
    let rs = listed_events(l.0[k].ws, true, l.0[k].ws.len() as int);
    assert(rs.len() > 0) by {
        reveal(host_reads_right);
        assert(read_lands(p.opened.0, plan as int, l.0[k].ws));
        reveal(read_lands);
    }
    lemma_reads_listed(l.0[k].ws, l.0[k].ws.len() as int);
    let i = rs[0] as int;
    assert(l.0[k].ws[i].work is Read);
    let q = choose|q: int| #[trigger] read_of(l, k, i, q);
    let y = l.1[q];
    lemma_reads_named_at(s, l.0, l.1, q);
    let (k2, i2) = lemma_read_listed_terms(s, l.0, y);
    assert(l.0[k].k == k && l.0[k2].k == k2) by {
        reveal(submissions_numbered);
    }
    lemma_item_parts(s, k as nat, l.0[k].ws[i]);
    lemma_item_parts(s, k2 as nat, l.0[k2].ws[i2]);
    assert(y.at.step == k);
    lemma_reads_planned_at(d, s, l.2, l.1, q);
    lemma_read_planned_terms(d, s, l.2, y);
    assert(read_unit(xs(plan as int), y.at.unit as int)) by {
        reveal(host_reads_right);
        assert(l.1[q] == y);
    }
    lemma_one_unit(xs(plan as int), e.unit as int, y.at.unit as int);
    assert(e == y.at && dev == s.hosts()[y.j as int].host()) by {
        assert(event_of(d, r, e) == contract_of(d, plan, e.unit as int).events[e.local as int]);
        assert(launched_on(event_of(d, r, e), dev));
    }
    lemma_read_place(s, (l.0, l.1), q);
    lemma_log_of_owners(s);
    let owner = LogOwner::Host(y.j);
    assert(owner_in(s, owner));
    assert(coral_spec::execution::run::entry_has(s.hosts()[y.j as int].log()[y.n as int], e)) by {
        reveal(coral_spec::execution::run::entry_has);
    }
    lemma_part_at(s, r, owner, y.n as int, e);
}

/// Each plan has at most one unit in which the host reads.
pub(super) proof fn lemma_one_read<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, q: int)
    requires
        opened_ok::<B, K>(p.opened.0, p.opened.1, p.host.0),
        0 <= q < p.opened.1.deployment.plans.len(),
    ensures
        exits_of(p.opened.0)(q).len() <= 1,
        q < p.opened.0.spec_plans().len(),
{
    let xs = exits_of(p.opened.0);
    lemma_opened_keys::<B, K>(p.opened.0, p.opened.1, p.host.0);
    assert(p.opened.0.spec_plans().len() == p.opened.1.raw.plans@.len()) by {
        reveal(opened_ok);
    }
    lemma_opened_orders::<B, K>(p.opened.0, p.opened.1, p.host.0, xs);
    assert(xs(q).len() <= 1);
}

/// A list with at most one unit has no two different ones.
proof fn lemma_one_unit(xs: Seq<PlanRead>, u: int, v: int)
    requires
        read_unit(xs, u) && read_unit(xs, v),
        xs.len() <= 1,
    ensures
        u == v,
{
    lemma_read_of_at(xs, u);
    lemma_read_of_at(xs, v);
}

/// **Every record below `first` counts as seen.**
pub(super) proof fn lemma_seen_all<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    s: Sides<B>,
    first: nat,
)
    requires
        all_read(p, d, s, first) && first >= 1,
    ensures
        seen_upto(d, run_of(d, s, p.lists.2), (first - 1) as nat),
{
    let r = run_of(d, s, p.lists.2);
    assert(steps_of_subs(d, r, p.lists.2)) by {
        reveal(all_read);
        lemma_steps_of_subs(d, r, p.lists.2, arbitrary::<BodyValues>());
    }
    assert forall|k2: int, u: int, j: int, dev: DeviceId|
        0 <= k2 <= first - 1 && k2 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len()
            && 0 <= j < r.invocations[k2].units[u].events.len() && #[trigger] parts(
            d,
            r,
            EventRef { step: k2 as nat, unit: u as nat, local: j as nat },
        ).contains(dev) implies part_seen(
        r,
        dev,
        EventRef { step: k2 as nat, unit: u as nat, local: j as nat },
    ) by {
        let e = EventRef { step: k2 as nat, unit: u as nat, local: j as nat };
        if k2 < p.finished_records {
            reveal(all_read);
            reveal(seen_upto);
        } else {
            assert(is_event(d, r, e)) by {
                reveal(steps_of_subs);
                assert(r.invocations[k2].units[u].events.len() == contract_of(
                    d,
                    r.invocations[k2].plan,
                    u,
                ).events.len());
            }
            lemma_one_part(p, d, s, first, e, dev);
        }
    }
    reveal(seen_upto);
}

} // verus!
