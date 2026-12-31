//! **How the path's calls keep the ends right**: what a record is given and leaves (`lemma_lent`,
//! `lemma_ends_sent`), what a wait or a read keeps (`lemma_ends_back`), and how taking in a record
//! adds its last end (`take_in`). What the ends say is in `ends`; this module applies it to the
//! path's state. The last lemma is the path's half of the statement about a copy that runs
//! concurrently with a step, for every run of the path (`lemma_path_waits_for_seen_records`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "statements and proofs: plain cargo strips what reads them"
    )
)]
use crate::session::path::ends::QueueEnds;
#[cfg(verus_keep_ghost)]
use {
    super::released_slots::{
        wait_or_read_applied,
        over::{ends_in, completions_match_tickets, InvocationCompletions},
        stands::stands,
    },
    crate::session::concurrent_copies::waits_for_seen_records,
    crate::session::control::planned::{kept_by_kind, record_planned, works_planned},
    crate::session::path::calls::path_later,
    crate::session::path::ends::*,
    crate::session::path::groups::*,
    crate::session::path::outs::is_copy,
    crate::session::path::send::{
        ask_right, in_flight_extended, placed_said, refused, runner_said, sent_one, sub_of,
        submitted_record_applied, works_give, SubmittedInvocationStep,
    },
    crate::session::path::released_slots::over::noted_more,
    crate::session::path::released_slots::seen::lemma_first_stays,
    crate::session::path::released_slots::stands::quiet,
    crate::session::path::view::PathView,
    crate::session::session_run::lemma_records_are,
    coral_runtime_runner::runner::record::between::{
        grew, lemma_record_tickets, lemma_grew_ended, lemma_last_ticket, lemma_places_in_order,
        ready_for_record, seen_listed, ticket_of, is_ticket_index, DeviceTickets, lemma_rests_none,
        lemma_ticket_end,
    },
    coral_runtime_runner::runner::record::for_path::{
        copies_host_cache_slot, lemma_gpu_owner, lemma_owner_before,
    },
    coral_runtime_runner::runner::record::kept::{
        lemma_submission_logged, submissions_logged, InvocationSubmission,
    },
    coral_runtime_runner::runner::record::listed::{
        lemma_listed_entries, lemma_listed_logged, listed, subs_fit,
    },
    coral_runtime_runner::runner::record::{log_of, occurrence, owner_id, LogOwner},
    coral_runtime_runner::runner::sides::Sides,
    coral_runtime_plugin::plugin::backend::{Backend, HostKernel},
    coral_runtime_plugin::plugin::held::{same_end, SeenEnd, HoldsDone},
    coral_spec::execution::plan_verifier::{is_host, Deployment},
    coral_spec::execution::memory::DeviceId,
    coral_spec::execution::run::Run,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- One kind a record
/// The items of each record on GPUs are either all copies of host cache slots, or none is.
#[verifier::opaque]
pub(super) open spec fn one_kind_each(recs: Seq<InvocationSubmission>) -> bool {
    forall|q: int, i: int, j: int|
        0 <= q < recs.len() && 0 <= i < recs[q].ws.len() && 0 <= j < recs[q].ws.len() && (
        #[trigger] recs[q].ws[i]).owner is Device && (#[trigger] recs[q].ws[j]).owner is Device
            ==> copies_host_cache_slot(recs[q].ws[i].work) == copies_host_cache_slot(
            recs[q].ws[j].work,
        )
}

/// `one_kind_each` holds for the path's records, by the kind of each record's plan.
pub(super) proof fn lemma_one_kind<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d),
    ensures
        one_kind_each(p.lists.0),
{
    reveal(one_kind_each);
    assert(works_planned(d, p.sides, p.host, p.opened.0, (p.lists.0, p.lists.2))) by {
        reveal(path_state);
        reveal(lists_right);
    }
    let l = (p.lists.0, p.lists.2);
    assert forall|q: int, i: int, j: int|
        0 <= q < l.0.len() && 0 <= i < l.0[q].ws.len() && 0 <= j < l.0[q].ws.len() && (
        #[trigger] l.0[q].ws[i]).owner is Device && (
        #[trigger] l.0[q].ws[j]).owner is Device implies copies_host_cache_slot(l.0[q].ws[i].work)
        == copies_host_cache_slot(l.0[q].ws[j].work) by {
        reveal(works_planned);
        assert(record_planned(d, p.sides, p.host, p.opened.0, l.0[q].k, l.1[q], l.0[q].ws));
        reveal(record_planned);
        reveal(kept_by_kind);
        assert(kept_by_kind(p.opened.0, l.1[q].plan, l.0[q].ws[i]) && kept_by_kind(
            p.opened.0,
            l.1[q].plan,
            l.0[q].ws[j],
        ));
    }
}

// ---------------------------------------------------------------- A record goes out
/// **The end that the path gives to its next record is one that the runner accepts, and the end of
/// a listed item.**
pub(super) proof fn lemma_lent<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    copies: bool,
    end: Option<SeenEnd>,
)
    requires
        path_state(p, d) && p.sides.live() && same_end(p.ends.other_queue_end(copies), end),
    ensures
        ready_for_record(p.sides, end, p.next) && seen_listed(p.sides, end, p.lists.0, p.lists.1),
{
    reveal(path_state);
    lemma_given_serves(
        p.sides,
        p.lists.0,
        p.lists.1,
        p.ends,
        (p.next, first_waiting(p.in_flight, p.next)),
        copies,
        end,
    );
}

/// **The ends after a record**: the path keeps the two that it had. The record waits for everything
/// that had been seen when it was submitted, whether it was submitted whole or in part.
pub(super) proof fn lemma_ends_sent<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: Option<SubmittedInvocationStep<B, K>>,
)
    requires
        path_state(p0, d) && sent_one(p0, p1, d, w),
    ensures
        ends_right(p1.sides, p1.lists.0, p1.ends, (p1.next, first_waiting(p1.in_flight, p1.next)))
            && records_wait_for_finished(p1.sides, p1.lists.0, p1.finished_at_submission),
{
    let recs = p0.lists.0;
    lemma_state(p0, d);
    lemma_listed_logged(p0.host, p0.sides, p0.lists, d);
    assert(ends_right(p0.sides, recs, p0.ends, (p0.next, first_waiting(p0.in_flight, p0.next)))
        && records_wait_for_finished(p0.sides, recs, p0.finished_at_submission)) by {
        reveal(path_state);
    }
    reveal(sent_one);
    match w {
        Some(y) => lemma_ends_after_submitted_record(p0, p1, d, y),
        None => {
            reveal(refused);
            lemma_grew_ended(p0.sides, p1.sides);
            lemma_handed_later((p0.sides, p1.sides), recs, p0.finished_at_submission);
            reveal(ends_right);
        },
    }
}

/// `lemma_ends_sent` for a record that reached the runner.
proof fn lemma_ends_after_submitted_record<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        path_state(p0, d) && submitted_record_applied(p0, p1, d, w),
        submissions_logged(p0.sides, p0.lists.0)
            && coral_runtime_runner::runner::record::kept::submissions_numbered(p0.lists.0),
        ends_right(p0.sides, p0.lists.0, p0.ends, (p0.next, first_waiting(p0.in_flight, p0.next)))
            && records_wait_for_finished(p0.sides, p0.lists.0, p0.finished_at_submission),
    ensures
        ends_right(p1.sides, p1.lists.0, p1.ends, (p1.next, first_waiting(p1.in_flight, p1.next)))
            && records_wait_for_finished(p1.sides, p1.lists.0, p1.finished_at_submission),
{
    let (recs, h, s) = (p0.lists.0, w.runner_call, (p0.sides, p1.sides));
    let first = first_waiting(p0.in_flight, p0.next);
    let copies = is_copy(p0, w.request.plan);
    lemma_state(p0, d);
    assert(p0.sides.live() && 0 <= w.request.plan) by {
        reveal(submitted_record_applied);
        reveal(ask_right);
    }
    super::released_slots::lemma_seen_before(p0, d);
    assert(first <= p0.next && out_in_order(p0.in_flight, p0.next)) by {
        reveal(path_state);
        reveal(slots_right);
        if p0.in_flight.len() > 0 {
            super::released_slots::lemma_in_order(p0.in_flight, p0.next, 0);
        }
    }
    reveal(submitted_record_applied);
    assert(placed_said(h) && grew(s.0, s.1) && p1.sides.live() == (h.tickets is Some)) by {
        reveal(runner_said);
    }
    assert forall|i: int|
        0 <= i < h.record.ws.len() && (
        #[trigger] h.record.ws[i]).owner is Device implies copies_host_cache_slot(
        h.record.ws[i].work,
    ) == copies by {
        reveal(works_give);
        reveal(record_planned);
        reveal(kept_by_kind);
        assert(kept_by_kind(p0.opened.0, sub_of(w.request, h.record.frame).plan, h.record.ws[i]));
    }
    assert(items_wait_for_records_before(s.1, recs.push(h.record), recs.len() as int, first)) by {
        reveal(placed_said);
        lemma_sent_record_waits(
            h.host,
            s,
            recs,
            p0.ends,
            (p0.next, first),
            (h.record, h.placed_count, copies),
            (h.slots.0, h.seen.0),
        );
    }
    lemma_items_wait_for_fewer(
        s.1,
        recs.push(h.record),
        recs.len() as int,
        first,
        p0.finished_records,
    );
    lemma_handed_more(s, recs, h.record, p0.finished_at_submission, p0.finished_records);
    assert(recs.is_prefix_of(p1.lists.0)) by {
        assert(p1.lists.0.subrange(0, recs.len() as int) =~= recs);
    }
    if let Some(t) = h.tickets {
        lemma_first_stays(p0.in_flight, p1.in_flight, w.request.starts_submission, p0.next, t.1);
        assert(ready_for_record(s.1, None, p1.next)) by {
            reveal(runner_said);
            reveal(crate::session::path::send::whole_said);
            lemma_rests_none(s.1, h.seen.1, p1.next);
        }
        lemma_ends_later(s, (recs, p1.lists.0), p0.ends, (p0.next, p1.next), first);
    } else {
        reveal(ends_right);
    }
}

// ---------------------------------------------------------------- A wait or a read
/// The ends are right for the sides that a wait has looked at.
pub(super) proof fn lemma_ends_seen<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    s: Sides<B>,
)
    requires
        path_state(p, d) && p.sides.live() && quiet(p.sides, s) && stands(p, d, s, p.free),
    ensures
        ends_right(s, p.lists.0, p.ends, (p.next, first_waiting(p.in_flight, p.next))),
{
    lemma_state(p, d);
    lemma_listed_logged(p.host, p.sides, p.lists, d);
    assert(p.lists.0.subrange(0, p.lists.0.len() as int) =~= p.lists.0);
    assert(first_waiting(p.in_flight, p.next) <= p.next) by {
        reveal(path_state);
        reveal(slots_right);
        if p.in_flight.len() > 0 {
            super::released_slots::lemma_in_order(p.in_flight, p.next, 0);
        }
    }
    assert(ready_for_record(s, None, p.next) && grew(p.sides, s)) by {
        reveal(stands);
        reveal(quiet);
    }
    reveal(path_state);
    lemma_ends_later(
        (p.sides, s),
        (p.lists.0, p.lists.0),
        p.ends,
        (p.next, p.next),
        first_waiting(p.in_flight, p.next),
    );
}

/// **The ends after a wait or a read**: if no record was taken in, they are the ones from before,
/// and the logs are longer. Which record waits for which does not change.
pub(super) proof fn lemma_ends_back<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    x: Option<coral_runtime_runner::runner::record::kept::LoggedHostRead>,
)
    requires
        path_state(p0, d) && wait_or_read_applied(p0, p1, d, x),
        slots_right(
            (p1.opened.1.raw, p1.opened.1.load_plan, p1.shapes()),
            p1.sides,
            p1.lists,
            p1.free,
            (p1.in_flight, p1.busy, p1.landed),
            (p1.depth, p1.next),
            p1.homes.at_open(),
        ),
        ends_right(p1.sides, p1.lists.0, p1.ends, (p1.next, first_waiting(p1.in_flight, p1.next)))
            || p1.ends == p0.ends && p1.in_flight == p0.in_flight,
    ensures
        ends_right(p1.sides, p1.lists.0, p1.ends, (p1.next, first_waiting(p1.in_flight, p1.next)))
            && records_wait_for_finished(p1.sides, p1.lists.0, p1.finished_at_submission),
{
    let (s, recs) = ((p0.sides, p1.sides), p0.lists.0);
    lemma_state(p0, d);
    lemma_listed_logged(p0.host, p0.sides, p0.lists, d);
    reveal(wait_or_read_applied);
    assert(records_wait_for_finished(p0.sides, recs, p0.finished_at_submission) && ends_right(
        p0.sides,
        recs,
        p0.ends,
        (p0.next, first_waiting(p0.in_flight, p0.next)),
    )) by {
        reveal(path_state);
    }
    lemma_handed_later(s, recs, p0.finished_at_submission);
    if p1.ends == p0.ends && p1.in_flight == p0.in_flight {
        if p1.sides.live() {
            let first = first_waiting(p0.in_flight, p0.next);
            assert(recs.subrange(0, recs.len() as int) =~= recs);
            assert(ready_for_record(p1.sides, None, p1.next) && first <= p0.next) by {
                reveal(slots_right);
                if p0.in_flight.len() > 0 {
                    super::released_slots::lemma_in_order(p1.in_flight, p1.next, 0);
                }
            }
            lemma_ends_later(s, (recs, recs), p0.ends, (p0.next, p1.next), first);
        } else {
            reveal(ends_right);
        }
    }
}

/// The ends stay right after a `Saw` was noted in the logs (`noted_more`).
pub(super) proof fn lemma_ends_noted<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    s: (Sides<B>, Sides<B>),
    e: QueueEnds,
    upto: nat,
)
    requires
        noted_more((p, d, upto), s.0, s.1) && stands(p, d, s.0, p.free) && upto <= p.lists.0.len(),
        ends_right(s.0, p.lists.0, e, (p.next, upto)),
    ensures
        ends_right(s.1, p.lists.0, e, (p.next, upto)),
{
    reveal(noted_more);
    assert(s.0.live() && listed(p.host, s.0, p.lists, d) && ready_for_record(s.1, None, p.next))
        by {
        reveal(stands);
    }
    lemma_listed_logged(p.host, s.0, p.lists, d);
    assert(p.lists.0.subrange(0, p.lists.0.len() as int) =~= p.lists.0);
    lemma_ends_later(s, (p.lists.0, p.lists.0), e, (p.next, p.next), upto);
}

// ---------------------------------------------------------------- A record is taken in
/// The index of ticket `w` of the record among the ends of its tickets.
spec fn ticket_end_index<B: Backend>(o: InvocationCompletions<B>, w: (int, int, int)) -> int {
    let (a, b, c) = (o.uploads@.len() as int, o.lasts@.len() as int, o.reads@.len() as int);
    if w.1 == 0 {
        w.2
    } else if w.1 == 1 {
        a + w.2
    } else if w.1 == 2 {
        a + b + w.2
    } else {
        a + b + c + w.2
    }
}

/// **Takes in record `g.2` of the path `g.0`**: the end of its last entry on the GPU becomes the
/// newest of its queue, whatever that entry is. `all` are the ends of its tickets. If the session
/// has more than one GPU, or the record has no item on the GPU, the ends do not change.
pub(super) proof fn take_in<B: Backend, K: HostKernel<B>>(
    tracked e: QueueEnds,
    tracked all: &Seq<SeenEnd>,
    g: (PathView<B, K>, Deployment, int),
    s: Sides<B>,
    of: (DeviceTickets<B>, InvocationCompletions<B>),
) -> (tracked r: QueueEnds)
    requires
        stands(g.0, g.1, s, g.0.free) && s.inv() && ends_right(
            s,
            g.0.lists.0,
            e,
            (g.0.next, g.2 as nat),
        ) && one_kind_each(g.0.lists.0),
        0 <= g.2 < g.0.lists.0.len() && record_tickets_current(s, g.0.lists.0, g.2, of.0)
            && completions_match_tickets(of.0, of.1) && ends_in(of.1, *all),
    ensures
        ends_right(s, g.0.lists.0, r, (g.0.next, (g.2 + 1) as nat)),
{
    let ((p, d, k), (f, o)) = (g, of);
    let recs = p.lists.0;
    let x = recs[k];
    assert(s.live() && listed(p.host, s, p.lists, d) && ready_for_record(s, None, p.next)) by {
        reveal(stands);
    }
    lemma_listed_logged(p.host, s, p.lists, d);
    lemma_listed_entries(p.host, s, p.lists, d);
    assert(x.k == k) by {
        reveal(coral_runtime_runner::runner::record::kept::submissions_numbered);
    }
    assert(sent_whole(recs, k)) by {
        reveal(record_tickets_current);
    }
    if s.devices().len() == 1 && exists|i: int|
        0 <= i < x.ws.len() && (#[trigger] x.ws[i]).owner is Device {
        let i = choose|i: int| 0 <= i < x.ws.len() && (#[trigger] x.ws[i]).owner is Device;
        reveal(record_tickets_current);
        let w = lemma_last_ticket(s, k as nat, x.ws, f, i);
        let (at, n) = (occurrence(k as nat, x.ws[w.0]), ticket_end_index(o, w));
        reveal(completions_match_tickets);
        let t = ticket_of(f, (w.1, w.2));
        let c = if w.1 == 0 {
            o.uploads@[w.2]@
        } else if w.1 == 1 {
            o.lasts@[w.2]@
        } else if w.1 == 2 {
            o.reads@[w.2]@
        } else {
            o.copies@[w.2]@
        };
        let tracked end = all.tracked_borrow(n).again();
        assert(end.done() == c.done());
        let m = lemma_ticket_end(s, p.next, t, at, c, end);
        let (owner, copies) = (x.ws[w.0].owner, copies_host_cache_slot(x.ws[w.0].work));
        lemma_submission_logged(s, recs, k, w.0);
        lemma_places_in_order(s, owner, (m, x.placed[w.0].1 as int), (at, at));
        lemma_places_in_order(s, owner, (x.placed[w.0].1 as int, m), (at, at));
        assert(end_of(s, recs, copies, end, (k, w.0))) by {
            reveal(end_of);
        }
        assert forall|j: int|
            0 <= j < x.placed.len() && (
            #[trigger] recs[k].ws[j]).owner is Device implies copies_host_cache_slot(
            recs[k].ws[j].work,
        ) == copies && (j == w.0 || coral_spec::execution::run::ref_lt(
            occurrence(k as nat, recs[k].ws[j]),
            occurrence(k as nat, recs[k].ws[w.0]),
        )) by {
            reveal(one_kind_each);
            lemma_submission_logged(s, recs, k, j);
            coral_runtime_runner::runner::record::for_path::lemma_one_gpu_owner(
                s,
                x.ws[j].owner,
                owner,
            );
            if j < w.0 {
                lemma_owner_before(k as nat, x.ws, j, w.0);
            }
        }
        let ghost e0 = e;
        let tracked r = e.with_newest_end(copies, end);
        lemma_newest_more(s, recs, (e0, r), p.next, (k, w.0), copies, end);
        r
    } else {
        assert forall|j: int| s.devices().len() == 1 && 0 <= j < recs[k].placed.len() implies !((
        #[trigger] recs[k].ws[j]).owner is Device) by {}
        lemma_newest_same(s, recs, e, p.next, k);
        e
    }
}

// ---------------------------------------------------------------- What a reader outside asks of
// the list
/// `handed` has a number for each record on the list, also for one that failed part way, and it is
/// at most the record's own.
pub proof fn lemma_handed_len<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d),
    ensures
        p.finished_at_submission.len() == p.lists.0.len() && p.lists.2.len() == p.lists.0.len(),
        forall|k: int|
            0 <= k < p.finished_at_submission.len() ==> #[trigger] p.finished_at_submission[k] <= k,
{
    lemma_state(p, d);
    assert(records_wait_for_finished(p.sides, p.lists.0, p.finished_at_submission)) by {
        reveal(path_state);
    }
    reveal(records_wait_for_finished);
    reveal(listed);
    reveal(subs_fit);
}

/// **After any call of the path** the old records keep their numbers, and each new one has at least
/// the number of records that had been seen finished before the call.
pub proof fn lemma_later_handed<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
)
    requires
        path_later(p0, p1),
    ensures
        p0.finished_at_submission.is_prefix_of(p1.finished_at_submission),
        forall|k: int|
            p0.finished_at_submission.len() <= k < p1.finished_at_submission.len()
                ==> #[trigger] p1.finished_at_submission[k] >= p0.finished_records,
{
    reveal(path_later);
    reveal(handed_later);
}

// ---------------------------------------------------------------- Every run of the path
/// **The path's half of the statement about a copy that runs concurrently with a step**
/// (`concurrent_copies::waits_for_seen_records`), for every run of the path: `handed` says for each
/// record how many records had been seen finished when it was submitted, and the record waits for
/// those. It holds if the session has one GPU, or if nothing is on a second queue
/// (`one_queue_per_gpu`). It does not depend on the numbers of the two queues.
pub proof fn lemma_path_waits_for_seen_records<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
)
    requires
        path_state(p, d) && is_run_of_path(p, d, r),
        p.sides.devices().len() == 1 || one_queue_per_gpu(d, r),
    ensures
        waits_for_seen_records(d, r, p.finished_at_submission),
{
    lemma_state(p, d);
    reveal(is_run_of_path);
    p.sides.lemma_logs_are_logs(r.logs);
    lemma_records_are(p.lists.2, r);
    assert(p.lists.2.len() == p.lists.0.len()) by {
        reveal(listed);
        reveal(subs_fit);
    }
    assert(records_wait_for_finished(p.sides, p.lists.0, p.finished_at_submission)) by {
        reveal(path_state);
    }
    assert forall|dev: DeviceId| #[trigger]
        r.logs.contains_key(dev) && !is_host(d.devices, dev) implies on_a_gpu(p.sides, dev) by {
        reveal(on_a_gpu);
        let x = lemma_gpu_owner(p.sides, d, dev);
    }
    lemma_waits_for_seen_records(p.host, p.sides, p.lists, d, r, p.finished_at_submission);
}

} // verus!
