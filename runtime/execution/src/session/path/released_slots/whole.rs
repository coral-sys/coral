//! **The oldest submission, record by record**: observing that all of it has finished
//! (`observe_submission`), noting that on the logs (`submission_noted`), and returning its slots
//! (`release_submission_slots`).
use super::record_slots::release_record_slots;
use super::over::{note_record, record_ends, observe_record, InvocationCompletions};
use crate::session::path::ends::QueueEnds;
#[cfg(verus_keep_ghost)]
use crate::session::path::ends_kept::{lemma_ends_noted, one_kind_each, take_in};
#[cfg(verus_keep_ghost)]
use crate::session::path::ends::ends_right;
use crate::session::path::view::PathView;
use crate::session::path::InFlightSubmission;
use coral_runtime_runner::runner::record::between::FinishedReadback;
use coral_runtime_runner::runner::record::TransferSlots;
use coral_runtime_runner::runner::sides::Sides;
use coral_runtime_plugin::plugin::backend::{Backend, Fault, HostKernel};
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use {
    super::all_seen::*,
    super::moves::*,
    super::over::{lemma_all_of, noted_more, completions_match_tickets},
    super::stands::*,
    crate::session::path::groups::*,
    crate::session::path::busy_ranges,
    crate::session::path::host_cache_slots::{lemma_kept_first_gone, lemma_kept_without},
    coral_runtime_runner::runner::record::between::{
        grew, lemma_grew_same, lemma_grew_trans, lemma_finished_readback, lemma_record_tickets,
        lemma_reads_listed, lemma_readers_later, lemma_start, listed_events, one_queue_each,
        ready_for_record, lemma_ticket_grew, DeviceTickets,
    },
    coral_runtime_runner::runner::record::last_use::slots_apart,
    coral_runtime_runner::runner::record::{occurrence, record_start},
};
use vstd::prelude::*;

verus! {

/// The completions of a submission's records, one entry per record.
#[verifier::opaque]
pub(super) open spec fn completions_match_submission<B: Backend>(
    fs: Seq<DeviceTickets<B>>,
    os: Seq<InvocationCompletions<B>>,
) -> bool {
    os.len() == fs.len() && forall|j: int|
        0 <= j < fs.len() ==> completions_match_tickets(fs[j], #[trigger] os[j])
}

/// The tickets of record `j` of the oldest submission belong to that record.
proof fn lemma_oldest_record_tickets_current<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    s: Sides<B>,
    free: Seq<TransferSlots<B>>,
    j: int,
)
    requires
        stands(p, d, s, free),
        p.in_flight.len() > 0 && 0 <= j < p.in_flight[0].tickets_by_record@.len() && first_of(
            p.in_flight[0],
        ) >= 0,
    ensures
        record_tickets_current(
            s,
            p.lists.0,
            first_of(p.in_flight[0]) + j,
            p.in_flight[0].tickets_by_record@[j],
        ),
        0 <= first_of(p.in_flight[0]) + j < p.lists.0.len(),
{
    reveal(stands);
    reveal(submission_tickets_current);
    assert(record_tickets_current(
        s,
        p.lists.0,
        first_of(p.in_flight[0]) + j,
        p.in_flight[0].tickets_by_record@[j],
    ));
    reveal(record_tickets_current);
}

/// **Whether all work of the oldest submission has finished**, on every GPU. `wait`: waits until it
/// has. After an error the session is over.
pub(super) fn observe_submission<B: Backend, K: HostKernel<B>>(
    sides: &mut Sides<B>,
    x: &InFlightSubmission<B>,
    wait: bool,
    g: Ghost<(PathView<B, K>, Deployment)>,
) -> (r: Result<Option<Vec<InvocationCompletions<B>>>, (usize, Fault)>)
    requires
        stands(g@.0, g@.1, *old(sides), g@.0.free) && old(sides).inv(),
        g@.0.in_flight.len() > 0 && g@.0.in_flight[0] == *x && first_of(*x) >= 0,
    ensures
        quiet(*old(sides), *final(sides)) && final(sides).inv(),
        final(sides).live() == (r is Ok) && (wait && r is Ok ==> r->Ok_0 is Some),
        r is Ok ==> stands(g@.0, g@.1, *final(sides), g@.0.free),
        r matches Ok(Some(os)) ==> completions_match_submission(x.tickets_by_record@, os@),
{
    let ghost (s0, p, d) = (*sides, g@.0, g@.1);
    let mut out: Vec<InvocationCompletions<B>> = Vec::with_capacity(x.tickets_by_record.len());
    let mut i: usize = 0;
    proof {
        lemma_quiet_same(s0);
        reveal(stands);
    }
    while i < x.tickets_by_record.len()
        invariant
            i <= x.tickets_by_record@.len() && out@.len() == i && s0 == *old(sides) && g@ == (p, d),
            quiet(s0, *sides) && sides.inv() && sides.live(),
            stands(p, d, *sides, p.free),
            p.in_flight.len() > 0 && p.in_flight[0] == *x && first_of(*x) >= 0,
            forall|j: int|
                0 <= j < i ==> completions_match_tickets(
                    x.tickets_by_record@[j],
                    #[trigger] out@[j],
                ),
        decreases x.tickets_by_record@.len() - i,
    {
        let ghost s1 = *sides;
        let ghost k = first_of(*x) + i;
        proof {
            lemma_oldest_record_tickets_current(p, d, s1, p.free, i as int);
            lemma_all_of(s1, p.lists.0, k, x.tickets_by_record@[i as int]);
        }
        let r = observe_record::<B, K>(
            sides,
            &x.tickets_by_record[i],
            wait,
            Ghost((p, d, k as nat)),
        );
        proof {
            lemma_quiet_trans(s0, s1, *sides);
        }
        match r {
            Ok(Some(o)) => out.push(o),
            Ok(None) => return Ok(None),
            Err(e) => return Err(e),
        }
        i += 1;
    }
    proof {
        reveal(completions_match_submission);
    }
    Ok(Some(out))
}

/// **Notes on the logs that every record of the submission was seen to finish.** `now` has the last
/// seen end of each queue, and the end of each record's last entry replaces the one of its queue.
pub(super) fn submission_noted<B: Backend, K: HostKernel<B>>(
    sides: &mut Sides<B>,
    x: &InFlightSubmission<B>,
    os: &[InvocationCompletions<B>],
    now: Tracked<QueueEnds>,
    g: Ghost<(PathView<B, K>, Deployment)>,
) -> (r: Tracked<QueueEnds>)
    requires
        ends_right(*old(sides), g@.0.lists.0, now@, (g@.0.next, first_of(*x) as nat))
            && one_kind_each(g@.0.lists.0) && x.last + 1 <= g@.0.lists.0.len(),
        stands(g@.0, g@.1, *old(sides), g@.0.free) && old(sides).inv() && old(sides).live(),
        g@.0.in_flight.len() > 0 && g@.0.in_flight[0] == *x && first_of(*x) >= 0,
        completions_match_submission(x.tickets_by_record@, os@),
        forall|q: int|
            0 <= q < g@.0.lists.0.len() ==> host_units_have_uploads((#[trigger] g@.0.lists.0[q]).ws)
                && one_queue_each(g@.0.lists.0[q].ws),
    ensures
        noted_more((g@.0, g@.1, 0), *old(sides), *final(sides)),
        forall|q: int|
            first_of(*x) <= q <= x.last ==> record_done(*final(sides), #[trigger] g@.0.lists.0[q]),
        ends_right(*final(sides), g@.0.lists.0, r@, (g@.0.next, (x.last + 1) as nat)),
{
    let ghost (s0, p, d) = (*sides, g@.0, g@.1);
    let tracked mut ends = now.get();
    let mut i: usize = 0;
    proof {
        lemma_grew_same(s0);
        reveal(noted_more);
        reveal(completions_match_submission);
    }
    while i < x.tickets_by_record.len()
        invariant
            i <= x.tickets_by_record@.len() == os@.len() && g@ == (p, d),
            noted_more((p, d, 0), s0, *sides),
            p.in_flight.len() > 0 && p.in_flight[0] == *x && first_of(*x) >= 0,
            forall|j: int|
                0 <= j < x.tickets_by_record@.len() ==> completions_match_tickets(
                    x.tickets_by_record@[j],
                    #[trigger] os@[j],
                ),
            forall|q: int|
                0 <= q < p.lists.0.len() ==> host_units_have_uploads((#[trigger] p.lists.0[q]).ws)
                    && one_queue_each(p.lists.0[q].ws),
            forall|q: int|
                first_of(*x) <= q < first_of(*x) + i ==> record_done(
                    *sides,
                    #[trigger] p.lists.0[q],
                ),
            ends_right(*sides, p.lists.0, ends, (p.next, (first_of(*x) + i) as nat))
                && one_kind_each(p.lists.0) && x.last + 1 <= p.lists.0.len(),
        decreases x.tickets_by_record@.len() - i,
    {
        let ghost s1 = *sides;
        let ghost k = first_of(*x) + i;
        proof {
            reveal(noted_more);
            lemma_grew_same(s1);
            lemma_oldest_record_tickets_current(p, d, s1, p.free, i as int);
            lemma_all_of(s1, p.lists.0, k, x.tickets_by_record@[i as int]);
            assert(completions_match_tickets(x.tickets_by_record@[i as int], os@[i as int]));
        }
        note_record::<B, K>(sides, &x.tickets_by_record[i], &os[i], Ghost((p, d, k as nat)));
        let Tracked(all) = record_ends::<B>(&os[i]);
        proof {
            let s2 = *sides;
            lemma_ends_noted(p, d, (s1, s2), ends, k as nat);
            lemma_oldest_record_tickets_current(p, d, s2, p.free, i as int);
            ends =
            take_in(ends, &all, (p, d, k), s2, (x.tickets_by_record@[i as int], os@[i as int]));
            lemma_grew_trans(s0, s1, s2);
            lemma_record_done(p, d, s2, k, x.tickets_by_record@[i as int]);
            assert forall|q: int| first_of(*x) <= q < first_of(*x) + i + 1 implies record_done(
                s2,
                #[trigger] p.lists.0[q],
            ) by {
                if q < k {
                    lemma_done_grew(s1, s2, p.lists.0[q]);
                }
            }
        }
        i += 1;
    }
    Tracked(ends)
}

// ---------------------------------------------------------------- One record comes back
/// The outbox of a finished readback is one that the host may read.
proof fn lemma_box_waits<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    s: Sides<B>,
    k: int,
    f: DeviceTickets<B>,
    l: FinishedReadback<B>,
    j: int,
)
    requires
        ready_for_record(s, None, p.next) && record_tickets_current(s, p.lists.0, k, f) && k >= 0,
        0 <= j < f.reads@.len() && outbox_is_of_ticket(f.reads@[j], l),
    ensures
        outbox_of(
            s,
            p.lists.0,
            (
                (
                    k as nat,
                    listed_events(p.lists.0[k].ws, true, p.lists.0[k].ws.len() as int)[j] as int,
                ),
                l,
            ),
        ),
        f.reads@.len() == listed_events(p.lists.0[k].ws, true, p.lists.0[k].ws.len() as int).len(),
{
    reveal(record_tickets_current);
    reveal(outbox_of);
    let ws = p.lists.0[k].ws;
    let rs = listed_events(ws, true, ws.len() as int);
    let i = rs[j] as int;
    lemma_record_tickets(s, k as nat, ws, f);
    lemma_reads_listed(ws, ws.len() as int);
    lemma_finished_readback(
        s,
        None,
        p.next,
        f.reads@[j],
        occurrence(k as nat, ws[i]),
        ws[i].work->Read_dst,
        l,
    );
}

/// **`stands` and `landed_right` hold after a record returned its slots.**
proof fn lemma_stands_gone<B: Backend, K: HostKernel<B>>(
    q0: PathView<B, K>,
    q1: PathView<B, K>,
    d: Deployment,
    s: Sides<B>,
    f: DeviceTickets<B>,
)
    requires
        stands(q0, d, s, q1.free) && s.inv(),
        first_record_released(q0, q1, f) && first_of(q0.in_flight[0]) >= 0,
        record_tickets_current(s, q0.lists.0, first_of(q0.in_flight[0]), f),
        landed_right(s, q0.lists, q0.landed, first_waiting(q0.in_flight, q0.next)),
    ensures
        stands(q1, d, s, q1.free),
        landed_right(s, q1.lists, q1.landed, first_waiting(q1.in_flight, q1.next)),
{
    let (l, k) = (q0.lists, first_of(q0.in_flight[0]));
    let ws = l.0[k].ws;
    let rs = listed_events(ws, true, ws.len() as int);
    reveal(stands);
    reveal(first_record_released);
    lemma_kept_first_gone(s, (l.0, l.1), q1.free, (q0.in_flight, q1.in_flight), q0.next);
    assert(first_waiting(q1.in_flight, q1.next) == k + 1 && first_waiting(q0.in_flight, q0.next)
        == k);
    assert(submission_tickets_current(s, l.0, q1.in_flight)) by {
        reveal(submission_tickets_current);
        assert forall|i: int, j: int|
            0 <= i < q1.in_flight.len() && 0 <= j
                < q1.in_flight[i].tickets_by_record@.len() implies record_tickets_current(
            s,
            l.0,
            first_of(q1.in_flight[i]) + j,
            #[trigger] q1.in_flight[i].tickets_by_record@[j],
        ) by {
            if i == 0 {
                assert(record_tickets_current(
                    s,
                    l.0,
                    first_of(q0.in_flight[0]) + (j + 1),
                    q0.in_flight[0].tickets_by_record@[j + 1],
                ));
            } else {
                assert(q1.in_flight.drop_first()[i - 1] == q1.in_flight[i]
                    && q0.in_flight.drop_first()[i - 1] == q0.in_flight[i]);
                assert(record_tickets_current(
                    s,
                    l.0,
                    first_of(q0.in_flight[i]) + j,
                    q0.in_flight[i].tickets_by_record@[j],
                ));
            }
        }
    }
    assert forall|j: int| 0 <= j < q1.landed.len() implies #[trigger] outbox_of(
        s,
        l.0,
        q1.landed[j],
    ) by {
        assert(outbox_is_of_ticket(f.reads@[j], q1.landed[j].1));
        lemma_box_waits(q0, s, k, f, q1.landed[j].1, j);
    }
    lemma_start((k + 1) as nat, record_start(k as nat));
    lemma_grew_same(s);
    lemma_readers_later(s, s, readers_until(q0), readers_until(q1));
    reveal(landed_right);
    lemma_reads_listed(ws, ws.len() as int);
    assert forall|k2: int, i: int|
        #![trigger l.0[k2].ws[i]]
        0 <= k2 < k + 1 && 0 <= i < l.0[k2].ws.len() && l.0[k2].ws[i].work is Read implies (exists|
        q: int,
    | #[trigger]
        read_of(l, k2, i, q)) || exists|m: int|
        0 <= m < q1.landed.len() && (#[trigger] q1.landed[m]).0 == (k2 as nat, i) by {
        if k2 == k {
            assert(rs.contains(i as nat));
            let m = choose|m: int| 0 <= m < rs.len() && rs[m] == i as nat;
            assert(q1.landed[m].0 == (k as nat, i));
        }
    }
}

/// `stands` still holds when the oldest submission, which has no record left, is removed.
proof fn lemma_stands_without<B: Backend, K: HostKernel<B>>(
    q0: PathView<B, K>,
    q1: PathView<B, K>,
    d: Deployment,
    s: Sides<B>,
)
    requires
        stands(q0, d, s, q0.free),
        q0.in_flight.len() > 0 && q0.in_flight[0].tickets_by_record@.len() == 0 && q1 == (PathView {
            in_flight: q0.in_flight.drop_first(),
            ..q0
        }),
        first_waiting(q1.in_flight, q1.next) == first_waiting(q0.in_flight, q0.next),
    ensures
        stands(q1, d, s, q1.free),
{
    reveal(stands);
    reveal(submission_tickets_current);
    lemma_kept_without(s, (q0.lists.0, q0.lists.1), q0.free, (q0.in_flight, q1.in_flight), q0.next);
    assert forall|i: int, j: int|
        0 <= i < q1.in_flight.len() && 0 <= j
            < q1.in_flight[i].tickets_by_record@.len() implies record_tickets_current(
        s,
        q0.lists.0,
        first_of(q1.in_flight[i]) + j,
        #[trigger] q1.in_flight[i].tickets_by_record@[j],
    ) by {
        assert(record_tickets_current(
            s,
            q0.lists.0,
            first_of(q0.in_flight[i + 1]) + j,
            q0.in_flight[i + 1].tickets_by_record@[j],
        ));
    }
}

/// How many readbacks record `k` has.
pub(super) open spec fn backs_of<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, k: int) -> nat {
    listed_events(p.lists.0[k].ws, true, p.lists.0[k].ws.len() as int).len()
}

/// **The path `q` after its oldest submission returned its slots**: only the free slots, the
/// outboxes that wait and the list of submissions differ from `p`, and every clause of
/// `slots_right` holds, for the handles `o.devs`.
#[verifier::opaque]
pub(super) open spec fn submission_released<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    q: PathView<B, K>,
    d: Deployment,
    s: Sides<B>,
    o: SlotCountContext<B>,
) -> bool {
    &&& q == PathView { free: q.free, in_flight: p.in_flight.drop_first(), landed: q.landed, ..p }
    &&& stands(q, d, s, q.free) && landed_right(
        s,
        q.lists,
        q.landed,
        first_waiting(q.in_flight, q.next),
    )
    &&& q.landed.len() == backs_of(p, p.in_flight[0].last as int) && first_waiting(
        q.in_flight,
        q.next,
    ) == p.in_flight[0].last + 1 && q.free.len() == p.free.len()
    &&& slots_owned(
        o.count_inputs.0,
        q.free,
        busy_ranges(q.in_flight, boxes(q.landed)),
        o.given,
        o.made,
    ) && slots_apart(q.free)
    &&& slots_on_rows(o.count_inputs.0, o.devs, q.free, q.in_flight, q.landed) && reads_last(
        o.count_inputs.0.den(),
        q.in_flight,
    )
    &&& slots_enough(o.count_inputs, o.devs, q.free, (q.in_flight, q.landed), (q.depth, q.next))
        && out_in_order(q.in_flight, q.next)
    &&& host_cache_slots_extend(p.free, q.free)
}

/// The path after the first record of its oldest submission returned its slots. `x`: what is left
/// of that submission.
pub(super) open spec fn one_less<B: Backend, K: HostKernel<B>>(
    q: PathView<B, K>,
    x: InFlightSubmission<B>,
    free: Seq<TransferSlots<B>>,
    landed: Seq<FinishedReadback<B>>,
) -> PathView<B, K> {
    let k = first_of(q.in_flight[0]);
    let rs = listed_events(q.lists.0[k].ws, true, q.lists.0[k].ws.len() as int);
    PathView {
        free,
        in_flight: q.in_flight.update(0, x),
        landed: Seq::new(landed.len(), |j: int| ((k as nat, rs[j] as int), landed[j])),
        ..q
    }
}

/// **One more record returned its slots**: what follows from the guarantee of
/// `release_record_slots`.
proof fn lemma_one_less<B: Backend, K: HostKernel<B>>(
    q0: PathView<B, K>,
    d: Deployment,
    s: (Sides<B>, Sides<B>),
    f: DeviceTickets<B>,
    x: InFlightSubmission<B>,
    to: (Seq<TransferSlots<B>>, Seq<FinishedReadback<B>>),
    o: SlotCountContext<B>,
)
    requires
        q0.in_flight.len() > 0 && q0.in_flight[0].tickets_by_record@.len() > 0 && f
            == q0.in_flight[0].tickets_by_record@[0] && q0.landed.len() == 0,
        x.last == q0.in_flight[0].last && x.light == q0.in_flight[0].light && x.tickets_by_record@
            == q0.in_flight[0].tickets_by_record@.drop_first(),
        counted(q0, o) && o.devs.len() == q0.free.len(),
        landed_right(s.0, q0.lists, q0.landed, first_waiting(q0.in_flight, q0.next)),
        stands(q0, d, s.1, to.0) && s.1.inv() && record_tickets_current(
            s.1,
            q0.lists.0,
            first_of(q0.in_flight[0]),
            f,
        ),
        gave_all(f, q0.free, to.0),
        to.1.len() == f.reads@.len() && forall|j: int|
            0 <= j < f.reads@.len() ==> outbox_is_of_ticket(f.reads@[j], #[trigger] to.1[j]),
    ensures
        ({
            let q = one_less(q0, x, to.0, to.1);
            &&& stands(q, d, s.1, to.0) && counted(q, o) && q.free.len() == q0.free.len()
                && q.in_flight.drop_first() == q0.in_flight.drop_first()
            &&& landed_right(s.1, q.lists, q.landed, first_waiting(q.in_flight, q.next)) && boxes(
                q.landed,
            ) == to.1
            &&& q.landed.len() == backs_of(q0, first_of(q0.in_flight[0])) && (q.landed.len() > 0
                ==> x.tickets_by_record@.len() == 0)
        }),
{
    let (q, k) = (one_less(q0, x, to.0, to.1), first_of(q0.in_flight[0]));
    let rs = listed_events(q0.lists.0[k].ws, true, q0.lists.0[k].ws.len() as int);
    assert(k >= 0) by {
        reveal(counted);
        reveal(in_order_back);
    }
    lemma_landed_quiet(q0, s.0, s.1);
    lemma_record_ticket_count(q0, s.1, k, f);
    assert(first_record_released(q0, q, f)) by {
        reveal(first_record_released);
        assert(q.in_flight.drop_first() =~= q0.in_flight.drop_first());
        assert forall|j: int| 0 <= j < f.reads@.len() implies outbox_is_of_ticket(
            f.reads@[j],
            (#[trigger] q.landed[j]).1,
        ) && q.landed[j].0 == (k as nat, rs[j] as int) by {
            assert(outbox_is_of_ticket(f.reads@[j], to.1[j]));
        }
    }
    lemma_stands_gone(q0, q, d, s.1, f);
    lemma_gone(q0, q, f, o);
    assert(boxes(q.landed) =~= to.1);
}

/// **Returns the slots of every record of the oldest submission.** `r`: the path afterwards.
pub(super) fn release_submission_slots<B: Backend, K: HostKernel<B>>(
    sides: &mut Sides<B>,
    x: InFlightSubmission<B>,
    os: Vec<InvocationCompletions<B>>,
    free: &mut Vec<TransferSlots<B>>,
    landed: &mut Vec<FinishedReadback<B>>,
    g: Ghost<(PathView<B, K>, Deployment)>,
) -> (r: Ghost<PathView<B, K>>)
    requires
        stands(g@.0, g@.1, *old(sides), g@.0.free) && old(sides).inv(),
        g@.0.free == old(free)@ && g@.0.landed.len() == 0 && old(landed)@.len() == 0,
        g@.0.in_flight.len() > 0 && g@.0.in_flight[0] == x && x.tickets_by_record@.len() > 0,
        counted(g@.0, over_path(g@.0, g@.0.sides)) && g@.0.sides.devices().len() == g@.0.free.len(),
        landed_right(
            *old(sides),
            g@.0.lists,
            g@.0.landed,
            first_waiting(g@.0.in_flight, g@.0.next),
        ),
        completions_match_submission(x.tickets_by_record@, os@),
    ensures
        quiet(*old(sides), *final(sides)) && final(sides).inv(),
        submission_released(g@.0, r@, g@.1, *final(sides), over_path(g@.0, g@.0.sides)),
        r@.free == final(free)@ && boxes(r@.landed) == final(landed)@,
{
    let ghost (s0, p, d, o, x0, os0) = (*sides, g@.0, g@.1, over_path(g@.0, g@.0.sides), x, os@);
    let (mut x, mut os) = (x, os);
    let ghost mut q = p;
    let ghost mut i: int = 0;
    proof {
        lemma_quiet_same(s0);
        reveal(completions_match_submission);
        assert(os0.skip(0) =~= os0 && x0.tickets_by_record@.skip(0) =~= x0.tickets_by_record@);
        lemma_host_cache_slots_extend_same(p.free);
        assert(boxes(q.landed) =~= landed@);
        reveal(counted);
        reveal(in_order_back);
    }
    while !x.tickets_by_record.is_empty() && !os.is_empty()
        invariant
            0 <= i <= x0.tickets_by_record@.len() == os0.len() && x.tickets_by_record@
                == x0.tickets_by_record@.skip(i) && os@ == os0.skip(i) && x.last == x0.last,
            quiet(s0, *sides) && sides.inv(),
            q == (PathView { free: free@, in_flight: q.in_flight, landed: q.landed, ..p }),
            q.in_flight.len() == p.in_flight.len() && q.in_flight.len() > 0 && q.in_flight[0] == x
                && q.in_flight.drop_first() == p.in_flight.drop_first() && p.in_flight[0] == x0,
            stands(q, d, *sides, free@) && counted(q, o) && o.devs.len() == q.free.len(),
            landed_right(*sides, q.lists, q.landed, first_waiting(q.in_flight, q.next)),
            boxes(q.landed) == landed@ && (q.landed.len() > 0 ==> x.tickets_by_record@.len() == 0),
            forall|j: int|
                0 <= j < x0.tickets_by_record@.len() ==> completions_match_tickets(
                    x0.tickets_by_record@[j],
                    #[trigger] os0[j],
                ),
            q.free.len() == p.free.len(),
            host_cache_slots_extend(p.free, free@),
            i > 0 ==> q.landed.len() == backs_of(
                p,
                x0.last + 1 - x0.tickets_by_record@.len() + i - 1,
            ),
        ensures
            x.tickets_by_record@.len() == 0 && i == x0.tickets_by_record@.len(),
        decreases x.tickets_by_record@.len(),
    {
        let ghost (s1, q0) = (*sides, q);
        let ghost k = first_of(q0.in_flight[0]);
        let f = x.tickets_by_record.remove(0);
        let c = os.remove(0);
        let ghost f0 = f;
        proof {
            assert(k >= 0) by {
                reveal(counted);
                reveal(in_order_back);
            }
            assert(f == q0.in_flight[0].tickets_by_record@[0] && f == x0.tickets_by_record@[i] && c
                == os0[i]);
            lemma_oldest_record_tickets_current(q0, d, s1, free@, 0);
            assert(landed@.len() == 0);
        }
        release_record_slots::<B, K>(sides, f, c, free, landed, Ghost((q0, d, k as nat)));
        proof {
            q = one_less(q0, x, free@, landed@);
            lemma_gave_all(f0, q0.free, free@);
            lemma_host_cache_slots_extend_trans(p.free, q0.free, free@);
            lemma_quiet_trans(s0, s1, *sides);
            assert(x.tickets_by_record@ =~= q0.in_flight[0].tickets_by_record@.drop_first());
            assert forall|j: int| 0 <= j < f0.reads@.len() implies outbox_is_of_ticket(
                f0.reads@[j],
                #[trigger] landed@[j],
            ) by {
                assert(outbox_is_of_ticket(f0.reads@[j], landed@[0 + j]));
            }
            lemma_one_less(q0, d, (s1, *sides), f0, x, (free@, landed@), o);
            assert(boxes(q.landed) =~= landed@);
            assert(x.tickets_by_record@ =~= x0.tickets_by_record@.skip(i + 1) && os@ =~= os0.skip(
                i + 1,
            ));
            i = i + 1;
        }
    }
    let ghost q1 = PathView { in_flight: q.in_flight.drop_first(), ..q };
    proof {
        lemma_oldest_gone(q, q1, o);
        assert(first_waiting(q.in_flight, q.next) == x0.last + 1);
        lemma_stands_without(q, q1, d, *sides);
        reveal(submission_released);
    }
    Ghost(q1)
}

/// `landed_right` reads no log while no outbox waits.
proof fn lemma_landed_quiet<B: Backend, K: HostKernel<B>>(
    q: PathView<B, K>,
    s0: Sides<B>,
    s1: Sides<B>,
)
    requires
        q.landed.len() == 0 && landed_right(
            s0,
            q.lists,
            q.landed,
            first_waiting(q.in_flight, q.next),
        ),
    ensures
        landed_right(s1, q.lists, q.landed, first_waiting(q.in_flight, q.next)),
{
    reveal(landed_right);
}

/// A record has one ticket for each of its readbacks.
proof fn lemma_record_ticket_count<B: Backend, K: HostKernel<B>>(
    q: PathView<B, K>,
    s: Sides<B>,
    k: int,
    f: DeviceTickets<B>,
)
    requires
        record_tickets_current(s, q.lists.0, k, f) && k >= 0,
    ensures
        f.reads@.len() == listed_events(q.lists.0[k].ws, true, q.lists.0[k].ws.len() as int).len(),
{
    reveal(record_tickets_current);
    lemma_record_tickets(s, k as nat, q.lists.0[k].ws, f);
}

} // verus!
