//! **What the path reads of the sides, the tickets and a submission between two records**, in terms
//! that it can use, since `ready_for_record`, `submission_matches_record`, `of_record` and
//! `is_readback_ticket` are closed; and what holds when no log moved (`lemma_logs_quiet`,
//! `lemma_none_moved`).
use super::*;

verus! {

// ---------------------------------------------------------------- What the path reads of the rest
/// Logs that moved in neither of two steps did not move over both, nor do they over no step.
pub proof fn lemma_same_logs<B: Backend>(s0: Sides<B>, s1: Sides<B>, s2: Sides<B>)
    ensures
        same_logs(s0, s0),
        same_logs(s0, s1) && same_logs(s1, s2) ==> same_logs(s0, s2),
{
    if same_logs(s0, s1) && same_logs(s1, s2) {
        assert forall|d: int| 0 <= d < s0.devices().len() implies run_log(
            (#[trigger] s2.devices()[d]).view(),
        ) == run_log(s0.devices()[d].view()) by {
            assert(run_log(s1.devices()[d].view()) == run_log(s0.devices()[d].view()));
        }
        assert forall|j: int| 0 <= j < s0.hosts().len() implies (#[trigger] s2.hosts()[j]).log()
            == s0.hosts()[j].log() by {
            assert(s1.hosts()[j].log() == s0.hosts()[j].log());
        }
    }
}

/// While a next record may come, the session is live, so every handle works.
pub proof fn lemma_rests_usable<B: Backend>(s: Sides<B>, seen: Option<SeenEnd>, k: nat)
    requires
        ready_for_record(s, seen, k),
    ensures
        s.inv() && s.live(),
        forall|d: int| 0 <= d < s.devices().len() ==> (#[trigger] s.devices()[d]).view().usable,
{
    reveal(ready_for_record);
    s.lemma_live_usable();
}

/// A call on device `d` that kept its run log moved no log.
pub proof fn lemma_no_log_moved<B: Backend>(s0: Sides<B>, s1: Sides<B>, d: int)
    requires
        0 <= d < s0.devices().len() == s1.devices().len(),
        s1.hosts() == s0.hosts(),
        forall|d2: int|
            0 <= d2 < s0.devices().len() && d2 != d ==> #[trigger] s1.devices()[d2]
                == s0.devices()[d2],
        run_log(s1.devices()[d].view()) == run_log(s0.devices()[d].view()),
    ensures
        same_logs(s0, s1),
{
    assert forall|d2: int| 0 <= d2 < s0.devices().len() implies run_log(
        (#[trigger] s1.devices()[d2]).view(),
    ) == run_log(s0.devices()[d2].view()) by {}
}

/// `submission_matches_record`, from what the submission says, with host kernel and units `by.0`
/// and frame `by.1`.
pub proof fn lemma_sent<B: Backend, K: HostKernel<B>>(
    x: SubmissionStates<B>,
    ws: Seq<EventWork>,
    t: InvocationTickets<B>,
    by: ((K, Seq<K::Unit>), InvocationFrame),
)
    requires
        works_fit(ws, x.n, x.s.0) && same_owners(x.s.0, x.s.1) && x.s.1.inv(),
        x.s.1.live(),
        all_before(x.s.0, record_start(x.k + 1)) ==> all_before(x.s.1, record_start(x.k + 1)),
        tokens_before_event(seen_sets(t.seen@), record_start(x.k + 1)) && sets_named(
            x.s.1,
            seen_sets(t.seen@),
        ),
        slots_fit::<B>(x.sl.1, x.s.1) && slots_named(x.s.1, x.sl.1) && lasts_before::<B>(
            x.sl.1,
            record_start(x.k),
        ),
        t.ticket_events@.1 == upload_events(ws, ws.len() as int) && t.ticket_events@.2
            == read_events(ws, ws.len() as int),
        tickets_slots::<B>(x.s.1, x.k, ws, t.uploads@, t.reads@, t.ticket_events@),
        forall|i: int|
            0 <= i < ws.len() && (#[trigger] ws[i]).work is Read ==> op_at(
                log_of(x.s.1, t.placed@[i].0)[t.placed@[i].1 as int],
                occurrence(x.k, ws[i]),
            ),
        lasts_cover(ws, t.ticket_events@, t.kept_events@),
        kept_so_far(x.s.1, x.sl, (x.k, ws), t.placed@, t, ws.len() as int),
        entries_match_events(by.0, (x.k, by.1, ws), x.s.1, t.placed@, (t.held@, t.left@)),
        placed_ok(x.s, x.k, ws, t.placed@, ws.len() as int),
        tickets_kinds::<B>(ws, t.lasts@, t.ticket_events@),
        tickets_named::<B>(
            x.s.1,
            ws,
            t.placed@,
            t.lasts@.map_values(|p: (usize, B::Ticket)| p.1),
            t.ticket_events@.0,
        ),
        tickets_named::<B>(x.s.1, ws, t.placed@, t.uploads@, t.ticket_events@.1),
        tickets_named::<B>(x.s.1, ws, t.placed@, t.reads@, t.ticket_events@.2),
    ensures
        submission_matches_record(x, ws, t),
        slots_fit::<B>(x.sl.1, x.s.1),
        x.sl.1.len() == x.s.1.devices().len(),
{
    // The proof reads `works_fit` as one fact. Unfolded, it takes the vacuity probe past the
    // solver's limit.
    hide(works_fit);
    lemma_uploads_stage(by.0, (x.k, by.1, ws), x.s.1, t.placed@, (t.held@, t.left@));
    reveal(slots_fit);
    reveal(submission_matches_record);
    reveal(handed);
    reveal(tickets_slots);
}

/// The premises of `lemma_sent` hold together: a record of no event, on sides that are well formed
/// and live with nothing logged after the last record, whose slots carry nothing.
pub proof fn lemma_sent_premises_hold<B: Backend, K: HostKernel<B>>(
    x: SubmissionStates<B>,
    t: InvocationTickets<B>,
    by: ((K, Seq<K::Unit>), InvocationFrame),
)
    requires
        x.s.1 == x.s.0 && x.s.1.inv() && all_before(x.s.1, record_start(x.k + 1)),
        x.s.1.live(),
        x.sl.1.len() == x.s.1.devices().len(),
        forall|d: int|
            0 <= d < x.sl.1.len() ==> (#[trigger] x.sl.1[d]).stage@.len() == 0
                && x.sl.1[d].reads@.len() == 0,
        x.sl.0 == x.sl.1 && t.kept@.len() == 0 && t.host_cache_evidence@.len() == 0
            && t.kept_events@.len() == 0,
        t.seen@ is None && t.lasts@.len() == 0 && t.uploads@.len() == 0 && t.reads@.len() == 0,
        t.placed@.len() == 0 && t.held@.len() == 0 && t.left@.len() == 0,
        t.ticket_events@ == (Seq::<nat>::empty(), Seq::<nat>::empty(), Seq::<nat>::empty()),
    ensures
        ({
            let ws = Seq::<EventWork>::empty();
            &&& works_fit(ws, x.n, x.s.0) && same_owners(x.s.0, x.s.1) && x.s.1.inv()
            &&& x.s.1.live()
            &&& all_before(x.s.0, record_start(x.k + 1)) ==> all_before(
                x.s.1,
                record_start(x.k + 1),
            )
            &&& tokens_before_event(seen_sets(t.seen@), record_start(x.k + 1)) && sets_named(
                x.s.1,
                seen_sets(t.seen@),
            )
            &&& slots_fit::<B>(x.sl.1, x.s.1) && slots_named(x.s.1, x.sl.1) && lasts_before::<B>(
                x.sl.1,
                record_start(x.k),
            )
            &&& t.ticket_events@.1 == upload_events(ws, ws.len() as int) && t.ticket_events@.2
                == read_events(ws, ws.len() as int)
            &&& tickets_slots::<B>(x.s.1, x.k, ws, t.uploads@, t.reads@, t.ticket_events@)
            &&& forall|i: int|
                0 <= i < ws.len() && (#[trigger] ws[i]).work is Read ==> op_at(
                    log_of(x.s.1, t.placed@[i].0)[t.placed@[i].1 as int],
                    occurrence(x.k, ws[i]),
                )
            &&& lasts_cover(ws, t.ticket_events@, t.kept_events@)
            &&& kept_so_far(x.s.1, x.sl, (x.k, ws), t.placed@, t, ws.len() as int)
            &&& entries_match_events(by.0, (x.k, by.1, ws), x.s.1, t.placed@, (t.held@, t.left@))
            &&& placed_ok(x.s, x.k, ws, t.placed@, ws.len() as int)
            &&& tickets_kinds::<B>(ws, t.lasts@, t.ticket_events@)
            &&& tickets_named::<B>(
                x.s.1,
                ws,
                t.placed@,
                t.lasts@.map_values(|p: (usize, B::Ticket)| p.1),
                t.ticket_events@.0,
            )
            &&& tickets_named::<B>(x.s.1, ws, t.placed@, t.uploads@, t.ticket_events@.1)
            &&& tickets_named::<B>(x.s.1, ws, t.placed@, t.reads@, t.ticket_events@.2)
        }),
{
    lemma_known_before_empty(record_start(x.k + 1));
    kept_slots::lemma_kept_start(x.s.1, x.sl.1, (x.k, Seq::<EventWork>::empty()), t);
    assert(seen_sets(t.seen@) =~= Seq::empty());
    reveal(coral_runtime_plugin::plugin::backend::same_handle);
    reveal(slots_fit);
    reveal(slots_named);
    reveal(lasts_before);
    reveal(tickets_slots);
    assert forall|owner: LogOwner| #[trigger] grew_by(x.s, owner, t.placed@, 0) by {
        assert(log_of(x.s.0, owner).subrange(0, log_of(x.s.0, owner).len() as int) =~= log_of(
            x.s.0,
            owner,
        ));
    }
}

/// The occurrence whose ticket `t` is, for a ticket of record `k`.
pub proof fn lemma_of_record<B: Backend>(s: Sides<B>, k: nat, t: (usize, B::Ticket)) -> (at:
    EventRef)
    requires
        of_record(s, k, t),
    ensures
        at.step == k && ticket_in(s, t, at, false),
        (t.0 as int) < s.devices().len(),
{
    reveal(of_record);
    let at = choose|at: EventRef| at.step == k && #[trigger] ticket_in(s, t, at, false);
    lemma_ticket_here(s, t, at, false);
    at
}

/// A ticket of record `k` stays one as the logs grow.
pub proof fn lemma_of_record_grew<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    k: nat,
    t: (usize, B::Ticket),
)
    requires
        of_record(s0, k, t),
        grew(s0, s1),
    ensures
        of_record(s1, k, t),
{
    let at = lemma_of_record(s0, k, t);
    lemma_ticket_grew(s0, s1, t, at, false);
    reveal(of_record);
}

/// What `is_readback_ticket` says of a readback's ticket.
pub proof fn lemma_is_readback_ticket<B: Backend>(
    s: Sides<B>,
    t: (usize, B::Ticket),
    at: EventRef,
    range: DevRange,
)
    requires
        is_readback_ticket(s, t, at, range),
    ensures
        ticket_in(s, t, at, true),
        B::ticket_slot(&t.1) matches Some(v) && v.range == range,
{
    reveal(is_readback_ticket);
}

/// The ticket of a readback stays one as the logs grow (`is_readback_ticket`).
pub proof fn lemma_readback_ticket_grew<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    t: (usize, B::Ticket),
    at: EventRef,
    range: DevRange,
)
    requires
        is_readback_ticket(s0, t, at, range),
        grew(s0, s1),
    ensures
        is_readback_ticket(s1, t, at, range),
{
    reveal(is_readback_ticket);
    lemma_ticket_here(s0, t, at, true);
    lemma_ticket_grew(s0, s1, t, at, true);
    lemma_slot_grew(s0, s1, t.0 as int, B::ticket_slot(&t.1)->0, false);
}

/// A call that kept a handle, in the backend's words, kept it in the runner's (`same_handle`), with
/// its run log.
pub proof fn lemma_same_handle(v0: HandleView, v1: HandleView)
    requires
        coral_runtime_plugin::plugin::backend::kept(v0, v1, true)
            || coral_runtime_plugin::plugin::backend::kept(v0, v1, false),
    ensures
        same_handle(v0, v1),
        run_log(v0) == run_log(v1),
{
    reveal(coral_runtime_plugin::plugin::backend::kept);
    reveal(same_handle);
}

// ---------------------------------------------------------------- Logs that did not move
/// The run's logs did not move.
pub proof fn lemma_logs_quiet<B: Backend>(s0: Sides<B>, s1: Sides<B>)
    requires
        grew(s0, s1),
        same_logs(s0, s1),
    ensures
        s1.logs() == s0.logs(),
{
    lemma_grew_facts(s0, s1);
    s0.lemma_logs_are_logs(s0.logs());
    s1.lemma_logs_are_logs(s0.logs());
    reveal(Sides::logs_are);
    reveal(same_handle);
    let l = s0.logs();
    assert forall|x: DeviceId| #[trigger] l.contains_key(x) implies (exists|d: int|
        0 <= d < s1.devices().len() && #[trigger] s1.devices()[d].view().device == x) || (exists|
        j: int,
    |
        0 <= j < s1.hosts().len() && #[trigger] s1.hosts()[j].host() == x) by {
        if exists|d: int|
            0 <= d < s0.devices().len() && #[trigger] s0.devices()[d].view().device == x {
            let d = choose|d: int|
                0 <= d < s0.devices().len() && #[trigger] s0.devices()[d].view().device == x;
            assert(s1.devices()[d].view().device == x);
        } else {
            let j = choose|j: int|
                0 <= j < s0.hosts().len() && #[trigger] s0.hosts()[j].host() == x;
            assert(s1.hosts()[j].host() == x);
        }
    }
    assert(s1.logs_are(l));
}

/// Nothing was placed, so no log moved.
pub proof fn lemma_none_moved<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    k: nat,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    n: int,
)
    requires
        placed_ok((s0, s1), k, ws, placed, n),
        placed.len() == 0,
    ensures
        same_logs(s0, s1),
{
    s0.lemma_counts();
    assert forall|d: int| 0 <= d < s0.devices().len() implies run_log(
        (#[trigger] s1.devices()[d]).view(),
    ) == run_log(s0.devices()[d].view()) by {
        assert(grew_by((s0, s1), LogOwner::Device(d as usize), placed, n));
        let (l0, l1) = (run_log(s0.devices()[d].view()), run_log(s1.devices()[d].view()));
        assert(l1.subrange(0, l0.len() as int) =~= l1);
    }
    assert forall|j: int| 0 <= j < s0.hosts().len() implies (#[trigger] s1.hosts()[j]).log()
        == s0.hosts()[j].log() by {
        assert(grew_by((s0, s1), LogOwner::Host(j as usize), placed, n));
        let (l0, l1) = (s0.hosts()[j].log(), s1.hosts()[j].log());
        assert(l1.subrange(0, l0.len() as int) =~= l1);
    }
}

} // verus!
