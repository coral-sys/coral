//! **How `submit_record`'s loop ends**: after a refused event (`lemma_loop_err` and its parts: what
//! the loop's facts say stays true, with or without the refused event's own entry), and on success
//! (`lemma_ok_end` and its parts: the loop's facts give every clause of the result).
use super::*;

verus! {

/// An owner whose log no event moved has the same log, id and captures.
pub(in crate::runner::record) proof fn lemma_owner_kept<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    r: LogOwner,
)
    requires
        logs_kept(s0, s1),
        same_owners(s0, s1),
        owner_in(s0, r),
    ensures
        log_of(s1, r) == log_of(s0, r),
        owner_id(s1, r) == owner_id(s0, r),
        captures_of(s1, r) == captures_of(s0, r),
{
    reveal(same_handle);
    lemma_owner_id_same(s0, s1, r);
    if let LogOwner::Device(d) = r {
        assert(same_handle(s0.devices()[d as int].view(), s1.devices()[d as int].view()));
        assert(run_log(s1.devices()[d as int].view()) == run_log(s0.devices()[d as int].view()));
    } else if let LogOwner::Host(j) = r {
        assert(s1.hosts()[j as int].log() == s0.hosts()[j as int].log());
    }
}

/// `host_done_held` reads only the sid, and the logs and ids of the placed events' owners: equal
/// ones keep it.
pub(in crate::runner::record) proof fn lemma_host_done_held_kept<B: Backend>(
    s: (Sides<B>, Sides<B>),
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    held: Seq<HeldSets>,
)
    requires
        host_done_held(s.0, ws, placed, held),
        held.len() <= placed.len(),
        s.1.sid() == s.0.sid() && s.1.uses_copy_stream() == s.0.uses_copy_stream(),
        forall|j: int|
            0 <= j < placed.len() ==> log_of(s.1, (#[trigger] ws[j]).owner) == log_of(
                s.0,
                ws[j].owner,
            ) && owner_id(s.1, ws[j].owner) == owner_id(s.0, ws[j].owner),
    ensures
        host_done_held(s.1, ws, placed, held),
{
    let (s0, s1) = s;
    if !host_done_held(s1, ws, placed, held) {
        let (i2, j) = choose|i2: int, j: int|
            !(0 <= j < i2 < held.len() && ws[i2].owner is Device && ws[j].work is Host && (forall|
                j2: int,
            |
                j < j2 < i2 ==> !(#[trigger] ws[j2].work is Host)) ==> exists|t: int, n: int|
                #![trigger held[i2].1[t], log_of(s1, ws[j].owner)[n]]
                0 <= t < held[i2].1.len() && placed[j].1 <= n < log_of(s1, ws[j].owner).len()
                    && held[i2].1[t] == entry_dones(
                    s1.sid(),
                    owner_id(s1, ws[j].owner),
                    log_of(s1, ws[j].owner)[n],
                ));
        assert(log_of(s1, ws[j].owner) == log_of(s0, ws[j].owner) && owner_id(s1, ws[j].owner)
            == owner_id(s0, ws[j].owner));
        assert(held[i2] == held[i2] && ws[j] == ws[j]);
        let (t, n) = choose|t: int, n: int|
            #![trigger held[i2].1[t], log_of(s0, ws[j].owner)[n]]
            0 <= t < held[i2].1.len() && placed[j].1 <= n < log_of(s0, ws[j].owner).len()
                && held[i2].1[t] == entry_dones(
                s0.sid(),
                owner_id(s0, ws[j].owner),
                log_of(s0, ws[j].owner)[n],
            );
        assert(log_of(s1, ws[j].owner)[n] == log_of(s0, ws[j].owner)[n]);
        assert(false);
    }
}

/// A refused event that moved no log keeps what the loop's facts say of the events placed before
/// it.
pub(in crate::runner::record) proof fn lemma_loop_err_kept<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    s: (Sides<B>, Sides<B>),
    sl: Seq<TransferSlots<B>>,
    out: InvocationTickets<B>,
    placed: Seq<(LogOwner, nat)>,
    i: int,
)
    requires
        loop_facts(g, s.0, sl, out, placed, i),
        logs_kept(s.0, s.1),
        same_owners(s.0, s.1),
        forall|j: int|
            0 <= j < placed.len() ==> owner_in(s.0, (#[trigger] placed[j]).0) && placed[j].0
                == g.rec.2[j].owner && placed[j].1 < log_of(s.0, placed[j].0).len(),
    ensures
        entries_match_events(g.k, g.rec, s.1, placed, (out.held@, out.left@)),
        evidence_held(g.sl, g.rec.2, out.held@),
        host_done_held(s.1, g.rec.2, placed, out.held@),
        held_tokens_have_origin(g.sl, g.seen, g.rec.2, placed, out.held@, s.1),
{
    reveal(loop_facts);
    let (s0, s1) = s;
    let ws = g.rec.2;
    let (held, left) = (out.held@, out.left@);
    assert(entries_match_events(g.k, g.rec, s0, placed, (held, left)));
    assert(held.len() == placed.len());
    assert forall|j: int| 0 <= j < placed.len() implies entry_matches_event(
        g.k,
        g.rec,
        j,
        (s1.sid(), owner_id(s1, g.rec.2[j].owner), s1.uses_copy_stream()),
        log_of(s1, (#[trigger] placed[j]).0)[placed[j].1 as int],
        held[j],
        left,
    ) && (log_of(s1, placed[j].0)[placed[j].1 as int] is Replay ==> replay_covers_event(
        g.rec,
        j,
        owner_id(s1, g.rec.2[j].owner),
        log_of(s1, placed[j].0)[placed[j].1 as int],
        captures_of(s1, placed[j].0),
        held,
    )) by {
        assert(owner_in(s0, placed[j].0) && placed[j].0 == g.rec.2[j].owner);
        lemma_owner_kept(s0, s1, placed[j].0);
    }
    assert forall|j: int| 0 <= j < placed.len() implies log_of(s1, (#[trigger] ws[j]).owner)
        == log_of(s0, ws[j].owner) && owner_id(s1, ws[j].owner) == owner_id(s0, ws[j].owner) by {
        assert(owner_in(s0, placed[j].0) && placed[j].0 == ws[j].owner);
        lemma_owner_kept(s0, s1, ws[j].owner);
    }
    lemma_host_done_held_kept((s0, s1), ws, placed, held);
    assert forall|i2: int| 0 <= i2 < held.len() implies #[trigger] held_from_at(
        g.sl,
        g.seen,
        ws,
        placed,
        held,
        s1,
        i2,
    ) by {
        assert(held_from_at(g.sl, g.seen, ws, placed, held, s0, i2));
        assert forall|t: int| 0 <= t < held[i2].1.len() implies #[trigger] set_from(
            g.sl,
            g.seen,
            ws,
            placed,
            s1,
            i2,
            held[i2].1[t],
        ) by {
            let x = held[i2].1[t];
            assert(set_from(g.sl, g.seen, ws, placed, s0, i2, x));
            if exists|j: int|
                #![trigger host_done_of(s0, ws, placed, j)]
                0 <= j < i2 && j < placed.len() && ws[j].work is Host && x == host_done_of(
                    s0,
                    ws,
                    placed,
                    j,
                ) {
                let j = choose|j: int|
                    #![trigger host_done_of(s0, ws, placed, j)]
                    0 <= j < i2 && j < placed.len() && ws[j].work is Host && x == host_done_of(
                        s0,
                        ws,
                        placed,
                        j,
                    );
                assert(owner_in(s0, placed[j].0) && placed[j].0 == ws[j].owner);
                lemma_owner_kept(s0, s1, ws[j].owner);
                assert(host_done_of(s1, ws, placed, j) == host_done_of(s0, ws, placed, j));
            }
        }
    }
}

/// The evidence that each call held is its slot's, with the call of a refused event whose entry
/// reached its log.
proof fn lemma_err_evidence<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    s: (Sides<B>, Sides<B>, Sides<B>),
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    placed: Seq<(LogOwner, nat)>,
    fit: nat,
)
    requires
        placed.len() < g.rec.2.len(),
        placed_ok((s.0, s.1), g.rec.0, g.rec.2, placed, placed.len() as int),
        c.0.out.held@.len() == placed.len() && c.0.out.left@.len() == placed.len(),
        loop_facts(g, s.1, sl.0, c.0.out, placed, placed.len() as int),
        works_fit(g.rec.2, fit, s.1),
        slots_fit::<B>(sl.0, s.1),
        kept_slots::kept_below((g.sl, sl.0)),
        is_host_cache_copy(g.rec.2[placed.len() as int].work)
            ==> sl.0[g.rec.2[placed.len() as int].owner->Device_0 as int].kept@.len() > 0,
        owner_in(s.1, g.rec.2[placed.len() as int].owner),
        same_owners(s.1, s.2),
        stepped(
            s.1,
            s.2,
            occurrence(g.rec.0, g.rec.2[placed.len() as int]),
            g.rec.2[placed.len() as int].owner,
        ),
        !(g.rec.2[placed.len() as int].work is Host) && g.rec.2[placed.len() as int].owner is Device
            && c.1.out.seen == c.0.out.seen,
        device_event_carried::<B, K>(
            (s.1, s.2),
            g.rec,
            (placed.len() as int, g.rec.2[placed.len() as int].owner->Device_0),
            sl.0,
            c,
        ),
        g.rec.2[placed.len() as int].work is Read ==> ({
            let d = g.rec.2[placed.len() as int].owner->Device_0 as int;
            sl.0[d].reads@.len() > 0 && B::slot(&sl.0[d].reads@.last().slot).range
                == g.rec.2[placed.len() as int].work->Read_dst
        }),
    ensures
        evidence_held(g.sl, g.rec.2, c.1.out.held@),
{
    reveal(loop_facts);
    assert(sl.0.len() == s.1.devices().len()) by {
        reveal(slots_fit);
    }
    let i = placed.len() as int;
    let ws = g.rec.2;
    let (c0, c1) = c;
    let (h0, l0) = (c0.out.held@, c0.out.left@);
    let hb = lemma_said_push((s.1, s.2), g.k, g.rec, i, (sl.0, sl.1), c);
    assert(ws[i] == ws[i]);
    lemma_evidence_step(
        (g.sl, sl.0, sl.1),
        ws,
        i,
        l0,
        EventHeld { held: (h0, c1.out.held@), h: hb.0, seen: (c0.out.seen@, c1.out.seen@) },
        (fit, s.1),
    );
}

/// What the entries say, that of a refused event among them, and where what each call held came
/// from. `works_fit` stays closed here (`fits_shut`).
proof fn lemma_err_entries<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    s: (Sides<B>, Sides<B>, Sides<B>),
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    placed: Seq<(LogOwner, nat)>,
    fit: nat,
)
    requires
        placed.len() < g.rec.2.len(),
        placed_ok((s.0, s.1), g.rec.0, g.rec.2, placed, placed.len() as int),
        c.0.out.held@.len() == placed.len() && c.0.out.left@.len() == placed.len(),
        loop_facts(g, s.1, sl.0, c.0.out, placed, placed.len() as int),
        fits_shut(g.rec.2, fit, s.1),
        slots_fit::<B>(sl.0, s.1),
        kept_slots::kept_below((g.sl, sl.0)),
        is_host_cache_copy(g.rec.2[placed.len() as int].work)
            ==> sl.0[g.rec.2[placed.len() as int].owner->Device_0 as int].kept@.len() > 0,
        owner_in(s.1, g.rec.2[placed.len() as int].owner),
        same_owners(s.1, s.2),
        stepped(
            s.1,
            s.2,
            occurrence(g.rec.0, g.rec.2[placed.len() as int]),
            g.rec.2[placed.len() as int].owner,
        ),
        !(g.rec.2[placed.len() as int].work is Host) && g.rec.2[placed.len() as int].owner is Device
            && c.1.out.seen == c.0.out.seen,
        device_event_carried::<B, K>(
            (s.1, s.2),
            g.rec,
            (placed.len() as int, g.rec.2[placed.len() as int].owner->Device_0),
            sl.0,
            c,
        ),
        g.rec.2[placed.len() as int].work is Read ==> ({
            let d = g.rec.2[placed.len() as int].owner->Device_0 as int;
            sl.0[d].reads@.len() > 0 && B::slot(&sl.0[d].reads@.last().slot).range
                == g.rec.2[placed.len() as int].work->Read_dst
        }),
    ensures
        ({
            let p2 = placed.push(
                (
                    g.rec.2[placed.len() as int].owner,
                    log_of(s.1, g.rec.2[placed.len() as int].owner).len(),
                ),
            );
            &&& entries_match_events(g.k, g.rec, s.2, p2, (c.1.out.held@, c.1.out.left@))
            &&& host_done_held(s.2, g.rec.2, p2, c.1.out.held@)
            &&& held_tokens_have_origin(g.sl, g.seen, g.rec.2, p2, c.1.out.held@, s.2)
        }),
{
    reveal(loop_facts);
    assert(sl.0.len() == s.1.devices().len()) by {
        reveal(slots_fit);
    }
    let i = placed.len() as int;
    let ws = g.rec.2;
    let (c0, c1) = c;
    let (h0, l0) = (c0.out.held@, c0.out.left@);
    let hb = lemma_said_push((s.1, s.2), g.k, g.rec, i, (sl.0, sl.1), c);
    lemma_placed_facts((s.0, s.1), g.rec.0, ws, placed, i);
    lemma_entries_say_push(g.k, g.rec, (s.1, s.2), placed, (h0, l0), hb);
    lemma_step_frame_of(s, g.rec.0, ws, placed, i);
    assert(ws[i] == ws[i]);
    lemma_host_done_push((s.1, s.2), ws, placed, h0, (c0.out.seen@, c1.out.seen@), hb.0);
    if ws[i].work is Upload {
        lemma_upload_top(sl.0, ws, i, l0, h0, fit, s.1);
    }
    lemma_held_from_step(
        (g.sl, sl.0, sl.1),
        g.seen,
        ws,
        g.rec.0,
        placed,
        EventHeld { held: (h0, c1.out.held@), h: hb.0, seen: (c0.out.seen@, c1.out.seen@) },
        (s.1, s.2),
    );
}

/// **A refused device event whose entry reached its log**: the loop's facts of the events before
/// it, and of its entry, make the record's facts over one more place (the 'there is' with
/// `m = i + 1`). `s` is the sides at the record's start, before the event and after it; `sl` and
/// `c` the slots and the carry before and after it.
pub(in crate::runner::record) proof fn lemma_loop_err_step<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    s: (Sides<B>, Sides<B>, Sides<B>),
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    placed: Seq<(LogOwner, nat)>,
    fit: nat,
)
    requires
        placed.len() < g.rec.2.len(),
        placed_ok((s.0, s.1), g.rec.0, g.rec.2, placed, placed.len() as int),
        c.0.out.held@.len() == placed.len() && c.0.out.left@.len() == placed.len(),
        loop_facts(g, s.1, sl.0, c.0.out, placed, placed.len() as int),
        works_fit(g.rec.2, fit, s.1),
        slots_fit::<B>(sl.0, s.1),
        kept_slots::kept_below((g.sl, sl.0)),
        is_host_cache_copy(g.rec.2[placed.len() as int].work)
            ==> sl.0[g.rec.2[placed.len() as int].owner->Device_0 as int].kept@.len() > 0,
        owner_in(s.1, g.rec.2[placed.len() as int].owner),
        same_owners(s.1, s.2),
        stepped(
            s.1,
            s.2,
            occurrence(g.rec.0, g.rec.2[placed.len() as int]),
            g.rec.2[placed.len() as int].owner,
        ),
        !(g.rec.2[placed.len() as int].work is Host) && g.rec.2[placed.len() as int].owner is Device
            && c.1.out.seen == c.0.out.seen,
        device_event_carried::<B, K>(
            (s.1, s.2),
            g.rec,
            (placed.len() as int, g.rec.2[placed.len() as int].owner->Device_0),
            sl.0,
            c,
        ),
        g.rec.2[placed.len() as int].work is Read ==> ({
            let d = g.rec.2[placed.len() as int].owner->Device_0 as int;
            sl.0[d].reads@.len() > 0 && B::slot(&sl.0[d].reads@.last().slot).range
                == g.rec.2[placed.len() as int].work->Read_dst
        }),
    ensures
        ({
            let p2 = placed.push(
                (
                    g.rec.2[placed.len() as int].owner,
                    log_of(s.1, g.rec.2[placed.len() as int].owner).len(),
                ),
            );
            &&& entries_match_events(g.k, g.rec, s.2, p2, (c.1.out.held@, c.1.out.left@))
            &&& evidence_held(g.sl, g.rec.2, c.1.out.held@)
            &&& host_done_held(s.2, g.rec.2, p2, c.1.out.held@)
            &&& held_tokens_have_origin(g.sl, g.seen, g.rec.2, p2, c.1.out.held@, s.2)
        }),
{
    assert(fits_shut(g.rec.2, fit, s.1)) by {
        reveal(fits_shut);
    }
    lemma_err_evidence::<B, K>(g, s, sl, c, placed, fit);
    lemma_err_entries::<B, K>(g, s, sl, c, placed, fit);
}

/// `kept_held` with the held sets of a refused device event added, whose entry reached its log.
proof fn lemma_err_kept_held<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    s: (Sides<B>, Sides<B>),
    sl: Seq<TransferSlots<B>>,
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    placed: Seq<(LogOwner, nat)>,
    i: int,
)
    requires
        0 <= i < g.rec.2.len() && c.0.out.held@.len() == i && c.0.out.left@.len() == i,
        kept_so_far(s.0, (g.sl, sl), (g.rec.0, g.rec.2), placed, c.0.out, i)
            && kept_slots::kept_below((g.sl, sl)),
        kept_held(g.sl, g.rec.2, c.0.out.held@, c.0.out.left@),
        g.rec.2[i].owner is Device && device_event_carried::<B, K>(
            s,
            g.rec,
            (i, g.rec.2[i].owner->Device_0),
            sl,
            c,
        ),
        is_host_cache_copy(g.rec.2[i].work) ==> ({
            let d = g.rec.2[i].owner->Device_0 as int;
            d < sl.len() && sl[d].kept@.len() > 0 && B::slot(&sl[d].kept@.last().slot).range
                == kept_range(g.rec.2[i].work)
        }),
    ensures
        kept_held(g.sl, g.rec.2, c.1.out.held@, c.1.out.left@),
{
    reveal(device_event_carried);
    let (ws, d) = (g.rec.2, g.rec.2[i].owner->Device_0 as int);
    let (a, b) = ((c.0.out.held@, c.0.out.left@), (c.1.out.held@, c.1.out.left@));
    a.1.lemma_push(entry_left::<B>(ws[i].work, sl[d]));
    if is_host_cache_copy(ws[i].work) {
        reveal(kept_so_far);
        assert(sl[d].kept@.len() + host_cache_copies_before(ws, ws[i].owner->Device_0, i)
            == g.sl[d].kept@.len());
        kept_slots::lemma_kept_held_step((g.sl, sl), ws, i, c.0.out.seen@, a, b);
    } else {
        assert(b.0.subrange(0, i) =~= a.0);
        kept_slots::lemma_kept_held_over(g.sl, ws, a, b);
    }
}

/// **A refused event**: the record's facts over the events placed, the one in flight among them
/// when its entry reached its log (`submit_record`'s 'there is'), and the next start kept.
pub(in crate::runner::record) proof fn lemma_loop_err<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    s: (Sides<B>, Sides<B>, Sides<B>),
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    placed: Seq<(LogOwner, nat)>,
    fit: nat,
    r: Result<(), InvocationRefused>,
)
    requires
        r is Err,
        placed.len() < g.rec.2.len(),
        placed_ok((s.0, s.1), g.rec.0, g.rec.2, placed, placed.len() as int),
        c.0.out.held@.len() == placed.len() && c.0.out.left@.len() == placed.len(),
        loop_facts(g, s.1, sl.0, c.0.out, placed, placed.len() as int),
        next_kept(s.0, s.1, g.rec.0),
        opaque_ran_from(s.0, s.1, g.rec.2, placed, c.0.out.left@),
        s.1.inv(),
        g.rec.2[placed.len() as int].work is Host ==> s.2.hosts() == s.1.hosts(),
        !(g.rec.2[placed.len() as int].work is Host) ==> s.2.hosts() == s.1.hosts(),
        works_fit(g.rec.2, fit, s.1),
        slots_fit::<B>(sl.0, s.1),
        same_owners(s.1, s.2),
        failed_event_logged(
            s.1,
            s.2,
            occurrence(g.rec.0, g.rec.2[placed.len() as int]),
            g.rec.2[placed.len() as int].owner,
            r,
        ),
        r is Err && g.rec.2[placed.len() as int].work is Host ==> logs_kept(s.1, s.2),
        !(g.rec.2[placed.len() as int].work is Host) ==> c.1.out.seen == c.0.out.seen
            && device_event_carried::<B, K>(
            (s.1, s.2),
            g.rec,
            (placed.len() as int, g.rec.2[placed.len() as int].owner->Device_0),
            sl.0,
            c,
        ),
        g.rec.2[placed.len() as int].work is Read && run_log(
            s.2.devices()[g.rec.2[placed.len() as int].owner->Device_0 as int].view(),
        ) != run_log(s.1.devices()[g.rec.2[placed.len() as int].owner->Device_0 as int].view())
            ==> sl.0[g.rec.2[placed.len() as int].owner->Device_0 as int].reads@.len() > 0
            && B::slot(
            &sl.0[g.rec.2[placed.len() as int].owner->Device_0 as int].reads@.last().slot,
        ).range == g.rec.2[placed.len() as int].work->Read_dst,
        kept_so_far(s.1, (g.sl, sl.0), (g.rec.0, g.rec.2), placed, c.0.out, placed.len() as int)
            && kept_slots::kept_below((g.sl, sl.0)),
        kept_held(g.sl, g.rec.2, c.0.out.held@, c.0.out.left@),
        is_host_cache_copy(g.rec.2[placed.len() as int].work) ==> ({
            let d = g.rec.2[placed.len() as int].owner->Device_0 as int;
            &&& g.rec.2[placed.len() as int].owner is Device && d < sl.0.len()
            &&& run_log(s.2.devices()[d].view()) != run_log(s.1.devices()[d].view())
                ==> sl.0[d].kept@.len() > 0 && B::slot(&sl.0[d].kept@.last().slot).range
                == kept_range(g.rec.2[placed.len() as int].work)
        }),
    ensures
        all_before(s.0, record_start(g.rec.0 + 1)) ==> all_before(s.2, record_start(g.rec.0 + 1)),
        exists|m: int, pl: Seq<(LogOwner, nat)>, hl: (Seq<HeldSets>, SlotBytesLeft)|
            0 <= m <= g.rec.2.len() && #[trigger] placed_ok((s.0, s.2), g.rec.0, g.rec.2, pl, m)
                && #[trigger] entries_match_events(g.k, g.rec, s.2, pl, hl) && evidence_held::<B>(
                g.sl,
                g.rec.2,
                hl.0,
            ) && host_done_held::<B>(s.2, g.rec.2, pl, hl.0) && held_tokens_have_origin::<B>(
                g.sl,
                g.seen,
                g.rec.2,
                pl,
                hl.0,
                s.2,
            ) && host_units_ran_from::<B>(s.0, s.2, g.rec.2, pl, hl.1) && kept_held::<B>(
                g.sl,
                g.rec.2,
                hl.0,
                hl.1,
            ),
{
    let i = placed.len() as int;
    let ws = g.rec.2;
    let ev = ws[i];
    let (c0, c1) = c;
    let x = (ev.owner, log_of(s.1, ev.owner).len());
    lemma_placed_facts((s.0, s.1), g.rec.0, ws, placed, i);
    assert(ws[i] == ws[i]);
    if logs_kept(s.1, s.2) {
        lemma_placed_kept(s, g.rec.0, ws, placed, i);
        lemma_loop_err_kept(g, (s.1, s.2), sl.0, c0.out, placed, i);
        lemma_next_kept_logs(s.0, (s.1, s.2), g.rec.0);
        lemma_ran_kept_hosts(s, ws, placed, c0.out.left@);
        lemma_ran_kept_end(s.0, s.2, ws, placed, c0.out.left@);
        assert(placed_ok((s.0, s.2), g.rec.0, ws, placed, i) && entries_match_events(
            g.k,
            g.rec,
            s.2,
            placed,
            (c0.out.held@, c0.out.left@),
        ));
    } else {
        assert(stepped(s.1, s.2, occurrence(g.rec.0, ev), ev.owner));
        lemma_placed_step(s, g.rec.0, ws, placed, i);
        assert(!(ev.work is Host));
        if ev.work is Read || is_host_cache_copy(ev.work) {
            let d = ev.owner->Device_0 as int;
            assert(log_of(s.2, ev.owner) == log_of(s.1, ev.owner).push(
                log_of(s.2, ev.owner).last(),
            ));
            assert(run_log(s.2.devices()[d].view()).len() == run_log(s.1.devices()[d].view()).len()
                + 1);
        }
        lemma_loop_err_step(g, s, sl, c, placed, fit);
        lemma_next_kept_step(s.0, (s.1, s.2), g.rec.0, ev);
        let b = entry_left::<B>(ev.work, sl.0[ev.owner->Device_0 as int]);
        assert(c1.out.left@ == c0.out.left@.push(b)) by {
            reveal(device_event_carried);
        }
        lemma_ran_kept_step(s, g.k, g.rec, sl, c, placed, b);
        lemma_err_kept_held(g, (s.1, s.2), sl.0, c, placed, i);
        lemma_ran_kept_end(s.0, s.2, ws, placed.push(x), c1.out.left@);
        assert(placed_ok((s.0, s.2), g.rec.0, ws, placed.push(x), i + 1) && entries_match_events(
            g.k,
            g.rec,
            s.2,
            placed.push(x),
            (c1.out.held@, c1.out.left@),
        ));
    }
    lemma_next_kept_end(s.0, s.2, g.rec.0);
}

/// The tickets after all `n` events: their kinds, their entries, every owner's last event covered,
/// the lists.
pub(in crate::runner::record) proof fn lemma_end_tickets<B: Backend>(
    s: Sides<B>,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
    out: InvocationTickets<B>,
    fit: nat,
)
    requires
        tickets_so_far(s, ws, placed, out, ws.len() as int),
        works_fit(ws, fit, s),
    ensures
        tickets_kinds::<B>(ws, out.lasts@, out.ticket_events@),
        tickets_named(
            s,
            ws,
            placed,
            out.lasts@.map_values(|p: (usize, B::Ticket)| p.1),
            out.ticket_events@.0,
        ),
        tickets_named(s, ws, placed, out.uploads@, out.ticket_events@.1),
        tickets_named(s, ws, placed, out.reads@, out.ticket_events@.2),
        lasts_cover(ws, out.ticket_events@, kept_events(ws, ws.len() as int)),
        out.ticket_events@.1 == upload_events(ws, ws.len() as int),
        out.ticket_events@.2 == read_events(ws, ws.len() as int),
{
    reveal(tickets_so_far);
    let n = ws.len() as int;
    let ats = out.ticket_events@;
    lemma_lists_kinds(ws, n);
    assert forall|i: int|
        #![trigger ws[i]]
        0 <= i < ws.len() && ws[i].owner is Device && (forall|i2: int|
            i < i2 < ws.len() ==> (#[trigger] ws[i2]).owner != ws[i].owner) implies (exists|j: int|
        0 <= j < ats.0.len() && #[trigger] ats.0[j] == i) || (exists|j: int|
        0 <= j < ats.1.len() && #[trigger] ats.1[j] == i) || (exists|j: int|
        0 <= j < ats.2.len() && #[trigger] ats.2[j] == i) || (exists|j: int|
        0 <= j < kept_events(ws, n).len() && #[trigger] kept_events(ws, n)[j] == i) by {
        assert(ws[i] == ws[i]);
        kept_slots::lemma_kept_listed(ws, n, i);
        assert(last_on_owner(ws, i));
        lemma_lists_hold(ws, n, i);
    }
}

/// The slots left after all `n` events: as many devices, each device's staging slots kept
/// (`staging_slots_preserved`), its outboxes a prefix of the given ones.
pub(in crate::runner::record) proof fn lemma_end_slots<B: Backend>(
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    ws: Seq<EventWork>,
)
    requires
        slots_so_far(sl.0, sl.1, ws, ws.len() as int),
        sl.0.len() <= usize::MAX,
    ensures
        sl.1.len() == sl.0.len(),
        forall|d: int|
            0 <= d < sl.0.len() ==> staging_slots_preserved::<B>(sl.0[d], #[trigger] sl.1[d])
                && sl.1[d].reads@.is_prefix_of(sl.0[d].reads@),
        forall|d: usize|
            d < sl.0.len() ==> #[trigger] slots_used::<B>(sl.0[d as int], sl.1[d as int], ws, d),
{
    reveal(slots_so_far);
    reveal(slot_so_far);
    assert forall|d: int| 0 <= d < sl.0.len() implies staging_slots_preserved::<B>(
        sl.0[d],
        #[trigger] sl.1[d],
    ) && sl.1[d].reads@.is_prefix_of(sl.0[d].reads@) by {
        let du = d as usize;
        assert(du as int == d);
        assert(slot_so_far(sl.0[du as int], sl.1[du as int], ws, du, ws.len() as int));
    }
    assert forall|d: usize| d < sl.0.len() implies #[trigger] slots_used::<B>(
        sl.0[d as int],
        sl.1[d as int],
        ws,
        d,
    ) by {
        assert(slot_so_far(sl.0[d as int], sl.1[d as int], ws, d, ws.len() as int));
    }
}

/// A readback's entry is an `Op` of its occurrence, from `ops_at`.
pub(in crate::runner::record) proof fn lemma_end_reads_op<B: Backend>(
    s: Sides<B>,
    k: nat,
    ws: Seq<EventWork>,
    placed: Seq<(LogOwner, nat)>,
)
    requires
        ops_at(s, k, ws, placed, ws.len() as int),
    ensures
        forall|i: int|
            0 <= i < ws.len() && (#[trigger] ws[i]).work is Read ==> log_of(
                s,
                placed[i].0,
            )[placed[i].1 as int] is Op && log_of(s, placed[i].0)[placed[i].1 as int]->Op_at
                == occurrence(k, ws[i]),
{
    assert forall|i: int| 0 <= i < ws.len() && (#[trigger] ws[i]).work is Read implies log_of(
        s,
        placed[i].0,
    )[placed[i].1 as int] is Op && log_of(s, placed[i].0)[placed[i].1 as int]->Op_at == occurrence(
        k,
        ws[i],
    ) by {
        assert(placed[i] == placed[i]);
    }
}

/// **Success**: after all events, every Ok clause of `submit_record` that the loop's facts give, in
/// its own form.
pub(in crate::runner::record) proof fn lemma_ok_end<B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    s: (Sides<B>, Sides<B>),
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    out: InvocationTickets<B>,
    seen_in: Option<SeenEnd>,
    fit: nat,
)
    requires
        loop_facts(
            SubmissionInputs { k, rec, sl: sl.0, seen: seen_in },
            s.1,
            sl.1,
            out,
            out.placed@,
            rec.2.len() as int,
        ),
        works_fit(rec.2, fit, s.1),
        lasts_before::<B>(sl.0, record_start(rec.0)),
        next_kept(s.0, s.1, rec.0),
        sl.1.len() == sl.0.len(),
        slots_fit::<B>(sl.0, s.0),
    ensures
        entries_match_events(k, rec, s.1, out.placed@, (out.held@, out.left@)),
        tickets_kinds::<B>(rec.2, out.lasts@, out.ticket_events@),
        evidence_held::<B>(sl.0, rec.2, out.held@),
        tickets_named::<B>(
            s.1,
            rec.2,
            out.placed@,
            out.lasts@.map_values(|p: (usize, B::Ticket)| p.1),
            out.ticket_events@.0,
        ) && tickets_named::<B>(s.1, rec.2, out.placed@, out.uploads@, out.ticket_events@.1)
            && tickets_named::<B>(s.1, rec.2, out.placed@, out.reads@, out.ticket_events@.2),
        host_done_held::<B>(s.1, rec.2, out.placed@, out.held@),
        held_tokens_have_origin::<B>(sl.0, seen_in, rec.2, out.placed@, out.held@, s.1),
        latest_end_origin::<B>(seen_in, rec.2, out.placed@, s.1, rec.2.len() as int, out.seen@),
        seen_latest::<B>(s.1, rec.2, out.placed@, rec.2.len() as int, out.seen@),
        all_before(s.0, record_start(rec.0 + 1)) ==> all_before(s.1, record_start(rec.0 + 1)),
        lasts_before::<B>(sl.1, record_start(rec.0)),
        forall|d: int|
            0 <= d < sl.0.len() ==> staging_slots_preserved::<B>(sl.0[d], #[trigger] sl.1[d])
                && sl.1[d].reads@.is_prefix_of(sl.0[d].reads@),
        forall|d: usize|
            d < sl.0.len() ==> #[trigger] slots_used::<B>(sl.0[d as int], sl.1[d as int], rec.2, d),
        tickets_slots::<B>(s.1, rec.0, rec.2, out.uploads@, out.reads@, out.ticket_events@),
        lasts_cover(rec.2, out.ticket_events@, kept_events(rec.2, rec.2.len() as int)),
        forall|i: int|
            0 <= i < rec.2.len() && (#[trigger] rec.2[i]).work is Read ==> log_of(
                s.1,
                out.placed@[i].0,
            )[out.placed@[i].1 as int] is Op && log_of(
                s.1,
                out.placed@[i].0,
            )[out.placed@[i].1 as int]->Op_at == occurrence(rec.0, rec.2[i]),
        out.ticket_events@.1 == upload_events(rec.2, rec.2.len() as int) && out.ticket_events@.2
            == read_events(rec.2, rec.2.len() as int),
{
    reveal(slots_fit);
    s.0.lemma_counts();
    lemma_loop_end(
        SubmissionInputs { k, rec, sl: sl.0, seen: seen_in },
        s.1,
        sl.1,
        out,
        out.placed@,
        fit,
    );
    lemma_end_tickets(s.1, rec.2, out.placed@, out, fit);
    lemma_end_slots(sl, rec.2);
    lemma_end_reads_op(s.1, rec.0, rec.2, out.placed@);
    lemma_lasts_kept(sl, record_start(rec.0));
    lemma_next_kept_end(s.0, s.1, rec.0);
}

/// **The loop's end**: after all `n` events, the facts `submit_record` gives on success that the
/// loop's facts hold.
pub(in crate::runner::record) proof fn lemma_loop_end<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    s: Sides<B>,
    sl: Seq<TransferSlots<B>>,
    out: InvocationTickets<B>,
    placed: Seq<(LogOwner, nat)>,
    fit: nat,
)
    requires
        loop_facts(g, s, sl, out, placed, g.rec.2.len() as int),
        works_fit(g.rec.2, fit, s),
    ensures
        entries_match_events(g.k, g.rec, s, placed, (out.held@, out.left@)),
        host_done_held(s, g.rec.2, placed, out.held@),
        evidence_held(g.sl, g.rec.2, out.held@),
        held_tokens_have_origin(g.sl, g.seen, g.rec.2, placed, out.held@, s),
        latest_end_origin(g.seen, g.rec.2, placed, s, g.rec.2.len() as int, out.seen@),
        seen_latest(s, g.rec.2, placed, g.rec.2.len() as int, out.seen@),
        tickets_so_far(s, g.rec.2, placed, out, g.rec.2.len() as int),
        slots_so_far(g.sl, sl, g.rec.2, g.rec.2.len() as int),
        ops_at(s, g.rec.0, g.rec.2, placed, g.rec.2.len() as int),
        tickets_slots::<B>(s, g.rec.0, g.rec.2, out.uploads@, out.reads@, out.ticket_events@),
{
    reveal(loop_facts);
}

} // verus!
