//! One step of `submit_next` over `loop_at`: what the event asks (`lemma_next_asks`), `loop_at`
//! after an event that went out (`lemma_next_ok`), and what the record left when it was refused
//! (`lemma_next_err`).
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::placed::reveal_placed_len;

verus! {

/// What `loop_facts` says, clause by clause, for a step proved outside this module (a slice's,
/// `replay_step.rs`).
pub(in crate::runner::record) proof fn lemma_loop_facts_are<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    s: Sides<B>,
    sl: Seq<TransferSlots<B>>,
    out: InvocationTickets<B>,
    placed: Seq<(LogOwner, nat)>,
    i: int,
)
    ensures
        loop_facts(g, s, sl, out, placed, i) == {
            &&& entries_match_events(g.k, g.rec, s, placed, (out.held@, out.left@))
            &&& held_tokens_have_origin(g.sl, g.seen, g.rec.2, placed, out.held@, s)
            &&& latest_end_origin(g.seen, g.rec.2, placed, s, i, out.seen@)
            &&& ops_at(s, g.rec.0, g.rec.2, placed, i)
            &&& tickets_slots::<B>(
                s,
                g.rec.0,
                g.rec.2,
                out.uploads@,
                out.reads@,
                out.ticket_events@,
            )
            &&& seen_latest(s, g.rec.2, placed, i, out.seen@)
            &&& host_done_held(s, g.rec.2, placed, out.held@)
            &&& tickets_so_far(s, g.rec.2, placed, out, i)
            &&& slots_so_far(g.sl, sl, g.rec.2, i)
            &&& fills_pending(sl, g.rec.2, out.left@, out.held@, i)
            &&& evidence_held(g.sl, g.rec.2, out.held@)
        },
{
    reveal(loop_facts);
}

/// `loop_at` before event `i` gives what the event asks.
pub(in crate::runner::record) proof fn lemma_next_asks<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    x: ReplaySlices<B>,
    s: (Sides<B>, Sides<B>),
    sl: Seq<TransferSlots<B>>,
    c: SubmissionProgress<B>,
    i: int,
)
    requires
        loop_at(g, x, s.0, s.1, sl, c, i),
        i < g.rec.2.len(),
    ensures
        event_asks(g.k, g.rec, s.1, sl, c, i),
{
    reveal(loop_at);
    reveal(event_asks);
    lemma_loop_upload(g, s.1, sl, c.out, c.out.placed@, i, g.k.1.len());
}

/// An event leaves the sides' invariant, refused or not.
pub(in crate::runner::record) proof fn lemma_said_inv<B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    s: (Sides<B>, Sides<B>),
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    i: int,
    r: Result<(), InvocationRefused>,
)
    requires
        event_said(k, rec, s, sl, c, i, r),
    ensures
        s.1.inv(),
{
    reveal(event_said);
}

/// What the loop's steps read of the kept slots before event `i`: those left are the lower ones of
/// those given, and one is there for a copy that has an entry.
proof fn lemma_kept_before<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    s: (Sides<B>, Sides<B>, Sides<B>),
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    i: int,
    r: Result<(), InvocationRefused>,
)
    requires
        kept_so_far(s.1, (g.sl, sl.0), (g.rec.0, g.rec.2), c.0.out.placed@, c.0.out, i),
        kept_said((s.1, s.2), (g.rec.0, g.rec.2), i, sl, c, r),
        slots_fit::<B>(sl.0, s.1),
        0 <= i < g.rec.2.len() && works_fit(g.rec.2, g.k.1.len(), s.1),
    ensures
        kept_slots::kept_below((g.sl, sl.0)) && sl.0.len() == g.sl.len() && g.sl.len()
            <= usize::MAX,
        is_host_cache_copy(g.rec.2[i].work) ==> ({
            let d = g.rec.2[i].owner->Device_0 as int;
            &&& g.rec.2[i].owner is Device && d < sl.0.len()
            &&& r is Ok || run_log(s.2.devices()[d].view()) != run_log(s.1.devices()[d].view())
                ==> sl.0[d].kept@.len() > 0 && B::slot(&sl.0[d].kept@.last().slot).range
                == kept_range(g.rec.2[i].work)
        }),
{
    s.1.lemma_counts();
    assert(sl.0.len() == s.1.devices().len()) by {
        reveal(slots_fit);
    }
    reveal(kept_so_far);
    kept_slots::lemma_kept_slot_terms(
        s.1,
        (g.sl, sl.0),
        (g.rec.0, g.rec.2),
        c.0.out.placed@,
        c.0.out,
        i,
    );
    reveal(kept_said);
    assert(g.rec.2[i] == g.rec.2[i]);
    if is_host_cache_copy(g.rec.2[i].work) && r is Ok {
        let d = g.rec.2[i].owner->Device_0 as int;
        assert(kept_step(sl.0[d], sl.1[d], g.rec.2[i], d));
    }
}

/// The kept slots after event `i`.
proof fn lemma_next_kept_slots<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    s: (Sides<B>, Sides<B>),
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    c: (SubmissionProgress<B>, SubmissionProgress<B>, SubmissionProgress<B>),
    i: int,
    r: Result<(), InvocationRefused>,
)
    requires
        r is Ok && event_said(g.k, g.rec, s, sl, (c.0, c.1), i, r),
        0 <= i < g.rec.2.len() && c.0.out.placed@.len() == i && c.0.out.held@.len() == i
            && c.0.out.left@.len() == i,
        kept_so_far(s.0, (g.sl, sl.0), (g.rec.0, g.rec.2), c.0.out.placed@, c.0.out, i),
        works_fit(g.rec.2, g.k.1.len(), s.0) && slots_fit::<B>(sl.0, s.0),
        kept_slots::places_stand(s.0, g.rec.2, c.0.out.placed@),
        c.2.out == (InvocationTickets {
            placed: Ghost(
                c.0.out.placed@.push((g.rec.2[i].owner, log_of(s.0, g.rec.2[i].owner).len())),
            ),
            ..c.1.out
        }),
    ensures
        kept_so_far(s.1, (g.sl, sl.1), (g.rec.0, g.rec.2), c.2.out.placed@, c.2.out, i + 1),
        kept_good(s.1, sl.1, record_start(g.rec.0)),
{
    reveal(event_said);
    let (ws, p0) = (g.rec.2, c.0.out.placed@);
    let owner = ws[i].owner;
    lemma_works_fit_owners(ws, g.k.1.len(), s.0);
    let hb = lemma_said_push(s, g.k, g.rec, i, sl, (c.0, c.1));
    assert(hb.0.0 =~= Seq::empty());
    assert forall|r2: LogOwner| owner_in(s.0, r2) implies log_of(s.0, r2).is_prefix_of(
        #[trigger] log_of(s.1, r2),
    ) by {
        if r2 != owner {
            lemma_stepped_other(s.0, s.1, occurrence(g.rec.0, ws[i]), owner, r2);
        }
    }
    assert(sl.0.len() == s.0.devices().len() && g.sl.len() == sl.0.len()) by {
        reveal(slots_fit);
        reveal(kept_so_far);
    }
    assert(ws[i] == ws[i]);
    kept_slots::lemma_kept_step(s, (g.sl, sl.0, sl.1), (g.rec.0, ws), p0, (c.0, c.1), hb, r);
    kept_slots::lemma_kept_placed(
        s.1,
        (g.sl, sl.1),
        (g.rec.0, ws),
        c.2.out.placed@,
        (c.1.out, c.2.out),
        i + 1,
    );
    reveal(kept_said);
}

/// **Event `i` went out**: `loop_at` after it. `s` is the sides at the record's start, before the
/// event and after it; `c` what the record carried before the event, after it, and with the event's
/// place.
pub(in crate::runner::record) proof fn lemma_next_ok<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    x: ReplaySlices<B>,
    s: (Sides<B>, Sides<B>, Sides<B>),
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    c: (SubmissionProgress<B>, SubmissionProgress<B>, SubmissionProgress<B>),
    i: int,
    r: Result<(), InvocationRefused>,
)
    requires
        loop_at(g, x, s.0, s.1, sl.0, c.0, i),
        i < g.rec.2.len() && !in_slice(x.at@, i),
        r is Ok && event_said(g.k, g.rec, (s.1, s.2), sl, (c.0, c.1), i, r),
        c.2.out == (InvocationTickets {
            placed: Ghost(
                c.0.out.placed@.push((g.rec.2[i].owner, log_of(s.1, g.rec.2[i].owner).len())),
            ),
            ..c.1.out
        }),
    ensures
        loop_at(g, x, s.0, s.2, sl.1, c.2, i + 1),
{
    let (k, ws) = (g.rec.0, g.rec.2);
    let p0 = c.0.out.placed@;
    let at = (ws[i].owner, log_of(s.1, ws[i].owner).len());
    let fit = g.k.1.len();
    reveal(loop_at);
    reveal(event_said);
    lemma_same_owners_trans(s.0, s.1, s.2);
    lemma_runs_fit_kept(s.1, s.2, g.rec, x);
    lemma_slots_len_kept(sl.0, sl.1, s.1, s.2);
    lemma_works_fit_same(ws, fit, s.1, s.2);
    lemma_kept_before(g, s, sl, (c.0, c.1), i, r);
    lemma_loop_step(g, s, sl, (c.0, c.1), p0, fit, r);
    lemma_ran_kept_step(s, g.k, g.rec, sl, (c.0, c.1), p0, c.1.out.left@.get(i));
    lemma_next_kept_slots(g, (s.1, s.2), sl, c, i, r);
    lemma_placed_step(s, k, ws, p0, i);
    lemma_next_kept_step(s.0, (s.1, s.2), k, ws[i]);
    lemma_reads_step::<B>(c.0.out.reads@, c.1.out.reads@, ws, i);
    lemma_ready_step(s.1, s.2, k, ws, i);
    assert(ref_lt(occurrence(k, ws[i]), record_start(k + 1)));
    assert(s.2.carry_ok(&c.1, record_start(k + 1)));
    assert(c.2.out.seen == c.1.out.seen);
    assert forall|i2: int| i + 1 <= i2 < ws.len() implies s.2.carry_ok(
        &c.2,
        occurrence(k, #[trigger] ws[i2]),
    ) by {
        assert(s.2.carry_ok(&c.1, occurrence(k, ws[i2])));
    }
    assert(p0.len() == i) by {
        reveal_placed_len(s, k, ws, p0, i);
    }
    lemma_longer_step((s.1, s.2), occurrence(k, ws[i]), ws[i].owner);
    lemma_event_sent((s.1, s.2), p0, x.at@, at);
    lemma_loop_facts_placed(g, s.2, sl.1, (c.1.out, c.2.out), p0.push(at), i + 1);
}

/// **Event `i` was refused**: what the record left, once the session is over. `s` is the sides at
/// the record's start, before the event, after it and at the end.
pub(in crate::runner::record) proof fn lemma_next_err<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    x: ReplaySlices<B>,
    s: (Sides<B>, Sides<B>, Sides<B>, Sides<B>),
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    i: int,
    r: Result<(), InvocationRefused>,
)
    requires
        loop_at(g, x, s.0, s.1, sl.0, c.0, i),
        i < g.rec.2.len(),
        r is Err && event_said(g.k, g.rec, (s.1, s.2), sl, c, i, r),
        s.3.inv() && !s.3.live() && s.3.devices() == s.2.devices() && s.3.hosts() == s.2.hosts()
            && s.3.sid() == s.2.sid() && s.3.arena() == s.2.arena(),
    ensures
        record_failed(g, s.0, s.3, r->Err_0),
        sl.1.len() == g.sl.len(),
{
    reveal(loop_at);
    reveal(event_said);
    lemma_same_owners_trans(s.0, s.1, s.2);
    lemma_slots_len_kept(sl.0, sl.1, s.1, s.2);
    lemma_kept_before(g, (s.0, s.1, s.2), sl, c, i, r);
    kept_slots::lemma_kept_held_is(
        s.1,
        (g.sl, sl.0),
        (g.rec.0, g.rec.2),
        c.0.out.placed@,
        c.0.out,
        i,
    );
    lemma_loop_err(g, (s.0, s.1, s.2), sl, c, c.0.out.placed@, g.k.1.len(), r);
    lemma_ended_said(g, s.0, (s.2, s.3));
    reveal(record_failed);
}

} // verus!
