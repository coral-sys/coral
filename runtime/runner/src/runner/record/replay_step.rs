//! **One slice of a record submitted as one replay**: the replay arm of `submit_record`'s loop
//! (`submit_slice`). The slice is one entry of its device's log, holding the latest host unit's
//! `Done` the record has; its device's launch ticket comes with it when the record has nothing
//! later on that device.
//!
//! The proof joins the lemmas over a slice, each about its own clauses of `loop_at`:
//! `lemma_slice_replayed` (places and entries), `lemma_slice_held` (evidence), `lemma_slice_quiet`
//! and `lemma_slice_ready` (host work, and what may come next), `lemma_slice_tickets`,
//! `lemma_slice_slots_fit` and `lemma_slice_ops` (tickets, slots and `Op`s). `lemma_slice_asks`
//! gives what the call asks, `lemma_slice_logged` what holds once the entry is in the log,
//! `lemma_slice_ok` and `lemma_slice_err` the two ends.
use super::*;
#[cfg(verus_keep_ghost)]
use super::event_lemmas::lemma_waits_ok;
#[cfg(verus_keep_ghost)]
use super::events::seen_held;
#[cfg(verus_keep_ghost)]
use super::placed::reveal_placed_len;
#[cfg(verus_keep_ghost)]
use super::replay_slice::{
    lemma_one_entry_more, lemma_slice_replayed, lemma_slice_sent, held_sets_after_slice, with_slice,
};
#[cfg(verus_keep_ghost)]
use super::replayed::lemma_run_refs_ordered;
#[cfg(verus_keep_ghost)]
use super::replay_slice::{lemma_one_entry_stands, one_entry_more};
#[cfg(verus_keep_ghost)]
use super::runs_at::RunAt;
#[cfg(verus_keep_ghost)]
use crate::runner::held::logs_extended;
#[cfg(verus_keep_ghost)]
use crate::runner::graph::run_ordered;
#[cfg(verus_keep_ghost)]
use crate::runner::sides::replay::{replays_run, RunGraph};
use coral_runtime_plugin::plugin::backend::Waits;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::same;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::held::ticket_sets;

verus! {

/// `l` after `m` more events that left nothing in a slot, as a slice's launches do.
pub closed spec fn with_events_leaving_nothing(l: SlotBytesLeft, m: nat) -> SlotBytesLeft {
    SlotBytesLeft {
        n: l.n + m,
        at: |i: int|
            if l.n <= i < l.n + m {
                Seq::<u8>::empty()
            } else {
                (l.at)(i)
            },
    }
}

/// The graph of slice `a` of `x`.
spec fn graph_at<B: Backend>(x: ReplaySlices<B>, a: RunAt) -> RunGraph<B> {
    x.graphs@[a.dev as int][a.graph as int]
}

/// The occurrences slice `a` of record `rec` replays.
spec fn refs_at(rec: (nat, InvocationFrame, Seq<EventWork>), a: RunAt) -> Seq<EventRef> {
    run_refs(rec, a.lo as int, (a.hi - a.lo) as nat)
}

/// The sets a slice's call holds: no ticket, and the latest host unit's `Done` the record has.
spec fn held_at(seen: Option<SeenEnd>) -> HeldSets {
    (Seq::empty(), seen_sets(seen))
}

/// What `runs_fit` says of slice `a` of `x`, on the sides `s`.
spec fn slice_fits<B: Backend>(
    s: Sides<B>,
    rec: (nat, InvocationFrame, Seq<EventWork>),
    x: ReplaySlices<B>,
    a: RunAt,
) -> bool {
    let g = graph_at(x, a);
    let v = s.devices()[a.dev as int].view();
    &&& a.dev < s.devices().len() && a.dev < x.graphs@.len() && a.graph
        < x.graphs@[a.dev as int].len()
    &&& a.lo < a.hi <= rec.2.len() && g.run().len() == a.hi - a.lo
    &&& rec.2[a.lo as int].owner == LogOwner::Device(a.dev)
    &&& g.of(v)
    &&& run_of_record(rec, a.lo as int, g.run(), v.device)
    &&& keeps_after(rec.2, a.lo as int, g.run().len(), g.before())
    &&& a.last == last_on_owner(rec.2, a.hi - 1)
}

/// What the call of slice `a` left, from the sides `s.0` to `s.1`, however it ended: no other
/// device and no host moved, and device `a.dev`'s log is as it was, or holds one entry more, the
/// replay of the slice holding `h`.
#[verifier::opaque]
spec fn slice_called<B: Backend>(
    s: (Sides<B>, Sides<B>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    x: ReplaySlices<B>,
    a: RunAt,
    h: HeldSets,
) -> bool {
    let (v0, v1) = (s.0.devices()[a.dev as int].view(), s.1.devices()[a.dev as int].view());
    let ent = run_log(v1).last();
    &&& s.1.inv() && s.1.arena() == s.0.arena() && s.1.sid() == s.0.sid() && s.1.hosts()
        == s.0.hosts()
    &&& s.1.devices().len() == s.0.devices().len()
    &&& forall|d2: int|
        0 <= d2 < s.0.devices().len() && d2 != a.dev ==> #[trigger] s.1.devices()[d2]
            == s.0.devices()[d2]
    &&& same(v0, v1)
    &&& run_log(v1) == run_log(v0) || {
        &&& run_log(v1) == run_log(v0).push(ent) && replays_run(
            ent,
            graph_at(x, a),
            refs_at(rec, a),
        )
        &&& ent->Replay_waits == waits_of(s.0.sid(), h.0, h.1) && ent->Replay_known == known_of(
            h.0,
            h.1,
        )
    }
}

/// What the record carries after slice `a` (`c.1`), from what it carried before (`c.0`). The events
/// of the slice share one place, position `at.1` of log `at.0`, and what the call held. They left
/// nothing in a slot.
spec fn slice_carried<B: Backend>(
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    at: (LogOwner, nat),
    a: RunAt,
) -> bool {
    let m = (a.hi - a.lo) as nat;
    &&& c.1.out.seen@ == c.0.out.seen@
    &&& c.1.out.placed@ == with_slice(c.0.out.placed@, at.0, at.1, m)
    &&& c.1.out.held@ == held_sets_after_slice(c.0.out.held@, held_at(c.0.out.seen@), m)
    &&& c.1.out.left@ == with_events_leaving_nothing(c.0.out.left@, m)
}

/// The call gives a ticket `t` exactly when the slice ends its device's owner, and the record keeps
/// it. It is the ticket of the new entry, on the device's handle, and stands in `lasts` under the
/// slice's last event.
spec fn slice_ticket<B: Backend>(
    s: (Sides<B>, Sides<B>),
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    a: RunAt,
    t: Option<B::Ticket>,
) -> bool {
    let v = s.0.devices()[a.dev as int].view();
    let (o0, o1) = (c.0.out, c.1.out);
    &&& t is Some <==> a.last
    &&& t matches Some(t) ==> tokens(&t) == entry_tokens(
        s.0.sid(),
        v.device,
        run_log(s.1.devices()[a.dev as int].view()).last(),
    ) && B::ticket_on(&t) == (s.0.sid(), v.device, v.number)
    &&& o1.lasts@ == match t {
        Some(t) => o0.lasts@.push((a.dev, t)),
        None => o0.lasts@,
    }
    &&& o1.uploads@ == o0.uploads@ && o1.reads@ == o0.reads@ && o1.kept@ == o0.kept@
        && o1.host_cache_evidence@ == o0.host_cache_evidence@ && o1.kept_events@ == o0.kept_events@
    &&& o1.ticket_events@ == (
        if t is Some {
            o0.ticket_events@.0.push((a.hi - 1) as nat)
        } else {
            o0.ticket_events@.0
        },
        o0.ticket_events@.1,
        o0.ticket_events@.2,
    )
}

/// `loop_at` before slice `n` gives what its replay asks: the slice fits, its first occurrence may
/// come next on its device's log and after all the call holds.
proof fn lemma_slice_asks<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    x: ReplaySlices<B>,
    s: (Sides<B>, Sides<B>),
    sl: Seq<TransferSlots<B>>,
    c: SubmissionProgress<B>,
    n: int,
)
    requires
        0 <= n < x.at@.len(),
        loop_at(g, x, s.0, s.1, sl, c, x.at@[n].lo as int),
    ensures
        slice_fits(s.1, g.rec, x, x.at@[n]),
        s.1.inv() && s.1.live(),
        ({
            let at = refs_at(g.rec, x.at@[n]);
            &&& run_ordered(at) && at.len() == x.at@[n].hi - x.at@[n].lo
            &&& s.1.next_on_device(x.at@[n].dev as int, at[0])
            &&& tokens_before_event(seen_sets(c.out.seen@), at[0])
        }),
        sets_named(s.1, seen_sets(c.out.seen@)),
        c.out.seen@ matches Some(d) ==> d.sid() == s.1.sid(),
        sl.len() == g.sl.len(),
{
    reveal(loop_at);
    reveal(runs_fit);
    let a = x.at@[n];
    let w = g.rec.2[a.lo as int];
    lemma_run_refs_ordered(
        g.rec,
        a.lo as int,
        graph_at(x, a).run(),
        s.1.devices()[a.dev as int].view().device,
    );
    assert(refs_at(g.rec, a)[0] == occurrence(g.rec.0, w));
    assert(s.1.carry_ok(&c, occurrence(g.rec.0, w)));
}

/// The call of a slice keeps the owners.
proof fn lemma_slice_owners<B: Backend>(
    s: (Sides<B>, Sides<B>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    x: ReplaySlices<B>,
    a: RunAt,
    h: HeldSets,
)
    requires
        slice_called(s, rec, x, a, h),
    ensures
        same_owners(s.0, s.1),
        s.1.inv(),
{
    reveal(slice_called);
    reveal(same_handle);
    assert forall|d: int| 0 <= d < s.0.devices().len() implies same_handle(
        (#[trigger] s.0.devices()[d]).view(),
        s.1.devices()[d].view(),
    ) by {
        assert(d == a.dev || s.1.devices()[d] == s.0.devices()[d]);
    }
}

/// **The slice's entry is in its device's log**: the loop's facts over the slice too, but for its
/// ticket. The call may have succeeded, or failed with its entry in flight. `s` is the sides at the
/// record's start, before the call and after it.
proof fn lemma_slice_logged<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    x: ReplaySlices<B>,
    s: (Sides<B>, Sides<B>, Sides<B>),
    sl: Seq<TransferSlots<B>>,
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    a: RunAt,
)
    requires
        loop_at(g, x, s.0, s.1, sl, c.0, a.lo as int),
        slice_fits(s.1, g.rec, x, a),
        slice_called((s.1, s.2), g.rec, x, a, held_at(c.0.out.seen@)),
        run_log(s.2.devices()[a.dev as int].view()) != run_log(s.1.devices()[a.dev as int].view()),
        slice_carried(c, (LogOwner::Device(a.dev), log_of(s.1, LogOwner::Device(a.dev)).len()), a),
    ensures
        step_frame((s.1, s.2), g.rec.2, c.0.out.placed@),
        placed_ok((s.0, s.2), g.rec.0, g.rec.2, c.1.out.placed@, a.hi as int),
        entries_match_events(g.k, g.rec, s.2, c.1.out.placed@, (c.1.out.held@, c.1.out.left@)),
        held_tokens_have_origin(g.sl, g.seen, g.rec.2, c.1.out.placed@, c.1.out.held@, s.2),
        evidence_held(g.sl, g.rec.2, c.1.out.held@),
        host_done_held(s.2, g.rec.2, c.1.out.placed@, c.1.out.held@),
        latest_end_origin(g.seen, g.rec.2, c.1.out.placed@, s.2, a.hi as int, c.1.out.seen@),
        seen_latest(s.2, g.rec.2, c.1.out.placed@, a.hi as int, c.1.out.seen@),
        fills_pending(sl, g.rec.2, c.1.out.left@, c.1.out.held@, a.hi as int),
        opaque_ran_from(s.0, s.2, g.rec.2, c.1.out.placed@, c.1.out.left@),
        next_kept(s.0, s.2, g.rec.0),
{
    let (k, ws) = (g.rec.0, g.rec.2);
    let gr = graph_at(x, a);
    let h = held_at(c.0.out.seen@);
    let p0 = c.0.out.placed@;
    let v = s.1.devices()[a.dev as int].view();
    let v2 = s.2.devices()[a.dev as int].view();
    let ent = run_log(v2).last();
    reveal(loop_at);
    lemma_loop_facts_are(g, s.1, sl, c.0.out, p0, a.lo as int);
    lemma_slice_owners((s.1, s.2), g.rec, x, a, h);
    reveal(slice_called);
    assert(ent is Replay) by {
        reveal(replays_run);
    }
    reveal_placed_len(s, k, ws, p0, a.lo as int);
    lemma_slice_frame(s, k, ws, p0, a.dev);
    lemma_one_entry_more((s.1, s.2), a.dev, ent);
    assert(v2.device == v.device) by {
        reveal(same_handle);
    }
    assert(gr.of(v2)) by {
        reveal(same_handle);
        gr.lemma_kept(v, v2);
    }
    lemma_slice_replayed(
        g.k,
        g.rec,
        s,
        p0,
        (c.0.out.held@, c.0.out.left@, c.1.out.left@),
        gr,
        (a.dev, ent, a.lo as int, h),
    );
    lemma_slice_held(
        (g.sl, g.seen),
        g.rec,
        (s.1, s.2),
        p0,
        (c.0.out.held@, c.0.out.seen@),
        (gr.run(), v.device),
        h,
    );
    assert(loop_before_slice(g, (s.0, s.1), sl, c.0, p0, g.k.1.len())) by {
        reveal(loop_before_slice);
    }
    lemma_slice_quiet(g, s, sl, c, p0, g.k.1.len(), (a.dev, gr, ent, h));
}

/// **A slice went out**: `loop_at` after its last event. `s` is the sides at the record's start,
/// before the call and after it; `c` what the record carried before and after it; `t` the call's
/// ticket.
proof fn lemma_slice_ok<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    x: ReplaySlices<B>,
    s: (Sides<B>, Sides<B>, Sides<B>),
    sl: Seq<TransferSlots<B>>,
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    a: RunAt,
    t: Option<B::Ticket>,
)
    requires
        loop_at(g, x, s.0, s.1, sl, c.0, a.lo as int),
        slices_apart(x.at@) && x.at@.contains(a),
        slice_fits(s.1, g.rec, x, a),
        slice_called((s.1, s.2), g.rec, x, a, held_at(c.0.out.seen@)),
        s.2.live(),
        run_log(s.2.devices()[a.dev as int].view()) != run_log(s.1.devices()[a.dev as int].view()),
        slice_carried(c, (LogOwner::Device(a.dev), log_of(s.1, LogOwner::Device(a.dev)).len()), a),
        slice_ticket((s.1, s.2), c, a, t),
    ensures
        loop_at(g, x, s.0, s.2, sl, c.1, a.hi as int),
{
    let (k, ws) = (g.rec.0, g.rec.2);
    let gr = graph_at(x, a);
    let h = held_at(c.0.out.seen@);
    let p0 = c.0.out.placed@;
    let ent = run_log(s.2.devices()[a.dev as int].view()).last();
    lemma_slice_logged(g, x, s, sl, c, a);
    lemma_slice_owners((s.1, s.2), g.rec, x, a, h);
    reveal(loop_at);
    lemma_loop_facts_are(g, s.1, sl, c.0.out, p0, a.lo as int);
    lemma_loop_facts_are(g, s.2, sl, c.1.out, c.1.out.placed@, a.hi as int);
    reveal(slice_called);
    reveal_placed_len(s, k, ws, p0, a.lo as int);
    lemma_same_owners_trans(s.0, s.1, s.2);
    lemma_runs_fit_kept(s.1, s.2, g.rec, x);
    lemma_works_fit_same(ws, g.k.1.len(), s.1, s.2);
    lemma_slice_slots_fit((s.1, s.2), sl);
    lemma_slice_ready((s.1, s.2), g.rec, a.lo as int, sl, c, (a.dev, gr, ent));
    lemma_run_one_owner(g.rec, a.lo as int, gr.run(), s.1.devices()[a.dev as int].view().device);
    lemma_slice_tickets(
        (s.1, s.2),
        k,
        ws,
        p0,
        (a.dev, a.hi as int, t),
        (g.sl, sl),
        (c.0.out, c.1.out),
    );
    lemma_slice_ops((s.1, s.2), k, ws, p0, a.hi as int);
    assert(ent is Replay) by {
        reveal(replays_run);
    }
    lemma_one_entry_more((s.1, s.2), a.dev, ent);
    lemma_slice_sent((s.1, s.2), p0, (LogOwner::Device(a.dev), ent), x.at@, a);
    lemma_slice_kept_slots(g, (s.1, s.2), sl, (c.0.out, c.1.out), a, ent);
}

/// `kept_held` over a slice: its events are launches, so the held sets say the same of the kept
/// slots as before.
proof fn lemma_slice_kept_held<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    s: Sides<B>,
    sl: Seq<TransferSlots<B>>,
    o: InvocationTickets<B>,
    a: RunAt,
)
    requires
        kept_so_far(s, (g.sl, sl), (g.rec.0, g.rec.2), o.placed@, o, a.lo as int),
        one_owner_launches(g.rec.2, a.lo as int, a.hi as int) && o.held@.len() == a.lo
            && o.left@.len() == a.lo,
    ensures
        kept_held(
            g.sl,
            g.rec.2,
            held_sets_after_slice(o.held@, held_at(o.seen@), (a.hi - a.lo) as nat),
            with_events_leaving_nothing(o.left@, (a.hi - a.lo) as nat),
        ),
{
    let (h, l) = (
        held_sets_after_slice(o.held@, held_at(o.seen@), (a.hi - a.lo) as nat),
        with_events_leaving_nothing(o.left@, (a.hi - a.lo) as nat),
    );
    lemma_owner_launches_are(g.rec.2, a.lo as int, a.hi as int);
    kept_slots::lemma_kept_held_is(s, (g.sl, sl), (g.rec.0, g.rec.2), o.placed@, o, a.lo as int);
    assert(h.subrange(0, a.lo as int) =~= o.held@);
    kept_slots::lemma_kept_held_over(g.sl, g.rec.2, (o.held@, o.left@), (h, l));
}

/// The kept slots after a slice: its events are launches, so no kept slot is touched, and the slots
/// still fit.
proof fn lemma_slice_kept_slots<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    s: (Sides<B>, Sides<B>),
    sl: Seq<TransferSlots<B>>,
    o: (InvocationTickets<B>, InvocationTickets<B>),
    a: RunAt,
    ent: Submission,
)
    requires
        kept_so_far(s.0, (g.sl, sl), (g.rec.0, g.rec.2), o.0.placed@, o.0, a.lo as int)
            && kept_good(s.0, sl, record_start(g.rec.0)),
        s.0.inv() && s.1.inv() && same_owners(s.0, s.1) && a.dev < s.0.devices().len()
            && slots_fit::<B>(sl, s.0),
        one_entry_more(s, LogOwner::Device(a.dev), ent) && logs_extended(s.0.logs(), s.1.logs()),
        one_owner_launches(g.rec.2, a.lo as int, a.hi as int),
        kept_slots::places_stand(s.0, g.rec.2, o.0.placed@) && o.0.placed@.len() == a.lo
            && o.0.held@.len() == a.lo && o.0.left@.len() == a.lo,
        o.1.placed@ == with_slice(
            o.0.placed@,
            LogOwner::Device(a.dev),
            log_of(s.0, LogOwner::Device(a.dev)).len(),
            (a.hi - a.lo) as nat,
        ),
        o.1.held@ == held_sets_after_slice(o.0.held@, held_at(o.0.seen@), (a.hi - a.lo) as nat)
            && o.1.left@ == with_events_leaving_nothing(o.0.left@, (a.hi - a.lo) as nat),
        o.1.kept@ == o.0.kept@ && o.1.host_cache_evidence@ == o.0.host_cache_evidence@
            && o.1.kept_events@ == o.0.kept_events@,
    ensures
        kept_so_far(s.1, (g.sl, sl), (g.rec.0, g.rec.2), o.1.placed@, o.1, a.hi as int)
            && kept_good(s.1, sl, record_start(g.rec.0)),
{
    lemma_owner_launches_are(g.rec.2, a.lo as int, a.hi as int);
    lemma_one_entry_stands(s, LogOwner::Device(a.dev), ent);
    assert(o.1.placed@.subrange(0, a.lo as int) =~= o.0.placed@);
    assert(o.1.held@.subrange(0, a.lo as int) =~= o.0.held@);
    kept_slots::lemma_kept_over(
        s,
        (g.sl, sl, sl),
        (g.rec.0, g.rec.2),
        (o.0.placed@, o.1.placed@),
        o,
        (a.lo as int, a.hi as int),
    );
    assert(sl.len() == s.0.devices().len()) by {
        reveal(slots_fit);
    }
    kept_slots::lemma_kept_good_kept(s, (sl, sl), record_start(g.rec.0));
}

/// A slice was refused with its entry in flight: the record's facts hold over the slice.
proof fn lemma_slice_err_logged<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    x: ReplaySlices<B>,
    s: (Sides<B>, Sides<B>, Sides<B>),
    sl: Seq<TransferSlots<B>>,
    c: SubmissionProgress<B>,
    a: RunAt,
    e: InvocationRefused,
)
    requires
        loop_at(g, x, s.0, s.1, sl, c, a.lo as int),
        slice_fits(s.1, g.rec, x, a),
        slice_called((s.1, s.2), g.rec, x, a, held_at(c.out.seen@)),
        !s.2.live(),
        !(e is NothingQueued),
        run_log(s.2.devices()[a.dev as int].view()) != run_log(s.1.devices()[a.dev as int].view()),
    ensures
        record_failed(g, s.0, s.2, e),
{
    let (k, ws) = (g.rec.0, g.rec.2);
    let p0 = c.out.placed@;
    let (owner, m) = (LogOwner::Device(a.dev), (a.hi - a.lo) as nat);
    let c1 = SubmissionProgress {
        out: InvocationTickets {
            placed: Ghost(with_slice(p0, owner, log_of(s.1, owner).len(), m)),
            held: Ghost(held_sets_after_slice(c.out.held@, held_at(c.out.seen@), m)),
            left: Ghost(with_events_leaving_nothing(c.out.left@, m)),
            ..c.out
        },
    };
    lemma_slice_owners((s.1, s.2), g.rec, x, a, held_at(c.out.seen@));
    assert(same_owners(s.0, s.2)) by {
        reveal(loop_at);
        lemma_same_owners_trans(s.0, s.1, s.2);
    }
    lemma_slice_logged(g, x, s, sl, (c, c1), a);
    lemma_ran_kept_end(s.0, s.2, ws, c1.out.placed@, c1.out.left@);
    lemma_next_kept_end(s.0, s.2, k);
    assert(kept_held(g.sl, ws, c1.out.held@, c1.out.left@)) by {
        reveal(loop_at);
        lemma_run_one_owner(
            g.rec,
            a.lo as int,
            graph_at(x, a).run(),
            s.1.devices()[a.dev as int].view().device,
        );
        lemma_slice_kept_held(g, s.1, sl, c.out, a);
    }
    reveal(record_failed);
    assert(placed_ok((s.0, s.2), k, ws, c1.out.placed@, a.hi as int) && entries_match_events(
        g.k,
        g.rec,
        s.2,
        c1.out.placed@,
        (c1.out.held@, c1.out.left@),
    ));
}

/// A slice was refused and no log moved: the record's facts hold before it.
proof fn lemma_slice_err_kept<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    x: ReplaySlices<B>,
    s: (Sides<B>, Sides<B>, Sides<B>),
    sl: Seq<TransferSlots<B>>,
    c: SubmissionProgress<B>,
    a: RunAt,
    e: InvocationRefused,
)
    requires
        loop_at(g, x, s.0, s.1, sl, c, a.lo as int),
        slice_called((s.1, s.2), g.rec, x, a, held_at(c.out.seen@)),
        !s.2.live(),
        e is NothingQueued ==> a.lo == 0,
        run_log(s.2.devices()[a.dev as int].view()) == run_log(s.1.devices()[a.dev as int].view()),
    ensures
        record_failed(g, s.0, s.2, e),
{
    let (k, ws) = (g.rec.0, g.rec.2);
    let p0 = c.out.placed@;
    lemma_slice_owners((s.1, s.2), g.rec, x, a, held_at(c.out.seen@));
    assert(logs_kept(s.1, s.2) && s.2.hosts() == s.1.hosts()) by {
        reveal(slice_called);
    }
    reveal(loop_at);
    lemma_same_owners_trans(s.0, s.1, s.2);
    lemma_placed_facts((s.0, s.1), k, ws, p0, a.lo as int);
    lemma_placed_kept(s, k, ws, p0, a.lo as int);
    lemma_loop_err_kept(g, (s.1, s.2), sl, c.out, p0, a.lo as int);
    lemma_next_kept_logs(s.0, (s.1, s.2), k);
    lemma_next_kept_end(s.0, s.2, k);
    lemma_ran_kept_hosts(s, ws, p0, c.out.left@);
    lemma_ran_kept_end(s.0, s.2, ws, p0, c.out.left@);
    kept_slots::lemma_kept_held_is(s.1, (g.sl, sl), (k, ws), p0, c.out, a.lo as int);
    reveal(record_failed);
    assert(placed_ok((s.0, s.2), k, ws, p0, a.lo as int) && entries_match_events(
        g.k,
        g.rec,
        s.2,
        p0,
        (c.out.held@, c.out.left@),
    ));
}

/// **A slice was refused**: what the record left. The slice's entry is in flight, or no log moved.
proof fn lemma_slice_err<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    x: ReplaySlices<B>,
    s: (Sides<B>, Sides<B>, Sides<B>),
    sl: Seq<TransferSlots<B>>,
    c: SubmissionProgress<B>,
    a: RunAt,
    e: InvocationRefused,
)
    requires
        loop_at(g, x, s.0, s.1, sl, c, a.lo as int),
        slice_fits(s.1, g.rec, x, a),
        slice_called((s.1, s.2), g.rec, x, a, held_at(c.out.seen@)),
        !s.2.live(),
        e is NothingQueued ==> a.lo == 0 && run_log(s.2.devices()[a.dev as int].view()) == run_log(
            s.1.devices()[a.dev as int].view(),
        ),
    ensures
        record_failed(g, s.0, s.2, e),
{
    if run_log(s.2.devices()[a.dev as int].view()) != run_log(s.1.devices()[a.dev as int].view()) {
        lemma_slice_err_logged(g, x, s, sl, c, a, e);
    } else {
        lemma_slice_err_kept(g, x, s, sl, c, a, e);
    }
}

/// A call that succeeded left its entry as the last of its device's log, nothing in flight.
proof fn lemma_slice_last<B: Backend>(s: (Sides<B>, Sides<B>), d: int)
    requires
        s.1.inv() && s.1.live(),
        0 <= d < s.1.devices().len(),
        s.1.devices()[d].view().log == s.0.devices()[d].view().log.push(
            s.1.devices()[d].view().log.last(),
        ),
        s.1.devices()[d].view().maybe_in_flight == s.0.devices()[d].view().maybe_in_flight,
    ensures
        run_log(s.1.devices()[d].view()) != run_log(s.0.devices()[d].view()),
        run_log(s.1.devices()[d].view()).last() == s.1.devices()[d].view().log.last(),
{
    s.1.lemma_live_usable();
    s.1.lemma_usable_log(d);
    assert(run_log(s.1.devices()[d].view()).len() == run_log(s.0.devices()[d].view()).len() + 1);
}

// Controls: what the loop's statement refuses of a slice. (`last` false on a slice that ends its
// owner, and `last` true on one that does not, are refused at `runs_fit`: `runs_at.rs`.)
/// **A slice that keeps no ticket though it ends its owner**: the loop does not stand after it,
/// whatever the call left.
proof fn control_ticket_not_kept<B: Backend, K: HostKernel<B>>(
    g: SubmissionInputs<B, K>,
    x: ReplaySlices<B>,
    s: (Sides<B>, Sides<B>, Sides<B>),
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    a: RunAt,
)
    requires
        loop_at(g, x, s.0, s.1, sl.0, c.0, a.lo as int),
        slice_fits(s.1, g.rec, x, a),
        a.last,
        c.1.out.lasts@ == c.0.out.lasts@,
    ensures
        !loop_at(g, x, s.0, s.2, sl.1, c.1, a.hi as int),
{
    let (p0, p1) = (c.0.out.placed@, c.1.out.placed@);
    reveal(loop_at);
    reveal_placed_len(s, g.rec.0, g.rec.2, p0, a.lo as int);
    lemma_loop_facts_are(g, s.1, sl.0, c.0.out, p0, a.lo as int);
    lemma_loop_facts_are(g, s.2, sl.1, c.1.out, p1, a.hi as int);
    lemma_run_one_owner(
        g.rec,
        a.lo as int,
        graph_at(x, a).run(),
        s.1.devices()[a.dev as int].view().device,
    );
    lemma_ticket_missed((s.1, s.2), g.rec.2, (p0, p1), a.hi as int, (c.0.out, c.1.out));
}

/// **A slice after a failed one**: a record that failed ended the session, and `submit_slice` asks
/// for `loop_at`, which holds of no session that is over. So no replay follows a fault, of this
/// record or of another.
proof fn control_slice_after_failure<B: Backend, K: HostKernel<B>>(
    g: (SubmissionInputs<B, K>, SubmissionInputs<B, K>),
    x: ReplaySlices<B>,
    s: (Sides<B>, Sides<B>, Sides<B>),
    e: InvocationRefused,
    at: (Seq<TransferSlots<B>>, SubmissionProgress<B>, int),
)
    requires
        record_failed(g.0, s.0, s.1, e),
    ensures
        !loop_at(g.1, x, s.2, s.1, at.0, at.1, at.2),
{
    reveal(record_failed);
    reveal(loop_at);
}

impl<B: Backend> Sides<B> {
    /// Submits slice `n` of `runs`, events `lo..hi` of the record, as one replay of its graph: one
    /// entry of its device's log. The device's launch ticket goes into `c` exactly when the slice
    /// has the device's last event of the record. A slice takes no slot, so the record's slots stay
    /// `sl`. A replay that failed ended the session, as a launch that failed does.
    pub(super) fn submit_slice<K: HostKernel<B>>(
        &mut self,
        rec: &InvocationToSubmit,
        runs: &ReplaySlices<'_, B>,
        n: usize,
        c: &mut SubmissionProgress<B>,
        x: Ghost<(SubmissionInputs<B, K>, Sides<B>)>,
        sl: Ghost<Seq<TransferSlots<B>>>,
    ) -> (r: Result<(), InvocationRefused>)
        requires
            n < runs.at@.len(),
            x@.0.rec == (rec.k as nat, rec.frame, rec.events@),
            loop_at(x@.0, *runs, x@.1, *old(self), sl@, *old(c), runs.at@[n as int].lo as int),
            holds_unsliced_events(*rec.events, runs.at@),
        ensures
            runs.at@[n as int].lo < runs.at@[n as int].hi <= rec.events@.len(),
            sl@.len() == x@.0.sl.len(),
            r is Ok ==> loop_at(
                x@.0,
                *runs,
                x@.1,
                *final(self),
                sl@,
                *final(c),
                runs.at@[n as int].hi as int,
            ),
            r matches Err(e) ==> record_failed(x@.0, x@.1, *final(self), e),
    {
        let a = &runs.at[n];
        let ghost (g, s0) = x@;
        let ghost sl = sl@;
        let ghost (sa, c0) = (*self, *c);
        let ghost h = held_at(c.out.seen@);
        let ghost owner = LogOwner::Device(a.dev);
        proof {
            lemma_slice_asks(g, *runs, (s0, sa), sl, c0, n as int);
        }
        let graph = match runs.graphs.get(a.dev, a.graph) {
            Some(graph) => graph,
            None => {
                // `runs_fit` names a graph for every slice. A caller that is not checked and names
                // none is refused.
                proof {
                    assert(false);
                }
                self.end();
                return Err(no_slot(a.lo));
            },
        };
        let at: Ghost<Seq<EventRef>> = Ghost(refs_at(g.rec, *a));
        let none: Vec<&B::Ticket> = Vec::new();
        let tracked mut held: Seq<&Done> = Seq::tracked_empty();
        proof {
            held = seen_held(c.out.seen.borrow(), sa.sid());
            lemma_waits_ok(sa, none@, held, at@[0]);
        }
        let w: Waits<B> = Waits {
            device: none.as_slice(),
            host: Tracked(held),
            sid: Ghost(sa.sid()),
        };
        let r = self.replay(a.dev, at, graph, a.last, w);
        proof {
            assert(ticket_sets(w.device@) == h.0 && done_sets(w.host@) == h.1);
            assert(slice_called((sa, *self), g.rec, *runs, *a, h)) by {
                reveal(slice_called);
            }
        }
        let t = match r {
            Ok(t) => t,
            Err(f) => {
                let e = record_error(f, a.dev, a.lo);
                proof {
                    lemma_slice_err(g, *runs, (s0, sa, *self), sl, c0, *a, e);
                }
                return Err(e);
            },
        };
        let ghost ticket = t;
        if let Some(t) = t {
            c.out.lasts.push((a.dev, t));
        }
        let ghost (o0, m) = (c0.out, (a.hi - a.lo) as nat);
        let ghost te = o0.ticket_events@;
        c.out.ticket_events = Ghost(
            (
                if a.last {
                    te.0.push((a.hi - 1) as nat)
                } else {
                    te.0
                },
                te.1,
                te.2,
            ),
        );
        c.out.placed = Ghost(with_slice(o0.placed@, owner, log_of(sa, owner).len(), m));
        c.out.held = Ghost(held_sets_after_slice(o0.held@, h, m));
        c.out.left = Ghost(with_events_leaving_nothing(o0.left@, m));
        proof {
            lemma_slice_last((sa, *self), a.dev as int);
            lemma_rest_apart(*rec.events, runs.at@);
            assert(runs.at@.contains(*a));
            lemma_slice_ok(g, *runs, (s0, sa, *self), sl, (c0, *c), *a, ticket);
        }
        Ok(())
    }
}

} // verus!
