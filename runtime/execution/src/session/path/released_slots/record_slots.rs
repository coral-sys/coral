//! **Returns the slots of a finished record** (`release_record_slots`). Each staging slot is free
//! again and carries the completion of its last upload. Each outbox waits to be read, with the
//! completion of its readback. Each host cache slot is free again and carries the completion of the
//! copy that filled or read it.
use super::over::{For, InvocationCompletions};
use coral_runtime_runner::runner::record::between::{DeviceTickets, FinishedReadback};
use coral_runtime_runner::runner::record::{
    TrackedHostCacheSlot, HostCacheSlotEvidence, TransferSlots, StagingSlot,
};
use coral_runtime_runner::runner::sides::Sides;
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
#[cfg(verus_keep_ghost)]
use {
    super::moves::*,
    super::over::{all_of, ended, lemma_all_of, completions_match_tickets},
    super::stands::*,
    crate::session::path::host_cache_slots::{
        after_copy, own_copy_tickets, copy_rides, evidence_after_ticket, lemma_kept_home_again,
        lemma_kept_some, lemma_oldest_rides, rides_as,
    },
    crate::session::path::groups::*,
    crate::session::path::view::PathView,
    coral_runtime_runner::runner::record::between::{
        lemma_done_listed_ticket, lemma_evidence_set, lemma_record_tickets, lemma_of_record,
        lemma_of_record_grew, lemma_slots_len, lemma_slots_set, lemma_ticket_done,
        lemma_ticket_here, lemma_is_upload_ticket, lemma_upload_grew, of_record, stage_listed,
        is_upload_ticket,
    },
    coral_runtime_runner::runner::record::last_use::fills_seen::{
        lemma_last_set, lemma_stage_of_ticket, lemma_up_grew,
    },
    coral_runtime_runner::runner::record::between::lemma_grew_stay,
    coral_runtime_plugin::plugin::held::dones,
};
use vstd::prelude::*;

verus! {

/// **`stands` still holds after the staging slot of ticket `t` was added to the free ones of its
/// device.**
proof fn lemma_stage_set<B: Backend, K: HostKernel<B>>(
    g: (PathView<B, K>, coral_spec::execution::plan_verifier::Deployment, nat),
    s: Sides<B>,
    free: Seq<TransferSlots<B>>,
    t: (usize, B::Ticket),
    x: StagingSlot<B>,
    to: TransferSlots<B>,
)
    requires
        stands(g.0, g.1, s, free) && s.inv(),
        is_upload_ticket(s, g.2, t) && t.0 < free.len(),
        has_last_use_in(s, g.0.lists.0, t, g.2 as int),
        B::ticket_slot(&t.1) == Some(B::slot(&x.slot)),
        x.last@ matches Some(c) && ended::<B>(t, c),
        to.stage@ == free[t.0 as int].stage@.push(x) && to.reads@ == free[t.0 as int].reads@
            && to.kept@ == free[t.0 as int].kept@,
    ensures
        stands(g.0, g.1, s, free.update(t.0 as int, to)),
{
    let (p, d, k) = g;
    let (l, c, e) = ((p.lists.0, p.lists.1), x.last@->Some_0, t.0 as int);
    reveal(stands);
    reveal(has_last_use_in);
    lemma_is_upload_ticket(s, k, t);
    let at = lemma_of_record(s, k, t);
    lemma_ticket_done(s, None, p.next, t, at, false, c);
    coral_runtime_runner::runner::record::between::lemma_stage_back(s, e, x, p.next);
    lemma_done_listed_ticket(p.host, s, p.lists, d, t, k, dones(&c));
    let i = choose|i: int| #[trigger] staging_ticket_is_current(s, p.lists.0, t, (k as int, i));
    lemma_stage_of_ticket(s, p.lists.0, x, t, (k as int, i));
    assert forall|j: int| 0 <= j < to.stage@.len() implies free[e].stage@.contains(
        #[trigger] to.stage@[j],
    ) || to.stage@[j] == x by {
        if j < free[e].stage@.len() {
            assert(to.stage@[j] == free[e].stage@[j]);
        }
    }
    assert forall|j: int| 0 <= j < to.reads@.len() implies free[e].reads@.contains(
        #[trigger] to.reads@[j],
    ) by {
        assert(to.reads@[j] == free[e].reads@[j]);
    }
    lemma_slots_set(s, free, e, to, p.next);
    assert(stage_listed(s, x, l.0, l.1));
    lemma_evidence_set(s, free, e, to, l.0, l.1);
    lemma_last_set(s, l, free, t.0, to);
    lemma_slots_len(s, free, p.next);
    lemma_kept_some(s, l, (free, free.update(e, to)), p.in_flight, p.next);
}

/// A call that submitted nothing leaves an upload in flight, and still the last use of its slot.
proof fn lemma_upload_quiet<B: Backend, K: HostKernel<B>>(
    g: (PathView<B, K>, coral_spec::execution::plan_verifier::Deployment, nat),
    s0: Sides<B>,
    s1: Sides<B>,
    free: Seq<TransferSlots<B>>,
    t: (usize, B::Ticket),
)
    requires
        stands(g.0, g.1, s0, free) && quiet(s0, s1),
        is_upload_ticket(s0, g.2, t),
        has_last_use_in(s0, g.0.lists.0, t, g.2 as int),
    ensures
        is_upload_ticket(s1, g.2, t),
        has_last_use_in(s1, g.0.lists.0, t, g.2 as int),
{
    let l = (g.0.lists.0, g.0.lists.1);
    reveal(quiet);
    reveal(has_last_use_in);
    lemma_upload_grew(s0, s1, g.2, t);
    lemma_grew_stay(s0, s1);
    let i = choose|i: int| #[trigger] staging_ticket_is_current(s0, l.0, t, (g.2 as int, i));
    assert(coral_runtime_runner::runner::record::last_use::slot_uses_knew_earlier(s0, l)) by {
        reveal(stands);
    }
    lemma_up_grew((s0, s1), l, t, (g.2 as int, i));
    assert(staging_ticket_is_current(s1, l.0, t, (g.2 as int, i)));
}

/// Ends one upload's ticket. The staging slot that it holds is free again.
fn upload_back<B: Backend, K: HostKernel<B>>(
    sides: &mut Sides<B>,
    t: (usize, B::Ticket),
    c: Tracked<B::Completed>,
    free: &mut Vec<TransferSlots<B>>,
    g: For<B, K>,
)
    requires
        stands(g@.0, g@.1, *old(sides), old(free)@) && old(sides).inv(),
        is_upload_ticket(*old(sides), g@.2, t) && ended::<B>(t, c@) && t.0 < old(free)@.len(),
        has_last_use_in(*old(sides), g@.0.lists.0, t, g@.2 as int),
    ensures
        quiet(*old(sides), *final(sides)) && final(sides).inv(),
        stands(g@.0, g@.1, *final(sides), final(free)@),
        forall|us: UploadTickets<B>, f0: Seq<TransferSlots<B>>| #[trigger]
            staging_slots_released(us, f0, old(free)@) ==> staging_slots_released(
                us.push(t),
                f0,
                final(free)@,
            ),
{
    let ghost (s0, free0, t0) = (*sides, free@, t);
    let (d, ticket) = t;
    let tracked done = c.get();
    proof {
        lemma_is_upload_ticket(s0, g@.2, t0);
        let at = lemma_of_record(s0, g@.2, t0);
        lemma_ticket_here(s0, t0, at, false);
        reveal(stands);
    }
    let slot = sides.release(d, ticket, Tracked(&done));
    proof {
        lemma_quiet_call(g@.0, g@.1, s0, *sides, free0, d, true);
    }
    if let Some(slot) = slot {
        let mut to = free.remove(d);
        let ghost was = to;
        let x = StagingSlot { slot, last: Tracked(Some(done)) };
        let ghost x0 = x;
        to.stage.push(x);
        let ghost to0 = to;
        free.insert(d, to);
        proof {
            let s1 = *sides;
            assert(free@ =~= free0.update(d as int, to0));
            lemma_upload_quiet(g@, s0, s1, free0, t0);
            lemma_stage_set(g@, s1, free0, t0, x0, to0);
            assert forall|us: UploadTickets<B>, f0: Seq<TransferSlots<B>>| #[trigger]
                staging_slots_released(us, f0, free0) implies staging_slots_released(
                us.push(t0),
                f0,
                free@,
            ) by {
                lemma_gave_one(us, t0, (f0, free0), to0, x0);
            }
        }
    }
}

/// Ends a ticket that holds no staging slot. `r`: the outbox that a readback's ticket holds.
fn other_back<B: Backend, K: HostKernel<B>>(
    sides: &mut Sides<B>,
    t: (usize, B::Ticket),
    c: &Tracked<B::Completed>,
    free: Ghost<Seq<TransferSlots<B>>>,
    g: For<B, K>,
) -> (r: Option<B::Slot>)
    requires
        stands(g@.0, g@.1, *old(sides), free@) && old(sides).inv(),
        of_record(*old(sides), g@.2, t) && ended::<B>(t, c@),
    ensures
        quiet(*old(sides), *final(sides)) && final(sides).inv(),
        stands(g@.0, g@.1, *final(sides), free@),
        r is Some <==> B::ticket_slot(&t.1) is Some,
        r matches Some(s) ==> Some(B::slot(&s)) == B::ticket_slot(&t.1),
{
    let ghost (s0, t0) = (*sides, t);
    proof {
        let at = lemma_of_record(s0, g@.2, t0);
        lemma_ticket_here(s0, t0, at, false);
        reveal(stands);
    }
    let r = sides.release(t.0, t.1, Tracked(c.borrow()));
    proof {
        lemma_quiet_call(g@.0, g@.1, s0, *sides, free@, t0.0, true);
    }
    r
}

/// What `upload_back` needs of the record's tickets, for the sides `s`.
proof fn lemma_ups_here<B: Backend, K: HostKernel<B>>(
    g: (PathView<B, K>, coral_spec::execution::plan_verifier::Deployment, nat),
    s: Sides<B>,
    free: Seq<TransferSlots<B>>,
    f: DeviceTickets<B>,
    j: int,
)
    requires
        stands(g.0, g.1, s, free) && record_tickets_current(s, g.0.lists.0, g.2 as int, f),
        0 <= j < f.uploads@.len(),
    ensures
        is_upload_ticket(s, g.2, f.uploads@[j]) && f.uploads@[j].0 < free.len(),
        has_last_use_in(s, g.0.lists.0, f.uploads@[j], g.2 as int),
{
    reveal(record_tickets_current);
    lemma_record_tickets(s, g.2, g.0.lists.0[g.2 as int].ws, f);
    lemma_is_upload_ticket(s, g.2, f.uploads@[j]);
    let _at = lemma_of_record(s, g.2, f.uploads@[j]);
    reveal(stands);
    lemma_slots_len(s, free, g.0.next);
}

/// Ends all uploads of a record.
fn uploads_back<B: Backend, K: HostKernel<B>>(
    sides: &mut Sides<B>,
    ts: Vec<(usize, B::Ticket)>,
    cs: Vec<Tracked<B::Completed>>,
    free: &mut Vec<TransferSlots<B>>,
    g: For<B, K>,
    f: Ghost<DeviceTickets<B>>,
)
    requires
        stands(g@.0, g@.1, *old(sides), old(free)@) && old(sides).inv(),
        record_tickets_current(*old(sides), g@.0.lists.0, g@.2 as int, f@),
        ts@ == f@.uploads@ && cs@.len() == ts@.len() && forall|j: int|
            0 <= j < ts@.len() ==> ended::<B>(#[trigger] ts@[j], cs@[j]@),
    ensures
        quiet(*old(sides), *final(sides)) && final(sides).inv(),
        stands(g@.0, g@.1, *final(sides), final(free)@),
        staging_slots_released(f@.uploads@, old(free)@, final(free)@),
{
    let ghost (s0, free0, ts0, cs0) = (*sides, free@, ts@, cs@);
    let (mut ts, mut cs) = (ts, cs);
    let ghost mut i: int = 0;
    proof {
        lemma_quiet_same(s0);
        lemma_gave_none(free0);
        assert(ts0.take(0) =~= Seq::empty() && ts0.skip(0) =~= ts0 && cs0.skip(0) =~= cs0);
    }
    while !ts.is_empty() && !cs.is_empty()
        invariant
            0 <= i <= ts0.len() == cs0.len() && ts@ == ts0.skip(i) && cs@ == cs0.skip(i) && ts0
                == f@.uploads@,
            quiet(s0, *sides) && sides.inv(),
            stands(g@.0, g@.1, *sides, free@),
            record_tickets_current(*sides, g@.0.lists.0, g@.2 as int, f@),
            forall|j: int| 0 <= j < ts0.len() ==> ended::<B>(#[trigger] ts0[j], cs0[j]@),
            staging_slots_released(ts0.take(i), free0, free@),
        ensures
            i == ts0.len(),
        decreases ts@.len(),
    {
        let ghost s1 = *sides;
        let t = ts.remove(0);
        let c = cs.remove(0);
        proof {
            assert(t == ts0[i] && c == cs0[i]);
            lemma_ups_here(g@, s1, free@, f@, i);
            lemma_knew_here(g@, s1, free@);
        }
        let ghost t0 = t;
        upload_back::<B, K>(sides, t, c, free, g);
        proof {
            lemma_quiet_trans(s0, s1, *sides);
            lemma_record_quiet(g@, s1, *sides, free@, f@);
            assert(ts0.take(i + 1) =~= ts0.take(i).push(t0));
            assert(ts@ =~= ts0.skip(i + 1) && cs@ =~= cs0.skip(i + 1));
            i = i + 1;
        }
    }
    proof {
        assert(ts0.take(i) =~= ts0);
    }
}

/// A call that submitted nothing leaves the record's tickets its own.
proof fn lemma_record_quiet<B: Backend, K: HostKernel<B>>(
    g: (PathView<B, K>, coral_spec::execution::plan_verifier::Deployment, nat),
    s0: Sides<B>,
    s1: Sides<B>,
    free: Seq<TransferSlots<B>>,
    f: DeviceTickets<B>,
)
    requires
        quiet(s0, s1) && record_tickets_current(s0, g.0.lists.0, g.2 as int, f),
        coral_runtime_runner::runner::record::last_use::slot_uses_knew_earlier(
            s0,
            (g.0.lists.0, g.0.lists.1),
        ),
    ensures
        record_tickets_current(s1, g.0.lists.0, g.2 as int, f),
{
    reveal(quiet);
    lemma_record_tickets_current_later(s0, s1, (g.0.lists.0, g.0.lists.1), g.2 as int, f);
}

/// Ends all readbacks of a record. Their outboxes wait to be read.
fn reads_back<B: Backend, K: HostKernel<B>>(
    sides: &mut Sides<B>,
    ts: Vec<(usize, B::Ticket)>,
    cs: Vec<Tracked<B::Completed>>,
    landed: &mut Vec<FinishedReadback<B>>,
    free: Ghost<Seq<TransferSlots<B>>>,
    g: For<B, K>,
)
    requires
        stands(g@.0, g@.1, *old(sides), free@) && old(sides).inv(),
        cs@.len() == ts@.len(),
        forall|j: int|
            0 <= j < ts@.len() ==> of_record(*old(sides), g@.2, #[trigger] ts@[j])
                && B::ticket_slot(&ts@[j].1) is Some && ended::<B>(ts@[j], cs@[j]@),
    ensures
        quiet(*old(sides), *final(sides)) && final(sides).inv(),
        stands(g@.0, g@.1, *final(sides), free@),
        final(landed)@.len() == old(landed)@.len() + ts@.len() && old(landed)@.is_prefix_of(
            final(landed)@,
        ),
        forall|j: int|
            0 <= j < ts@.len() ==> outbox_is_of_ticket(
                ts@[j],
                #[trigger] final(landed)@[old(landed)@.len() + j],
            ),
{
    let ghost (s0, l0, ts0, cs0) = (*sides, landed@, ts@, cs@);
    let (mut ts, mut cs) = (ts, cs);
    let ghost mut i: int = 0;
    proof {
        lemma_quiet_same(s0);
        assert(ts0.skip(0) =~= ts0 && cs0.skip(0) =~= cs0);
    }
    while !ts.is_empty() && !cs.is_empty()
        invariant
            0 <= i <= ts0.len() == cs0.len() && ts@ == ts0.skip(i) && cs@ == cs0.skip(i),
            quiet(s0, *sides) && sides.inv(),
            stands(g@.0, g@.1, *sides, free@),
            forall|j: int|
                0 <= j < ts0.len() ==> of_record(s0, g@.2, #[trigger] ts0[j]) && B::ticket_slot(
                    &ts0[j].1,
                ) is Some && ended::<B>(ts0[j], cs0[j]@),
            landed@.len() == l0.len() + i,
            forall|j: int| 0 <= j < l0.len() ==> #[trigger] landed@[j] == l0[j],
            forall|j: int|
                0 <= j < i ==> outbox_is_of_ticket(ts0[j], #[trigger] landed@[l0.len() + j]),
        ensures
            i == ts0.len(),
        decreases ts@.len(),
    {
        let ghost s1 = *sides;
        let t = ts.remove(0);
        let c = cs.remove(0);
        proof {
            assert(t == ts0[i] && c == cs0[i]);
            reveal(quiet);
            coral_runtime_runner::runner::record::between::lemma_of_record_grew(s0, s1, g@.2, t);
        }
        let dev = t.0;
        if let Some(slot) = other_back::<B, K>(sides, t, &c, free, g) {
            landed.push(FinishedReadback { dev, slot, done: c });
        }
        proof {
            lemma_quiet_trans(s0, s1, *sides);
            assert(ts@ =~= ts0.skip(i + 1) && cs@ =~= cs0.skip(i + 1));
            i = i + 1;
        }
    }
    proof {
        assert(landed@.subrange(0, l0.len() as int) =~= l0);
    }
}

/// Ends the tickets of a record's last launches, which hold nothing.
fn lasts_back<B: Backend, K: HostKernel<B>>(
    sides: &mut Sides<B>,
    ts: Vec<(usize, B::Ticket)>,
    cs: &[Tracked<B::Completed>],
    free: Ghost<Seq<TransferSlots<B>>>,
    g: For<B, K>,
)
    requires
        stands(g@.0, g@.1, *old(sides), free@) && old(sides).inv(),
        cs@.len() == ts@.len(),
        forall|j: int|
            0 <= j < ts@.len() ==> of_record(*old(sides), g@.2, #[trigger] ts@[j]) && ended::<B>(
                ts@[j],
                cs@[j]@,
            ),
    ensures
        quiet(*old(sides), *final(sides)) && final(sides).inv(),
        stands(g@.0, g@.1, *final(sides), free@),
{
    let ghost (s0, ts0) = (*sides, ts@);
    let mut ts = ts;
    let mut i: usize = 0;
    proof {
        lemma_quiet_same(s0);
        assert(ts0.skip(0) =~= ts0);
    }
    while !ts.is_empty() && i < cs.len()
        invariant
            i <= ts0.len() == cs@.len() && ts@ == ts0.skip(i as int),
            quiet(s0, *sides) && sides.inv(),
            stands(g@.0, g@.1, *sides, free@),
            forall|j: int|
                0 <= j < ts0.len() ==> of_record(s0, g@.2, #[trigger] ts0[j]) && ended::<B>(
                    ts0[j],
                    cs@[j]@,
                ),
        decreases ts@.len(),
    {
        let ghost s1 = *sides;
        let t = ts.remove(0);
        proof {
            assert(t == ts0[i as int]);
            reveal(quiet);
            coral_runtime_runner::runner::record::between::lemma_of_record_grew(s0, s1, g@.2, t);
        }
        let _none = other_back::<B, K>(sides, t, &cs[i], free, g);
        proof {
            lemma_quiet_trans(s0, s1, *sides);
            assert(ts@ =~= ts0.skip(i + 1));
        }
        i += 1;
    }
}

// ---------------------------------------------------------------- The host cache slots
/// Copy ticket `m` of the record, and what its slot carried when the copy took it.
pub(super) open spec fn copy_at<B: Backend>(f: DeviceTickets<B>, m: int) -> (
    (usize, B::Ticket),
    HostCacheSlotEvidence<B>,
) {
    (f.kept@[m], f.host_cache_evidence@[m])
}

/// `g`'s record is the first one of the oldest submission, and `f` are its tickets.
pub(super) open spec fn is_oldest<B: Backend, K: HostKernel<B>>(
    g: (PathView<B, K>, coral_spec::execution::plan_verifier::Deployment, nat),
    f: DeviceTickets<B>,
) -> bool {
    g.0.in_flight.len() > 0 && g.0.in_flight[0].tickets_by_record@.len() > 0
        && g.0.in_flight[0].tickets_by_record@[0] == f && first_of(g.0.in_flight[0]) == g.2
}

/// Each copy ticket of that record belongs to one of the record's own copies (`copy_rides`), and
/// holds a slot of a device that has a list of slots.
proof fn lemma_copies_here<B: Backend, K: HostKernel<B>>(
    g: (PathView<B, K>, coral_spec::execution::plan_verifier::Deployment, nat),
    s: Sides<B>,
    free: Seq<TransferSlots<B>>,
    f: DeviceTickets<B>,
)
    requires
        stands(g.0, g.1, s, free) && is_oldest(g, f),
    ensures
        f.host_cache_evidence@.len() == f.kept@.len(),
        forall|m: int|
            0 <= m < f.kept@.len() ==> copy_rides(
                s,
                (g.0.lists.0, g.0.lists.1),
                g.2 as int,
                #[trigger] copy_at(f, m),
                g.0.next,
            ),
        forall|m: int|
            0 <= m < f.kept@.len() ==> (#[trigger] f.kept@[m]).0 < free.len() && B::ticket_slot(
                &f.kept@[m].1,
            ) is Some,
{
    let l = (g.0.lists.0, g.0.lists.1);
    reveal(stands);
    lemma_oldest_rides(s, l, free, g.0.in_flight, g.0.next, 0);
    lemma_slots_len(s, free, g.0.next);
    reveal(own_copy_tickets);
    assert forall|m: int| 0 <= m < f.kept@.len() implies copy_rides(
        s,
        l,
        g.2 as int,
        #[trigger] copy_at(f, m),
        g.0.next,
    ) by {
        assert(copy_rides(s, l, g.2 as int, (f.kept@[m], f.host_cache_evidence@[m]), g.0.next));
    }
    assert forall|m: int| 0 <= m < f.kept@.len() implies (#[trigger] f.kept@[m]).0 < free.len()
        && B::ticket_slot(&f.kept@[m].1) is Some by {
        assert(copy_rides(s, l, g.2 as int, copy_at(f, m), g.0.next));
        let ix = lemma_rides_on(s, l, g.2 as int, copy_at(f, m), g.0.next);
        reveal(rides_as);
    }
}

/// **`stands` still holds after the host cache slot of ticket `t`, whose completion is `c`, was
/// added at the end of its device's free ones.**
proof fn lemma_host_cache_slot_returned<B: Backend, K: HostKernel<B>>(
    g: (PathView<B, K>, coral_spec::execution::plan_verifier::Deployment, nat),
    s: Sides<B>,
    free: Seq<TransferSlots<B>>,
    t: ((usize, B::Ticket), HostCacheSlotEvidence<B>),
    c: B::Completed,
    y: TrackedHostCacheSlot<B>,
    to: TransferSlots<B>,
)
    requires
        stands(g.0, g.1, s, free) && s.inv(),
        of_record(s, g.2, t.0) && t.0.0 < free.len() && ended::<B>(t.0, c),
        copy_rides(s, (g.0.lists.0, g.0.lists.1), g.2 as int, t, g.0.next),
        B::ticket_slot(&t.0.1) == Some(B::slot(&y.slot)),
        evidence_after_ticket(
            (g.0.lists.0, g.0.lists.1),
            g.2 as int,
            t,
            c,
            g.0.next,
            s,
            (y.filled@, y.sent@),
        ),
        to.kept@ == free[t.0.0 as int].kept@.push(y) && to.stage@ == free[t.0.0 as int].stage@
            && to.reads@ == free[t.0.0 as int].reads@,
    ensures
        stands(g.0, g.1, s, free.update(t.0.0 as int, to)),
{
    let (p, k, e) = (g.0, g.2, t.0.0 as int);
    let l = (p.lists.0, p.lists.1);
    reveal(stands);
    let at = lemma_of_record(s, k, t.0);
    lemma_ticket_done(s, None, p.next, t.0, at, false, c);
    assert forall|j: int| 0 <= j < to.stage@.len() implies free[e].stage@.contains(
        #[trigger] to.stage@[j],
    ) by {
        assert(to.stage@[j] == free[e].stage@[j]);
    }
    assert forall|j: int| 0 <= j < to.reads@.len() implies free[e].reads@.contains(
        #[trigger] to.reads@[j],
    ) by {
        assert(to.reads@[j] == free[e].reads@[j]);
    }
    lemma_slots_set(s, free, e, to, p.next);
    lemma_evidence_set(s, free, e, to, l.0, l.1);
    lemma_last_set(s, l, free, t.0.0, to);
    lemma_kept_home_again(
        s,
        l,
        (free, free.update(e, to)),
        p.in_flight,
        (k as int, t),
        (y, c),
        p.next,
    );
}

/// What a host cache slot carries after a copy with the completion `c`. `into`: the copy filled the
/// slot, and otherwise it read it.
proof fn carried<C>(tracked was: (Option<C>, Option<C>), tracked c: C, into: bool) -> (tracked r: (
    Option<C>,
    Option<C>,
))
    ensures
        r == if into {
            (Some(c), was.1)
        } else {
            (was.0, Some(c))
        },
{
    let tracked (filled, sent) = was;
    if into {
        (Some(c), sent)
    } else {
        (filled, Some(c))
    }
}

/// The copy that a ticket belongs to, and the slot as it was when that copy took it.
proof fn lemma_rides_on<B: Backend>(
    s: Sides<B>,
    l: (
        Seq<coral_runtime_runner::runner::record::kept::InvocationSubmission<'static>>,
        Seq<coral_runtime_runner::runner::record::kept::LoggedHostRead>,
    ),
    k: int,
    t: ((usize, B::Ticket), HostCacheSlotEvidence<B>),
    next: nat,
) -> (ix: (int, TrackedHostCacheSlot<B>))
    requires
        copy_rides(s, l, k, t, next),
    ensures
        rides_as(s, l, t, (k, ix.0), ix.1, next),
{
    reveal(copy_rides);
    choose|i: int, x: TrackedHostCacheSlot<B>| #[trigger] rides_as(s, l, t, (k, i), x, next)
}

/// Ends the ticket of copy `m` of the record. Its host cache slot is free again.
fn release_copy_slot<B: Backend, K: HostKernel<B>>(
    sides: &mut Sides<B>,
    t: (usize, B::Ticket),
    was: HostCacheSlotEvidence<B>,
    c: Tracked<B::Completed>,
    free: &mut Vec<TransferSlots<B>>,
    g: For<B, K>,
    of: Ghost<(DeviceTickets<B>, int)>,
)
    requires
        stands(g@.0, g@.1, *old(sides), old(free)@) && old(sides).inv() && is_oldest(g@, of@.0),
        0 <= of@.1 < of@.0.kept@.len() && copy_at(of@.0, of@.1) == (t, was),
        of_record(*old(sides), g@.2, t) && ended::<B>(t, c@),
    ensures
        quiet(*old(sides), *final(sides)) && final(sides).inv(),
        stands(g@.0, g@.1, *final(sides), final(free)@),
        forall|ks: Seq<(usize, B::Ticket)>, f0: Seq<TransferSlots<B>>| #[trigger]
            host_cache_slots_released(ks, f0, old(free)@) ==> host_cache_slots_released(
                seq![t] + ks,
                f0,
                final(free)@,
            ),
{
    let ghost (s0, free0, t0, w0, c0, l) = (
        *sides,
        free@,
        t,
        was,
        c@,
        (g@.0.lists.0, g@.0.lists.1),
    );
    let (d, ticket) = t;
    let tracked done = c.get();
    proof {
        lemma_copies_here(g@, s0, free0, of@.0);
        assert(copy_rides(s0, l, g@.2 as int, copy_at(of@.0, of@.1), g@.0.next));
        let at = lemma_of_record(s0, g@.2, t0);
        lemma_ticket_here(s0, t0, at, false);
        reveal(stands);
    }
    let slot = sides.release(d, ticket, Tracked(&done));
    proof {
        lemma_quiet_call(g@.0, g@.1, s0, *sides, free0, d, true);
        lemma_copies_here(g@, *sides, free0, of@.0);
        assert(copy_rides(*sides, l, g@.2 as int, copy_at(of@.0, of@.1), g@.0.next));
        reveal(quiet);
        lemma_of_record_grew(s0, *sides, g@.2, t0);
    }
    if let Some(slot) = slot {
        let ghost (k, s1) = (g@.2 as int, *sides);
        let ghost (i, x1) = lemma_rides_on(s1, l, k, (t0, w0), g@.0.next);
        let tracked now = carried(was.get(), done, l.0[k].ws[i].work is Keep);
        let tracked (filled, sent) = now;
        let x = TrackedHostCacheSlot { slot, filled: Tracked(filled), sent: Tracked(sent) };
        let ghost x0 = x;
        let mut to = free.remove(d);
        to.kept.push(x);
        let ghost to0 = to;
        free.insert(d, to);
        proof {
            assert(free@ =~= free0.update(d as int, to0));
            assert(evidence_after_ticket(l, k, (t0, w0), c0, g@.0.next, s1, (x0.filled@, x0.sent@)))
                by {
                reveal(evidence_after_ticket);
                assert(rides_as(s1, l, (t0, w0), (k, i), x1, g@.0.next));
                assert((x0.filled@, x0.sent@) == after_copy::<B>(l, (k, i), w0@, c0));
            }
            lemma_host_cache_slot_returned(g@, s1, free0, (t0, w0), c0, x0, to0);
            assert forall|ks: Seq<(usize, B::Ticket)>, f0: Seq<TransferSlots<B>>| #[trigger]
                host_cache_slots_released(ks, f0, free0) implies host_cache_slots_released(
                seq![t0] + ks,
                f0,
                free@,
            ) by {
                lemma_gave_kept_one(ks, t0, (f0, free0), to0, x0);
            }
        }
    }
}

/// Ends all copies of a record, the last one first, so that no entry of the lists has to move.
#[allow(clippy::while_let_loop, reason = "the loop says what holds when it ends, which a `while let` cannot")]
fn release_copy_slots<B: Backend, K: HostKernel<B>>(
    sides: &mut Sides<B>,
    ts: Vec<(usize, B::Ticket)>,
    was: Vec<HostCacheSlotEvidence<B>>,
    cs: Vec<Tracked<B::Completed>>,
    free: &mut Vec<TransferSlots<B>>,
    g: For<B, K>,
    f: Ghost<DeviceTickets<B>>,
)
    requires
        stands(g@.0, g@.1, *old(sides), old(free)@) && old(sides).inv() && is_oldest(g@, f@),
        ts@ == f@.kept@ && was@ == f@.host_cache_evidence@ && was@.len() == ts@.len() && cs@.len()
            == ts@.len(),
        forall|j: int|
            0 <= j < ts@.len() ==> of_record(*old(sides), g@.2, #[trigger] ts@[j]) && ended::<B>(
                ts@[j],
                cs@[j]@,
            ),
    ensures
        quiet(*old(sides), *final(sides)) && final(sides).inv(),
        stands(g@.0, g@.1, *final(sides), final(free)@),
        host_cache_slots_released(f@.kept@, old(free)@, final(free)@),
{
    let ghost (s0, free0, ts0, ws0, cs0) = (*sides, free@, ts@, was@, cs@);
    let (mut ts, mut was, mut cs) = (ts, was, cs);
    proof {
        lemma_quiet_same(s0);
        lemma_gave_kept_none::<B>(free0);
        assert(ts0.skip(ts0.len() as int) =~= Seq::empty() && ts0.take(ts0.len() as int) =~= ts0);
        assert(ws0.take(ts0.len() as int) =~= ws0 && cs0.take(ts0.len() as int) =~= cs0);
    }
    loop
        invariant
            ts@.len() <= ts0.len() == cs0.len() && ws0.len() == ts0.len() && ts0 == f@.kept@ && ws0
                == f@.host_cache_evidence@,
            ts@ == ts0.take(ts@.len() as int) && was@ == ws0.take(ts@.len() as int) && cs@
                == cs0.take(ts@.len() as int),
            quiet(s0, *sides) && sides.inv() && is_oldest(g@, f@),
            stands(g@.0, g@.1, *sides, free@),
            forall|j: int|
                0 <= j < ts0.len() ==> of_record(s0, g@.2, #[trigger] ts0[j]) && ended::<B>(
                    ts0[j],
                    cs0[j]@,
                ),
            host_cache_slots_released(ts0.skip(ts@.len() as int), free0, free@),
        ensures
            ts@.len() == 0,
        decreases ts@.len(),
    {
        let ghost (s1, n) = (*sides, ts@.len() as int);
        match (ts.pop(), was.pop(), cs.pop()) {
            (Some(t), Some(w), Some(c)) => {
                proof {
                    assert(t == ts0[n - 1] && w == ws0[n - 1] && c == cs0[n - 1]);
                    reveal(quiet);
                    lemma_of_record_grew(s0, s1, g@.2, t);
                }
                let ghost t0 = t;
                release_copy_slot::<B, K>(sides, t, w, c, free, g, Ghost((f@, n - 1)));
                proof {
                    lemma_quiet_trans(s0, s1, *sides);
                    assert(ts0.skip(n - 1) =~= seq![t0] + ts0.skip(n));
                    assert(ts@ =~= ts0.take(n - 1) && was@ =~= ws0.take(n - 1) && cs@ =~= cs0.take(
                        n - 1,
                    ));
                }
            },
            _ => break,
        }
    }
    proof {
        assert(ts0.skip(0) =~= ts0);
    }
}

/// **Returns what a finished record's tickets hold**: its staging slots and its host cache slots to
/// `free`, each with the completion of its use, and its outboxes to `landed`, in the order of its
/// readbacks.
pub(super) fn release_record_slots<B: Backend, K: HostKernel<B>>(
    sides: &mut Sides<B>,
    f: DeviceTickets<B>,
    o: InvocationCompletions<B>,
    free: &mut Vec<TransferSlots<B>>,
    landed: &mut Vec<FinishedReadback<B>>,
    g: For<B, K>,
)
    requires
        stands(g@.0, g@.1, *old(sides), old(free)@) && old(sides).inv(),
        record_tickets_current(*old(sides), g@.0.lists.0, g@.2 as int, f)
            && completions_match_tickets(f, o) && is_oldest(g@, f),
    ensures
        quiet(*old(sides), *final(sides)) && final(sides).inv(),
        stands(g@.0, g@.1, *final(sides), final(free)@),
        gave_all(f, old(free)@, final(free)@),
        record_tickets_current(*final(sides), g@.0.lists.0, g@.2 as int, f),
        final(landed)@.len() == old(landed)@.len() + f.reads@.len() && old(landed)@.is_prefix_of(
            final(landed)@,
        ),
        forall|j: int|
            0 <= j < f.reads@.len() ==> outbox_is_of_ticket(
                f.reads@[j],
                #[trigger] final(landed)@[old(landed)@.len() + j],
            ),
{
    let ghost (s0, f0) = (*sides, f);
    let ghost free0 = free@;
    let (uploads, reads, lasts, kept, was) = (
        f.uploads,
        f.reads,
        f.lasts,
        f.kept,
        f.host_cache_evidence,
    );
    let (up_done, last_done, read_done, kept_done) = (o.uploads, o.lasts, o.reads, o.copies);
    proof {
        reveal(completions_match_tickets);
        lemma_knew_here(g@, s0, free@);
    }
    uploads_back::<B, K>(sides, uploads, up_done, free, g, Ghost(f0));
    let ghost s1 = *sides;
    proof {
        lemma_record_quiet(g@, s0, s1, free@, f0);
        lemma_all_of(s1, g@.0.lists.0, g@.2 as int, f0);
        reveal(all_of);
    }
    lasts_back::<B, K>(sides, lasts, last_done.as_slice(), Ghost(free@), g);
    let ghost s2 = *sides;
    proof {
        lemma_quiet_trans(s0, s1, s2);
        lemma_record_quiet(g@, s0, s2, free@, f0);
        lemma_all_of(s2, g@.0.lists.0, g@.2 as int, f0);
        lemma_reads_hold(g@, s2, f0);
    }
    reads_back::<B, K>(sides, reads, read_done, landed, Ghost(free@), g);
    let ghost (s3, free1) = (*sides, free@);
    proof {
        lemma_quiet_trans(s0, s2, s3);
        lemma_record_quiet(g@, s0, s3, free1, f0);
        lemma_all_of(s3, g@.0.lists.0, g@.2 as int, f0);
        lemma_copies_here(g@, s3, free1, f0);
    }
    release_copy_slots::<B, K>(sides, kept, was, kept_done, free, g, Ghost(f0));
    proof {
        lemma_quiet_trans(s0, s3, *sides);
        lemma_record_quiet(g@, s0, *sides, free@, f0);
        assert(gave_all(f0, free0, free@)) by {
            reveal(gave_all);
            assert(staging_slots_released(f0.uploads@, free0, free1));
        }
    }
}

/// `stands` includes `slot_uses_knew_earlier`: every listed use of a slot knew the uses before it.
proof fn lemma_knew_here<B: Backend, K: HostKernel<B>>(
    g: (PathView<B, K>, coral_spec::execution::plan_verifier::Deployment, nat),
    s: Sides<B>,
    free: Seq<TransferSlots<B>>,
)
    requires
        stands(g.0, g.1, s, free),
    ensures
        coral_runtime_runner::runner::record::last_use::slot_uses_knew_earlier(
            s,
            (g.0.lists.0, g.0.lists.1),
        ),
{
    reveal(stands);
}

/// The ticket of every readback holds an outbox.
proof fn lemma_reads_hold<B: Backend, K: HostKernel<B>>(
    g: (PathView<B, K>, coral_spec::execution::plan_verifier::Deployment, nat),
    s: Sides<B>,
    f: DeviceTickets<B>,
)
    requires
        record_tickets_current(s, g.0.lists.0, g.2 as int, f),
    ensures
        forall|j: int|
            0 <= j < f.reads@.len() ==> B::ticket_slot(&(#[trigger] f.reads@[j]).1) is Some,
{
    reveal(record_tickets_current);
    let ws = g.0.lists.0[g.2 as int].ws;
    lemma_record_tickets(s, g.2, ws, f);
    assert forall|j: int| 0 <= j < f.reads@.len() implies B::ticket_slot(
        &(#[trigger] f.reads@[j]).1,
    ) is Some by {
        let i = coral_runtime_runner::runner::record::between::listed_events(
            ws,
            true,
            ws.len() as int,
        )[j] as int;
        coral_runtime_runner::runner::record::between::lemma_is_readback_ticket(
            s,
            f.reads@[j],
            coral_runtime_runner::runner::record::occurrence(g.2, ws[i]),
            ws[i].work->Read_dst,
        );
    }
}

} // verus!
