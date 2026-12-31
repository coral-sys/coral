//! The submission itself: the loop over a record's events, and the one call that each event makes.
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::frame_args;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::held::HoldsDone;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{EventRef, SessionId, ref_lt};
#[cfg(verus_keep_ghost)]
use crate::runner::sides::{run_log, tokens_before_event};
#[cfg(verus_keep_ghost)]
use super::{
    SlotBytesLeft, all_before, device_post, device_pre, entries_match_events, event_asks,
    event_said, events, events_in_order, evidence_held, host_done_held, host_post, hosts_bind,
    kept_events, last_on_owner, lasts_before, lasts_cover, lemma_same_owners_refl, log_of, loop_at,
    occurrence, outboxes, placed_ok, host_units_ran_from, read_events, readback_tickets_at,
    ready_from, record_failed, record_start, runs_at, same_owners, seen_latest, seen_sets,
    sets_named, slots_fit, slots_named, staged_for, tickets_kinds, tickets_named, tickets_slots,
    upload_events, works_fit,
};
#[cfg(verus_keep_ghost)]
use super::kept_slots::{kept_good, kept_held, kept_so_far, lemma_kept_said, lemma_kept_start};
#[cfg(verus_keep_ghost)]
use super::loop_proof::*;
#[cfg(verus_keep_ghost)]
use super::outbox::lemma_reads_empty;
#[cfg(verus_keep_ghost)]
use super::owner_ends::{lemma_only_a_launch_ends_an_owner, lemma_owner_ends};
#[cfg(verus_keep_ghost)]
use super::parts::{HeldSets, StagingSlot};
#[cfg(verus_keep_ghost)]
use super::placed::lemma_placed_empty;
#[cfg(verus_keep_ghost)]
use super::runs_at::runs_fit;
#[cfg(verus_keep_ghost)]
use super::sent_replayed::{lemma_sent_none, replays_sent};
#[cfg(verus_keep_ghost)]
use super::work_list::{
    at_place, holds_unsliced_events, in_slice, lemma_place_entry, lemma_place_slice,
    lemma_place_start, lemma_rest_entry, lemma_rest_len,
};
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
use coral_runtime_plugin::plugin::held::SeenEnd;
use crate::runner::sides::Sides;
use super::no_slot;
use super::loop_proof::SubmissionInputs;
use super::parts::{SubmissionProgress, InvocationToSubmit, InvocationTickets, TransferSlots};
use super::runs_at::ReplaySlices;
use super::variants::{Doing, LogOwner, InvocationRefused};
use vstd::prelude::*;

verus! {

/// Taking the top staging slot off keeps the rest fitting.
pub(super) proof fn lemma_staged_drop<B: Backend>(
    st: Seq<StagingSlot<B>>,
    dev: (DeviceId, nat),
    host: DeviceId,
    sid: SessionId,
)
    requires
        staged_for::<B>(st, dev, host, sid),
        st.len() > 0,
    ensures
        staged_for::<B>(st.drop_last(), dev, host, sid),
        B::slot(&st.last().slot).device == dev.0 && B::slot(&st.last().slot).range.device() == host
            && B::slot(&st.last().slot).bytes.len() == B::slot(&st.last().slot).range.len(),
        B::slot(&st.last().slot).on == (sid, dev.0, dev.1),
        st.last().last@ matches Some(c) ==> c.done().sid() == sid,
{
    assert forall|j: int| 0 <= j < st.drop_last().len() implies (#[trigger] B::slot(
        &st.drop_last()[j].slot,
    )).device == dev.0 && B::slot(&st.drop_last()[j].slot).range.device() == host && B::slot(
        &st.drop_last()[j].slot,
    ).bytes.len() == B::slot(&st.drop_last()[j].slot).range.len() && B::slot(
        &st.drop_last()[j].slot,
    ).on == (sid, dev.0, dev.1) && (st.drop_last()[j].last@ matches Some(c) ==> c.done().sid()
        == sid) by {
        assert(st.drop_last()[j] == st[j]);
        assert(B::slot(&st[j].slot).device == dev.0);
    }
    assert(B::slot(&st[st.len() - 1].slot).device == dev.0);
}

/// Putting a fitting staging slot back keeps them fitting.
pub(super) proof fn lemma_staged_push<B: Backend>(
    st: Seq<StagingSlot<B>>,
    x: StagingSlot<B>,
    dev: (DeviceId, nat),
    host: DeviceId,
    sid: SessionId,
)
    requires
        staged_for::<B>(st, dev, host, sid),
        B::slot(&x.slot).device == dev.0 && B::slot(&x.slot).range.device() == host && B::slot(
            &x.slot,
        ).bytes.len() == B::slot(&x.slot).range.len(),
        B::slot(&x.slot).on == (sid, dev.0, dev.1),
        x.last@ matches Some(c) ==> c.done().sid() == sid,
    ensures
        staged_for::<B>(st.push(x), dev, host, sid),
{
    assert forall|j: int| 0 <= j < st.push(x).len() implies (#[trigger] B::slot(
        &st.push(x)[j].slot,
    )).device == dev.0 && B::slot(&st.push(x)[j].slot).range.device() == host && B::slot(
        &st.push(x)[j].slot,
    ).bytes.len() == B::slot(&st.push(x)[j].slot).range.len() && B::slot(&st.push(x)[j].slot).on
        == (sid, dev.0, dev.1) && (st.push(x)[j].last@ matches Some(c) ==> c.done().sid()
        == sid) by {
        if j < st.len() {
            assert(st.push(x)[j] == st[j]);
            assert(B::slot(&st[j].slot).device == dev.0);
        } else {
            assert(st.push(x)[j] == x);
        }
    }
}

/// Whether event `at.0`, whose entry is `at.2`, is the last one on its device or host: no later
/// entry is there, and no slice from `at.1` on is of that device.
pub(super) fn ends_owner<B: Backend>(
    rec: &InvocationToSubmit,
    runs: &ReplaySlices<'_, B>,
    at: (usize, usize, usize),
    s: Ghost<Sides<B>>,
) -> (r: bool)
    requires
        holds_unsliced_events(*rec.events, runs.at@),
        at_place(*rec.events, runs.at@, (at.0 as int, at.1 as int, at.2 as int)),
        at.0 < rec.events@.len() && at.2 < rec.events.spec_unsliced_entries().len()
            && rec.events.spec_unsliced_entries()[at.2 as int].0 == at.0,
        runs_fit(s@, (rec.k as nat, rec.frame, rec.events@), *runs),
    ensures
        r == last_on_owner(rec.events@, at.0 as int),
{
    let own = rec.events.own();
    let owner = &own[at.2].1.owner;
    let ghost (w, x, i, k) = (*rec.events, runs.at@, at.0 as int, at.2 as int);
    let ghost r3 = (rec.k as nat, rec.frame, rec.events@);
    proof {
        lemma_rest_entry(w, x, k);
    }
    let mut j = at.2 + 1;
    while j < own.len()
        invariant
            own@ == w.spec_unsliced_entries() && holds_unsliced_events(w, x) && w == *rec.events,
            k < j <= own@.len() && k == at.2 && i == at.0,
            own@[k].0 == i && *owner == w@[i].owner,
            forall|a: int| k < a < j ==> (#[trigger] own@[a]).1.owner != *owner,
        decreases own@.len() - j,
    {
        if own[j].1.owner.same(owner) {
            proof {
                lemma_rest_entry(w, x, j as int);
                assert(w@[own@[j as int].0 as int].owner == w@[i].owner && own@[k].0
                    < own@[j as int].0);
            }
            return false;
        }
        j += 1;
    }
    let mut n = at.1;
    proof {
        reveal(at_place);
    }
    while n < runs.at.len()
        invariant
            x == runs.at@ && holds_unsliced_events(w, x) && w == *rec.events && r3 == (
                rec.k as nat,
                rec.frame,
                w@,
            ),
            at_place(w, x, (i, at.1 as int, k)) && runs_fit(s@, r3, *runs),
            i == at.0 && at.1 <= n <= x.len() && 0 <= i < w@.len() && !in_slice(x, i) && *owner
                == w@[i].owner,
            forall|a: int| at.1 <= a < n ==> *owner != LogOwner::Device((#[trigger] x[a]).dev),
        decreases x.len() - n,
    {
        if owner.same(&LogOwner::Device(runs.at[n].dev)) {
            proof {
                let a = x[n as int];
                assert(a.lo < a.hi) by {
                    reveal(runs_fit);
                }
                runs_at::lemma_slice_owner(s@, r3, *runs, n as int, a.lo as int);
                assert(i < a.lo) by {
                    reveal(at_place);
                    reveal(in_slice);
                    assert(!(x[n as int].lo <= i < x[n as int].hi));
                }
                assert(w@[a.lo as int].owner == w@[i].owner);
            }
            return false;
        }
        n += 1;
    }
    proof {
        lemma_owner_ends(s@, r3, w, *runs, (i, at.1 as int, k));
    }
    true
}

impl<B: Backend> Sides<B> {
    /// Submits record `rec.k`: every event in order, each on its own log; host units of kernel
    /// `host.0` from `host.1` into the staging slots of the device they feed, uploads from each
    /// device's staging slots, readbacks into its readback slots. `seen` is an end that the host
    /// saw, which every entry holds up to the record's first host unit, if any: so the record
    /// stands after it. `runs` names the slices of the record that go as one graph replay each;
    /// every other event goes by itself, from its entry (`holds_unsliced_events`).
    pub fn submit_record<K: HostKernel<B>>(
        &mut self,
        rec: &InvocationToSubmit,
        host: (&K, &[K::Unit]),
        runs: &ReplaySlices<'_, B>,
        slots: &mut Vec<TransferSlots<B>>,
        seen: Tracked<Option<SeenEnd>>,
    ) -> (r: Result<InvocationTickets<B>, InvocationRefused>)
        requires
            old(self).inv(),
            old(self).live(),
            rec.events@.len() > 0,
            events_in_order(rec.k as nat, rec.events@),
            ready_from(*old(self), rec.k as nat, rec.events@, 0),
            seen@ matches Some(d) ==> d.sid() == old(self).sid(),
            tokens_before_event(seen_sets(seen@), record_start(rec.k as nat)),
            // The slots' evidence is before the record's first possible occurrence (unit 0, event
            // 0).
            lasts_before::<B>(old(slots)@, record_start(rec.k as nat)),
            sets_named(*old(self), seen_sets(seen@)),
            slots_named(*old(self), old(slots)@),
            works_fit(rec.events@, host.1@.len() as nat, *old(self)),
            slots_fit::<B>(old(slots)@, *old(self)),
            kept_good(*old(self), old(slots)@, record_start(rec.k as nat)),
            hosts_bind(*host.0, host.1@, rec.events@, frame_args(rec.frame)),
            runs_fit(*old(self), (rec.k as nat, rec.frame, rec.events@), *runs),
            // Each event is in one of the slices, or its entry is held.
            holds_unsliced_events(*rec.events, runs.at@),
        ensures
            final(self).inv(),
            same_owners(*old(self), *final(self)),
            final(self).arena() == old(self).arena(),
            r matches Ok(s) ==> (s.seen@ matches Some(d) ==> d.sid() == old(self).sid()),
            r matches Ok(s) ==> readback_tickets_at::<B>(
                s.reads@,
                outboxes(rec.events@, rec.events@.len() as int),
            ),
            r matches Ok(s) ==> placed_ok(
                (*old(self), *final(self)),
                rec.k as nat,
                rec.events@,
                s.placed@,
                rec.events@.len() as int,
            ),
            r matches Ok(s) ==> entries_match_events(
                (*host.0, host.1@),
                (rec.k as nat, rec.frame, rec.events@),
                *final(self),
                s.placed@,
                (s.held@, s.left@),
            ),
            r matches Ok(s) ==> tickets_kinds::<B>(rec.events@, s.lasts@, s.ticket_events@),
            r matches Ok(s) ==> evidence_held::<B>(old(slots)@, rec.events@, s.held@),
            r matches Ok(s) ==> tickets_named::<B>(
                *final(self),
                rec.events@,
                s.placed@,
                s.lasts@.map_values(|p: (usize, B::Ticket)| p.1),
                s.ticket_events@.0,
            ) && tickets_named::<B>(
                *final(self),
                rec.events@,
                s.placed@,
                s.uploads@,
                s.ticket_events@.1,
            ) && tickets_named::<B>(
                *final(self),
                rec.events@,
                s.placed@,
                s.reads@,
                s.ticket_events@.2,
            ),
            r matches Ok(s) ==> host_done_held::<B>(*final(self), rec.events@, s.placed@, s.held@),
            // Where each held set came from (the path keeps the evidence of its list with it).
            r matches Ok(s) ==> held_tokens_have_origin::<B>(
                old(slots)@,
                seen@,
                rec.events@,
                s.placed@,
                s.held@,
                *final(self),
            ),
            // The returned `seen` is the given one or a placed host unit's `Done`.
            r matches Ok(s) ==> latest_end_origin::<B>(
                seen@,
                rec.events@,
                s.placed@,
                *final(self),
                rec.events@.len() as int,
                s.seen@,
            ),
            // Which host unit's `Done` the returned `seen` is: the latest one's, at its entry or at
            // a later one of its host.
            r matches Ok(s) ==> seen_latest::<B>(
                *final(self),
                rec.events@,
                s.placed@,
                rec.events@.len() as int,
                s.seen@,
            ),
            // What each host unit ran: no log entry holds the bytes, so only the record's call can
            // say it.
            r matches Ok(s) ==> host_units_ran_from::<B>(
                *old(self),
                *final(self),
                rec.events@,
                s.placed@,
                s.left@,
            ),
            // Every slice of `runs` went out as one replay.
            r matches Ok(s) ==> replays_sent(*final(self), s.placed@, runs.at@),
            // What the next record needs: its start, `seen`, the slots left, the tickets' slots,
            // every device's last event covered.
            all_before(*old(self), record_start(rec.k as nat + 1)) ==> all_before(
                *final(self),
                record_start(rec.k as nat + 1),
            ),
            r matches Ok(s) ==> tokens_before_event(
                seen_sets(s.seen@),
                record_start(rec.k as nat + 1),
            ) && sets_named(*final(self), seen_sets(s.seen@)),
            r is Ok ==> slots_fit::<B>(final(slots)@, *final(self)) && slots_named::<B>(
                *final(self),
                final(slots)@,
            ) && lasts_before::<B>(final(slots)@, record_start(rec.k as nat)) && final(slots)@.len()
                == old(slots)@.len() && forall|d: int|
                0 <= d < old(slots)@.len() ==> staging_slots_preserved::<B>(
                    old(slots)@[d],
                    #[trigger] final(slots)@[d],
                ) && final(slots)@[d].reads@.is_prefix_of(old(slots)@[d].reads@),
            // On success each device's slots left are the given ones less one per upload (staging)
            // or readback (outbox).
            r is Ok ==> forall|d: usize|
                d < old(slots)@.len() ==> #[trigger] slots_used::<B>(
                    old(slots)@[d as int],
                    final(slots)@[d as int],
                    rec.events@,
                    d,
                ),
            final(slots)@.len() == old(slots)@.len(),
            r matches Ok(s) ==> tickets_slots::<B>(
                *final(self),
                rec.k as nat,
                rec.events@,
                s.uploads@,
                s.reads@,
                s.ticket_events@,
            ),
            r matches Ok(s) ==> lasts_cover(rec.events@, s.ticket_events@, s.kept_events@),
            // The kept slots: those left, and for each copy into one or out of one its ticket, its
            // slot and what its call held.
            r matches Ok(s) ==> kept_so_far(
                *final(self),
                (old(slots)@, final(slots)@),
                (rec.k as nat, rec.events@),
                s.placed@,
                s,
                rec.events@.len() as int,
            ) && kept_good(*final(self), final(slots)@, record_start(rec.k as nat)),
            // The next record finds the session live; any refusal ended it, `NothingQueued` too.
            final(self).live() == (r is Ok),
            // A readback's entry is an Op of its own occurrence (entry_says gives entry_has only,
            // which a replay entry could meet too).
            r matches Ok(s) ==> forall|i: int|
                0 <= i < rec.events@.len() && (#[trigger] rec.events@[i]).work is Read ==> log_of(
                    *final(self),
                    s.placed@[i].0,
                )[s.placed@[i].1 as int] is Op && log_of(
                    *final(self),
                    s.placed@[i].0,
                )[s.placed@[i].1 as int]->Op_at == occurrence(rec.k as nat, rec.events@[i]),
            r matches Ok(s) ==> s.ticket_events@.1 == upload_events(
                rec.events@,
                rec.events@.len() as int,
            ) && s.ticket_events@.2 == read_events(rec.events@, rec.events@.len() as int),
            r matches Err(InvocationRefused::NothingQueued(_)) ==> forall|d: int|
                0 <= d < old(self).devices().len() ==> run_log(
                    (#[trigger] final(self).devices()[d]).view(),
                ) == run_log(old(self).devices()[d].view()),
            r matches Err(InvocationRefused::NothingQueued(_)) ==> forall|j: int|
                0 <= j < old(self).hosts().len() ==> (#[trigger] final(self).hosts()[j]).log()
                    == old(self).hosts()[j].log(),
            // The Err case: the first `m` events are placed, the last of them possibly the entry
            // the failing call left in flight (a device's run log holds it).
            r is Err ==> exists|
                m: int,
                pl: Seq<(LogOwner, nat)>,
                hl: (Seq<HeldSets>, SlotBytesLeft),
            |
                0 <= m <= rec.events@.len() && #[trigger] placed_ok(
                    (*old(self), *final(self)),
                    rec.k as nat,
                    rec.events@,
                    pl,
                    m,
                ) && #[trigger] entries_match_events(
                    (*host.0, host.1@),
                    (rec.k as nat, rec.frame, rec.events@),
                    *final(self),
                    pl,
                    hl,
                ) && evidence_held::<B>(old(slots)@, rec.events@, hl.0) && host_done_held::<B>(
                    *final(self),
                    rec.events@,
                    pl,
                    hl.0,
                ) && held_tokens_have_origin::<B>(
                    old(slots)@,
                    seen@,
                    rec.events@,
                    pl,
                    hl.0,
                    *final(self),
                ) && host_units_ran_from::<B>(*old(self), *final(self), rec.events@, pl, hl.1)
                    && kept_held::<B>(old(slots)@, rec.events@, hl.0, hl.1),
    {
        let out = InvocationTickets {
            record: rec.k,
            lasts: Vec::new(),
            uploads: Vec::new(),
            reads: Vec::new(),
            kept: Vec::new(),
            host_cache_evidence: Vec::new(),
            seen,
            placed: Ghost(Seq::empty()),
            held: Ghost(Seq::empty()),
            left: Ghost(SlotBytesLeft::empty()),
            ticket_events: Ghost((Seq::empty(), Seq::empty(), Seq::empty())),
            kept_events: Ghost(Seq::empty()),
        };
        let mut c = SubmissionProgress { out };
        let n = rec.events.len();
        proof {
            let e0 = record_start(rec.k as nat);
            assert forall|i2: int| 0 <= i2 < rec.events@.len() implies self.carry_ok(
                &c,
                occurrence(rec.k as nat, #[trigger] rec.events@[i2]),
            ) by {
                events::lemma_start_le(rec.k as nat, rec.events@[i2]);
                self.lemma_carry_later(&c, e0, occurrence(rec.k as nat, rec.events@[i2]));
            }
            lemma_placed_empty(*self, rec.k as nat, rec.events@);
            lemma_reads_empty::<B>(rec.events@);
            SlotBytesLeft::lemma_empty();
            lemma_loop_start(
                (*host.0, host.1@),
                (rec.k as nat, rec.frame, rec.events@),
                *self,
                slots@,
                c.out,
            );
            assert(c.out.reads@ =~= Seq::empty());
            lemma_same_owners_refl(*self);
            lemma_next_kept_start(*self, rec.k as nat);
            lemma_ran_kept_start(*self, rec.events@, c.out.left@);
            lemma_sent_none(*self, runs.at@);
            lemma_kept_start(*self, slots@, (rec.k as nat, rec.events@), c.out);
            crate::runner::sides::lemma_known_before_later(
                seen_sets(seen@),
                e0,
                record_start(rec.k as nat + 1),
            );
        }
        let ghost g = SubmissionInputs {
            k: (*host.0, host.1@),
            rec: (rec.k as nat, rec.frame, rec.events@),
            sl: old(slots)@,
            seen: seen@,
        };
        proof {
            reveal(loop_at);
            lemma_rest_len(*rec.events, runs.at@);
            lemma_place_start(*rec.events, runs.at@);
        }
        let mut i: usize = 0;
        let mut slice: usize = 0;
        let mut entry: usize = 0;
        while i < n
            invariant
                i <= n,
                n == rec.events@.len(),
                g == (SubmissionInputs {
                    k: (*host.0, host.1@),
                    rec: (rec.k as nat, rec.frame, rec.events@),
                    sl: old(slots)@,
                    seen: seen@,
                }),
                loop_at(g, *runs, *old(self), *self, slots@, c, i as int),
                holds_unsliced_events(*rec.events, runs.at@),
                at_place(*rec.events, runs.at@, (i as int, slice as int, entry as int)),
            decreases n - i,
        {
            match self.submit_next(
                (rec, runs),
                (i, slice, entry),
                host,
                slots,
                &mut c,
                Ghost((g, *old(self))),
            ) {
                Ok(next) => {
                    i = next.0;
                    slice = next.1;
                    entry = next.2;
                },
                Err(e) => {
                    proof {
                        reveal(record_failed);
                    }
                    return Err(e);
                },
            }
        }
        proof {
            reveal(loop_at);
            lemma_ok_end(
                (*host.0, host.1@),
                (rec.k as nat, rec.frame, rec.events@),
                (*old(self), *self),
                (old(slots)@, slots@),
                c.out,
                seen@,
                host.1@.len() as nat,
            );
            lemma_ran_kept_end(*old(self), *self, rec.events@, c.out.placed@, c.out.left@);
            assert(c.out.kept_events@ == kept_events(rec.events@, rec.events@.len() as int)) by {
                reveal(kept_so_far);
            }
        }
        Ok(c.out)
    }

    /// One step of record `rec.0` from event `at.0`: the slice of `rec.1` that starts there, as one
    /// replay, or that event by itself. `at.1` is the first slice not yet submitted, `at.2` the
    /// first entry. Gives the next event, slice and entry. `x` is what `submit_record` was given
    /// and the sides it was called on.
    pub(super) fn submit_next<K: HostKernel<B>>(
        &mut self,
        rec: (&InvocationToSubmit, &ReplaySlices<'_, B>),
        at: (usize, usize, usize),
        host: (&K, &[K::Unit]),
        slots: &mut Vec<TransferSlots<B>>,
        c: &mut SubmissionProgress<B>,
        x: Ghost<(SubmissionInputs<B, K>, Sides<B>)>,
    ) -> (r: Result<(usize, usize, usize), InvocationRefused>)
        requires
            at.0 < rec.0.events@.len(),
            x@.0.k == (*host.0, host.1@) && x@.0.rec == (
                rec.0.k as nat,
                rec.0.frame,
                rec.0.events@,
            ),
            loop_at(x@.0, *rec.1, x@.1, *old(self), old(slots)@, *old(c), at.0 as int),
            holds_unsliced_events(*rec.0.events, rec.1.at@),
            at_place(*rec.0.events, rec.1.at@, (at.0 as int, at.1 as int, at.2 as int)),
        ensures
            r matches Ok(next) ==> at.0 < next.0 <= rec.0.events@.len() && loop_at(
                x@.0,
                *rec.1,
                x@.1,
                *final(self),
                final(slots)@,
                *final(c),
                next.0 as int,
            ) && at_place(*rec.0.events, rec.1.at@, (next.0 as int, next.1 as int, next.2 as int)),
            r matches Err(e) ==> final(slots)@.len() == x@.0.sl.len() && record_failed(
                x@.0,
                x@.1,
                *final(self),
                e,
            ),
    {
        let (rec, runs) = rec;
        let (i, slice, entry) = at;
        let ghost (g, s0) = x@;
        let ghost (sa, sl0, c0) = (*self, slots@, *c);
        if slice < runs.at.len() && runs.at[slice].lo == i {
            proof {
                lemma_place_slice(*rec.events, runs.at@, (i as int, slice as int, entry as int));
            }
            return match self.submit_slice::<K>(rec, runs, slice, c, x, Ghost(sl0)) {
                Ok(()) => Ok((runs.at[slice].hi, slice + 1, entry)),
                Err(e) => Err(e),
            };
        }
        proof {
            lemma_rest_len(*rec.events, runs.at@);
            lemma_place_entry(*rec.events, runs.at@, (i as int, slice as int, entry as int));
            lemma_rest_entry(*rec.events, runs.at@, entry as int);
        }
        if entry >= rec.events.own().len() || rec.events.own()[entry].0 != i {
            // `holds_unsliced_events` has an entry here. A caller that is not checked and left it
            // out is refused.
            proof {
                assert(false);
            }
            self.end();
            return Err(no_slot(i));
        }
        proof {
            lemma_next_asks(g, *runs, (s0, sa), sl0, c0, i as int);
            assert(runs_fit(sa, g.rec, *runs)) by {
                reveal(loop_at);
            }
        }
        let r = self.submit_event((rec, runs), at, host, slots, c);
        let ghost (sf, c1) = (*self, *c);
        if let Err(e) = r {
            proof {
                lemma_said_inv(g.k, g.rec, (sa, sf), (sl0, slots@), (c0, c1), i as int, r);
            }
            self.end();
            proof {
                lemma_next_err(g, *runs, (s0, sa, sf, *self), (sl0, slots@), (c0, c1), i as int, r);
            }
            return Err(e);
        }
        c.out.placed = Ghost(
            c0.out.placed@.push(
                (g.rec.2[i as int].owner, log_of(sa, g.rec.2[i as int].owner).len()),
            ),
        );
        proof {
            lemma_next_ok(g, *runs, (s0, sa, sf), (sl0, slots@), (c0, c1, *c), i as int, r);
        }
        Ok((i + 1, slice, entry + 1))
    }

    /// Event `at.0` of record `rec.0`, whose entry is `at.2`: a host unit on its host, or a device
    /// event on its device. Its ticket, if any, goes into `c`.
    pub(super) fn submit_event<K: HostKernel<B>>(
        &mut self,
        rec: (&InvocationToSubmit, &ReplaySlices<'_, B>),
        at: (usize, usize, usize),
        host: (&K, &[K::Unit]),
        slots: &mut Vec<TransferSlots<B>>,
        c: &mut SubmissionProgress<B>,
    ) -> (r: Result<(), InvocationRefused>)
        requires
            event_asks(
                (*host.0, host.1@),
                (rec.0.k as nat, rec.0.frame, rec.0.events@),
                *old(self),
                old(slots)@,
                *old(c),
                at.0 as int,
            ),
            holds_unsliced_events(*rec.0.events, rec.1.at@),
            at_place(*rec.0.events, rec.1.at@, (at.0 as int, at.1 as int, at.2 as int)),
            at.2 < rec.0.events.spec_unsliced_entries().len()
                && rec.0.events.spec_unsliced_entries()[at.2 as int].0 == at.0,
            runs_fit(*old(self), (rec.0.k as nat, rec.0.frame, rec.0.events@), *rec.1),
        ensures
            event_said(
                (*host.0, host.1@),
                (rec.0.k as nat, rec.0.frame, rec.0.events@),
                (*old(self), *final(self)),
                (old(slots)@, final(slots)@),
                (*old(c), *final(c)),
                at.0 as int,
                r,
            ),
    {
        let ((rec, runs), (i, _, entry)) = (rec, at);
        proof {
            reveal(event_asks);
            lemma_rest_entry(*rec.events, runs.at@, entry as int);
        }
        let ev = &rec.events.own()[entry].1;
        // A launch gives a ticket when it is the last event on its device. A copy always gives one,
        // so it does not look.
        let ticket = matches!(&ev.work, Doing::Launch(_)) && ends_owner(
            rec,
            runs,
            at,
            Ghost(*self),
        );
        let ghost sa = *self;
        let ghost ca = *c;
        let ghost at = occurrence(rec.k as nat, rec.events@[i as int]);
        proof {
            lemma_rest_entry(*rec.events, runs.at@, entry as int);
            assert(rec.events@[i as int] == *ev);
            assert(works_fit(rec.events@, host.1@.len() as nat, sa));
            assert(hosts_bind(*host.0, host.1@, rec.events@, frame_args(rec.frame)));
            events::lemma_start_le(rec.k as nat, rec.events@[i as int]);
            assert(old(self).carry_ok(old(c), at));
        }
        let r = match &ev.work {
            Doing::Host { dev, unit, from, dst } => {
                let owner = match ev.owner {
                    LogOwner::Host(j) => j,
                    LogOwner::Device(_) => {
                        proof {
                            assert(false);
                        }
                        0
                    },
                };
                let r = self.host_event(
                    rec,
                    i,
                    ((*dev, owner), *unit, *from, *dst),
                    host,
                    slots,
                    c,
                );
                proof {
                    reveal(host_post);
                }
                r
            },
            _ => {
                let d = match ev.owner {
                    LogOwner::Device(d) => d,
                    LogOwner::Host(_) => {
                        proof {
                            assert(false);
                        }
                        0
                    },
                };
                proof {
                    events::lemma_device_work_fits(
                        rec.events@,
                        host.1@.len() as nat,
                        sa,
                        old(slots)@,
                        i as int,
                        d,
                    );
                    reveal(device_pre);
                }
                let r = self.device_event::<K>(rec, (i, d), ev, ticket, slots, c);
                proof {
                    reveal(device_post);
                    lemma_only_a_launch_ends_an_owner::<B>(
                        (sa, *self),
                        (rec.k as nat, rec.events@),
                        (i as int, d, ticket),
                        old(slots)@,
                        (ca, *c),
                        r,
                    );
                }
                r
            },
        };
        proof {
            if r is Ok && !(rec.events@[i as int].work is Host) {
                let c1 = *c;
                assert forall|e: EventRef| ref_lt(at, e) implies #[trigger] self.carry_ok(
                    &c1,
                    e,
                ) by {
                    sa.lemma_carry_later(&ca, at, e);
                }
            }
            if r is Ok {
                let c1 = *c;
                assert forall|i2: int| i < i2 < rec.events@.len() implies self.carry_ok(
                    &c1,
                    occurrence(rec.k as nat, #[trigger] rec.events@[i2]),
                ) by {
                    let e = occurrence(rec.k as nat, rec.events@[i2]);
                    if rec.events@[i as int].work is Host {
                        assert(ref_lt(at, e));
                    } else {
                        assert(sa.carry_ok(&ca, e));
                    }
                }
            }
            lemma_kept_said(
                (sa, *self),
                (rec.k as nat, rec.events@),
                i as int,
                (old(slots)@, slots@),
                (ca, *c),
                r,
            );
            reveal(event_said);
        }
        r
    }
}

} // verus!
