//! **The host cache slots of the path** (`host_cache_slots_valid`): the slots in the host's memory
//! that copies fill and read, both the free ones and those that a copy in flight holds. The free
//! ones are the third list of the path's free slots, so a slot is free or in a ticket, never both.
//! This module adds the evidence that each slot carries: which copy filled it last, which one read
//! it last, and that the host saw both end.
//!
//! It has one closed statement about the state, and one lemma for each thing that a call does: a
//! call that touches no slot (`lemma_kept_stands_later`), a record that is submitted
//! (`slots::restored_from_named_slots`), and a copy whose end was seen (`lemma_kept_home_again`).
//! The statement is about every GPU: a slot belongs to one, and each list has one entry per GPU.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use {
    crate::session::path::groups::first_of,
    crate::session::path::InFlightSubmission,
    coral_runtime_runner::runner::record::between::kept_rest::{
        lemma_kept_fresh, lemma_kept_good_grew, lemma_kept_one_back, lemma_kept_one_grew,
        lemma_kept_part, lemma_kept_put, lemma_listed_back,
    },
    coral_runtime_runner::runner::record::between::{
        grew, all_host_cache_evidence_listed, one_listed, lemma_grew_facts, lemma_grew_stay,
        sets_ok, DeviceTickets,
    },
    coral_runtime_runner::runner::record::last_sets,
    coral_runtime_plugin::plugin::backend::dones_of,
    coral_runtime_plugin::plugin::held::{dones, tokens, HoldsDone, HoldsSubmitted},
    coral_runtime_runner::runner::record::{kept_good, kept_one},
    coral_runtime_runner::runner::record::last_use::kept_last::{
        lemma_kept_home, lemma_kept_quiet, lemma_host_cache_ticket_quiet,
        lemma_host_cache_ticket_stays, lemma_kept_stay, lemma_work_of_is,
    },
    coral_runtime_runner::runner::record::last_use::{
        host_cache_evidences_are_last, is_host_cache_ticket, list_grew, slot_uses_knew_earlier,
        uses, taken_slot_evidence_is_last,
    },
    coral_runtime_runner::runner::record::{
        occurrence, record_start, Doing, TrackedHostCacheSlot, HostCacheSlotEvidence, TransferSlots,
    },
    coral_runtime_runner::runner::sides::Sides,
    coral_runtime_plugin::plugin::backend::Backend,
    coral_spec::execution::memory::Addr,
};
use coral_runtime_runner::runner::record::kept::{LoggedHostRead, InvocationSubmission};
use vstd::prelude::*;

verus! {

/// The lists of the path to which a slot's evidence refers: the records and the host's reads.
pub(super) type Uses = (Seq<InvocationSubmission<'static>>, Seq<LoggedHostRead>);

/// The ticket `tw.0` belongs to copy `u`, the last use of the slot that it holds, and `tw.1` is
/// what that slot, `x`, carried when the copy took it. `next`: the next record's number.
#[verifier::opaque]
pub(super) open spec fn rides_as<B: Backend>(
    s: Sides<B>,
    l: Uses,
    tw: ((usize, B::Ticket), HostCacheSlotEvidence<B>),
    u: (int, int),
    x: TrackedHostCacheSlot<B>,
    next: nat,
) -> bool {
    &&& is_host_cache_ticket(s, l, tw.0, u) && taken_slot_evidence_is_last(s, l.0, x, u)
    &&& B::ticket_slot(&tw.0.1) matches Some(v) && v.range == B::slot(&x.slot).range && v.device
        == B::slot(&x.slot).device && v.on == B::slot(&x.slot).on && !v.one_copy
    &&& tw.1@ == (
        x.filled@,
        x.sent@,
    )
    // What the slot holds once the copy has ended: its copy if that filled the slot, and what it
    // held before if the copy only read it.
    &&& 0 <= u.0 < l.0.len() && 0 <= u.1 < l.0[u.0].ws.len()
    &&& match l.0[u.0].ws[u.1].work {
        Doing::Keep { .. } => B::ticket_slot(&tw.0.1)->Some_0.holds == Some(
            occurrence(l.0[u.0].k, l.0[u.0].ws[u.1]),
        ),
        Doing::RestoreCopy { .. } => B::ticket_slot(&tw.0.1)->Some_0.holds == B::slot(
            &x.slot,
        ).holds,
        _ => false,
    }
    &&& tw.0.0 < s.devices().len() && kept_one(s, tw.0.0 as int, x, record_start(next))
        && one_listed(s, x, l.0, l.1)
}

/// Ticket `tw` belongs to one of the copies of record `k` (`rides_as`).
#[verifier::opaque]
pub(super) open spec fn copy_rides<B: Backend>(
    s: Sides<B>,
    l: Uses,
    k: int,
    tw: ((usize, B::Ticket), HostCacheSlotEvidence<B>),
    next: nat,
) -> bool {
    exists|i: int, x: TrackedHostCacheSlot<B>| #[trigger] rides_as(s, l, tw, (k, i), x, next)
}

/// `copy_rides` for each host cache ticket of record `k`.
#[verifier::opaque]
pub(super) open spec fn own_copy_tickets<B: Backend>(
    s: Sides<B>,
    l: Uses,
    k: int,
    f: DeviceTickets<B>,
    next: nat,
) -> bool {
    &&& f.host_cache_evidence@.len() == f.kept@.len()
    &&& forall|m: int|
        0 <= m < f.kept@.len() ==> copy_rides(
            s,
            l,
            k,
            (#[trigger] f.kept@[m], f.host_cache_evidence@[m]),
            next,
        )
}

/// `own_copy_tickets` for every record in flight.
#[verifier::opaque]
pub(super) open spec fn all_own_copy_tickets<B: Backend>(
    s: Sides<B>,
    l: Uses,
    out: Seq<InFlightSubmission<B>>,
    next: nat,
) -> bool {
    forall|i: int, j: int|
        0 <= i < out.len() && 0 <= j < out[i].tickets_by_record@.len() ==> own_copy_tickets(
            s,
            l,
            first_of(out[i]) + j,
            #[trigger] out[i].tickets_by_record@[j],
            next,
        )
}

/// **The evidence of the host cache slots is right.** Each free slot belongs to its device and
/// carries the evidence of its last uses, which are on the list. Each slot in flight is held by the
/// ticket of its last use, with what it carried before.
#[verifier::opaque]
pub(super) open spec fn host_cache_slots_valid<B: Backend>(
    s: Sides<B>,
    l: Uses,
    free: Seq<TransferSlots<B>>,
    out: Seq<InFlightSubmission<B>>,
    next: nat,
) -> bool {
    &&& host_cache_evidences_are_last(s, l, free) && kept_good(s, free, record_start(next))
        && all_host_cache_evidence_listed(s, free, l.0, l.1)
    &&& all_own_copy_tickets(s, l, out, next)
}

// ---------------------------------------------------------------- At verified startup
/// **The host cache slots are new**: each belongs to its handle and lies on the GPU's home host,
/// and nothing has filled or read it.
#[verifier::opaque]
pub(super) open spec fn host_cache_slots_fresh<B: Backend>(
    devs: Seq<B>,
    free: Seq<TransferSlots<B>>,
) -> bool {
    forall|d: int, j: int|
        0 <= d < free.len() && 0 <= j < free[d].kept@.len() ==> {
            let (x, v, h) = (#[trigger]
                free[d].kept@[j],
                B::slot(&free[d].kept@[j].slot),
                devs[d].view(),
            );
            x.filled@ is None && x.sent@ is None && v.device == h.device && v.on == (
                h.sid,
                h.device,
                h.number,
            ) && v.range.device() == h.host && !v.one_copy
        }
}

/// `host_cache_slots_valid` holds for new host cache slots, before the first record.
pub(super) proof fn lemma_kept_opened<B: Backend>(s: Sides<B>, free: Seq<TransferSlots<B>>)
    requires
        host_cache_slots_fresh(s.devices(), free) && s.inv() && free.len() == s.devices().len(),
        forall|e: int|
            0 <= e < s.devices().len() ==> (#[trigger] s.devices()[e]).view().sid == s.sid(),
    ensures
        host_cache_slots_valid(s, (Seq::empty(), Seq::empty()), free, Seq::empty(), 0),
{
    assert forall|d: int, j: int| 0 <= d < free.len() && 0 <= j < free[d].kept@.len() implies {
        let (x, v, h) = (#[trigger]
            free[d].kept@[j],
            B::slot(&free[d].kept@[j].slot),
            s.devices()[d].view(),
        );
        x.filled@ is None && x.sent@ is None && v.device == h.device && v.on == (
            s.sid(),
            h.device,
            h.number,
        ) && h.hosts.contains(v.range.device()) && !v.one_copy
    } by {
        reveal(host_cache_slots_fresh);
        s.lemma_home_owner(d);
        assert(s.devices()[d].view().sid == s.sid());
    }
    lemma_kept_fresh(s, free);
    reveal(host_cache_slots_valid);
    reveal(all_own_copy_tickets);
}

// ---------------------------------------------------------------- The list grows
/// Nothing that the list `l2` has beyond `l` uses the slot at `at`: no record does, and no host
/// read is of it.
#[verifier::opaque]
pub(super) open spec fn untouched(l: Uses, l2: Uses, at: ISet<Addr>) -> bool {
    &&& forall|v: (int, int)| #[trigger] uses(l2.0, at, v) ==> v.0 < l.0.len()
    &&& forall|q: int| l.1.len() <= q < l2.1.len() ==> (#[trigger] l2.1[q]).src.addrs() != at
}

/// `copy_rides` for one ticket, after the list grew.
proof fn lemma_ride_on<B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: Uses,
    l2: Uses,
    k: int,
    tw: ((usize, B::Ticket), HostCacheSlotEvidence<B>),
    next: (nat, nat),
)
    requires
        copy_rides(s.0, l, k, tw, next.0),
        grew(s.0, s.1) && slot_uses_knew_earlier(s.0, l) && next.0 <= next.1,
        list_grew(l, l2) && l.0.is_prefix_of(l2.0),
        untouched(l, l2, B::ticket_slot(&tw.0.1)->Some_0.range.addrs()),
        forall|x: TrackedHostCacheSlot<B>|
            one_listed(s.0, x, l.0, l.1) ==> #[trigger] one_listed(s.1, x, l2.0, l2.1),
    ensures
        copy_rides(s.1, l2, k, tw, next.1),
{
    reveal(copy_rides);
    reveal(rides_as);
    reveal(untouched);
    let (i, x) = choose|i: int, x: TrackedHostCacheSlot<B>| #[trigger]
        rides_as(s.0, l, tw, (k, i), x, next.0);
    lemma_grew_stay(s.0, s.1);
    lemma_grew_facts(s.0, s.1);
    lemma_host_cache_ticket_stays(s, l, l2, tw.0, x, (k, i));
    lemma_kept_one_grew(s, tw.0.0 as int, x, next);
    assert(l2.0[k] == l.0[k]);
    assert(one_listed(s.1, x, l2.0, l2.1));
    assert(rides_as(s.1, l2, tw, (k, i), x, next.1));
}

/// **A call that put a record or a read on the list leaves the host cache slots that it did not
/// touch as they are**, both the free ones and those in flight.
pub(super) proof fn lemma_kept_stands_on<B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: Uses,
    l2: Uses,
    free: Seq<TransferSlots<B>>,
    out: Seq<InFlightSubmission<B>>,
    next: (nat, nat),
)
    requires
        host_cache_slots_valid(s.0, l, free, out, next.0),
        grew(s.0, s.1) && slot_uses_knew_earlier(s.0, l) && next.0 <= next.1 && free.len()
            <= s.0.devices().len(),
        list_grew(l, l2) && l.0.is_prefix_of(l2.0) && all_host_cache_evidence_listed(
            s.1,
            free,
            l2.0,
            l2.1,
        ),
        forall|x: TrackedHostCacheSlot<B>|
            one_listed(s.0, x, l.0, l.1) ==> #[trigger] one_listed(s.1, x, l2.0, l2.1),
        forall|d: int, j: int|
            0 <= d < free.len() && 0 <= j < free[d].kept@.len() ==> untouched(
                l,
                l2,
                B::slot(&(#[trigger] free[d].kept@[j]).slot).range.addrs(),
            ),
        forall|i: int, j: int, m: int|
            0 <= i < out.len() && 0 <= j < out[i].tickets_by_record@.len() && 0 <= m
                < out[i].tickets_by_record@[j].kept@.len() ==> untouched(
                l,
                l2,
                B::ticket_slot(
                    &(#[trigger] out[i].tickets_by_record@[j].kept@[m]).1,
                )->Some_0.range.addrs(),
            ),
    ensures
        host_cache_slots_valid(s.1, l2, free, out, next.1),
{
    reveal(host_cache_slots_valid);
    reveal(all_own_copy_tickets);
    lemma_grew_stay(s.0, s.1);
    assert(host_cache_evidences_are_last(s.1, l2, free)) by {
        reveal(untouched);
        assert forall|d: int, j: int, v: (int, int)|
            0 <= d < free.len() && 0 <= j < free[d].kept@.len() && #[trigger] uses(
                l2.0,
                B::slot(&(#[trigger] free[d].kept@[j]).slot).range.addrs(),
                v,
            ) implies v.0 < l.0.len() by {
            assert(untouched(l, l2, B::slot(&free[d].kept@[j].slot).range.addrs()));
        }
        assert forall|d: int, j: int, q: int|
            0 <= d < free.len() && 0 <= j < free[d].kept@.len() && l.1.len() <= q
                < l2.1.len() implies (#[trigger] l2.1[q]).src.addrs() != B::slot(
            &(#[trigger] free[d].kept@[j]).slot,
        ).range.addrs() by {
            assert(untouched(l, l2, B::slot(&free[d].kept@[j].slot).range.addrs()));
        }
        lemma_kept_stay(s, l, l2, free);
    }
    lemma_kept_good_grew(s, free, next);
    assert forall|i: int, j: int|
        0 <= i < out.len() && 0 <= j < out[i].tickets_by_record@.len() implies own_copy_tickets(
        s.1,
        l2,
        first_of(out[i]) + j,
        #[trigger] out[i].tickets_by_record@[j],
        next.1,
    ) by {
        let (k, f) = (first_of(out[i]) + j, out[i].tickets_by_record@[j]);
        assert(own_copy_tickets(s.0, l, k, f, next.0));
        reveal(own_copy_tickets);
        assert forall|m: int| 0 <= m < f.kept@.len() implies copy_rides(
            s.1,
            l2,
            k,
            (#[trigger] f.kept@[m], f.host_cache_evidence@[m]),
            next.1,
        ) by {
            assert(untouched(
                l,
                l2,
                B::ticket_slot(&out[i].tickets_by_record@[j].kept@[m].1)->Some_0.range.addrs(),
            ));
            lemma_ride_on(s, l, l2, k, (f.kept@[m], f.host_cache_evidence@[m]), next);
        }
    }
}

// ---------------------------------------------------------------- Nothing uses a slot
/// `copy_rides` for one ticket, after a call that added nothing to the list.
proof fn lemma_ride_later<B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: Uses,
    k: int,
    tw: ((usize, B::Ticket), HostCacheSlotEvidence<B>),
    next: (nat, nat),
)
    requires
        copy_rides(s.0, l, k, tw, next.0),
        grew(s.0, s.1) && slot_uses_knew_earlier(s.0, l) && next.0 <= next.1,
        forall|x: TrackedHostCacheSlot<B>| #[trigger]
            one_listed(s.0, x, l.0, l.1) ==> one_listed(s.1, x, l.0, l.1),
    ensures
        copy_rides(s.1, l, k, tw, next.1),
{
    reveal(copy_rides);
    reveal(rides_as);
    let (i, x) = choose|i: int, x: TrackedHostCacheSlot<B>| #[trigger]
        rides_as(s.0, l, tw, (k, i), x, next.0);
    lemma_grew_stay(s.0, s.1);
    lemma_grew_facts(s.0, s.1);
    lemma_host_cache_ticket_quiet(s, l, tw.0, x, (k, i));
    lemma_kept_one_grew(s, tw.0.0 as int, x, next);
    assert(rides_as(s.1, l, tw, (k, i), x, next.1));
}

/// **A call that put no record and no read on the list leaves the host cache slots as they are**,
/// whatever it wrote to the logs. That the evidence is still listed is a premise, which the runner
/// proves for each such call.
pub(super) proof fn lemma_kept_stands_later<B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: Uses,
    free: Seq<TransferSlots<B>>,
    out: Seq<InFlightSubmission<B>>,
    next: (nat, nat),
)
    requires
        host_cache_slots_valid(s.0, l, free, out, next.0),
        grew(s.0, s.1) && slot_uses_knew_earlier(s.0, l) && next.0 <= next.1 && free.len()
            <= s.0.devices().len(),
        all_host_cache_evidence_listed(s.1, free, l.0, l.1),
        forall|x: TrackedHostCacheSlot<B>| #[trigger]
            one_listed(s.0, x, l.0, l.1) ==> one_listed(s.1, x, l.0, l.1),
    ensures
        host_cache_slots_valid(s.1, l, free, out, next.1),
{
    reveal(host_cache_slots_valid);
    reveal(all_own_copy_tickets);
    lemma_grew_stay(s.0, s.1);
    lemma_kept_quiet(s, l, free);
    lemma_kept_good_grew(s, free, next);
    assert forall|i: int, j: int|
        0 <= i < out.len() && 0 <= j < out[i].tickets_by_record@.len() implies own_copy_tickets(
        s.1,
        l,
        first_of(out[i]) + j,
        #[trigger] out[i].tickets_by_record@[j],
        next.1,
    ) by {
        let (k, f) = (first_of(out[i]) + j, out[i].tickets_by_record@[j]);
        assert(own_copy_tickets(s.0, l, k, f, next.0));
        reveal(own_copy_tickets);
        assert forall|m: int| 0 <= m < f.kept@.len() implies copy_rides(
            s.1,
            l,
            k,
            (#[trigger] f.kept@[m], f.host_cache_evidence@[m]),
            next.1,
        ) by {
            lemma_ride_later(s, l, k, (f.kept@[m], f.host_cache_evidence@[m]), next);
        }
    }
}

/// `host_cache_slots_valid` also holds for a part of the free slots, in any order. It does not read
/// the tickets.
pub(super) proof fn lemma_kept_some<B: Backend>(
    s: Sides<B>,
    l: Uses,
    free: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    out: Seq<InFlightSubmission<B>>,
    next: nat,
)
    requires
        host_cache_slots_valid(s, l, free.0, out, next),
        free.1.len() == free.0.len(),
        forall|d: int, j: int|
            0 <= d < free.1.len() && 0 <= j < free.1[d].kept@.len() ==> free.0[d].kept@.contains(
                #[trigger] free.1[d].kept@[j],
            ),
    ensures
        host_cache_slots_valid(s, l, free.1, out, next),
{
    reveal(host_cache_slots_valid);
    lemma_kept_part(s, l, free, record_start(next));
}

/// **The slot of a copy whose end was seen is free again**, at the end of its device's list. `yc.0`
/// is made from the ticket's slot, from what the slot carried and from the end `yc.1`
/// (`evidence_after_ticket`).
pub(super) proof fn lemma_kept_home_again<B: Backend>(
    s: Sides<B>,
    l: Uses,
    free: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    out: Seq<InFlightSubmission<B>>,
    t: (int, ((usize, B::Ticket), HostCacheSlotEvidence<B>)),
    yc: (TrackedHostCacheSlot<B>, B::Completed),
    next: nat,
)
    requires
        host_cache_slots_valid(s, l, free.0, out, next) && copy_rides(s, l, t.0, t.1, next),
        dones_of(tokens(&t.1.0.1), dones(&yc.1)) && yc.1.done().sid() == s.sid() && sets_ok(
            s,
            last_sets::<B>(Some(yc.1)),
            next,
        ),
        B::ticket_slot(&t.1.0.1) == Some(B::slot(&yc.0.slot)),
        evidence_after_ticket(l, t.0, t.1, yc.1, next, s, (yc.0.filled@, yc.0.sent@)),
        t.1.0.0 < free.0.len() && free.1.len() == free.0.len() && free.1[t.1.0.0 as int].kept@
            == free.0[t.1.0.0 as int].kept@.push(yc.0),
        forall|e: int|
            0 <= e < free.0.len() && e != t.1.0.0 ==> (#[trigger] free.1[e]).kept@
                == free.0[e].kept@,
    ensures
        host_cache_slots_valid(s, l, free.1, out, next),
{
    let (y, c) = yc;
    let (k, tw) = (t.0, t.1);
    reveal(evidence_after_ticket);
    let (i, x) = choose|i: int, x: TrackedHostCacheSlot<B>| #[trigger]
        rides_as(s, l, tw, (k, i), x, next) && (y.filled@, y.sent@) == after_copy::<B>(
            l,
            (k, i),
            tw.1@,
            c,
        );
    reveal(rides_as);
    lemma_work_of_is(l.0, (k, i));
    lemma_kept_home(s, l, (x, y), tw.0, (k, i), c);
    lemma_listed_back(s, l, (x, y), c);
    lemma_kept_one_back(s, tw.0.0 as int, (x, y), c, next);
    reveal(host_cache_slots_valid);
    lemma_kept_put(s, l, free, tw.0.0, y, record_start(next));
}

/// What a host cache slot carries once copy `u`, whose end is `c`, has ended: `c` as the evidence
/// of the last fill or of the last read, and the other one from `was`.
// verus-lint: allow(no-new-open-spec): two cases of one item
pub(super) open spec fn after_copy<B: Backend>(
    l: Uses,
    u: (int, int),
    was: (Option<B::Completed>, Option<B::Completed>),
    c: B::Completed,
) -> (Option<B::Completed>, Option<B::Completed>) {
    if l.0[u.0].ws[u.1].work is Keep {
        (Some(c), was.1)
    } else {
        (was.0, Some(c))
    }
}

/// `now` is `after_copy` for the copy to which the ticket `tw` of record `k` belongs.
#[verifier::opaque]
pub(super) open spec fn evidence_after_ticket<B: Backend>(
    l: Uses,
    k: int,
    tw: ((usize, B::Ticket), HostCacheSlotEvidence<B>),
    c: B::Completed,
    next: nat,
    s: Sides<B>,
    now: (Option<B::Completed>, Option<B::Completed>),
) -> bool {
    exists|i: int, x: TrackedHostCacheSlot<B>| #[trigger]
        rides_as(s, l, tw, (k, i), x, next) && now == after_copy::<B>(l, (k, i), tw.1@, c)
}

/// **The first record of the oldest submission is removed from it** once its slots were returned.
pub(super) proof fn lemma_kept_first_gone<B: Backend>(
    s: Sides<B>,
    l: Uses,
    free: Seq<TransferSlots<B>>,
    out: (Seq<InFlightSubmission<B>>, Seq<InFlightSubmission<B>>),
    next: nat,
)
    requires
        host_cache_slots_valid(s, l, free, out.0, next),
        out.0.len() > 0 && out.0[0].tickets_by_record@.len() > 0 && out.1.len() == out.0.len()
            && out.1.drop_first() == out.0.drop_first(),
        out.1[0].last == out.0[0].last && out.1[0].tickets_by_record@
            == out.0[0].tickets_by_record@.drop_first(),
    ensures
        host_cache_slots_valid(s, l, free, out.1, next),
{
    reveal(host_cache_slots_valid);
    reveal(all_own_copy_tickets);
    assert forall|i: int, j: int|
        0 <= i < out.1.len() && 0 <= j < out.1[i].tickets_by_record@.len() implies own_copy_tickets(
        s,
        l,
        first_of(out.1[i]) + j,
        #[trigger] out.1[i].tickets_by_record@[j],
        next,
    ) by {
        if i == 0 {
            assert(own_copy_tickets(
                s,
                l,
                first_of(out.0[0]) + (j + 1),
                out.0[0].tickets_by_record@[j + 1],
                next,
            ));
        } else {
            assert(out.1.drop_first()[i - 1] == out.1[i] && out.0.drop_first()[i - 1] == out.0[i]);
            assert(own_copy_tickets(
                s,
                l,
                first_of(out.0[i]) + j,
                out.0[i].tickets_by_record@[j],
                next,
            ));
        }
    }
}

/// The host cache tickets of record `j` of the oldest submission belong to that record's copies.
pub(super) proof fn lemma_oldest_rides<B: Backend>(
    s: Sides<B>,
    l: Uses,
    free: Seq<TransferSlots<B>>,
    out: Seq<InFlightSubmission<B>>,
    next: nat,
    j: int,
)
    requires
        host_cache_slots_valid(s, l, free, out, next),
        out.len() > 0 && 0 <= j < out[0].tickets_by_record@.len(),
    ensures
        own_copy_tickets(s, l, first_of(out[0]) + j, out[0].tickets_by_record@[j], next),
{
    reveal(host_cache_slots_valid);
    reveal(all_own_copy_tickets);
}

/// **The oldest submission is removed from the list of those in flight**, and
/// `host_cache_slots_valid` still holds.
pub(super) proof fn lemma_kept_without<B: Backend>(
    s: Sides<B>,
    l: Uses,
    free: Seq<TransferSlots<B>>,
    out: (Seq<InFlightSubmission<B>>, Seq<InFlightSubmission<B>>),
    next: nat,
)
    requires
        host_cache_slots_valid(s, l, free, out.0, next),
        out.0.len() > 0 && out.1 == out.0.drop_first(),
    ensures
        host_cache_slots_valid(s, l, free, out.1, next),
{
    reveal(host_cache_slots_valid);
    reveal(all_own_copy_tickets);
    assert forall|i: int, j: int|
        0 <= i < out.1.len() && 0 <= j < out.1[i].tickets_by_record@.len() implies own_copy_tickets(
        s,
        l,
        first_of(out.1[i]) + j,
        #[trigger] out.1[i].tickets_by_record@[j],
        next,
    ) by {
        assert(out.1[i] == out.0[i + 1]);
        assert(own_copy_tickets(
            s,
            l,
            first_of(out.0[i + 1]) + j,
            out.0[i + 1].tickets_by_record@[j],
            next,
        ));
    }
}

} // verus!
