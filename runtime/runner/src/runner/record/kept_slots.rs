//! **A slot that one copy fills and that later copies read** (`TrackedHostCacheSlot`): the third
//! kind, beside a staging slot, which the host fills, and an outbox, which the host reads. A record
//! names it by two items: `Doing::Keep`, a copy from the GPU into it, and `Doing::RestoreCopy`, a
//! copy from it to the GPU.
//!
//! Each of the two takes the top kept slot of its device, which must be the range that the item
//! names. It holds both pieces of the slot's evidence: the completion of the copy that filled it
//! last and that of the last copy out of it. Its ticket holds the slot, so no other copy gets the
//! slot before the end of this one was seen.
//!
//! This file says what the submission keeps of these slots, beside what it keeps of the two other
//! kinds: that each fits its device (`kept_good`), what an event took (`kept_step`), and for each
//! event which given slot it used and what its call held (`kept_used`, `kept_ticket`).
use super::*;
#[cfg(verus_keep_ghost)]
use super::event_lemmas::*;
#[cfg(verus_keep_ghost)]
use crate::runner::held::{logs_extended, tickets_in};
#[cfg(verus_keep_ghost)]
use crate::runner::sides::copies_queue;
#[cfg(verus_keep_ghost)]
use crate::runner::sides::{
    dones_of_session, lemma_held_of, lemma_held_of_elim, lemma_known_before_add,
    lemma_known_before_later,
};
use super::runs_at::RunAt;
use super::work_list::WorkList;
use coral_runtime_plugin::plugin::backend::{DevRange, Waits};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::held::{ticket_sets, waits_in};
#[cfg(verus_keep_ghost)]
use coral_runtime_submission::tokens::held_known;

verus! {

// ---------------------------------------------------------------- What is kept of them
/// Kept slot `x` was made by the handle of device `d`, lies on one of its hosts, and its evidence
/// is of the session, named in the logs, and of occurrences before `e`. It is not a slot for one
/// copy only (`one_copy`): it is copied to the device more than once, and read back into.
#[verifier::opaque]
pub open(super) spec fn kept_one<B: Backend>(
    s: Sides<B>,
    d: int,
    x: TrackedHostCacheSlot<B>,
    e: EventRef,
) -> bool {
    let (v, h) = (B::slot(&x.slot), s.devices()[d].view());
    &&& v.device == h.device && v.on == (s.sid(), h.device, h.number) && h.hosts.contains(
        v.range.device(),
    ) && !v.one_copy
    &&& x.filled@ matches Some(c) ==> c.done().sid() == s.sid()
    &&& x.sent@ matches Some(c) ==> c.done().sid() == s.sid()
    &&& tokens_before_event(last_sets::<B>(x.filled@), e) && sets_named(
        s,
        last_sets::<B>(x.filled@),
    )
    &&& tokens_before_event(last_sets::<B>(x.sent@), e) && sets_named(s, last_sets::<B>(x.sent@))
}

/// Every kept slot of `sl` fits its device (`kept_one`).
#[verifier::opaque]
pub open(super) spec fn kept_good<B: Backend>(
    s: Sides<B>,
    sl: Seq<TransferSlots<B>>,
    e: EventRef,
) -> bool {
    forall|d: int, j: int|
        0 <= d < sl.len() && 0 <= j < sl[d].kept@.len() ==> kept_one(
            s,
            d,
            #[trigger] sl[d].kept@[j],
            e,
        )
}

/// Every copy into a kept slot or out of one that has a held set used its slot (`kept_used`).
#[verifier::opaque]
pub open(super) spec fn kept_held<B: Backend>(
    sl: Seq<TransferSlots<B>>,
    ws: Seq<EventWork>,
    held: Seq<HeldSets>,
    left: SlotBytesLeft,
) -> bool {
    forall|i: int|
        0 <= i < held.len() && i < ws.len() && is_host_cache_copy((#[trigger] ws[i]).work) ==> i
            < left.len() && kept_used(sl, ws, i, held[i], left)
}

/// **The kept slots after the first `i` events of a record**: each device has the given ones less
/// those that its copies took, each such copy has one ticket, in order, and each held what it must.
#[verifier::opaque]
pub open(super) spec fn kept_so_far<B: Backend>(
    s: Sides<B>,
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    rec: (nat, Seq<EventWork>),
    placed: Seq<(LogOwner, nat)>,
    out: InvocationTickets<B>,
    i: int,
) -> bool {
    let ats = out.kept_events@;
    &&& sl.1.len() == sl.0.len()
    &&& forall|d: usize|
        #![trigger sl.1[d as int]]
        d < sl.0.len() ==> sl.1[d as int].kept@.len() + host_cache_copies_before(rec.1, d, i)
            == sl.0[d as int].kept@.len() && sl.1[d as int].kept@.is_prefix_of(sl.0[d as int].kept@)
    &&& ats == kept_events(rec.1, i) && out.kept@.len() == ats.len()
        && out.host_cache_evidence@.len() == ats.len()
    &&& forall|j: int|
        0 <= j < out.kept@.len() ==> kept_ticket(
            s,
            rec.0,
            sl.0,
            rec.1,
            placed,
            (#[trigger] out.kept@[j], out.host_cache_evidence@[j]),
            ats[j] as int,
        )
    &&& kept_held(sl.0, rec.1, out.held@, out.left@)
}

/// **What event `i` of record `rec` did to the kept slots**, from the sides `s.0`, slots `sl.0` and
/// carry `c.0` to `s.1`, `sl.1` and `c.1`. They still fit. An entry of a copy into a kept slot or
/// out of one names the top one; on success the copy took it and its ticket holds it. Any other
/// event left all of them.
#[verifier::opaque]
pub open(super) spec fn kept_said<B: Backend>(
    s: (Sides<B>, Sides<B>),
    rec: (nat, Seq<EventWork>),
    i: int,
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    r: Result<(), InvocationRefused>,
) -> bool {
    let w = rec.1[i];
    let d = w.owner->Device_0;
    let h = s.0.devices()[d as int].view();
    let top = sl.0[d as int].kept@.last();
    let t = c.1.out.kept@.last();
    &&& kept_good(s.1, sl.1, record_start(rec.0)) && sl.1.len() == sl.0.len()
    &&& is_host_cache_copy(w.work) && run_log(s.1.devices()[d as int].view()) != run_log(h)
        ==> sl.0[d as int].kept@.len() > 0 && B::slot(&top.slot).range == kept_range(w.work)
    &&& r is Ok ==> forall|e: int|
        0 <= e < sl.0.len() ==> kept_step(sl.0[e], #[trigger] sl.1[e], w, e)
    &&& r is Ok && !is_host_cache_copy(w.work) ==> c.1.out.kept@ == c.0.out.kept@
        && c.1.out.host_cache_evidence@ == c.0.out.host_cache_evidence@ && c.1.out.kept_events@
        == c.0.out.kept_events@
    &&& r is Ok && is_host_cache_copy(w.work) ==> {
        &&& c.1.out.kept@ == c.0.out.kept@.push(t) && c.1.out.kept_events@
            == c.0.out.kept_events@.push(i as nat) && t.0 == d
        &&& c.1.out.host_cache_evidence@ == c.0.out.host_cache_evidence@.push(
            c.1.out.host_cache_evidence@.last(),
        ) && c.1.out.host_cache_evidence@.last()@ == (top.filled@, top.sent@)
        &&& tokens(&t.1) == entry_tokens(
            s.0.sid(),
            h.device,
            run_log(s.1.devices()[d as int].view()).last(),
        ) && B::ticket_on(&t.1) == (s.0.sid(), h.device, h.number)
        &&& B::ticket_slot(&t.1) matches Some(v) && v.range == kept_range(w.work) && v.device
            == h.device && v.on == (s.0.sid(), h.device, h.number) && h.hosts.contains(
            v.range.device(),
        ) && (w.work is Keep ==> v.holds == Some(occurrence(rec.0, w))) && (w.work is RestoreCopy
            ==> v == B::slot(&top.slot)) && v.device == B::slot(&top.slot).device && v.on
            == B::slot(&top.slot).on && !v.one_copy
    }
}

/// What event `w` did to the kept slots of device `d` when it succeeded: a copy into a kept slot or
/// out of one on `d` took the top one, which was at the range that it names; any other event left
/// them as they were.
pub(super) open spec fn kept_step<B: Backend>(
    s0: TransferSlots<B>,
    s1: TransferSlots<B>,
    w: EventWork,
    d: int,
) -> bool {
    if (w.owner matches LogOwner::Device(dd) && dd as int == d) && is_host_cache_copy(w.work) {
        s0.kept@.len() > 0 && B::slot(&s0.kept@.last().slot).range == kept_range(w.work) && s1.kept@
            == s0.kept@.drop_last()
    } else {
        s1.kept@ == s0.kept@
    }
}

/// **Event `i` used one of the given kept slots**, at the range that it names, and its call held
/// both pieces of that slot's evidence; a copy out of it staged the bytes that it held (`left`).
/// Nothing says how many those are: a readback filled the slot, and the backend's `submit_readback`
/// says what the slot `holds` and nothing of its bytes. No reader needs it: what an upload staged
/// has its destination's addresses, whatever the slot held (`staged_mem`).
pub(super) open spec fn kept_used<B: Backend>(
    sl: Seq<TransferSlots<B>>,
    ws: Seq<EventWork>,
    i: int,
    h: HeldSets,
    left: SlotBytesLeft,
) -> bool {
    let x = host_cache_slot_of_event(sl, ws, i);
    &&& ws[i].owner matches LogOwner::Device(d) && d < sl.len() && host_cache_copies_before(
        ws,
        d,
        i,
    ) < sl[d as int].kept@.len()
    &&& B::slot(&x.slot).range == kept_range(ws[i].work)
    &&& x.filled@ matches Some(c) ==> h.1.contains(c.done().tokens())
    &&& x.sent@ matches Some(c) ==> h.1.contains(c.done().tokens())
    &&& ws[i].work is RestoreCopy ==> left.get(i) == B::slot(&x.slot).bytes
}

/// The kept slots and their tickets are as they were, as after an event that is no copy into a kept
/// slot or out of one.
pub(super) open spec fn kept_same<B: Backend>(
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
) -> bool {
    &&& sl.1.len() == sl.0.len() && forall|d: int|
        0 <= d < sl.0.len() ==> (#[trigger] sl.1[d]).kept@ == sl.0[d].kept@
    &&& c.1.out.kept@ == c.0.out.kept@ && c.1.out.host_cache_evidence@
        == c.0.out.host_cache_evidence@ && c.1.out.kept_events@ == c.0.out.kept_events@
}

// ---------------------------------------------------------------- One event
/// Before the first event: as given, no ticket.
pub(super) proof fn lemma_kept_start<B: Backend>(
    s: Sides<B>,
    sl: Seq<TransferSlots<B>>,
    rec: (nat, Seq<EventWork>),
    out: InvocationTickets<B>,
)
    requires
        out.held@.len() == 0 && out.kept@.len() == 0 && out.host_cache_evidence@.len() == 0
            && out.kept_events@.len() == 0,
    ensures
        kept_so_far(s, (sl, sl), rec, out.placed@, out, 0),
{
    reveal(kept_so_far);
    reveal(kept_held);
    assert(out.kept_events@ =~= Seq::empty());
    assert forall|d: usize|
        #![trigger sl[d as int]]
        d < sl.len() implies sl[d as int].kept@.is_prefix_of(sl[d as int].kept@) by {
        assert(sl[d as int].kept@.subrange(0, sl[d as int].kept@.len() as int)
            =~= sl[d as int].kept@);
    }
}

/// Without a kept slot `kept_good` holds: what a session that keeps none gives.
pub proof fn lemma_none_kept<B: Backend>(s: Sides<B>, sl: Seq<TransferSlots<B>>, e: EventRef)
    requires
        forall|d: int| 0 <= d < sl.len() ==> (#[trigger] sl[d]).kept@.len() == 0,
    ensures
        kept_good(s, sl, e),
{
    reveal(kept_good);
}

/// The evidence that a copy into a kept slot or out of one holds: that of every entry of the record
/// (`seen_held`), that of the copy that filled its slot last, and that of the last copy out of it.
pub(super) proof fn kept_sets_held<'a, B: Backend>(
    tracked seen: &'a Option<SeenEnd>,
    tracked filled: &'a Option<B::Completed>,
    tracked sent: &'a Option<B::Completed>,
    sid: SessionId,
) -> (tracked h: Seq<&'a Done>)
    requires
        seen matches Some(dn) ==> dn.sid() == sid,
        filled matches Some(c) ==> c.done().sid() == sid,
        sent matches Some(c) ==> c.done().sid() == sid,
    ensures
        done_sets(h) == seen_sets(*seen) + (last_sets::<B>(*filled) + last_sets::<B>(*sent)),
        dones_of_session(h, sid),
{
    let tracked mut h = events::seen_held(seen, sid);
    let ghost (h0, f, g) = (h, last_sets::<B>(*filled), last_sets::<B>(*sent));
    assert forall|j: int| 0 <= j < h0.len() implies (#[trigger] h0[j]).sid() == sid by {
        lemma_held_of_elim(h0, sid, j);
    }
    if filled is Some {
        let tracked e = filled.tracked_borrow().held_done();
        lemma_done_sets_push(h, e);
        h.tracked_push(e);
    }
    assert(done_sets(h) =~= seen_sets(*seen) + f);
    if sent is Some {
        let tracked e = sent.tracked_borrow().held_done();
        lemma_done_sets_push(h, e);
        h.tracked_push(e);
    }
    assert(done_sets(h) =~= seen_sets(*seen) + (f + g));
    lemma_held_of(h, sid);
    h
}

/// A call on `owner` left every other device and every other host as they were.
pub(super) open spec fn others_kept<B: Backend>(s: (Sides<B>, Sides<B>), owner: LogOwner) -> bool {
    match owner {
        LogOwner::Device(d) => s.1.hosts() == s.0.hosts() && forall|d2: int|
            0 <= d2 < s.0.devices().len() && d2 != d ==> #[trigger] s.1.devices()[d2]
                == s.0.devices()[d2],
        LogOwner::Host(j) => s.1.devices() == s.0.devices() && forall|j2: int|
            0 <= j2 < s.0.hosts().len() && j2 != j ==> #[trigger] s.1.hosts()[j2]
                == s.0.hosts()[j2],
    }
}

/// Every kept slot still fits when the logs only grew and each device has the ones that it had, or
/// fewer.
pub(super) proof fn lemma_kept_good_kept<B: Backend>(
    s: (Sides<B>, Sides<B>),
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    e: EventRef,
)
    requires
        same_owners(s.0, s.1) && logs_extended(s.0.logs(), s.1.logs()),
        kept_good(s.0, sl.0, e),
        sl.1.len() == sl.0.len() && sl.0.len() <= s.0.devices().len(),
        forall|d: int, j: int|
            0 <= d < sl.1.len() && 0 <= j < sl.1[d].kept@.len() ==> sl.0[d].kept@.contains(
                #[trigger] sl.1[d].kept@[j],
            ),
    ensures
        kept_good(s.1, sl.1, e),
{
    reveal(kept_good);
    assert forall|d: int, j: int|
        0 <= d < sl.1.len() && 0 <= j < sl.1[d].kept@.len() implies kept_one(
        s.1,
        d,
        #[trigger] sl.1[d].kept@[j],
        e,
    ) by {
        let x = sl.1[d].kept@[j];
        let j0 = choose|j0: int| 0 <= j0 < sl.0[d].kept@.len() && sl.0[d].kept@[j0] == x;
        assert(kept_one(s.0, d, sl.0[d].kept@[j0], e));
        reveal(kept_one);
        reveal(same_handle);
        assert(same_handle(s.0.devices()[d].view(), s.1.devices()[d].view()));
        lemma_sets_named_grow(s.0, s.1, last_sets::<B>(x.filled@));
        lemma_sets_named_grow(s.0, s.1, last_sets::<B>(x.sent@));
    }
}

/// `kept_said` of any event: the call of a copy into a kept slot or out of one says it already, and
/// any other event touched no kept slot (`kept_same`).
pub(super) proof fn lemma_kept_said<B: Backend>(
    s: (Sides<B>, Sides<B>),
    rec: (nat, Seq<EventWork>),
    i: int,
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    r: Result<(), InvocationRefused>,
)
    requires
        0 <= i < rec.1.len(),
        s.0.inv() && s.1.inv() && same_owners(s.0, s.1) && slots_fit::<B>(sl.0, s.0),
        others_kept(s, rec.1[i].owner),
        kept_good(s.0, sl.0, record_start(rec.0)),
        r is Ok ==> stepped(s.0, s.1, occurrence(rec.0, rec.1[i]), rec.1[i].owner),
        failed_event_logged(s.0, s.1, occurrence(rec.0, rec.1[i]), rec.1[i].owner, r),
        is_host_cache_copy(rec.1[i].work) ==> kept_said(s, rec, i, sl, c, r),
        !is_host_cache_copy(rec.1[i].work) ==> kept_same(sl, c),
    ensures
        kept_said(s, rec, i, sl, c, r),
{
    if !is_host_cache_copy(rec.1[i].work) {
        assert(sl.0.len() <= s.0.devices().len()) by {
            reveal(slots_fit);
        }
        assert forall|d: int, j: int|
            0 <= d < sl.1.len() && 0 <= j < sl.1[d].kept@.len() implies sl.0[d].kept@.contains(
            #[trigger] sl.1[d].kept@[j],
        ) by {
            assert(sl.1[d].kept@ == sl.0[d].kept@);
            assert(sl.0[d].kept@[j] == sl.1[d].kept@[j]);
        }
        lemma_logs_grew(s.0, s.1, occurrence(rec.0, rec.1[i]), rec.1[i].owner);
        lemma_kept_good_kept(s, sl, record_start(rec.0));
        reveal(kept_said);
    }
}

/// The top kept slot of device `d`, out of `kept_good`, with its evidence before a later occurrence
/// `at`.
proof fn lemma_kept_top<B: Backend>(
    s: Sides<B>,
    sl: Seq<TransferSlots<B>>,
    d: int,
    e: EventRef,
    at: EventRef,
)
    requires
        kept_good(s, sl, e) && (e == at || ref_lt(e, at)),
        0 <= d < sl.len() && sl[d].kept@.len() > 0,
    ensures
        ({
            let (x, h) = (sl[d].kept@.last(), s.devices()[d].view());
            let v = B::slot(&x.slot);
            &&& v.device == h.device && v.on == (s.sid(), h.device, h.number) && h.hosts.contains(
                v.range.device(),
            ) && !v.one_copy
            &&& x.filled@ matches Some(c) ==> c.done().sid() == s.sid()
            &&& x.sent@ matches Some(c) ==> c.done().sid() == s.sid()
            &&& tokens_before_event(kept_sets(x), at) && sets_named(s, kept_sets(x))
        }),
{
    reveal(kept_good);
    reveal(kept_one);
    let x = sl[d].kept@[sl[d].kept@.len() - 1];
    assert(kept_one(s, d, x, e));
    let (f, g) = (last_sets::<B>(x.filled@), last_sets::<B>(x.sent@));
    lemma_known_before_later(f, e, at);
    lemma_known_before_later(g, e, at);
    lemma_known_before_add(f, g, at);
    lemma_sets_named_add(s, f, g);
}

/// **What the call of a copy into a kept slot or out of one did gives all that it promises**:
/// device `id.1`'s slots are `x` after it, whose staging slots and outboxes are as they were.
proof fn lemma_kept_arm<B: Backend, K: HostKernel<B>>(
    s: (Sides<B>, Sides<B>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    id: (int, usize),
    sl0: Seq<TransferSlots<B>>,
    x: TransferSlots<B>,
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    r: Result<(), InvocationRefused>,
)
    requires
        device_pre(s.0, (rec.0, rec.2), id.0, id.1, sl0, c.0),
        kept_good(s.0, sl0, record_start(rec.0)),
        is_host_cache_copy(rec.2[id.0].work),
        device_call(s.0, s.1, id.1, occurrence(rec.0, rec.2[id.0]), r is Ok),
        r matches Err(InvocationRefused::NothingQueued(_)) ==> id.0 == 0 && logs_kept(s.0, s.1),
        x.stage@ == sl0[id.1 as int].stage@ && x.reads@ == sl0[id.1 as int].reads@,
        x.kept@ == sl0[id.1 as int].kept@ || (sl0[id.1 as int].kept@.len() > 0 && x.kept@
            == sl0[id.1 as int].kept@.drop_last()) || kept_put_back(
            sl0[id.1 as int].kept@,
            x.kept@,
        ),
        c.1.out.seen == c.0.out.seen && c.1.out.placed == c.0.out.placed && c.1.out.lasts@
            == c.0.out.lasts@,
        c.1.out.uploads@ == c.0.out.uploads@ && c.1.out.reads@ == c.0.out.reads@
            && c.1.out.ticket_events@ == c.0.out.ticket_events@,
        c.1.out.held@ == c.0.out.held@.push(
            (
                Seq::<ISet<Know>>::empty(),
                entry_sets::<B>(c.0.out.seen@, rec.2[id.0].work, sl0[id.1 as int]),
            ),
        ),
        c.1.out.left@ == c.0.out.left@.push(entry_left::<B>(rec.2[id.0].work, sl0[id.1 as int])),
        run_log(s.1.devices()[id.1 as int].view()) != run_log(s.0.devices()[id.1 as int].view())
            ==> ({
            let e = run_log(s.1.devices()[id.1 as int].view()).last();
            let v = B::slot(&sl0[id.1 as int].kept@.last().slot);
            &&& sl0[id.1 as int].kept@.len() > 0 && v.range == kept_range(rec.2[id.0].work)
            &&& events::op_entry(
                e,
                copies_queue(s.0.uses_copy_stream()),
                occurrence(rec.0, rec.2[id.0]),
                s.0.sid(),
                entry_sets::<B>(c.0.out.seen@, rec.2[id.0].work, sl0[id.1 as int]),
            )
            &&& rec.2[id.0].work matches Doing::Keep { src, dst } ==> e->Op_staged is None
                && e->Op_sent == seq![copy_sent(B::copy_code(), seq![(src, dst)])]
            &&& rec.2[id.0].work matches Doing::RestoreCopy { src, dst } ==> e->Op_staged == Some(
                staged_mem(dst, v.bytes),
            ) && e->Op_sent == seq![copy_sent(B::copy_code(), seq![(src, dst)])]
        }),
        r is Ok ==> sl0[id.1 as int].kept@.len() > 0 && x.kept@
            == sl0[id.1 as int].kept@.drop_last() && ({
            let (t, h, w) = (
                c.1.out.kept@.last(),
                s.0.devices()[id.1 as int].view(),
                rec.2[id.0].work,
            );
            &&& c.1.out.kept@ == c.0.out.kept@.push(t) && c.1.out.kept_events@
                == c.0.out.kept_events@.push(id.0 as nat) && t.0 == id.1
            &&& c.1.out.host_cache_evidence@ == c.0.out.host_cache_evidence@.push(
                c.1.out.host_cache_evidence@.last(),
            ) && c.1.out.host_cache_evidence@.last()@ == (
                sl0[id.1 as int].kept@.last().filled@,
                sl0[id.1 as int].kept@.last().sent@,
            )
            &&& tokens(&t.1) == entry_tokens(
                s.0.sid(),
                h.device,
                s.1.devices()[id.1 as int].view().log.last(),
            ) && B::ticket_on(&t.1) == (s.0.sid(), h.device, h.number)
            &&& B::ticket_slot(&t.1) matches Some(v) && v.range == kept_range(w) && v.device
                == h.device && v.on == (s.0.sid(), h.device, h.number) && h.hosts.contains(
                v.range.device(),
            ) && (w is Keep ==> v.holds == Some(occurrence(rec.0, rec.2[id.0]))) && (
            w is RestoreCopy ==> v == B::slot(&sl0[id.1 as int].kept@.last().slot)) && v.device
                == B::slot(&sl0[id.1 as int].kept@.last().slot).device && v.on == B::slot(
                &sl0[id.1 as int].kept@.last().slot,
            ).on && !v.one_copy
        }),
    ensures
        device_post(s, (rec.0, rec.2), id.0, id.1, (sl0, sl0.update(id.1 as int, x)), c, r),
        device_event_carried::<B, K>(s, rec, id, sl0, c),
        device_tickets::<B>(s, (rec.0, rec.2), (id.0, id.1, false), sl0, c, r),
        r is Ok ==> slots_step::<B>(sl0, sl0.update(id.1 as int, x), rec.2[id.0]),
        kept_said(s, (rec.0, rec.2), id.0, (sl0, sl0.update(id.1 as int, x)), c, r),
{
    let (i, d) = id;
    let (w, at) = (rec.2[i], occurrence(rec.0, rec.2[i]));
    let h = (Seq::<ISet<Know>>::empty(), entry_sets::<B>(c.0.out.seen@, w.work, sl0[d as int]));
    let sl1 = sl0.update(d as int, x);
    lemma_device_pre(s.0, (rec.0, rec.2), i, d, sl0, c.0);
    lemma_device_call_says(s.0, s.1, d, at, r is Ok);
    c.0.out.left@.lemma_push(entry_left::<B>(w.work, sl0[d as int]));
    if run_log(s.1.devices()[d as int].view()) != run_log(s.0.devices()[d as int].view()) {
        events::lemma_device_says::<B, K>(
            rec,
            i,
            (s.0.sid(), s.0.devices()[d as int].view().device, s.0.uses_copy_stream()),
            run_log(s.1.devices()[d as int].view()).last(),
            h,
            c.1.out.left@,
            arbitrary(),
        );
    }
    if r is Ok {
        lemma_call_log(s.0, s.1, d, at);
        lemma_slots_step_at::<B>(sl0, d as int, x, w);
    }
    assert(device_tickets::<B>(s, (rec.0, rec.2), (i, d, false), sl0, c, r)) by {
        reveal(device_tickets);
    }
    lemma_device_post::<B, K>(s, rec, id, sl0, x, c, r);
    let e0 = record_start(rec.0);
    lemma_logs_grew(s.0, s.1, at, LogOwner::Device(d));
    assert(kept_good(s.1, sl1, e0)) by {
        reveal(kept_good);
        assert forall|d2: int, j: int|
            0 <= d2 < sl1.len() && 0 <= j < sl1[d2].kept@.len() implies kept_one(
            s.1,
            d2,
            #[trigger] sl1[d2].kept@[j],
            e0,
        ) by {
            let x0 = sl0[d2].kept@[j];
            assert(kept_one(s.0, d2, x0, e0));
            reveal(kept_one);
            reveal(same_handle);
            assert(same_handle(s.0.devices()[d2].view(), s.1.devices()[d2].view()));
            lemma_sets_named_grow(s.0, s.1, last_sets::<B>(x0.filled@));
            lemma_sets_named_grow(s.0, s.1, last_sets::<B>(x0.sent@));
            assert(sl1[d2].kept@[j].filled == x0.filled && sl1[d2].kept@[j].sent == x0.sent
                && B::slot(&sl1[d2].kept@[j].slot) == B::slot(&x0.slot));
        }
    }
    reveal(kept_said);
    assert forall|e: int| 0 <= e < sl0.len() implies r is Ok ==> kept_step(
        sl0[e],
        #[trigger] sl1[e],
        w,
        e,
    ) by {
        if e != d {
            assert(sl1[e] == sl0[e]);
        }
    }
}

/// The top slot came back from a refused call: the same slots, by what they are and by their
/// evidence.
closed spec fn kept_put_back<B: Backend>(
    a: Seq<TrackedHostCacheSlot<B>>,
    b: Seq<TrackedHostCacheSlot<B>>,
) -> bool {
    &&& b.len() == a.len()
    &&& forall|j: int|
        0 <= j < b.len() ==> B::slot(&(#[trigger] b[j]).slot) == B::slot(&a[j].slot) && b[j].filled
            == a[j].filled && b[j].sent == a[j].sent
}

/// What the call of a copy into a kept slot or out of one reads of `device_pre`; the rest speaks of
/// the other slots.
proof fn lemma_kept_pre<B: Backend>(
    s: Sides<B>,
    rec: (nat, Seq<EventWork>),
    i: int,
    d: usize,
    sl: Seq<TransferSlots<B>>,
    c: SubmissionProgress<B>,
)
    requires
        device_pre(s, rec, i, d, sl, c),
    ensures
        s.inv() && s.live() && 0 <= i < rec.1.len() && rec.1[i].owner == LogOwner::Device(d) && !(
        rec.1[i].work is Host),
        s.next_on_device(d as int, occurrence(rec.0, rec.1[i])) && s.carry_ok(
            &c,
            occurrence(rec.0, rec.1[i]),
        ),
        d < s.devices().len() && sl.len() == s.devices().len(),
        s.devices()[d as int].view().hosts.contains(s.devices()[d as int].view().host),
        rec.1[i].work matches Doing::Keep { src, dst } ==> src.device()
            == s.devices()[d as int].view().device && dst.len() == src.len(),
        rec.1[i].work matches Doing::RestoreCopy { src, dst } ==> dst.device()
            == s.devices()[d as int].view().device && dst.len() == src.len(),
{
    lemma_device_pre(s, rec, i, d, sl, c);
    events::lemma_kept_work_fits(rec.1[i].work, d, s, sl);
}

/// The call may wait for what it holds: the end seen last and both pieces of its slot's evidence.
proof fn lemma_kept_waits<B: Backend>(
    s: Sides<B>,
    of: (Option<SeenEnd>, TrackedHostCacheSlot<B>),
    ts: Seq<&B::Ticket>,
    held: Seq<&Done>,
    at: EventRef,
)
    requires
        ts.len() == 0 && dones_of_session(held, s.sid()) && done_sets(held) == seen_sets(of.0)
            + kept_sets(of.1),
        tokens_before_event(seen_sets(of.0), at) && sets_named(s, seen_sets(of.0)),
        tokens_before_event(kept_sets(of.1), at) && sets_named(s, kept_sets(of.1)),
    ensures
        waits_in(ts, held, s.sid()),
        tokens_before_event(ticket_sets(ts), at) && tokens_before_event(done_sets(held), at),
        ticket_sets(ts) == Seq::<ISet<Know>>::empty(),
        known_named(s.logs(), s.sid(), known_of(ticket_sets(ts), done_sets(held))),
        tickets_in(known_of(ticket_sets(ts), done_sets(held)), s.dev_ids()),
        known_named(s.logs(), s.sid(), held_known(Seq::empty(), held)),
{
    lemma_known_before_add(seen_sets(of.0), kept_sets(of.1), at);
    lemma_sets_named_add(s, seen_sets(of.0), kept_sets(of.1));
    lemma_waits_ok(s, ts, held, at);
}

impl<B: Backend> Sides<B> {
    /// Device event `i.0` on device `i.1`, a copy between the GPU's range `w.0` and the device's
    /// top kept slot, which must be the range `w.1`: out of the slot when `back`, else into it. The
    /// call holds the latest host unit's `Done`, or the end that the record was given, and both
    /// pieces of the slot's evidence.
    #[allow(clippy::extra_unused_type_parameters, reason = "K names the host kernel only in the ghost promise (device_event_carried); the plain build erases it")]
    #[allow(clippy::ptr_arg, reason = "every arm takes the slots as the record's Vec, whose view its ghost frame speaks of")]
    pub(super) fn kept_arm<K: HostKernel<B>>(
        &mut self,
        rec: &InvocationToSubmit,
        i: (usize, usize),
        w: (&DevRange, &DevRange),
        back: bool,
        slots: &mut Vec<TransferSlots<B>>,
        c: &mut SubmissionProgress<B>,
    ) -> (r: Result<(), InvocationRefused>)
        requires
            device_pre(
                *old(self),
                (rec.k as nat, rec.events@),
                i.0 as int,
                i.1,
                old(slots)@,
                *old(c),
            ),
            kept_good(*old(self), old(slots)@, record_start(rec.k as nat)),
            rec.events@[i.0 as int].work == if back {
                Doing::RestoreCopy { src: *w.1, dst: *w.0 }
            } else {
                Doing::Keep { src: *w.0, dst: *w.1 }
            },
        ensures
            device_post(
                (*old(self), *final(self)),
                (rec.k as nat, rec.events@),
                i.0 as int,
                i.1,
                (old(slots)@, final(slots)@),
                (*old(c), *final(c)),
                r,
            ),
            device_event_carried::<B, K>(
                (*old(self), *final(self)),
                (rec.k as nat, rec.frame, rec.events@),
                (i.0 as int, i.1),
                old(slots)@,
                (*old(c), *final(c)),
            ),
            device_tickets::<B>(
                (*old(self), *final(self)),
                (rec.k as nat, rec.events@),
                (i.0 as int, i.1, false),
                old(slots)@,
                (*old(c), *final(c)),
                r,
            ),
            r is Ok ==> slots_step::<B>(old(slots)@, final(slots)@, rec.events@[i.0 as int]),
            kept_said(
                (*old(self), *final(self)),
                (rec.k as nat, rec.events@),
                i.0 as int,
                (old(slots)@, final(slots)@),
                (*old(c), *final(c)),
                r,
            ),
    {
        let (i, d) = i;
        let at: Ghost<EventRef> = Ghost(occurrence(rec.k as nat, rec.events@[i as int]));
        let ghost (s0, sl0, c0) = (*self, slots@, *c);
        let ghost sid = self.sid();
        let ghost work = rec.events@[i as int].work;
        let ghost h = (
            Seq::<ISet<Know>>::empty(),
            entry_sets::<B>(c.out.seen@, work, sl0[d as int]),
        );
        let ghost left = entry_left::<B>(work, sl0[d as int]);
        proof {
            lemma_kept_pre(s0, (rec.k as nat, rec.events@), i as int, d, sl0, c0);
        }
        c.out.held = Ghost(c.out.held@.push(h));
        c.out.left = Ghost(c.out.left@.push(left));
        let ghost dev = s0.devices()[d as int].view().device;
        let ghost ks = sl0[d as int].kept@;
        proof {
            if ks.len() > 0 {
                lemma_kept_top(s0, sl0, d as int, record_start(rec.k as nat), at@);
            }
        }
        let sl = &mut slots[d];
        let r = match sl.kept.pop() {
            None => {
                proof {
                    lemma_device_call_none(s0, d, at@);
                    lemma_logs_kept_refl(s0);
                }
                Err(no_slot(i))
            },
            Some(x) => if !B::slot_range(&x.slot).same(w.1) {
                sl.kept.push(x);
                proof {
                    lemma_device_call_none(s0, d, at@);
                    lemma_logs_kept_refl(s0);
                }
                Err(InvocationRefused::WrongSlot(i))
            } else {
                let (slot, filled, sent) = (x.slot, x.filled, x.sent);
                let tracked mut held: Seq<&Done> = Seq::tracked_empty();
                proof {
                    held =
                    kept_sets_held::<B>(c.out.seen.borrow(), filled.borrow(), sent.borrow(), sid);
                }
                let none: Vec<&B::Ticket> = Vec::new();
                let waits: Waits<B> = Waits {
                    device: none.as_slice(),
                    host: Tracked(held),
                    sid: Ghost(self.sid()),
                };
                proof {
                    assert(kept_sets(ks.last()) == last_sets::<B>(filled@) + last_sets::<B>(sent@));
                    lemma_kept_waits(s0, (c0.out.seen@, ks.last()), waits.device@, held, at@);
                }
                let on = self.read_copies_queue();
                let r = if back {
                    self.upload(on, d, at, slot, w.0, waits)
                } else {
                    self.submit_readback(on, d, at, w.0, slot, waits)
                };
                proof {
                    lemma_device_call(s0, *self, d, at@, r is Ok);
                    if run_log(self.devices()[d as int].view()) != run_log(
                        s0.devices()[d as int].view(),
                    ) {
                        lemma_grew_op(s0, *self, d, at@, r is Ok);
                    }
                }
                match r {
                    Ok(t) => {
                        c.out.kept.push((d, t));
                        c.out.host_cache_evidence.push(Tracked((filled.get(), sent.get())));
                        c.out.kept_events = Ghost(c.out.kept_events@.push(i as nat));
                        Ok(())
                    },
                    Err((f, slot)) => {
                        if let Some(slot) = slot {
                            sl.kept.push(TrackedHostCacheSlot { slot, filled, sent });
                        }
                        let e = record_error(f, d, i);
                        proof {
                            if e is NothingQueued {
                                assert(logs_kept(s0, *self));
                            }
                        }
                        Err(e)
                    },
                }
            },
        };
        let ghost sl1 = slots@[d as int];
        proof {
            assert(slots@ =~= sl0.update(d as int, sl1));
            assert(sl1.stage@ == sl0[d as int].stage@ && sl1.reads@ == sl0[d as int].reads@);
            lemma_kept_arm::<B, K>(
                (s0, *self),
                (rec.k as nat, rec.frame, rec.events@),
                (i as int, d),
                sl0,
                sl1,
                (c0, *c),
                r,
            );
        }
        r
    }
}

// ---------------------------------------------------------------- Over the loop
/// Events that copy into no kept slot and out of none change neither count nor list.
proof fn lemma_none_taken(ws: Seq<EventWork>, d: usize, lo: int, hi: int)
    requires
        0 <= lo <= hi <= ws.len(),
        forall|e: int| lo <= e < hi ==> !is_host_cache_copy((#[trigger] ws[e]).work),
    ensures
        host_cache_copies_before(ws, d, hi) == host_cache_copies_before(ws, d, lo),
        kept_events(ws, hi) == kept_events(ws, lo),
    decreases hi - lo,
{
    if lo < hi {
        lemma_none_taken(ws, d, lo, hi - 1);
        assert(!is_host_cache_copy(ws[hi - 1].work));
    }
}

/// `kept_events` lists every copy into a kept slot or out of one among the first `n` events, and
/// nothing else.
pub(super) proof fn lemma_kept_listed(ws: Seq<EventWork>, n: int, i: int)
    requires
        0 <= n <= ws.len(),
    ensures
        0 <= i < n && is_host_cache_copy(ws[i].work) ==> exists|j: int|
            0 <= j < kept_events(ws, n).len() && #[trigger] kept_events(ws, n)[j] == i,
        forall|j: int|
            0 <= j < kept_events(ws, n).len() ==> (#[trigger] kept_events(ws, n)[j]) < n
                && is_host_cache_copy(ws[kept_events(ws, n)[j] as int].work),
    decreases n,
{
    if n > 0 {
        lemma_kept_listed(ws, n - 1, i);
        let (a, b) = (kept_events(ws, n - 1), kept_events(ws, n));
        if 0 <= i < n - 1 && is_host_cache_copy(ws[i].work) {
            let j = choose|j: int| 0 <= j < a.len() && #[trigger] a[j] == i;
            assert(b[j] == i);
        } else if i == n - 1 && is_host_cache_copy(ws[i].work) {
            assert(b[b.len() - 1] == i);
        }
        assert forall|j: int| 0 <= j < b.len() implies (#[trigger] b[j]) < n && is_host_cache_copy(
            ws[b[j] as int].work,
        ) by {
            if j < a.len() {
                assert(b[j] == a[j]);
            }
        }
    }
}

/// The logs of `s.0` are prefixes of those of `s.1`, and the devices and hosts are the same.
pub(super) open spec fn logs_stand<B: Backend>(s: (Sides<B>, Sides<B>)) -> bool {
    same_owners(s.0, s.1) && forall|r: LogOwner|
        owner_in(s.0, r) ==> log_of(s.0, r).is_prefix_of(#[trigger] log_of(s.1, r))
}

/// Each place of `p` is one in the log of its event's device or host.
pub(super) open spec fn places_stand<B: Backend>(
    s: Sides<B>,
    ws: Seq<EventWork>,
    p: Seq<(LogOwner, nat)>,
) -> bool {
    p.len() <= ws.len() && forall|j: int|
        0 <= j < p.len() ==> owner_in(s, (#[trigger] p[j]).0) && p[j].0 == ws[j].owner && p[j].1
            < log_of(s, p[j].0).len()
}

/// A ticket stays its event's as the logs and the places grow.
proof fn lemma_kept_ticket_grew<B: Backend>(
    s: (Sides<B>, Sides<B>),
    k: nat,
    sl: Seq<TransferSlots<B>>,
    ws: Seq<EventWork>,
    p: (Seq<(LogOwner, nat)>, Seq<(LogOwner, nat)>),
    tw: ((usize, B::Ticket), HostCacheSlotEvidence<B>),
    i: int,
)
    requires
        kept_ticket(s.0, k, sl, ws, p.0, tw, i),
        logs_stand(s) && places_stand(s.0, ws, p.0),
        p.0.is_prefix_of(p.1),
    ensures
        kept_ticket(s.1, k, sl, ws, p.1, tw, i),
{
    let t = tw.0;
    reveal(same_handle);
    assert(same_handle(s.0.devices()[t.0 as int].view(), s.1.devices()[t.0 as int].view()));
    assert(p.1[i] == p.0[i]);
    let r = p.0[i].0;
    assert(owner_in(s.0, r));
    assert(log_of(s.1, r)[p.0[i].1 as int] == log_of(s.0, r)[p.0[i].1 as int]);
}

/// `kept_held` stays when events are added that copy into no kept slot and out of none.
pub(super) proof fn lemma_kept_held_over<B: Backend>(
    sl: Seq<TransferSlots<B>>,
    ws: Seq<EventWork>,
    a: (Seq<HeldSets>, SlotBytesLeft),
    b: (Seq<HeldSets>, SlotBytesLeft),
)
    requires
        kept_held(sl, ws, a.0, a.1),
        a.0.is_prefix_of(b.0) && a.1.len() <= b.1.len(),
        forall|i: int| 0 <= i < a.0.len() ==> #[trigger] b.1.get(i) == a.1.get(i),
        forall|e: int|
            a.0.len() <= e < b.0.len() && e < ws.len() ==> !is_host_cache_copy(
                (#[trigger] ws[e]).work,
            ),
    ensures
        kept_held(sl, ws, b.0, b.1),
{
    reveal(kept_held);
    assert forall|i: int|
        0 <= i < b.0.len() && i < ws.len() && is_host_cache_copy((#[trigger] ws[i]).work) implies i
        < b.1.len() && kept_used(sl, ws, i, b.0[i], b.1) by {
        assert(i < a.0.len());
        assert(b.0[i] == a.0[i]);
        assert(kept_used(sl, ws, i, a.0[i], a.1));
    }
}

/// **Events that touch no kept slot** (a slice of launches, or one event) keep `kept_so_far`. `p`,
/// `o` and `n` are the places, the record's tickets and the number of its events, each before them
/// and after.
pub(super) proof fn lemma_kept_over<B: Backend>(
    s: (Sides<B>, Sides<B>),
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    rec: (nat, Seq<EventWork>),
    p: (Seq<(LogOwner, nat)>, Seq<(LogOwner, nat)>),
    o: (InvocationTickets<B>, InvocationTickets<B>),
    n: (int, int),
)
    requires
        kept_so_far(s.0, (sl.0, sl.1), rec, p.0, o.0, n.0),
        logs_stand(s) && places_stand(s.0, rec.1, p.0) && p.0.is_prefix_of(p.1),
        0 <= n.0 <= n.1 <= rec.1.len() && o.0.held@.len() == n.0 && o.1.held@.len() == n.1,
        forall|e: int| n.0 <= e < n.1 ==> !is_host_cache_copy((#[trigger] rec.1[e]).work),
        sl.2.len() == sl.1.len() && forall|d: int|
            0 <= d < sl.1.len() ==> (#[trigger] sl.2[d]).kept@ == sl.1[d].kept@,
        o.1.kept@ == o.0.kept@ && o.1.host_cache_evidence@ == o.0.host_cache_evidence@
            && o.1.kept_events@ == o.0.kept_events@,
        o.0.held@.is_prefix_of(o.1.held@) && o.0.left@.len() <= o.1.left@.len(),
        forall|i: int| 0 <= i < n.0 ==> #[trigger] o.1.left@.get(i) == o.0.left@.get(i),
    ensures
        kept_so_far(s.1, (sl.0, sl.2), rec, p.1, o.1, n.1),
{
    reveal(kept_so_far);
    let ats = o.0.kept_events@;
    lemma_kept_held_over(sl.0, rec.1, (o.0.held@, o.0.left@), (o.1.held@, o.1.left@));
    lemma_none_taken(rec.1, 0, n.0, n.1);
    assert forall|d: usize|
        #![trigger sl.2[d as int]]
        d < sl.0.len() implies sl.2[d as int].kept@.len() + host_cache_copies_before(rec.1, d, n.1)
        == sl.0[d as int].kept@.len() && sl.2[d as int].kept@.is_prefix_of(
        sl.0[d as int].kept@,
    ) by {
        lemma_none_taken(rec.1, d, n.0, n.1);
        assert(sl.2[d as int].kept@ == sl.1[d as int].kept@);
    }
    assert forall|j: int| 0 <= j < o.1.kept@.len() implies kept_ticket(
        s.1,
        rec.0,
        sl.0,
        rec.1,
        p.1,
        (#[trigger] o.1.kept@[j], o.1.host_cache_evidence@[j]),
        ats[j] as int,
    ) by {
        lemma_kept_ticket_grew(
            s,
            rec.0,
            sl.0,
            rec.1,
            p,
            (o.0.kept@[j], o.0.host_cache_evidence@[j]),
            ats[j] as int,
        );
    }
}

/// Copy `i` used the given slot that the copies before it left on top, and its call held both
/// pieces of that slot's evidence.
proof fn lemma_used_top<B: Backend>(
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    ws: Seq<EventWork>,
    i: int,
    seen: Option<SeenEnd>,
    h: HeldSets,
    left: SlotBytesLeft,
)
    requires
        0 <= i < ws.len() && is_host_cache_copy(ws[i].work) && took_top(sl, ws, i),
        h.1 == entry_sets::<B>(seen, ws[i].work, sl.1[ws[i].owner->Device_0 as int]),
        left.get(i) == entry_left::<B>(ws[i].work, sl.1[ws[i].owner->Device_0 as int]),
    ensures
        kept_used(sl.0, ws, i, h, left),
{
    let d = ws[i].owner->Device_0 as int;
    let (ks, k0) = (sl.1[d].kept@, sl.0[d].kept@);
    let x = host_cache_slot_of_event(sl.0, ws, i);
    assert(x == ks.last()) by {
        assert(ks[ks.len() - 1] == k0[ks.len() - 1]);
    }
    let (s0, f, g) = (seen_sets(seen), last_sets::<B>(x.filled@), last_sets::<B>(x.sent@));
    let hs = s0 + (f + g);
    assert(h.1 == hs);
    if x.filled@ is Some {
        assert(hs[s0.len() as int] == f[0]);
    }
    if x.sent@ is Some {
        assert(hs[(s0.len() + f.len()) as int] == g[0]);
    }
}

/// Before event `i`, a copy into a kept slot or out of one on device `d`, the kept slots left are
/// the lower ones of those given, and the top one is at the event's range.
pub(super) open spec fn took_top<B: Backend>(
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    ws: Seq<EventWork>,
    i: int,
) -> bool {
    &&& ws[i].owner matches LogOwner::Device(d) && d < sl.0.len() && sl.1.len() == sl.0.len()
        && sl.1[d as int].kept@.len() > 0
    &&& sl.1[ws[i].owner->Device_0 as int].kept@.len() + host_cache_copies_before(
        ws,
        ws[i].owner->Device_0,
        i,
    ) == sl.0[ws[i].owner->Device_0 as int].kept@.len()
    &&& sl.1[ws[i].owner->Device_0 as int].kept@.is_prefix_of(
        sl.0[ws[i].owner->Device_0 as int].kept@,
    )
    &&& B::slot(&sl.1[ws[i].owner->Device_0 as int].kept@.last().slot).range == kept_range(
        ws[i].work,
    )
}

/// **The held sets after one more copy into a kept slot or out of one**: it used the given slot
/// that the copies before it left on top, and held both pieces of its evidence.
pub(super) proof fn lemma_kept_held_step<B: Backend>(
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    ws: Seq<EventWork>,
    i: int,
    seen: Option<SeenEnd>,
    a: (Seq<HeldSets>, SlotBytesLeft),
    b: (Seq<HeldSets>, SlotBytesLeft),
)
    requires
        kept_held(sl.0, ws, a.0, a.1),
        0 <= i < ws.len() && a.0.len() == i && a.1.len() == i && is_host_cache_copy(ws[i].work)
            && took_top(sl, ws, i),
        b.0 == a.0.push(
            (
                Seq::<ISet<Know>>::empty(),
                entry_sets::<B>(seen, ws[i].work, sl.1[ws[i].owner->Device_0 as int]),
            ),
        ),
        b.1 == a.1.push(entry_left::<B>(ws[i].work, sl.1[ws[i].owner->Device_0 as int])),
    ensures
        kept_held(sl.0, ws, b.0, b.1),
{
    a.1.lemma_push(entry_left::<B>(ws[i].work, sl.1[ws[i].owner->Device_0 as int]));
    lemma_used_top(sl, ws, i, seen, b.0[i], b.1);
    assert(kept_used(sl.0, ws, i, b.0[i], b.1));
    reveal(kept_held);
    assert forall|i2: int|
        0 <= i2 < b.0.len() && i2 < ws.len() && is_host_cache_copy(
            (#[trigger] ws[i2]).work,
        ) implies i2 < b.1.len() && kept_used(sl.0, ws, i2, b.0[i2], b.1) by {
        if i2 < i {
            assert(b.0[i2] == a.0[i2]);
            assert(kept_used(sl.0, ws, i2, a.0[i2], a.1));
        }
    }
}

/// `kept_so_far` does not read the places field of the tickets.
pub(super) proof fn lemma_kept_placed<B: Backend>(
    s: Sides<B>,
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    rec: (nat, Seq<EventWork>),
    placed: Seq<(LogOwner, nat)>,
    out: (InvocationTickets<B>, InvocationTickets<B>),
    i: int,
)
    requires
        kept_so_far(s, sl, rec, placed, out.0, i),
        out.1.held == out.0.held && out.1.left == out.0.left && out.1.kept == out.0.kept
            && out.1.host_cache_evidence == out.0.host_cache_evidence && out.1.kept_events
            == out.0.kept_events,
    ensures
        kept_so_far(s, sl, rec, placed, out.1, i),
{
    reveal(kept_so_far);
}

/// What `kept_so_far` says of the held sets.
pub(super) proof fn lemma_kept_held_is<B: Backend>(
    s: Sides<B>,
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    rec: (nat, Seq<EventWork>),
    placed: Seq<(LogOwner, nat)>,
    out: InvocationTickets<B>,
    i: int,
)
    requires
        kept_so_far(s, sl, rec, placed, out, i),
    ensures
        kept_held(sl.0, rec.1, out.held@, out.left@),
{
    reveal(kept_so_far);
}

/// What `kept_so_far` says of the slots and the held sets: the kept slots left are the lower ones
/// of those given, and `kept_held` holds.
pub(super) proof fn lemma_kept_slot_terms<B: Backend>(
    s: Sides<B>,
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    rec: (nat, Seq<EventWork>),
    placed: Seq<(LogOwner, nat)>,
    out: InvocationTickets<B>,
    i: int,
)
    requires
        kept_so_far(s, sl, rec, placed, out, i),
        sl.0.len() <= usize::MAX,
    ensures
        kept_below(sl),
        kept_held(sl.0, rec.1, out.held@, out.left@),
        out.kept_events@ == kept_events(rec.1, i),
{
    reveal(kept_so_far);
    assert forall|d: int| 0 <= d < sl.1.len() implies (#[trigger] sl.1[d]).kept@.is_prefix_of(
        sl.0[d].kept@,
    ) by {
        assert(sl.1[(d as usize) as int].kept@.is_prefix_of(sl.0[d].kept@));
    }
}

/// The kept slots of `sl.1` are the lower ones of `sl.0`'s, device by device.
pub(super) open spec fn kept_below<B: Backend>(
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
) -> bool {
    sl.1.len() == sl.0.len() && forall|d: int|
        0 <= d < sl.1.len() ==> (#[trigger] sl.1[d]).kept@.is_prefix_of(sl.0[d].kept@)
}

/// **One event of the loop** keeps `kept_so_far`, from what the event promised (`kept_said`) and
/// the held sets and bytes it added.
pub(super) proof fn lemma_kept_step<B: Backend>(
    s: (Sides<B>, Sides<B>),
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    rec: (nat, Seq<EventWork>),
    p: Seq<(LogOwner, nat)>,
    c: (SubmissionProgress<B>, SubmissionProgress<B>),
    hb: (HeldSets, Seq<u8>),
    r: Result<(), InvocationRefused>,
)
    requires
        r is Ok && p.len() < rec.1.len(),
        kept_so_far(s.0, (sl.0, sl.1), rec, p, c.0.out, p.len() as int),
        kept_said(s, rec, p.len() as int, (sl.1, sl.2), c, r),
        logs_stand(s) && places_stand(s.0, rec.1, p) && owner_in(s.0, rec.1[p.len() as int].owner),
        log_of(s.1, rec.1[p.len() as int].owner) == log_of(s.0, rec.1[p.len() as int].owner).push(
            log_of(s.1, rec.1[p.len() as int].owner).last(),
        ),
        c.0.out.held@.len() == p.len() && c.0.out.left@.len() == p.len(),
        c.1.out.held@ == c.0.out.held@.push(hb.0) && c.1.out.left@ == c.0.out.left@.push(hb.1),
        is_host_cache_copy(rec.1[p.len() as int].work) ==> (
        rec.1[p.len() as int].owner matches LogOwner::Device(d) && d < sl.0.len() && hb.0 == (
            Seq::<ISet<Know>>::empty(),
            entry_sets::<B>(c.0.out.seen@, rec.1[p.len() as int].work, sl.1[d as int]),
        ) && hb.1 == entry_left::<B>(rec.1[p.len() as int].work, sl.1[d as int])),
    ensures
        kept_so_far(
            s.1,
            (sl.0, sl.2),
            rec,
            p.push((rec.1[p.len() as int].owner, log_of(s.0, rec.1[p.len() as int].owner).len())),
            c.1.out,
            p.len() as int + 1,
        ),
{
    let (k, ws, i) = (rec.0, rec.1, p.len() as int);
    let w = ws[i];
    let p1 = p.push((w.owner, log_of(s.0, w.owner).len()));
    let (o0, o1) = (c.0.out, c.1.out);
    o0.left@.lemma_push(hb.1);
    assert(p1.subrange(0, i) =~= p);
    assert(o1.held@.subrange(0, i) =~= o0.held@);
    reveal(kept_said);
    if !is_host_cache_copy(w.work) {
        assert forall|d: int| 0 <= d < sl.1.len() implies (#[trigger] sl.2[d]).kept@
            == sl.1[d].kept@ by {
            assert(kept_step(sl.1[d], sl.2[d], w, d));
        }
        lemma_kept_over(s, sl, rec, (p, p1), (o0, o1), (i, i + 1));
    } else {
        reveal(kept_so_far);
        reveal(same_handle);
        let d = w.owner->Device_0;
        let (ats, t) = (o0.kept_events@, o1.kept@.last());
        assert(kept_step(sl.1[d as int], sl.2[d as int], w, d as int));
        assert(sl.1[d as int].kept@.len() + host_cache_copies_before(ws, d, i)
            == sl.0[d as int].kept@.len());
        lemma_kept_held_step(
            (sl.0, sl.1),
            ws,
            i,
            o0.seen@,
            (o0.held@, o0.left@),
            (o1.held@, o1.left@),
        );
        assert(host_cache_slot_of_event(sl.0, ws, i) == sl.1[d as int].kept@.last()) by {
            let ks = sl.1[d as int].kept@;
            assert(ks[ks.len() - 1] == sl.0[d as int].kept@[ks.len() - 1]);
        }
        assert(same_handle(s.0.devices()[d as int].view(), s.1.devices()[d as int].view()));
        assert(run_log(s.1.devices()[d as int].view()) == log_of(s.1, w.owner));
        assert(kept_ticket(s.1, k, sl.0, ws, p1, (t, o1.host_cache_evidence@.last()), i));
        assert forall|j: int| 0 <= j < o1.kept@.len() implies kept_ticket(
            s.1,
            k,
            sl.0,
            ws,
            p1,
            (#[trigger] o1.kept@[j], o1.host_cache_evidence@[j]),
            o1.kept_events@[j] as int,
        ) by {
            if j < o0.kept@.len() {
                assert(o1.kept@[j] == o0.kept@[j] && o1.host_cache_evidence@[j]
                    == o0.host_cache_evidence@[j] && o1.kept_events@[j] == ats[j]);
                lemma_kept_ticket_grew(
                    s,
                    k,
                    sl.0,
                    ws,
                    (p, p1),
                    (o0.kept@[j], o0.host_cache_evidence@[j]),
                    ats[j] as int,
                );
            }
        }
        assert forall|e: usize|
            #![trigger sl.2[e as int]]
            e < sl.0.len() implies sl.2[e as int].kept@.len() + host_cache_copies_before(
            ws,
            e,
            i + 1,
        ) == sl.0[e as int].kept@.len() && sl.2[e as int].kept@.is_prefix_of(
            sl.0[e as int].kept@,
        ) by {
            assert(sl.1[e as int].kept@.len() + host_cache_copies_before(ws, e, i)
                == sl.0[e as int].kept@.len());
            assert(kept_step(sl.1[e as int], sl.2[e as int], w, e as int));
        }
    }
}

// ---------------------------------------------------------------- Counted before a record goes out
/// **How many kept slots device `d` needs for the record**: one for each of its copies into one or
/// out of one. A copy's record asks this once for each device. The events that have no entry of
/// their own are launches.
pub fn count_host_cache_copies(w: &WorkList<'_>, d: usize, at: Ghost<Seq<RunAt>>) -> (n: usize)
    requires
        holds_unsliced_events(*w, at@),
    ensures
        n == host_cache_copies_before(w@, d, w@.len() as int),
{
    let own = w.own();
    let mut j: usize = 0;
    let mut n: usize = 0;
    let ghost mut e: int = 0;
    while j < own.len()
        invariant
            holds_unsliced_events(*w, at@) && own@ == w.spec_unsliced_entries(),
            j <= own@.len() && 0 <= e <= w@.len(),
            n == host_cache_copies_before(w@, d, e) && n <= j,
            forall|a: int| 0 <= a < j ==> (#[trigger] w.spec_unsliced_entries()[a]).0 < e,
            forall|a: int|
                j <= a < w.spec_unsliced_entries().len() ==> e <= (
                #[trigger] w.spec_unsliced_entries()[a]).0,
        decreases own@.len() - j,
    {
        let ghost i = own@[j as int].0 as int;
        proof {
            lemma_rest_entry(*w, at@, j as int);
            lemma_gap_untaken(*w, at@, d, (e, i), j as int);
            assert(w@[i] == own@[j as int].1);
        }
        let here = match own[j].1.owner {
            LogOwner::Device(x) => x == d,
            LogOwner::Host(_) => false,
        };
        let copy = matches!(own[j].1.work, Doing::Keep { .. } | Doing::RestoreCopy { .. });
        if here && copy {
            n += 1;
        }
        proof {
            e = i + 1;
        }
        j += 1;
    }
    proof {
        lemma_rest_len(*w, at@);
        lemma_gap_untaken(*w, at@, d, (e, w@.len() as int), j as int);
    }
    n
}

/// The events from `x.0` up to `x.1` lie between two entries held, the later one entry `j`: they
/// are launches, so none takes a kept slot.
proof fn lemma_gap_untaken(w: WorkList, at: Seq<RunAt>, d: usize, x: (int, int), j: int)
    requires
        holds_unsliced_events(w, at),
        0 <= x.0 <= x.1 <= w@.len() && 0 <= j <= w.spec_unsliced_entries().len(),
        forall|a: int| 0 <= a < j ==> (#[trigger] w.spec_unsliced_entries()[a]).0 < x.0,
        forall|a: int|
            j <= a < w.spec_unsliced_entries().len() ==> x.1 <= (
            #[trigger] w.spec_unsliced_entries()[a]).0,
    ensures
        host_cache_copies_before(w@, d, x.1) == host_cache_copies_before(w@, d, x.0),
{
    assert forall|e: int| x.0 <= e < x.1 implies !is_host_cache_copy((#[trigger] w@[e]).work) by {
        lemma_rest_slice(w, at, e);
    }
    lemma_none_taken(w@, d, x.0, x.1);
}

} // verus!
