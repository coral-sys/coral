//! **The evidence of a kept slot, and what each copy into it or out of it knew**: the third kind of
//! evidence, beside `stage_last` and `box_last`.
//!
//! A copy fills the slot (`Doing::Keep`), and copies read it, one after the other
//! (`Doing::RestoreCopy`), with no host read or write between.
//!
//! - The evidence (`kept_last`): the completion of the LAST listed copy into the slot, and that of
//!   the LAST listed copy out of it, whichever came later. A new copy replaces the evidence of its
//!   own kind alone. No host unit filled the slot and no host read took it (`kept_of`).
//! - A copy out of it knew (`sent_back_knew`) the `Done` of the last copy into it before, and of
//!   every copy out of it before: core refuses two uploads from one slot in flight (`slots_kept`).
//! - A copy into it knew (`refill_knew`) the `Done` of every copy out of it before: nobody writes
//!   the slot before the last of them ended.
//!
//! The last two are cases of `use_knew`, so `slot_uses_knew_earlier` says them of the whole list.
//! `lemma_back_knew`, `lemma_refill_knew` and `lemma_none_between` say them in the terms that
//! core's `kept_from` asks for.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports))]
use super::*;

verus! {

// ---------------------------------------------------------------- As the list grows
/// An old use still knows the copies out of the slot that it knew.
proof fn lemma_backs_grow<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    recs2: Seq<InvocationSubmission<'a>>,
    at: ISet<Addr>,
    p: int,
    ts: Seq<ISet<Know>>,
)
    requires
        slot_uses_knew_earlier(s.0, l) && entries_stay(s.0, s.1),
        l.0.is_prefix_of(recs2) && p <= l.0.len(),
        knew_backs(s.0, l.0, at, p, ts),
    ensures
        knew_backs(s.1, recs2, at, p, ts),
{
    reveal(knew_backs);
    assert forall|v: (int, int)| #[trigger]
        uses(recs2, at, v) && listed_action(recs2, v) is RestoreCopy && v.0 < p implies exists|
        w: (int, int),
    | #[trigger]
        back_since(s.1, recs2, at, (v, p), w, ts) by {
        lemma_uses_grow(s, l.0, recs2, at, v);
        let w = choose|w: (int, int)| #[trigger] back_since(s.0, l.0, at, (v, p), w, ts);
        reveal(back_since);
        lemma_knew_at(s.0, l, at, w);
        lemma_uses_grow(s, l.0, recs2, at, w);
        assert(back_since(s.1, recs2, at, (v, p), w, ts));
    }
}

/// The last fill before record `p` is still the last one, and its `Done` is the same.
proof fn lemma_fill_grows<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    recs2: Seq<InvocationSubmission<'a>>,
    at: ISet<Addr>,
    p: int,
    v: (int, int),
)
    requires
        slot_uses_knew_earlier(s.0, l) && entries_stay(s.0, s.1),
        l.0.is_prefix_of(recs2) && p <= l.0.len(),
        is_last_offload(l.0, at, p, v),
    ensures
        is_last_offload(recs2, at, p, v),
        log_owner_of(recs2, v) == log_owner_of(l.0, v) && done_of(s.1, recs2, v) == done_of(
            s.0,
            l.0,
            v,
        ) && recs2[v.0] == l.0[v.0],
{
    lemma_knew_at(s.0, l, at, v);
    lemma_uses_grow(s, l.0, recs2, at, v);
    assert forall|w: (int, int)| #[trigger]
        uses(recs2, at, w) && listed_action(recs2, w) is Keep && w.0 < p implies no_later(w, v) by {
        lemma_uses_grow(s, l.0, recs2, at, w);
    }
}

/// An old copy into a kept slot or out of one still knows what it knew, when no new host read is of
/// the slot.
pub(super) proof fn lemma_kept_use_grows<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    l2: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    at: ISet<Addr>,
    u: (int, int),
    ts: Seq<ISet<Know>>,
)
    requires
        slot_uses_knew_earlier(s.0, l) && entries_stay(s.0, s.1) && list_grew(l, l2),
        uses(l.0, at, u),
        forall|q: int| l.1.len() <= q < l2.1.len() ==> (#[trigger] l2.1[q]).src.addrs() != at,
    ensures
        refill_knew(s.0, l, at, u, ts) ==> refill_knew(s.1, l2, at, u, ts),
        sent_back_knew(s.0, l, at, u, ts) ==> sent_back_knew(s.1, l2, at, u, ts),
{
    reveal(refill_knew);
    reveal(sent_back_knew);
    if no_read(l.1, at) && knew_backs(s.0, l.0, at, u.0, ts) {
        lemma_backs_grow(s, l, l2.0, at, u.0, ts);
        assert forall|q: int| 0 <= q < l2.1.len() implies (#[trigger] l2.1[q]).src.addrs()
            != at by {
            if q < l.1.len() {
                assert(l2.1[q] == l.1[q]);
            }
        }
    }
    if sent_back_knew(s.0, l, at, u, ts) {
        lemma_uses_grow(s, l.0, l2.0, at, u);
        let v = choose|v: (int, int)| #[trigger]
            fill_seen(s.0, l.0, at, (u.0, log_owner_of(l.0, u)), v, ts);
        reveal(fill_seen);
        lemma_fill_grows(s, l, l2.0, at, u.0, v);
        assert(fill_seen(s.1, l2.0, at, (u.0, log_owner_of(l2.0, u)), v, ts));
    }
}

/// The copies that were the last before record `p` stay the last before it.
proof fn lemma_is_grows<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    recs2: Seq<InvocationSubmission<'a>>,
    at: ISet<Addr>,
    p: int,
    c: (Option<B::Completed>, Option<B::Completed>),
)
    requires
        slot_uses_knew_earlier(s.0, l) && entries_stay(s.0, s.1),
        l.0.is_prefix_of(recs2) && p <= l.0.len(),
        fill_is(s.0, l.0, at, p, c.0) && back_is(s.0, l.0, at, p, c.1),
    ensures
        fill_is(s.1, recs2, at, p, c.0) && back_is(s.1, recs2, at, p, c.1),
{
    assert forall|w: (int, int)| #[trigger] uses(recs2, at, w) && w.0 < p implies uses(l.0, at, w)
        && listed_action(recs2, w) == listed_action(l.0, w) by {
        lemma_uses_grow(s, l.0, recs2, at, w);
    }
    if let Some(f) = c.0 {
        let v = choose|v: (int, int)| #[trigger]
            is_last_offload(l.0, at, p, v) && f.done().tokens() == done_of(s.0, l.0, v);
        lemma_fill_grows(s, l, recs2, at, p, v);
    }
    if let Some(b) = c.1 {
        let u = choose|u: (int, int)| #[trigger]
            last_back(l.0, at, p, u) && b.done().tokens() == done_of(s.0, l.0, u);
        lemma_knew_at(s.0, l, at, u);
        lemma_uses_grow(s, l.0, recs2, at, u);
        assert(last_back(recs2, at, p, u));
    }
}

/// With no use of the slot from record `p` on, the last copies before `p` are the last of all.
proof fn lemma_is_all<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    at: ISet<Addr>,
    p: (int, int),
    c: (Option<B::Completed>, Option<B::Completed>),
)
    requires
        p.0 <= p.1,
        forall|w: (int, int)| #[trigger] uses(recs, at, w) && w.0 < p.1 ==> w.0 < p.0,
    ensures
        fill_is(s, recs, at, p.0, c.0) ==> fill_is(s, recs, at, p.1, c.0),
        back_is(s, recs, at, p.0, c.1) ==> back_is(s, recs, at, p.1, c.1),
{
    if fill_is(s, recs, at, p.0, c.0) && c.0 is Some {
        let v = choose|v: (int, int)| #[trigger]
            is_last_offload(recs, at, p.0, v) && c.0->Some_0.done().tokens() == done_of(s, recs, v);
        assert(is_last_offload(recs, at, p.1, v));
    }
    if back_is(s, recs, at, p.0, c.1) && c.1 is Some {
        let u = choose|u: (int, int)| #[trigger]
            last_back(recs, at, p.0, u) && c.1->Some_0.done().tokens() == done_of(s, recs, u);
        assert(last_back(recs, at, p.1, u));
    }
}

/// The evidence of a kept slot that no new event used and no new host read took is still that of
/// its last uses.
pub(super) proof fn lemma_kept_grows<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    l2: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: TrackedHostCacheSlot<B>,
    d: usize,
)
    requires
        slot_uses_knew_earlier(s.0, l) && entries_stay(s.0, s.1) && list_grew(l, l2),
        kept_last(s.0, l, x, d) && kept_holds(l.0, x),
        forall|v: (int, int)| #[trigger]
            uses(l2.0, B::slot(&x.slot).range.addrs(), v) ==> v.0 < l.0.len(),
        forall|q: int|
            l.1.len() <= q < l2.1.len() ==> (#[trigger] l2.1[q]).src.addrs() != B::slot(
                &x.slot,
            ).range.addrs(),
    ensures
        kept_last(s.1, l2, x, d) && kept_holds(l2.0, x),
{
    reveal(kept_last);
    reveal(kept_holds);
    let at = B::slot(&x.slot).range.addrs();
    let (p, p2) = (l.0.len() as int, l2.0.len() as int);
    assert forall|v: (int, int)| #[trigger] uses(l2.0, at, v) implies uses(l.0, at, v)
        && listed_action(l2.0, v) == listed_action(l.0, v) && log_owner_of(l2.0, v) == log_owner_of(
        l.0,
        v,
    ) by {
        lemma_uses_grow(s, l.0, l2.0, at, v);
    }
    assert(kept_of(l2, at, d)) by {
        assert forall|q: int| 0 <= q < l2.1.len() implies (#[trigger] l2.1[q]).src.addrs()
            != at by {
            if q < l.1.len() {
                assert(l2.1[q] == l.1[q]);
            }
        }
    }
    lemma_is_grows(s, l, l2.0, at, p, (x.filled@, x.sent@));
    lemma_is_all(s.1, l2.0, at, (p, p2), (x.filled@, x.sent@));
    if x.filled@ is Some {
        let v0 = choose|v0: (int, int)| #[trigger]
            is_last_offload(l.0, at, p, v0) && B::slot(&x.slot).holds == Some(
                occurrence(l.0[v0.0].k, l.0[v0.0].ws[v0.1]),
            );
        lemma_fill_grows(s, l, l2.0, at, p, v0);
        assert(is_last_offload(l2.0, at, p2, v0));
    }
}

// ---------------------------------------------------------------- A new copy
/// **What a new copy knew, from the evidence that its slot carried**: its call held both
/// completions, so it knew the last fill and every copy out of the slot. `l.0.len()` is the new
/// record's number, and `d` the device that the copy runs on.
pub(super) proof fn lemma_kept_knew<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    recs2: Seq<InvocationSubmission<'a>>,
    x: TrackedHostCacheSlot<B>,
    d: usize,
    ts: Seq<ISet<Know>>,
)
    requires
        slot_uses_knew_earlier(s.0, l) && entries_stay(s.0, s.1) && l.0.is_prefix_of(recs2),
        kept_last(s.0, l, x, d),
        x.filled@ matches Some(c) ==> ts.contains(c.done().tokens()),
        x.sent@ matches Some(c) ==> ts.contains(c.done().tokens()),
    ensures
        no_read(l.1, B::slot(&x.slot).range.addrs()),
        knew_backs(s.1, recs2, B::slot(&x.slot).range.addrs(), l.0.len() as int, ts),
        x.filled@ is Some ==> exists|v: (int, int)| #[trigger]
            fill_seen(
                s.1,
                recs2,
                B::slot(&x.slot).range.addrs(),
                (l.0.len() as int, LogOwner::Device(d)),
                v,
                ts,
            ),
{
    let at = B::slot(&x.slot).range.addrs();
    let p = l.0.len() as int;
    reveal(kept_last);
    reveal(fill_seen);
    if let Some(f) = x.filled@ {
        let v = choose|v: (int, int)| #[trigger]
            is_last_offload(l.0, at, p, v) && f.done().tokens() == done_of(s.0, l.0, v);
        lemma_fill_grows(s, l, recs2, at, p, v);
        assert(fill_seen(s.1, recs2, at, (p, LogOwner::Device(d)), v, ts));
    }
    assert(knew_backs(s.0, l.0, at, p, ts)) by {
        reveal(knew_backs);
        reveal(back_since);
        if let Some(c) = x.sent@ {
            let w = choose|w: (int, int)| #[trigger]
                last_back(l.0, at, p, w) && c.done().tokens() == done_of(s.0, l.0, w);
            assert forall|u: (int, int)| #[trigger]
                uses(l.0, at, u) && listed_action(l.0, u) is RestoreCopy && u.0 < p implies exists|
                w: (int, int),
            | #[trigger]
                back_since(s.0, l.0, at, (u, p), w, ts) by {
                assert(back_since(s.0, l.0, at, (u, p), w, ts));
            }
        }
    }
    lemma_backs_grow(s, l, recs2, at, p, ts);
}

// ---------------------------------------------------------------- An end was seen
/// **The kept slot that comes back with a ticket**: `y` is the slot after the end of copy `u`,
/// which is still its last use (`host_cache_copy_is_last`). `x` is the slot as the copy took it,
/// with the evidence of the uses before (`taken_slot_evidence_is_last`). The end replaces the
/// evidence of its own kind; that of the other kind stays.
pub proof fn lemma_kept_back<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    xy: (TrackedHostCacheSlot<B>, TrackedHostCacheSlot<B>),
    u: (int, int),
    d: usize,
)
    requires
        host_cache_copy_is_last(l, B::slot(&xy.1.slot).range.addrs(), u, d),
        taken_slot_evidence_is_last(s, l.0, xy.0, u) && B::slot(&xy.1.slot).range.addrs()
            == B::slot(&xy.0.slot).range.addrs(),
        listed_action(l.0, u) is Keep ==> (xy.1.filled@ matches Some(c) && c.done().tokens()
            == done_of(s, l.0, u)) && xy.1.sent@ == xy.0.sent@ && B::slot(&xy.1.slot).holds == Some(
            occurrence(l.0[u.0].k, l.0[u.0].ws[u.1]),
        ),
        listed_action(l.0, u) is RestoreCopy ==> xy.1.filled@ == xy.0.filled@ && B::slot(
            &xy.1.slot,
        ).holds == B::slot(&xy.0.slot).holds && (xy.1.sent@ matches Some(c) && c.done().tokens()
            == done_of(s, l.0, u)),
    ensures
        kept_last(s, l, xy.1, d) && kept_holds(l.0, xy.1),
{
    reveal(host_cache_copy_is_last);
    reveal(kept_last);
    reveal(kept_holds);
    reveal(taken_slot_evidence_is_last);
    let (x, y) = xy;
    let at = B::slot(&y.slot).range.addrs();
    let p = l.0.len() as int;
    if listed_action(l.0, u) is Keep {
        assert(is_last_offload(l.0, at, p, u));
        if let Some(c) = x.sent@ {
            let w = choose|w: (int, int)| #[trigger]
                last_back(l.0, at, u.0, w) && c.done().tokens() == done_of(s, l.0, w);
            assert(last_back(l.0, at, p, w));
        }
    } else {
        assert(last_back(l.0, at, p, u));
        if let Some(c) = x.filled@ {
            let v = choose|v: (int, int)| #[trigger]
                is_last_offload(l.0, at, u.0, v) && c.done().tokens() == done_of(s, l.0, v);
            assert(is_last_offload(l.0, at, p, v));
            let v0 = choose|v0: (int, int)| #[trigger]
                is_last_offload(l.0, at, u.0, v0) && B::slot(&x.slot).holds == Some(
                    occurrence(l.0[v0.0].k, l.0[v0.0].ws[v0.1]),
                );
            assert(is_last_offload(l.0, at, p, v0));
        }
    }
}

// ---------------------------------------------------------------- For the session's proof of
// core's rule
/// **A copy out of a kept slot knew its fill**: the last copy into the slot before it, of an
/// earlier record, on its log, whose `Done` its call held.
pub proof fn lemma_back_knew<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    at: ISet<Addr>,
    u: (int, int),
) -> (v: (int, int))
    requires
        slot_uses_knew_earlier(s, l),
        uses(l.0, at, u) && listed_action(l.0, u) is RestoreCopy,
    ensures
        uses(l.0, at, v) && listed_action(l.0, v) is Keep && v.0 < u.0,
        log_owner_of(l.0, v) == log_owner_of(l.0, u) && log_owner_of(l.0, u) is Device,
        u.1 < l.0[u.0].held.len() && l.0[u.0].held[u.1].1.contains(done_of(s, l.0, v)),
        forall|w: (int, int)| #[trigger]
            uses(l.0, at, w) && listed_action(l.0, w) is Keep && w.0 < u.0 ==> no_later(w, v),
{
    lemma_knew_at(s, l, at, u);
    reveal(use_knew);
    reveal(sent_back_knew);
    reveal(fill_seen);
    choose|v: (int, int)| #[trigger]
        fill_seen(s, l.0, at, (u.0, log_owner_of(l.0, u)), v, l.0[u.0].held[u.1].1)
}

/// **A later use of a kept slot knew every copy out of it before**: its call held the `Done` of
/// that copy, or of a later copy out of it on its log.
pub proof fn lemma_refill_knew<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    at: ISet<Addr>,
    u: (int, int),
    v: (int, int),
) -> (w: (int, int))
    requires
        slot_uses_knew_earlier(s, l),
        uses(l.0, at, u) && listed_action(l.0, u) is RestoreCopy,
        uses(l.0, at, v) && u.0 < v.0,
    ensures
        uses(l.0, at, w) && listed_action(l.0, w) is RestoreCopy && no_later(u, w) && w.0 < v.0
            && log_owner_of(l.0, w) == log_owner_of(l.0, u),
        v.1 < l.0[v.0].held.len() && l.0[v.0].held[v.1].1.contains(done_of(s, l.0, w)),
        is_host_cache_copy(listed_action(l.0, v)) && log_owner_of(l.0, v) == log_owner_of(l.0, u),
{
    lemma_knew_at(s, l, at, v);
    lemma_agree_at(s, l, at, u, v);
    reveal(uses_agree);
    reveal(use_knew);
    reveal(sent_back_knew);
    reveal(refill_knew);
    let ts = l.0[v.0].held[v.1].1;
    assert(knew_backs(s, l.0, at, v.0, ts));
    reveal(knew_backs);
    let w = choose|w: (int, int)| #[trigger] back_since(s, l.0, at, (u, v.0), w, ts);
    reveal(back_since);
    w
}

/// **All uses of a kept slot are copies on one device, one in each record.**
pub proof fn lemma_kept_uses<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    at: ISet<Addr>,
    v: (int, int),
    w: (int, int),
)
    requires
        slot_uses_knew_earlier(s, l),
        uses(l.0, at, v) && uses(l.0, at, w),
        listed_action(l.0, v) is Keep || listed_action(l.0, v) is RestoreCopy,
    ensures
        listed_action(l.0, w) is Keep || listed_action(l.0, w) is RestoreCopy,
        log_owner_of(l.0, w) == log_owner_of(l.0, v),
        w.0 == v.0 ==> w == v,
        no_later(v, w) ==> w == v || v.0 < w.0,
{
    lemma_agree_at(s, l, at, v, w);
    reveal(uses_agree);
}

/// **No copy into the slot stands between a copy out of it and its fill** `v` (`lemma_back_knew`):
/// each is `v` or before it, or of the record of `u` or a later one. And one record uses a kept
/// slot once.
pub proof fn lemma_none_between<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    at: ISet<Addr>,
    uv: ((int, int), (int, int)),
    w: (int, int),
)
    requires
        slot_uses_knew_earlier(s, l),
        uses(l.0, at, uv.0) && listed_action(l.0, uv.0) is RestoreCopy,
        forall|w: (int, int)| #[trigger]
            uses(l.0, at, w) && listed_action(l.0, w) is Keep && w.0 < uv.0.0 ==> no_later(w, uv.1),
        uses(l.0, at, w) && listed_action(l.0, w) is Keep,
    ensures
        no_later(w, uv.1) || uv.0.0 < w.0,
{
    let u = uv.0;
    if w.0 == u.0 {
        lemma_agree_at(s, l, at, u, w);
        reveal(uses_agree);
        assert(u.1 != w.1);
    }
}

// ---------------------------------------------------------------- One record
/// `kept_apart` and `host_cache_evidences_are_last` hold of slots of which none is a kept one.
pub proof fn lemma_no_kept_slot<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    sl: Seq<TransferSlots<B>>,
)
    requires
        forall|d: int| 0 <= d < sl.len() ==> (#[trigger] sl[d]).kept@.len() == 0,
    ensures
        kept_apart(sl) && host_cache_evidences_are_last(s, l, sl),
{
    reveal(kept_apart);
    reveal(host_cache_evidences_are_last);
}

/// **Slots that nothing used yet**, before the first record: without evidence, as they come from
/// verified startup.
pub proof fn lemma_last_fresh<'a, B: Backend>(s: Sides<B>, sl: Seq<TransferSlots<B>>)
    requires
        forall|d: int, j: int|
            0 <= d < sl.len() && 0 <= j < sl[d].kept@.len() ==> (
            #[trigger] sl[d].kept@[j]).filled@ is None && sl[d].kept@[j].sent@ is None,
    ensures
        host_cache_evidences_are_last(
            s,
            (Seq::<InvocationSubmission<'a>>::empty(), Seq::<LoggedHostRead>::empty()),
            sl,
        ),
{
    reveal(host_cache_evidences_are_last);
    reveal(kept_last);
    reveal(kept_holds);
}

/// `backs_filled` asks nothing where no event is a copy out of a kept slot.
pub proof fn lemma_no_back<B: Backend>(sl: Seq<TransferSlots<B>>, ws: Seq<EventWork>, n: int)
    requires
        forall|i: int| 0 <= i < n && i < ws.len() ==> !((#[trigger] ws[i]).work is RestoreCopy),
    ensures
        backs_filled(sl, ws, n),
{
    reveal(backs_filled);
}

/// The new record's copy `i` used a given kept slot at `at`, with its evidence, whose completions
/// its call held.
pub(super) open spec fn new_kept_use<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: InvocationSubmission<'a>,
    sl: Seq<TransferSlots<B>>,
    i: int,
    at: ISet<Addr>,
) -> bool {
    let d = x.ws[i].owner->Device_0;
    let y = host_cache_slot_of_event(sl, x.ws, i);
    &&& host_cache_copies_before(x.ws, d, i) < sl[d as int].kept@.len() && B::slot(
        &y.slot,
    ).range.addrs() == at
    &&& kept_last(s, l, y, d) && kept_holds(l.0, y)
    &&& y.filled@ matches Some(c) ==> x.held[i].1.contains(c.done().tokens())
    &&& y.sent@ matches Some(c) ==> x.held[i].1.contains(c.done().tokens())
    &&& x.ws[i].work is RestoreCopy ==> y.filled@ is Some
}

/// `new_kept_use` holds of each such copy, from what the submission said (`kept_held`).
pub(super) proof fn lemma_new_kept_use<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: InvocationSubmission<'a>,
    sl: Seq<TransferSlots<B>>,
    i: int,
    at: ISet<Addr>,
)
    requires
        host_cache_evidences_are_last(s, l, sl) && kept_apart(sl) && kept_held(
            sl,
            x.ws,
            x.held,
            x.left,
        ) && backs_filled(sl, x.ws, x.placed.len() as int),
        0 <= i < x.placed.len() && i < x.ws.len() && i < x.held.len(),
        is_host_cache_copy(x.ws[i].work) && event_uses_slot(x.ws, i, at),
    ensures
        new_kept_use(s, l, x, sl, i, at),
        x.ws[i].owner is Device && x.ws[i].owner->Device_0 < sl.len(),
        exists|a: Addr| #[trigger] at.contains(a),
{
    reveal(kept_held);
    reveal(host_cache_evidences_are_last);
    reveal(kept_apart);
    reveal(backs_filled);
    assert(kept_used(sl, x.ws, i, x.held[i], x.left));
    let d = x.ws[i].owner->Device_0;
    let ks = sl[d as int].kept@;
    let y = ks[ks.len() - 1 - host_cache_copies_before(x.ws, d, i)];
    assert(kept_last(s, l, y, d));
    lemma_first_byte(B::slot(&y.slot).range);
}

/// More events take no fewer kept slots, and at least one more if event `i` is a copy that uses a
/// kept slot of device `d`.
pub(super) proof fn lemma_taken_mono(ws: Seq<EventWork>, d: usize, i: int, i2: int)
    requires
        0 <= i <= i2 <= ws.len(),
    ensures
        host_cache_copies_before(ws, d, i) <= host_cache_copies_before(ws, d, i2),
        i < i2 && ws[i].owner == LogOwner::Device(d) && is_host_cache_copy(ws[i].work)
            ==> host_cache_copies_before(ws, d, i) < host_cache_copies_before(ws, d, i2),
    decreases i2 - i,
{
    if i < i2 {
        lemma_taken_mono(ws, d, i, i2 - 1);
    }
}

/// **The kept slots that a record left still carry the evidence of their last uses**: its copies
/// used the others.
pub proof fn lemma_kept_left<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: InvocationSubmission<'a>,
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
)
    requires
        steps::record_facts(k, s, l, x, sl.0),
        sl.1.len() == sl.0.len(),
        forall|d: usize|
            #![trigger sl.1[d as int]]
            d < sl.0.len() ==> sl.1[d as int].kept@.len() + host_cache_copies_before(
                x.ws,
                d,
                x.placed.len() as int,
            ) <= sl.0[d as int].kept@.len() && sl.1[d as int].kept@.is_prefix_of(
                sl.0[d as int].kept@,
            ),
    ensures
        host_cache_evidences_are_last(s.1, (l.0.push(x), l.1), sl.1),
{
    let recs2 = l.0.push(x);
    let (p, n) = (l.0.len() as int, x.placed.len() as int);
    assert(recs2[p] == x);
    assert(recs2.subrange(0, p) =~= l.0);
    assert(l.1.subrange(0, l.1.len() as int) =~= l.1);
    steps::lemma_facts_kept(k, s, l, x, sl.0);
    reveal(host_cache_evidences_are_last);
    assert forall|d: usize, j: int|
        d < sl.1.len() && 0 <= j < sl.1[d as int].kept@.len() implies kept_last(
        s.1,
        (recs2, l.1),
        #[trigger] sl.1[d as int].kept@[j],
        d,
    ) && kept_holds(recs2, sl.1[d as int].kept@[j]) by {
        let y = sl.0[d as int].kept@[j];
        assert(sl.1[d as int].kept@[j] == y);
        assert(kept_last(s.0, l, y, d) && kept_holds(l.0, y));
        let at = B::slot(&y.slot).range.addrs();
        assert forall|v: (int, int)| #[trigger] uses(recs2, at, v) implies v.0 < p by {
            if v.0 >= p {
                steps::lemma_new_use(k, s, l, x, sl.0, v.1, at);
                reveal(kept_apart);
                let d2 = steps::slot_dev(x.ws, v.1);
                if is_host_cache_copy(x.ws[v.1].work) {
                    let ks2 = sl.0[d2 as int].kept@;
                    let j2 = ks2.len() - 1 - host_cache_copies_before(x.ws, d2, v.1);
                    assert(B::slot(&ks2[j2].slot).range.addrs() == B::slot(
                        &sl.0[d as int].kept@[j].slot,
                    ).range.addrs());
                    assert(d2 == d && j2 == j);
                    lemma_taken_mono(x.ws, d, v.1, n);
                } else if x.ws[v.1].work is Read {
                    let rs = sl.0[d2 as int].reads@;
                    assert(B::slot(&sl.0[d as int].kept@[j].slot).range.addrs() != B::slot(
                        &rs[rs.len() - 1 - steps::slot_index_from_top(x.ws, v.1)].slot,
                    ).range.addrs());
                } else {
                    let st = sl.0[d2 as int].stage@;
                    assert(B::slot(&sl.0[d as int].kept@[j].slot).range.addrs() != B::slot(
                        &st[st.len() - 1 - steps::slot_index_from_top(x.ws, v.1)].slot,
                    ).range.addrs());
                }
            }
        }
        lemma_kept_grows(s, l, (recs2, l.1), y, d);
    }
}

/// **Kept slots that nothing new used** still carry the evidence of their last uses: after a call
/// without a use, after a record that does not name them, or after a host read of an outbox. `l2`
/// is the list with the new record or read, if there is one.
pub proof fn lemma_kept_stay<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    l2: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    sl: Seq<TransferSlots<B>>,
)
    requires
        slot_uses_knew_earlier(s.0, l) && host_cache_evidences_are_last(s.0, l, sl) && entries_stay(
            s.0,
            s.1,
        ) && list_grew(l, l2),
        forall|d: int, j: int, v: (int, int)|
            0 <= d < sl.len() && 0 <= j < sl[d].kept@.len() && #[trigger] uses(
                l2.0,
                B::slot(&(#[trigger] sl[d].kept@[j]).slot).range.addrs(),
                v,
            ) ==> v.0 < l.0.len(),
        forall|d: int, j: int, q: int|
            0 <= d < sl.len() && 0 <= j < sl[d].kept@.len() && l.1.len() <= q < l2.1.len() ==> (
            #[trigger] l2.1[q]).src.addrs() != B::slot(
                &(#[trigger] sl[d].kept@[j]).slot,
            ).range.addrs(),
    ensures
        host_cache_evidences_are_last(s.1, l2, sl),
{
    reveal(host_cache_evidences_are_last);
    assert forall|d: usize, j: int|
        d < sl.len() && 0 <= j < sl[d as int].kept@.len() implies kept_last(
        s.1,
        l2,
        #[trigger] sl[d as int].kept@[j],
        d,
    ) && kept_holds(l2.0, sl[d as int].kept@[j]) by {
        lemma_kept_grows(s, l, l2, sl[d as int].kept@[j], d);
    }
}

/// **The new record's own copies are the last uses of their kept slots**, as their tickets say, and
/// each slot was taken with the evidence of the uses before.
pub proof fn lemma_kept_flies_new<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: InvocationSubmission<'a>,
    sl: Seq<TransferSlots<B>>,
    i: int,
    at: ISet<Addr>,
)
    requires
        steps::record_facts(k, s, l, x, sl),
        0 <= i < x.placed.len() && event_uses_slot(x.ws, i, at) && is_host_cache_copy(x.ws[i].work),
    ensures
        x.ws[i].owner is Device && host_cache_copy_is_last(
            (l.0.push(x), l.1),
            at,
            (l.0.len() as int, i),
            x.ws[i].owner->Device_0,
        ),
        taken_slot_evidence_is_last(
            s.1,
            l.0.push(x),
            host_cache_slot_of_event(sl, x.ws, i),
            (l.0.len() as int, i),
        ),
{
    let recs2 = l.0.push(x);
    let p = l.0.len() as int;
    let u = (p, i);
    let d = x.ws[i].owner->Device_0;
    let y = host_cache_slot_of_event(sl, x.ws, i);
    assert(recs2[p] == x);
    assert(recs2.subrange(0, p) =~= l.0);
    steps::lemma_new_use(k, s, l, x, sl, i, at);
    assert(uses(recs2, at, u));
    assert forall|v: (int, int)| #[trigger] uses(recs2, at, v) implies is_host_cache_copy(
        listed_action(recs2, v),
    ) && log_owner_of(recs2, v) == LogOwner::Device(d) && no_later(v, u) && (v.0 == p ==> v
        == u) by {
        steps::lemma_agree_record(k, s, l, x, sl, at, (u, v));
        steps::lemma_agree_record(k, s, l, x, sl, at, (v, u));
        reveal(uses_agree);
    }
    reveal(kept_last);
    reveal(host_cache_copy_is_last);
    steps::lemma_facts_kept(k, s, l, x, sl);
    reveal(taken_slot_evidence_is_last);
    reveal(kept_holds);
    lemma_is_grows(s, l, recs2, at, p, (y.filled@, y.sent@));
    if y.filled@ is Some {
        let v0 = choose|v0: (int, int)| #[trigger]
            is_last_offload(l.0, at, p, v0) && B::slot(&y.slot).holds == Some(
                occurrence(l.0[v0.0].k, l.0[v0.0].ws[v0.1]),
            );
        lemma_fill_grows(s, l, recs2, at, p, v0);
    }
}

/// A copy stays the last use of its kept slot (`host_cache_copy_is_last`) when nothing new uses the
/// slot.
pub proof fn lemma_kept_flies_stay<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    l2: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: TrackedHostCacheSlot<B>,
    ud: ((int, int), usize),
)
    requires
        slot_uses_knew_earlier(s.0, l) && entries_stay(s.0, s.1) && list_grew(l, l2),
        host_cache_copy_is_last(l, B::slot(&x.slot).range.addrs(), ud.0, ud.1),
        forall|v: (int, int)| #[trigger]
            uses(l2.0, B::slot(&x.slot).range.addrs(), v) ==> v.0 < l.0.len(),
        forall|q: int|
            l.1.len() <= q < l2.1.len() ==> (#[trigger] l2.1[q]).src.addrs() != B::slot(
                &x.slot,
            ).range.addrs(),
    ensures
        host_cache_copy_is_last(l2, B::slot(&x.slot).range.addrs(), ud.0, ud.1),
        done_of(s.1, l2.0, ud.0) == done_of(s.0, l.0, ud.0),
        taken_slot_evidence_is_last(s.0, l.0, x, ud.0) ==> taken_slot_evidence_is_last(
            s.1,
            l2.0,
            x,
            ud.0,
        ),
{
    let at = B::slot(&x.slot).range.addrs();
    let (u, p, p2) = (ud.0, l.0.len() as int, l2.0.len() as int);
    reveal(host_cache_copy_is_last);
    lemma_knew_at(s.0, l, at, u);
    lemma_uses_grow(s, l.0, l2.0, at, u);
    assert forall|v: (int, int)| #[trigger] uses(l2.0, at, v) implies uses(l.0, at, v)
        && listed_action(l2.0, v) == listed_action(l.0, v) && log_owner_of(l2.0, v) == log_owner_of(
        l.0,
        v,
    ) by {
        lemma_uses_grow(s, l.0, l2.0, at, v);
    }
    assert forall|q: int| 0 <= q < l2.1.len() implies (#[trigger] l2.1[q]).src.addrs() != at by {
        if q < l.1.len() {
            assert(l2.1[q] == l.1[q]);
        }
    }
    if taken_slot_evidence_is_last(s.0, l.0, x, u) {
        reveal(taken_slot_evidence_is_last);
        lemma_is_grows(s, l, l2.0, at, u.0, (x.filled@, x.sent@));
        if x.filled@ is Some {
            let v0 = choose|v0: (int, int)| #[trigger]
                is_last_offload(l.0, at, u.0, v0) && B::slot(&x.slot).holds == Some(
                    occurrence(l.0[v0.0].k, l.0[v0.0].ws[v0.1]),
                );
            lemma_fill_grows(s, l, l2.0, at, u.0, v0);
        }
    }
}

// ---------------------------------------------------------------- For the session's lists and
// tickets
/// `kept_apart`, from its clauses.
pub proof fn lemma_kept_apart_of<B: Backend>(sl: Seq<TransferSlots<B>>)
    requires
        forall|d: int, j: int|
            0 <= d < sl.len() && 0 <= j < sl[d].kept@.len() ==> B::slot(
                &(#[trigger] sl[d].kept@[j]).slot,
            ).range.len() > 0,
        forall|d: int, j: int, d2: int, j2: int|
            0 <= d < sl.len() && 0 <= d2 < sl.len() && 0 <= j < sl[d].kept@.len() && 0 <= j2
                < sl[d2].kept@.len() && B::slot(&(#[trigger] sl[d].kept@[j]).slot).range.addrs()
                == B::slot(&(#[trigger] sl[d2].kept@[j2]).slot).range.addrs() ==> d == d2 && j
                == j2,
        forall|d: int, j: int, d2: int, j2: int|
            0 <= d < sl.len() && 0 <= d2 < sl.len() && 0 <= j < sl[d].kept@.len() && 0 <= j2
                < sl[d2].stage@.len() ==> B::slot(&(#[trigger] sl[d].kept@[j]).slot).range.addrs()
                != B::slot(&(#[trigger] sl[d2].stage@[j2]).slot).range.addrs(),
        forall|d: int, j: int, d2: int, j2: int|
            0 <= d < sl.len() && 0 <= d2 < sl.len() && 0 <= j < sl[d].kept@.len() && 0 <= j2
                < sl[d2].reads@.len() ==> B::slot(&(#[trigger] sl[d].kept@[j]).slot).range.addrs()
                != B::slot(&(#[trigger] sl[d2].reads@[j2]).slot).range.addrs(),
    ensures
        kept_apart(sl),
{
    reveal(kept_apart);
}

/// Slots taken from a list keep the evidence that they carry in it.
pub proof fn lemma_last_part<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
)
    requires
        sl.1.len() == sl.0.len(),
        forall|d: int, j: int|
            0 <= d < sl.1.len() && 0 <= j < sl.1[d].kept@.len() ==> sl.0[d].kept@.contains(
                #[trigger] sl.1[d].kept@[j],
            ),
    ensures
        host_cache_evidences_are_last(s, l, sl.0) ==> host_cache_evidences_are_last(s, l, sl.1),
{
    reveal(host_cache_evidences_are_last);
    if host_cache_evidences_are_last(s, l, sl.0) {
        assert forall|d: usize, j: int|
            d < sl.1.len() && 0 <= j < sl.1[d as int].kept@.len() implies kept_last(
            s,
            l,
            #[trigger] sl.1[d as int].kept@[j],
            d,
        ) && kept_holds(l.0, sl.1[d as int].kept@[j]) by {
            let i = choose|i: int|
                0 <= i < sl.0[d as int].kept@.len() && sl.0[d as int].kept@[i]
                    == sl.1[d as int].kept@[j];
            assert(kept_last(s, l, sl.0[d as int].kept@[i], d));
        }
    }
}

/// A list with one more slot, which carries its own evidence.
pub proof fn lemma_last_put<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    d: usize,
    y: TrackedHostCacheSlot<B>,
)
    requires
        host_cache_evidences_are_last(s, l, sl.0),
        d < sl.0.len() && sl.1.len() == sl.0.len() && sl.1[d as int].kept@
            == sl.0[d as int].kept@.push(y),
        forall|c: int|
            0 <= c < sl.0.len() && c != d ==> (#[trigger] sl.1[c]).kept@ == sl.0[c].kept@,
        kept_last(s, l, y, d) && kept_holds(l.0, y),
    ensures
        host_cache_evidences_are_last(s, l, sl.1),
{
    reveal(host_cache_evidences_are_last);
    assert forall|c: usize, j: int|
        c < sl.1.len() && 0 <= j < sl.1[c as int].kept@.len() implies kept_last(
        s,
        l,
        #[trigger] sl.1[c as int].kept@[j],
        c,
    ) && kept_holds(l.0, sl.1[c as int].kept@[j]) by {
        if c != d || j < sl.0[c as int].kept@.len() {
            assert(sl.1[c as int].kept@[j] == sl.0[c as int].kept@[j]);
            assert(kept_last(s, l, sl.0[c as int].kept@[j], c));
        }
    }
}

/// `lemma_kept_stay` of a call that added nothing to the list.
pub proof fn lemma_kept_quiet<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    sl: Seq<TransferSlots<B>>,
)
    requires
        slot_uses_knew_earlier(s.0, l) && host_cache_evidences_are_last(s.0, l, sl) && entries_stay(
            s.0,
            s.1,
        ),
    ensures
        host_cache_evidences_are_last(s.1, l, sl),
{
    assert(l.0.subrange(0, l.0.len() as int) =~= l.0);
    assert(l.1.subrange(0, l.1.len() as int) =~= l.1);
    lemma_kept_stay(s, l, l, sl);
}

/// The ticket of the new record's copy `i` holds a slot whose last use is that copy
/// (`is_host_cache_ticket`), and the evidence kept beside the ticket is what the slot carried
/// before.
pub proof fn lemma_new_host_cache_ticket<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: InvocationSubmission<'a>,
    sl: Seq<TransferSlots<B>>,
    tw: ((usize, B::Ticket), HostCacheSlotEvidence<B>),
    i: int,
)
    requires
        steps::record_facts(k, s, l, x, sl),
        kept_ticket(s.1, x.k, sl, x.ws, x.placed, tw, i) && i < x.ws.len(),
    ensures
        is_host_cache_ticket(s.1, (l.0.push(x), l.1), tw.0, (l.0.len() as int, i)),
        taken_slot_evidence_is_last(
            s.1,
            l.0.push(x),
            host_cache_slot_of_event(sl, x.ws, i),
            (l.0.len() as int, i),
        ),
        tw.1@ == (
            host_cache_slot_of_event(sl, x.ws, i).filled@,
            host_cache_slot_of_event(sl, x.ws, i).sent@,
        ),
{
    let at = B::ticket_slot(&tw.0.1)->Some_0.range.addrs();
    assert(event_uses_slot(x.ws, i, at));
    lemma_kept_flies_new(k, s, l, x, sl, i, at);
    assert(l.0.push(x)[l.0.len() as int] == x);
    reveal(is_host_cache_ticket);
}

/// `is_host_cache_ticket` still holds of a ticket when nothing new uses its slot.
pub proof fn lemma_host_cache_ticket_stays<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    l2: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    t: (usize, B::Ticket),
    x: TrackedHostCacheSlot<B>,
    u: (int, int),
)
    requires
        slot_uses_knew_earlier(s.0, l) && entries_stay(s.0, s.1) && list_grew(l, l2),
        is_host_cache_ticket(s.0, l, t, u) && taken_slot_evidence_is_last(s.0, l.0, x, u),
        B::slot(&x.slot).range.addrs() == B::ticket_slot(&t.1)->Some_0.range.addrs(),
        forall|v: (int, int)| #[trigger]
            uses(l2.0, B::slot(&x.slot).range.addrs(), v) ==> v.0 < l.0.len(),
        forall|q: int|
            l.1.len() <= q < l2.1.len() ==> (#[trigger] l2.1[q]).src.addrs() != B::slot(
                &x.slot,
            ).range.addrs(),
    ensures
        is_host_cache_ticket(s.1, l2, t, u) && taken_slot_evidence_is_last(s.1, l2.0, x, u),
{
    let at = B::slot(&x.slot).range.addrs();
    reveal(is_host_cache_ticket);
    lemma_kept_flies_stay(s, l, l2, x, (u, t.0));
    assert(uses(l.0, at, u)) by {
        reveal(host_cache_copy_is_last);
    }
    lemma_knew_at(s.0, l, at, u);
    lemma_uses_grow(s, l.0, l2.0, at, u);
}

/// The same over a call that added nothing to the list.
pub proof fn lemma_host_cache_ticket_quiet<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    t: (usize, B::Ticket),
    x: TrackedHostCacheSlot<B>,
    u: (int, int),
)
    requires
        slot_uses_knew_earlier(s.0, l) && entries_stay(s.0, s.1),
        is_host_cache_ticket(s.0, l, t, u) && taken_slot_evidence_is_last(s.0, l.0, x, u),
        B::slot(&x.slot).range.addrs() == B::ticket_slot(&t.1)->Some_0.range.addrs(),
    ensures
        is_host_cache_ticket(s.1, l, t, u) && taken_slot_evidence_is_last(s.1, l.0, x, u),
{
    assert(l.0.subrange(0, l.0.len() as int) =~= l.0);
    assert(l.1.subrange(0, l.1.len() as int) =~= l.1);
    lemma_host_cache_ticket_stays(s, l, l, t, x, u);
}

/// **The slot of an ended ticket is a kept slot again, with the evidence of its last uses**: `c` is
/// the ticket's completion, `x` the slot as the copy took it, `y` the slot after the end. And `c`
/// is the `Done` of a listed event.
pub proof fn lemma_kept_home<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    xy: (TrackedHostCacheSlot<B>, TrackedHostCacheSlot<B>),
    t: (usize, B::Ticket),
    u: (int, int),
    c: B::Completed,
)
    requires
        is_host_cache_ticket(s, l, t, u) && taken_slot_evidence_is_last(s, l.0, xy.0, u),
        dones_of(tokens(&t.1), dones(&c)),
        B::ticket_slot(&t.1) == Some(B::slot(&xy.1.slot)) && B::slot(&xy.1.slot).range.addrs()
            == B::slot(&xy.0.slot).range.addrs(),
        listed_action(l.0, u) is Keep ==> xy.1.filled@ == Some(c) && xy.1.sent@ == xy.0.sent@
            && B::slot(&xy.1.slot).holds == Some(occurrence(l.0[u.0].k, l.0[u.0].ws[u.1])),
        listed_action(l.0, u) is RestoreCopy ==> xy.1.filled@ == xy.0.filled@ && xy.1.sent@ == Some(
            c,
        ) && B::slot(&xy.1.slot).holds == B::slot(&xy.0.slot).holds,
    ensures
        kept_last(s, l, xy.1, t.0) && kept_holds(l.0, xy.1),
        super::super::listed::done_listed(s, l.0, l.1, c.done().tokens()),
{
    reveal(is_host_cache_ticket);
    let at = B::slot(&xy.1.slot).range.addrs();
    crate::runner::sides::lemma_dones_of_entry(
        s.sid(),
        owner_id(s, log_owner_of(l.0, u)),
        entry_of(s, l.0, u),
        dones(&c),
    );
    assert(uses(l.0, at, u) && is_host_cache_copy(listed_action(l.0, u))) by {
        reveal(host_cache_copy_is_last);
    }
    lemma_kept_back(s, l, xy, u, t.0);
    super::super::listed::lemma_done_listed_event(s, l.0, l.1, u.0, u.1, c.done().tokens());
}

/// What `listed_action` is, for a reader outside this module.
pub proof fn lemma_work_of_is<'a>(recs: Seq<InvocationSubmission<'a>>, u: (int, int))
    ensures
        listed_action(recs, u) == recs[u.0].ws[u.1].work,
{
}

// ---------------------------------------------------------------- What a list with one entry more
// is
/// A host read joined: the records' uses are the old ones.
pub proof fn lemma_list_read<'a>(
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    y: LoggedHostRead,
    at: ISet<Addr>,
)
    ensures
        list_grew(l, (l.0, l.1.push(y))),
        forall|v: (int, int)| #[trigger] uses(l.0, at, v) ==> v.0 < l.0.len(),
{
    assert(l.0.subrange(0, l.0.len() as int) =~= l.0);
    assert(l.1.push(y).subrange(0, l.1.len() as int) =~= l.1);
}

/// A record joined: the list grew.
pub proof fn lemma_list_push<'a>(
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: InvocationSubmission<'a>,
)
    ensures
        list_grew(l, (l.0.push(x), l.1)),
{
    assert(l.0.push(x).subrange(0, l.0.len() as int) =~= l.0);
    assert(l.1.subrange(0, l.1.len() as int) =~= l.1);
}

/// A record joined that does not use the slot at `at`: its uses are the old ones.
pub proof fn lemma_list_sent<'a>(
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: InvocationSubmission<'a>,
    at: ISet<Addr>,
)
    requires
        steps::slot_unused_by_record(x, at),
    ensures
        list_grew(l, (l.0.push(x), l.1)),
        forall|v: (int, int)| #[trigger] uses(l.0.push(x), at, v) ==> v.0 < l.0.len(),
{
    let recs2 = l.0.push(x);
    assert(recs2.subrange(0, l.0.len() as int) =~= l.0);
    assert(l.1.subrange(0, l.1.len() as int) =~= l.1);
    assert(recs2[l.0.len() as int] == x);
    assert forall|v: (int, int)| #[trigger] uses(recs2, at, v) implies v.0 < l.0.len() by {
        if v.0 == l.0.len() {
            steps::lemma_no_use_at(x, at, v.1);
        }
    }
}

/// Slots that each come from one of two lists keep the evidence that they carry there.
pub proof fn lemma_last_join<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
)
    requires
        host_cache_evidences_are_last(s, l, sl.0) && host_cache_evidences_are_last(s, l, sl.1),
        sl.2.len() == sl.0.len() && sl.2.len() == sl.1.len(),
        forall|d: int, j: int|
            0 <= d < sl.2.len() && 0 <= j < sl.2[d].kept@.len() ==> sl.0[d].kept@.contains(
                #[trigger] sl.2[d].kept@[j],
            ) || sl.1[d].kept@.contains(sl.2[d].kept@[j]),
    ensures
        host_cache_evidences_are_last(s, l, sl.2),
{
    reveal(host_cache_evidences_are_last);
    assert forall|d: usize, j: int|
        d < sl.2.len() && 0 <= j < sl.2[d as int].kept@.len() implies kept_last(
        s,
        l,
        #[trigger] sl.2[d as int].kept@[j],
        d,
    ) && kept_holds(l.0, sl.2[d as int].kept@[j]) by {
        let y = sl.2[d as int].kept@[j];
        let from = if sl.0[d as int].kept@.contains(y) {
            sl.0
        } else {
            sl.1
        };
        let i = choose|i: int| 0 <= i < from[d as int].kept@.len() && from[d as int].kept@[i] == y;
        assert(kept_last(s, l, from[d as int].kept@[i], d));
    }
}

// ---------------------------------------------------------------- Which slots are filled
/// A kept slot of the list that a listed copy filled carries the evidence of a fill.
pub proof fn lemma_filled_used<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    sl: Seq<TransferSlots<B>>,
    d: int,
    y: TrackedHostCacheSlot<B>,
    u: (int, int),
)
    requires
        host_cache_evidences_are_last(s, l, sl),
        0 <= d < sl.len() && d <= usize::MAX && sl[d].kept@.contains(y),
        uses(l.0, B::slot(&y.slot).range.addrs(), u) && listed_action(l.0, u) is Keep,
    ensures
        y.filled@ is Some,
{
    reveal(host_cache_evidences_are_last);
    reveal(kept_last);
    let j = choose|j: int| 0 <= j < sl[d].kept@.len() && sl[d].kept@[j] == y;
    let dx = d as usize;
    assert(kept_last(s, l, sl[dx as int].kept@[j], dx));
}

/// Where every given slot is filled and there is one for each copy, every copy out of a slot takes
/// a filled one.
pub proof fn lemma_backs_all<B: Backend>(sl: Seq<TransferSlots<B>>, ws: Seq<EventWork>)
    requires
        forall|d: int, j: int|
            0 <= d < sl.len() && 0 <= j < sl[d].kept@.len() ==> (
            #[trigger] sl[d].kept@[j]).filled@ is Some,
        forall|d: usize|
            d < sl.len() ==> #[trigger] host_cache_copies_before(ws, d, ws.len() as int)
                <= sl[d as int].kept@.len(),
        forall|i: int|
            0 <= i < ws.len() && (#[trigger] ws[i]).work is RestoreCopy ==> (
            ws[i].owner matches LogOwner::Device(d) && d < sl.len()),
    ensures
        backs_filled(sl, ws, ws.len() as int),
{
    reveal(backs_filled);
    assert forall|i: int|
        0 <= i < ws.len() && (
        #[trigger] ws[i]).work is RestoreCopy implies host_cache_slot_of_event(
        sl,
        ws,
        i,
    ).filled@ is Some by {
        let d = ws[i].owner->Device_0;
        lemma_taken_mono(ws, d, i, ws.len() as int);
        let ks = sl[d as int].kept@;
        assert(host_cache_copies_before(ws, d, ws.len() as int) <= ks.len());
        assert(ks[ks.len() - 1 - host_cache_copies_before(ws, d, i)].filled@ is Some);
    }
}

/// `backs_filled` of a record's first `m` events gives it of the first `n`, for a record that went
/// out in part.
pub proof fn lemma_backs_first<B: Backend>(
    sl: Seq<TransferSlots<B>>,
    ws: Seq<EventWork>,
    n: int,
    m: int,
)
    requires
        n <= m,
    ensures
        backs_filled(sl, ws, m) ==> backs_filled(sl, ws, n),
{
    reveal(backs_filled);
}

} // verus!
