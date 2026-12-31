//! **The kept slots between two records**, for a session that takes them out of a list, orders them
//! anew and puts them back: each fits its device (`kept_one`), carries the evidence of its last
//! uses (`host_cache_evidences_are_last`), and that evidence is of the list
//! (`all_host_cache_evidence_listed`).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports))]
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::kept_one;
#[cfg(verus_keep_ghost)]
use super::super::last_use::kept_last::{
    lemma_last_fresh, lemma_last_join, lemma_last_part, lemma_last_put, lemma_no_kept_slot,
};
#[cfg(verus_keep_ghost)]
use super::super::last_use::{host_cache_evidences_are_last, kept_apart, kept_holds, kept_last};
#[cfg(verus_keep_ghost)]
use super::super::listed::{
    done_listed, lemma_done_listed_read, lemma_done_listed_record, lemma_done_listed_same, listed,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::SubmittedInvocation;

verus! {

/// **Without a kept slot** all that is asked of kept slots holds: a startup that has none, or a
/// session that keeps none.
pub proof fn lemma_kept_none<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    sl: Seq<TransferSlots<B>>,
    e: EventRef,
)
    requires
        forall|d: int| 0 <= d < sl.len() ==> (#[trigger] sl[d]).kept@.len() == 0,
    ensures
        host_cache_evidences_are_last(s, l, sl) && kept_apart(sl) && kept_good(s, sl, e)
            && all_host_cache_evidence_listed(s, sl, l.0, l.1),
{
    lemma_no_kept_slot(s, l, sl);
    kept_slots::lemma_none_kept(s, sl, e);
    reveal(all_host_cache_evidence_listed);
}

/// **Kept slots as verified startup gives them**, made by their devices' handles on their hosts,
/// with no evidence: before the first record all that is asked of them holds.
pub proof fn lemma_kept_fresh<'a, B: Backend>(s: Sides<B>, sl: Seq<TransferSlots<B>>)
    requires
        forall|d: int, j: int|
            0 <= d < sl.len() && 0 <= j < sl[d].kept@.len() ==> {
                let (x, v, h) = (#[trigger]
                    sl[d].kept@[j],
                    B::slot(&sl[d].kept@[j].slot),
                    s.devices()[d].view(),
                );
                x.filled@ is None && x.sent@ is None && v.device == h.device && v.on == (
                    s.sid(),
                    h.device,
                    h.number,
                ) && h.hosts.contains(v.range.device()) && !v.one_copy
            },
    ensures
        host_cache_evidences_are_last(
            s,
            (Seq::<InvocationSubmission<'a>>::empty(), Seq::<LoggedHostRead>::empty()),
            sl,
        ),
        kept_good(s, sl, record_start(0)),
        all_host_cache_evidence_listed(
            s,
            sl,
            Seq::<InvocationSubmission<'a>>::empty(),
            Seq::<LoggedHostRead>::empty(),
        ),
{
    lemma_last_fresh::<B>(s, sl);
    reveal(kept_good);
    reveal(all_host_cache_evidence_listed);
    assert forall|d: int, j: int| 0 <= d < sl.len() && 0 <= j < sl[d].kept@.len() implies kept_one(
        s,
        d,
        #[trigger] sl[d].kept@[j],
        record_start(0),
    ) by {
        reveal(kept_one);
        lemma_known_before_empty(record_start(0));
    }
}

/// **Kept slots taken out of a list, left in it or put in another order** are what they were.
pub proof fn lemma_kept_part<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    e: EventRef,
)
    requires
        sl.1.len() == sl.0.len(),
        forall|d: int, j: int|
            0 <= d < sl.1.len() && 0 <= j < sl.1[d].kept@.len() ==> sl.0[d].kept@.contains(
                #[trigger] sl.1[d].kept@[j],
            ),
    ensures
        host_cache_evidences_are_last(s, l, sl.0) ==> host_cache_evidences_are_last(s, l, sl.1),
        kept_good(s, sl.0, e) ==> kept_good(s, sl.1, e),
        all_host_cache_evidence_listed(s, sl.0, l.0, l.1) ==> all_host_cache_evidence_listed(
            s,
            sl.1,
            l.0,
            l.1,
        ),
{
    lemma_last_part(s, l, sl);
    reveal(kept_good);
    reveal(all_host_cache_evidence_listed);
    assert forall|d: int, j: int| 0 <= d < sl.1.len() && 0 <= j < sl.1[d].kept@.len() implies (
    kept_good(s, sl.0, e) ==> kept_one(s, d, #[trigger] sl.1[d].kept@[j], e)) && (
    all_host_cache_evidence_listed(s, sl.0, l.0, l.1) ==> one_listed(
        s,
        sl.1[d].kept@[j],
        l.0,
        l.1,
    )) by {
        let i = choose|i: int| 0 <= i < sl.0[d].kept@.len() && sl.0[d].kept@[i] == sl.1[d].kept@[j];
        if kept_good(s, sl.0, e) {
            assert(kept_one(s, d, sl.0[d].kept@[i], e));
        }
        if all_host_cache_evidence_listed(s, sl.0, l.0, l.1) {
            assert(one_listed(s, sl.0[d].kept@[i], l.0, l.1));
        }
    }
}

/// **One kept slot put back** on top of device `d`'s.
pub proof fn lemma_kept_put<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    d: usize,
    y: TrackedHostCacheSlot<B>,
    e: EventRef,
)
    requires
        host_cache_evidences_are_last(s, l, sl.0) && kept_good(s, sl.0, e)
            && all_host_cache_evidence_listed(s, sl.0, l.0, l.1),
        d < sl.0.len() && sl.1.len() == sl.0.len() && sl.1[d as int].kept@
            == sl.0[d as int].kept@.push(y),
        forall|c: int|
            0 <= c < sl.0.len() && c != d ==> (#[trigger] sl.1[c]).kept@ == sl.0[c].kept@,
        kept_last(s, l, y, d) && kept_holds(l.0, y) && kept_one(s, d as int, y, e) && one_listed(
            s,
            y,
            l.0,
            l.1,
        ),
    ensures
        host_cache_evidences_are_last(s, l, sl.1) && kept_good(s, sl.1, e)
            && all_host_cache_evidence_listed(s, sl.1, l.0, l.1),
{
    lemma_last_put(s, l, sl, d, y);
    reveal(kept_good);
    reveal(all_host_cache_evidence_listed);
    assert forall|c: int, j: int|
        0 <= c < sl.1.len() && 0 <= j < sl.1[c].kept@.len() implies kept_one(
        s,
        c,
        #[trigger] sl.1[c].kept@[j],
        e,
    ) && one_listed(s, sl.1[c].kept@[j], l.0, l.1) by {
        if c != d || j < sl.0[c].kept@.len() {
            assert(sl.1[c].kept@[j] == sl.0[c].kept@[j]);
            assert(kept_one(s, c, sl.0[c].kept@[j], e) && one_listed(
                s,
                sl.0[c].kept@[j],
                l.0,
                l.1,
            ));
        }
    }
}

/// A kept slot still fits its device as the logs grow and later records come next.
pub proof fn lemma_kept_one_grew<B: Backend>(
    s: (Sides<B>, Sides<B>),
    d: int,
    x: TrackedHostCacheSlot<B>,
    k: (nat, nat),
)
    requires
        grew(s.0, s.1) && k.0 <= k.1 && 0 <= d < s.0.devices().len(),
        kept_one(s.0, d, x, record_start(k.0)),
    ensures
        kept_one(s.1, d, x, record_start(k.1)),
{
    reveal(kept_one);
    lemma_grew_facts(s.0, s.1);
    reveal(same_handle);
    assert(same_handle(s.0.devices()[d].view(), s.1.devices()[d].view()));
    let (f, g) = (last_sets::<B>(x.filled@), last_sets::<B>(x.sent@));
    assert(sets_ok(s.0, f, k.0) && sets_ok(s.0, g, k.0)) by {
        reveal(sets_ok);
    }
    lemma_sets_grew(s.0, s.1, f, k.0, k.1);
    lemma_sets_grew(s.0, s.1, g, k.0, k.1);
    reveal(sets_ok);
}

/// Every kept slot still fits its device as the logs grow and later records come next.
pub proof fn lemma_kept_good_grew<B: Backend>(
    s: (Sides<B>, Sides<B>),
    sl: Seq<TransferSlots<B>>,
    k: (nat, nat),
)
    requires
        grew(s.0, s.1) && k.0 <= k.1 && sl.len() <= s.0.devices().len(),
        kept_good(s.0, sl, record_start(k.0)),
    ensures
        kept_good(s.1, sl, record_start(k.1)),
{
    reveal(kept_good);
    assert forall|d: int, j: int| 0 <= d < sl.len() && 0 <= j < sl[d].kept@.len() implies kept_one(
        s.1,
        d,
        #[trigger] sl[d].kept@[j],
        record_start(k.1),
    ) by {
        lemma_kept_one_grew(s, d, sl[d].kept@[j], k);
    }
}

/// **The slot of an ended ticket fits its device**: `y` lies where `x` lay, and each piece of its
/// evidence is one that `x` had or the end `c`, which is of the session and good
/// (`lemma_ticket_done`).
pub proof fn lemma_kept_one_back<B: Backend>(
    s: Sides<B>,
    d: int,
    xy: (TrackedHostCacheSlot<B>, TrackedHostCacheSlot<B>),
    c: B::Completed,
    k: nat,
)
    requires
        kept_one(s, d, xy.0, record_start(k)),
        c.done().sid() == s.sid() && sets_ok(s, last_sets::<B>(Some(c)), k),
        ({
            let (v, w) = (B::slot(&xy.0.slot), B::slot(&xy.1.slot));
            w.range == v.range && w.device == v.device && w.on == v.on && !w.one_copy
        }),
        xy.1.filled@ == xy.0.filled@ || xy.1.filled@ == Some(c),
        xy.1.sent@ == xy.0.sent@ || xy.1.sent@ == Some(c),
    ensures
        kept_one(s, d, xy.1, record_start(k)),
{
    reveal(kept_one);
    reveal(sets_ok);
}

/// **The evidence of an ended ticket's slot is listed**: each piece that `x` had was, and the end
/// `c` is that of a listed event (`lemma_kept_home`).
pub proof fn lemma_listed_back<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    xy: (TrackedHostCacheSlot<B>, TrackedHostCacheSlot<B>),
    c: B::Completed,
)
    requires
        one_listed(s, xy.0, l.0, l.1) && done_listed(s, l.0, l.1, c.done().tokens()),
        xy.1.filled@ == xy.0.filled@ || xy.1.filled@ == Some(c),
        xy.1.sent@ == xy.0.sent@ || xy.1.sent@ == Some(c),
    ensures
        one_listed(s, xy.1, l.0, l.1),
{
}

// ---------------------------------------------------------------- As the logs and the list grow
/// Where each listed `Done` stays a listed one, the kept slots' evidence stays listed, of one slot
/// and of every list of them.
pub(super) proof fn lemma_listed_if<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
    recs2: Seq<InvocationSubmission<'a>>,
    reads2: Seq<LoggedHostRead>,
)
    requires
        forall|ts: ISet<Know>|
            done_listed(s.0, recs, reads, ts) ==> #[trigger] done_listed(s.1, recs2, reads2, ts),
    ensures
        forall|z: TrackedHostCacheSlot<B>|
            one_listed(s.0, z, recs, reads) ==> #[trigger] one_listed(s.1, z, recs2, reads2),
        forall|sl: Seq<TransferSlots<B>>|
            all_host_cache_evidence_listed(s.0, sl, recs, reads)
                ==> #[trigger] all_host_cache_evidence_listed(s.1, sl, recs2, reads2),
{
    reveal(all_host_cache_evidence_listed);
    assert forall|sl: Seq<TransferSlots<B>>|
        all_host_cache_evidence_listed(
            s.0,
            sl,
            recs,
            reads,
        ) implies #[trigger] all_host_cache_evidence_listed(s.1, sl, recs2, reads2) by {
        assert forall|d: int, j: int|
            0 <= d < sl.len() && 0 <= j < sl[d].kept@.len() implies one_listed(
            s.1,
            #[trigger] sl[d].kept@[j],
            recs2,
            reads2,
        ) by {
            assert(one_listed(s.0, sl[d].kept@[j], recs, reads));
        }
    }
}

/// The kept slots' evidence stays listed over a call that moved no log, as `lemma_evidence_quiet`.
pub proof fn lemma_kept_listed_quiet<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
)
    requires
        listed(k, s.0, l, d),
        grew(s.0, s.1) && same_logs(s.0, s.1),
    ensures
        forall|z: TrackedHostCacheSlot<B>|
            one_listed(s.0, z, l.0, l.1) ==> #[trigger] one_listed(s.1, z, l.0, l.1),
        forall|sl: Seq<TransferSlots<B>>|
            all_host_cache_evidence_listed(s.0, sl, l.0, l.1)
                ==> #[trigger] all_host_cache_evidence_listed(s.1, sl, l.0, l.1),
{
    reveal(grew);
    assert forall|ts: ISet<Know>| done_listed(s.0, l.0, l.1, ts) implies #[trigger] done_listed(
        s.1,
        l.0,
        l.1,
        ts,
    ) by {
        lemma_done_listed_same(k, s, l, d, ts);
    }
    lemma_listed_if(s, l.0, l.1, l.0, l.1);
}

/// The kept slots' evidence stays listed over a host read, which joins the reads, as
/// `lemma_evidence_read`.
pub proof fn lemma_kept_listed_read<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    y: LoggedHostRead,
)
    requires
        listed(k, s.0, l, d),
        grew(s.0, s.1),
        y.j < s.0.hosts().len(),
        s.1.devices() == s.0.devices(),
        s.1.hosts()[y.j as int].log() == s.0.hosts()[y.j as int].log().push(
            s.1.hosts()[y.j as int].log().last(),
        ),
        forall|j2: int|
            0 <= j2 < s.0.hosts().len() && j2 != y.j ==> #[trigger] s.1.hosts()[j2]
                == s.0.hosts()[j2],
    ensures
        forall|z: TrackedHostCacheSlot<B>|
            one_listed(s.0, z, l.0, l.1) ==> #[trigger] one_listed(s.1, z, l.0, l.1.push(y)),
        forall|sl: Seq<TransferSlots<B>>|
            all_host_cache_evidence_listed(s.0, sl, l.0, l.1)
                ==> #[trigger] all_host_cache_evidence_listed(s.1, sl, l.0, l.1.push(y)),
{
    reveal(grew);
    assert forall|ts: ISet<Know>| done_listed(s.0, l.0, l.1, ts) implies #[trigger] done_listed(
        s.1,
        l.0,
        l.1.push(y),
        ts,
    ) by {
        lemma_done_listed_read(k, s, l, d, y, ts);
    }
    lemma_listed_if(s, l.0, l.1, l.0, l.1.push(y));
}

/// The kept slots' evidence stays listed over a record, which joins the list, as
/// `lemma_evidence_sent`: for the slots that it left and for those that it was not given
/// (`lemma_kept_part`).
pub proof fn lemma_kept_listed_sent<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    x: InvocationSubmission<'a>,
)
    requires
        listed(k, s.0, l, d),
        placed_ok(s, x.k, x.ws, x.placed, x.placed.len() as int),
        same_owners(s.0, s.1),
    ensures
        forall|z: TrackedHostCacheSlot<B>|
            one_listed(s.0, z, l.0, l.1) ==> #[trigger] one_listed(s.1, z, l.0.push(x), l.1),
        forall|sl: Seq<TransferSlots<B>>|
            all_host_cache_evidence_listed(s.0, sl, l.0, l.1)
                ==> #[trigger] all_host_cache_evidence_listed(s.1, sl, l.0.push(x), l.1),
{
    reveal(grew);
    assert forall|ts: ISet<Know>| done_listed(s.0, l.0, l.1, ts) implies #[trigger] done_listed(
        s.1,
        l.0.push(x),
        l.1,
        ts,
    ) by {
        lemma_done_listed_record(k, s, l, d, x, ts);
    }
    lemma_listed_if(s, l.0, l.1, l.0.push(x), l.1);
}

// ---------------------------------------------------------------- A record that goes out
/// **The slot of ticket `j`** is one of those that its device was given. It still lies there, and
/// holds what the event says.
pub proof fn lemma_kept_slot<B: Backend>(
    x: SubmissionStates<B>,
    ws: Seq<EventWork>,
    t: InvocationTickets<B>,
    j: int,
)
    requires
        submission_matches_record(x, ws, t),
        0 <= j < t.kept@.len(),
    ensures
        ({
            let i = t.kept_events@[j] as int;
            let y = host_cache_slot_of_event(x.sl.0, ws, i);
            &&& t.kept@[j].0 < x.sl.0.len() && x.sl.0[t.kept@[j].0 as int].kept@.contains(y)
            &&& B::ticket_slot(&t.kept@[j].1) matches Some(v) && v.range == B::slot(&y.slot).range
                && v.device == B::slot(&y.slot).device && v.on == B::slot(&y.slot).on && !v.one_copy
                && match ws[i].work {
                Doing::Keep { .. } => v.holds == Some(occurrence(x.k, ws[i])),
                Doing::RestoreCopy { .. } => v.holds == B::slot(&y.slot).holds,
                _ => false,
            }
        }),
{
    lemma_kept_right(x, ws, t, j);
    let i = t.kept_events@[j] as int;
    let d = t.kept@[j].0;
    let ks = x.sl.0[d as int].kept@;
    let n = ks.len() - 1 - host_cache_copies_before(ws, d, i);
    assert(0 <= n < ks.len() && ks[n] == host_cache_slot_of_event(x.sl.0, ws, i));
}

/// What `lemma_kept_left` asks of the slots left, from a whole record.
pub proof fn lemma_kept_left_all<B: Backend>(
    s: Sides<B>,
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    rec: (nat, Seq<EventWork>),
    placed: Seq<(LogOwner, nat)>,
    t: InvocationTickets<B>,
)
    requires
        kept_so_far(s, sl, rec, placed, t, rec.1.len() as int),
    ensures
        t.kept@.len() == t.host_cache_evidence@.len(),
        sl.1.len() == sl.0.len(),
        forall|d: usize|
            #![trigger sl.1[d as int]]
            d < sl.0.len() ==> sl.1[d as int].kept@.len() + host_cache_copies_before(
                rec.1,
                d,
                rec.1.len() as int,
            ) <= sl.0[d as int].kept@.len() && sl.1[d as int].kept@.is_prefix_of(
                sl.0[d as int].kept@,
            ),
{
    reveal(kept_so_far);
}

/// **Two lists of kept slots joined**: what a record left, and what it was not given.
pub proof fn lemma_kept_join<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    sl: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    e: EventRef,
)
    requires
        host_cache_evidences_are_last(s, l, sl.0) && kept_good(s, sl.0, e)
            && all_host_cache_evidence_listed(s, sl.0, l.0, l.1),
        host_cache_evidences_are_last(s, l, sl.1) && kept_good(s, sl.1, e)
            && all_host_cache_evidence_listed(s, sl.1, l.0, l.1),
        sl.2.len() == sl.0.len() && sl.2.len() == sl.1.len(),
        forall|d: int, j: int|
            0 <= d < sl.2.len() && 0 <= j < sl.2[d].kept@.len() ==> sl.0[d].kept@.contains(
                #[trigger] sl.2[d].kept@[j],
            ) || sl.1[d].kept@.contains(sl.2[d].kept@[j]),
    ensures
        host_cache_evidences_are_last(s, l, sl.2) && kept_good(s, sl.2, e)
            && all_host_cache_evidence_listed(s, sl.2, l.0, l.1),
{
    lemma_last_join(s, l, sl);
    assert forall|d: int, j: int|
        0 <= d < sl.2.len() && 0 <= j < sl.2[d].kept@.len() implies kept_one(
        s,
        d,
        #[trigger] sl.2[d].kept@[j],
        e,
    ) && one_listed(s, sl.2[d].kept@[j], l.0, l.1) by {
        let y = sl.2[d].kept@[j];
        if sl.0[d].kept@.contains(y) {
            lemma_kept_in(s, l, sl.0, d, y, e);
        } else {
            lemma_kept_in(s, l, sl.1, d, y, e);
        }
    }
    reveal(kept_good);
    reveal(all_host_cache_evidence_listed);
}

/// One kept slot of a list.
pub proof fn lemma_kept_in<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    sl: Seq<TransferSlots<B>>,
    d: int,
    y: TrackedHostCacheSlot<B>,
    e: EventRef,
)
    requires
        0 <= d < sl.len() && sl[d].kept@.contains(y),
    ensures
        kept_good(s, sl, e) ==> kept_one(s, d, y, e),
        all_host_cache_evidence_listed(s, sl, l.0, l.1) ==> one_listed(s, y, l.0, l.1),
{
    reveal(kept_good);
    reveal(all_host_cache_evidence_listed);
    let i = choose|i: int| 0 <= i < sl[d].kept@.len() && sl[d].kept@[i] == y;
    assert(sl[d].kept@[i] == y);
}

} // verus!
