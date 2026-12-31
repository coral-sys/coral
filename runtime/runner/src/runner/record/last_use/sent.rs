//! **What a session keeps of its slots when a record goes out**, for a session that takes the
//! record's slots out of its free ones: which slots a record used (`lemma_use_given`,
//! `lemma_unused`), what its tickets carry (`lemma_new_upload_last_use`,
//! `lemma_new_readback_last_use`), that an upload in flight stays the last use of its slot
//! (`lemma_up_stays`), and the evidence of slots put together or taken apart (`lemma_last_of`).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports))]
#[cfg(verus_keep_ghost)]
use super::steps::{
    lemma_new_uses_are_last, lemma_unused_slot_in_flight, lemma_last_kept, lemma_new_use,
    lemma_no_use, slot_unused_by_record, record_facts, slot_dev, slot_index_from_top,
};
use super::*;
#[cfg(verus_keep_ghost)]
use super::between::{
    lemma_back_ticket, lemma_up_ticket, listed_events, same_tickets, submission_matches_record,
};
use super::between::{DeviceTickets, SubmissionStates};

verus! {

// ---------------------------------------------------------------- Lists of slots
/// `slots_apart`, from its clauses.
pub proof fn lemma_slots_apart<B: Backend>(sl: Seq<TransferSlots<B>>)
    requires
        forall|d: int, j: int|
            0 <= d < sl.len() && 0 <= j < sl[d].stage@.len() ==> B::slot(
                &(#[trigger] sl[d].stage@[j]).slot,
            ).range.len() > 0,
        forall|d: int, j: int|
            0 <= d < sl.len() && 0 <= j < sl[d].reads@.len() ==> B::slot(
                &(#[trigger] sl[d].reads@[j]).slot,
            ).range.len() > 0,
        forall|d: int, j: int, d2: int, j2: int|
            0 <= d < sl.len() && 0 <= d2 < sl.len() && 0 <= j < sl[d].stage@.len() && 0 <= j2
                < sl[d2].stage@.len() && B::slot(&(#[trigger] sl[d].stage@[j]).slot).range.addrs()
                == B::slot(&(#[trigger] sl[d2].stage@[j2]).slot).range.addrs() ==> d == d2 && j
                == j2,
        forall|d: int, j: int, d2: int, j2: int|
            0 <= d < sl.len() && 0 <= d2 < sl.len() && 0 <= j < sl[d].reads@.len() && 0 <= j2
                < sl[d2].reads@.len() && B::slot(&(#[trigger] sl[d].reads@[j]).slot).range.addrs()
                == B::slot(&(#[trigger] sl[d2].reads@[j2]).slot).range.addrs() ==> d == d2 && j
                == j2,
        forall|d: int, j: int, d2: int, j2: int|
            0 <= d < sl.len() && 0 <= d2 < sl.len() && 0 <= j < sl[d].stage@.len() && 0 <= j2
                < sl[d2].reads@.len() ==> B::slot(&(#[trigger] sl[d].stage@[j]).slot).range.addrs()
                != B::slot(&(#[trigger] sl[d2].reads@[j2]).slot).range.addrs(),
    ensures
        slots_apart(sl),
{
    reveal(slots_apart);
}

/// **Slots put together or taken apart keep their evidence**: each of `c` is one of `a` or of `b`,
/// on the same device.
pub proof fn lemma_last_of<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    a: Seq<TransferSlots<B>>,
    b: Seq<TransferSlots<B>>,
    c: Seq<TransferSlots<B>>,
)
    requires
        slots_last(s, l, a) && slots_last(s, l, b),
        c.len() == a.len() && c.len() == b.len(),
        forall|d: int, j: int|
            0 <= d < c.len() && 0 <= j < c[d].stage@.len() ==> a[d].stage@.contains(
                #[trigger] c[d].stage@[j],
            ) || b[d].stage@.contains(c[d].stage@[j]),
        forall|d: int, j: int|
            0 <= d < c.len() && 0 <= j < c[d].reads@.len() ==> a[d].reads@.contains(
                #[trigger] c[d].reads@[j],
            ) || b[d].reads@.contains(c[d].reads@[j]),
    ensures
        slots_last(s, l, c),
{
    reveal(slots_last);
}

// ---------------------------------------------------------------- What a record used
/// `at` is where a slot of `sl` lies.
// verus-lint: allow(no-new-open-spec): opaque: two quantifiers over the lists; the session reveals it to find the slot's home
#[verifier::opaque]
pub open spec fn slot_among<B: Backend>(sl: Seq<TransferSlots<B>>, at: ISet<Addr>) -> bool {
    ||| exists|d: int, j: int|
        0 <= d < sl.len() && 0 <= j < sl[d].stage@.len() && B::slot(
            &(#[trigger] sl[d].stage@[j]).slot,
        ).range.addrs() == at
    ||| exists|d: int, j: int|
        0 <= d < sl.len() && 0 <= j < sl[d].reads@.len() && B::slot(
            &(#[trigger] sl[d].reads@[j]).slot,
        ).range.addrs() == at
    ||| exists|d: int, j: int|
        0 <= d < sl.len() && 0 <= j < sl[d].kept@.len() && B::slot(
            &(#[trigger] sl[d].kept@[j]).slot,
        ).range.addrs() == at
}

/// **A use in the list with the new record is an old one, or it is of a slot that the record was
/// given.**
pub proof fn lemma_use_given<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: InvocationSubmission<'a>,
    sl: Seq<TransferSlots<B>>,
    at: ISet<Addr>,
    u: (int, int),
)
    requires
        record_facts(k, s, l, x, sl),
        uses(l.0.push(x), at, u),
    ensures
        (u.0 < l.0.len() && uses(l.0, at, u)) || slot_among(sl, at),
{
    reveal(slot_among);
    if u.0 < l.0.len() {
        assert(l.0.push(x)[u.0] == l.0[u.0]);
    } else {
        assert(l.0.push(x)[u.0] == x);
        lemma_new_use(k, s, l, x, sl, u.1, at);
        let d = slot_dev(x.ws, u.1) as int;
        let (st, rs) = (sl[d].stage@, sl[d].reads@);
        if is_host_cache_copy(x.ws[u.1].work) {
            let ks = sl[d].kept@;
            assert(B::slot(
                &ks[ks.len() - 1 - host_cache_copies_before(x.ws, d as usize, u.1)].slot,
            ).range.addrs() == at);
        } else if x.ws[u.1].work is Read {
            assert(B::slot(&rs[rs.len() - 1 - slot_index_from_top(x.ws, u.1)].slot).range.addrs()
                == at);
        } else {
            assert(B::slot(&st[st.len() - 1 - slot_index_from_top(x.ws, u.1)].slot).range.addrs()
                == at);
        }
    }
}

/// **A record uses no slot that it was not given.**
pub proof fn lemma_unused<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: InvocationSubmission<'a>,
    sl: Seq<TransferSlots<B>>,
    at: ISet<Addr>,
)
    requires
        record_facts(k, s, l, x, sl),
        !slot_among(sl, at),
    ensures
        slot_unused_by_record(x, at),
{
    let p = l.0.len() as int;
    assert(l.0.push(x)[p] == x);
    assert forall|i: int| 0 <= i < x.placed.len() && i < x.ws.len() implies !(
    #[trigger] event_uses_slot(x.ws, i, at)) by {
        if event_uses_slot(x.ws, i, at) {
            lemma_use_given(k, s, l, x, sl, at, (p, i));
        }
    }
    lemma_no_use(x, at);
}

// ---------------------------------------------------------------- What the tickets carry
/// What a session keeps of an upload's ticket `t`: it is of event `u` of the list, the last use of
/// the slot it holds.
// verus-lint: allow(no-new-open-spec): three equations over the list, which the session states of its tickets
pub open spec fn is_last_upload_ticket<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    t: (usize, B::Ticket),
    u: (int, int),
) -> bool {
    &&& upload_is_last_use(recs, B::ticket_slot(&t.1)->Some_0.range.addrs(), u) && log_owner_of(
        recs,
        u,
    ) == LogOwner::Device(t.0)
    &&& tokens(&t.1) == entry_tokens(
        s.sid(),
        owner_id(s, log_owner_of(recs, u)),
        entry_of(s, recs, u),
    )
}

/// **The ticket of the new record's upload `j`** is of its own event, the last use of its slot.
pub proof fn lemma_new_upload_last_use<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: InvocationSubmission<'a>,
    h: SubmissionStates<B>,
    t: InvocationTickets<B>,
    f: DeviceTickets<B>,
    j: int,
)
    requires
        record_facts(k, h.s, l, x, h.sl.0),
        submission_matches_record(h, x.ws, t) && same_tickets(x.ws, t, f),
        t.placed@ == x.placed && x.placed.len() == x.ws.len(),
        0 <= j < f.uploads@.len(),
    ensures
        is_last_upload_ticket(
            h.s.1,
            l.0.push(x),
            f.uploads@[j],
            (l.0.len() as int, listed_events(x.ws, false, x.ws.len() as int)[j] as int),
        ),
{
    lemma_up_ticket(h, x.ws, t, f, j);
    let i = listed_events(x.ws, false, x.ws.len() as int)[j] as int;
    let at = B::ticket_slot(&f.uploads@[j].1)->Some_0.range.addrs();
    assert(l.0.push(x)[l.0.len() as int] == x);
    assert(event_uses_slot(x.ws, i, at));
    lemma_new_uses_are_last(k, h.s, l, x, h.sl.0, i, at);
}

/// The ticket of the new record's readback `j` holds an outbox whose last use is that readback.
pub proof fn lemma_new_readback_last_use<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: InvocationSubmission<'a>,
    h: SubmissionStates<B>,
    t: InvocationTickets<B>,
    f: DeviceTickets<B>,
    j: int,
)
    requires
        record_facts(k, h.s, l, x, h.sl.0),
        submission_matches_record(h, x.ws, t) && same_tickets(x.ws, t, f),
        x.placed.len() == x.ws.len(),
        0 <= j < f.reads@.len(),
    ensures
        readback_is_last_use(
            l.0.push(x),
            B::ticket_slot(&f.reads@[j].1)->Some_0.range.addrs(),
            (l.0.len() as int, listed_events(x.ws, true, x.ws.len() as int)[j] as int),
        ),
{
    lemma_back_ticket(h, x.ws, t, f, j);
    let i = listed_events(x.ws, true, x.ws.len() as int)[j] as int;
    let at = B::ticket_slot(&f.reads@[j].1)->Some_0.range.addrs();
    assert(event_uses_slot(x.ws, i, at));
    lemma_new_uses_are_last(k, h.s, l, x, h.sl.0, i, at);
}

/// **An upload in flight stays the last use of its slot** when the new record does not use that
/// slot, and its ticket stays that of its entry.
pub proof fn lemma_up_stays<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: InvocationSubmission<'a>,
    t: (usize, B::Ticket),
    u: (int, int),
)
    requires
        slot_uses_knew_earlier(s.0, l),
        entries_stay(s.0, s.1),
        is_last_upload_ticket(s.0, l.0, t, u),
        slot_unused_by_record(x, B::ticket_slot(&t.1)->Some_0.range.addrs()),
    ensures
        is_last_upload_ticket(s.1, l.0.push(x), t, u),
{
    let at = B::ticket_slot(&t.1)->Some_0.range.addrs();
    lemma_unused_slot_in_flight(l.0, x, at, u);
    assert(uses(l.0, at, u)) by {
        reveal(upload_is_last_use);
    }
    assert(l.0.push(x).subrange(0, l.0.len() as int) =~= l.0);
    lemma_knew_at(s.0, l, at, u);
    lemma_uses_grow(s, l.0, l.0.push(x), at, u);
}

// ---------------------------------------------------------------- A session that ended
/// The list's uses still know what they knew, once the session ended with nothing submitted.
pub proof fn lemma_knew_ended<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
)
    requires
        slot_uses_knew_earlier(s.0, l),
        s.1.devices() == s.0.devices() && s.1.hosts() == s.0.hosts() && s.1.sid() == s.0.sid()
            && s.1.uses_copy_stream() == s.0.uses_copy_stream(),
    ensures
        slot_uses_knew_earlier(s.1, l),
{
    let none = Seq::<TransferSlots<B>>::empty();
    assert(slots_last(s.0, l, none)) by {
        reveal(slots_last);
    }
    lemma_last_kept(s, l, none);
}

} // verus!
