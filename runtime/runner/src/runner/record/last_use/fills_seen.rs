//! **A host unit was seen to finish once its upload is on the log**: the upload's call knew the
//! `Done` of its own fill or of a later unit of its record (`slot_uses_knew_earlier`).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports))]
use super::*;
#[cfg(verus_keep_ghost)]
use super::sent::is_last_upload_ticket;
#[cfg(verus_keep_ghost)]
use super::super::between::{
    finished_from, lemma_finished_at, lemma_finished_from, lemma_known_by, lemma_places_in_order,
};
#[cfg(verus_keep_ghost)]
use super::super::kept::{lemma_submission_logged, submissions_numbered};
#[cfg(verus_keep_ghost)]
use super::super::listed::{lemma_listed_entries, lemma_listed_fit, lemma_listed_logged, listed};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::SubmittedInvocation;

verus! {

/// **Host unit `i` of record `q`, or a later entry of its host, was seen to finish**, if upload
/// `up` comes after the unit in the record.
pub proof fn lemma_host_entry_finished<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    q: int,
    i: int,
    up: int,
)
    requires
        s.inv() && listed(k, s, l, d) && slot_uses_knew_earlier(s, (l.0, l.1)),
        0 <= q < l.0.len() && l.0[q].placed.len() == l.0[q].ws.len(),
        0 <= i < up < l.0[q].ws.len() && l.0[q].ws[i].work is Host && l.0[q].ws[up].work is Upload,
    ensures
        finished_from(s, l.0[q].placed[i].0, l.0[q].placed[i].1 as int),
{
    let x = l.0[q];
    let (ws, placed, u) = (x.ws, x.placed, (q, up));
    lemma_listed_logged(k, s, l, d);
    lemma_listed_entries(k, s, l, d);
    lemma_listed_fit(k, s, l, d, q);
    assert(ws[up].work is Upload && ws[i].work is Host);
    let fill = ws[up].work->Upload_fill as int;
    assert(fill_ok(ws, up, ws[up].owner->Device_0, fill));
    let at = ws[fill].work->Host_dst.addrs();
    assert(event_uses_slot(ws, up, at));
    assert(uses(l.0, at, u));
    lemma_knew_at(s, (l.0, l.1), at, u);
    let h = x.held[up];
    assert(knew_fill(s, x, up, h.1) && entry_known(entry_of(s, l.0, u)) == known_of(h.0, h.1)) by {
        reveal(use_knew);
    }
    reveal(knew_fill);
    reveal(fill_since);
    let j = choose|j: (int, int)| #[trigger] fill_since(s, x, up, j, h.1);
    assert(i <= j.0);
    let owner = ws[i].owner;
    assert(ws[j.0].owner == owner && ws[j.1].owner == owner);
    let (e0, e1) = (occurrence(x.k, ws[i]), occurrence(x.k, ws[j.0]));
    lemma_submission_logged(s, l.0, q, i);
    lemma_submission_logged(s, l.0, q, j.0);
    lemma_submission_logged(s, l.0, q, j.1);
    lemma_submission_logged(s, l.0, q, up);
    if i != j.0 {
        assert(events_in_order(x.k, ws));
        assert(ref_lt(e0, e1));
    }
    lemma_places_in_order(s, owner, (placed[i].1 as int, placed[j.0].1 as int), (e0, e1));
    let n = placed[j.1].1 as int;
    let ds = entry_dones(s.sid(), owner_id(s, owner), log_of(s, owner)[n]);
    assert(ds.subset_of(known_of(h.0, h.1))) by {
        broadcast use vstd::iset::group_iset_lemmas;

        reveal(known_of);
        let t = choose|t: int| 0 <= t < h.1.len() && h.1[t] == ds;
        assert forall|kn: Know| ds.contains(kn) implies known_of(h.0, h.1).contains(kn) by {
            assert(h.1[t].contains(kn));
        }
    }
    let by = (ws[up].owner, placed[up].1 as int);
    lemma_known_by(s, owner, n, by, occurrence(x.k, ws[j.1]));
    lemma_finished_at(s, owner, n, by);
    assert(ws[j.1].work is Host);
    lemma_finished_from(s, owner, placed[i].1 as int, n);
}

// ---------------------------------------------------------------- Slots that come back
/// One device's lists changed: every slot in them was there before, or comes with the evidence of
/// its last use.
pub proof fn lemma_last_set<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    sl: Seq<TransferSlots<B>>,
    d: usize,
    x: TransferSlots<B>,
)
    requires
        slots_last(s, l, sl) && d < sl.len(),
        forall|j: int|
            0 <= j < x.stage@.len() ==> sl[d as int].stage@.contains(#[trigger] x.stage@[j])
                || stage_last(s, l.0, x.stage@[j], d),
        forall|j: int|
            0 <= j < x.reads@.len() ==> sl[d as int].reads@.contains(#[trigger] x.reads@[j])
                || box_last(s, l, x.reads@[j], d),
    ensures
        slots_last(s, l, sl.update(d as int, x)),
{
    reveal(slots_last);
    let s2 = sl.update(d as int, x);
    assert forall|e: usize, j: int|
        e < s2.len() && 0 <= j < s2[e as int].stage@.len() implies stage_last(
        s,
        l.0,
        #[trigger] s2[e as int].stage@[j],
        e,
    ) by {
        if e != d {
            assert(stage_last(s, l.0, sl[e as int].stage@[j], e));
        } else if sl[d as int].stage@.contains(x.stage@[j]) {
            let i = choose|i: int|
                0 <= i < sl[d as int].stage@.len() && sl[d as int].stage@[i] == x.stage@[j];
            assert(stage_last(s, l.0, sl[d as int].stage@[i], d));
        }
    }
    assert forall|e: usize, j: int|
        e < s2.len() && 0 <= j < s2[e as int].reads@.len() implies box_last(
        s,
        l,
        #[trigger] s2[e as int].reads@[j],
        e,
    ) by {
        if e != d {
            assert(box_last(s, l, sl[e as int].reads@[j], e));
        } else if sl[d as int].reads@.contains(x.reads@[j]) {
            let i = choose|i: int|
                0 <= i < sl[d as int].reads@.len() && sl[d as int].reads@[i] == x.reads@[j];
            assert(box_last(s, l, sl[d as int].reads@[i], d));
        }
    }
}

/// An upload's ticket stays the ticket of its event as the logs grow.
pub proof fn lemma_up_grew<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    t: (usize, B::Ticket),
    u: (int, int),
)
    requires
        slot_uses_knew_earlier(s.0, l),
        entries_stay(s.0, s.1),
        is_last_upload_ticket(s.0, l.0, t, u),
    ensures
        is_last_upload_ticket(s.1, l.0, t, u),
{
    let at = B::ticket_slot(&t.1)->Some_0.range.addrs();
    assert(uses(l.0, at, u)) by {
        reveal(upload_is_last_use);
    }
    lemma_knew_at(s.0, l, at, u);
}

/// **The staging slot that came back with a ticket carries the evidence of its last use**: the
/// ticket's completion.
pub proof fn lemma_stage_of_ticket<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    x: StagingSlot<B>,
    t: (usize, B::Ticket),
    u: (int, int),
)
    requires
        is_last_upload_ticket(s, recs, t, u),
        B::ticket_slot(&t.1) == Some(B::slot(&x.slot)),
        x.last@ matches Some(c) && dones_of(tokens(&t.1), dones(&c)),
    ensures
        stage_last(s, recs, x, t.0),
{
    let c = x.last@->Some_0;
    crate::runner::sides::lemma_dones_of_entry(
        s.sid(),
        owner_id(s, log_owner_of(recs, u)),
        entry_of(s, recs, u),
        dones(&c),
    );
    steps::lemma_stage_back(s, recs, x, u, t.0);
}

/// **A listed host read knew the readback whose bytes it read.**
pub proof fn lemma_read_knew<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    x: LoggedHostRead,
)
    requires
        super::super::listed::read_listed(s, recs, x) && submissions_numbered(recs),
        s.hosts()[x.j as int].host() == x.src.device() && x.src.len() > 0,
        s.hosts()[x.j as int].log()[x.n as int] is Op
            && s.hosts()[x.j as int].log()[x.n as int]->Op_at == x.at,
        ref_lt(x.rb.0, x.at),
    ensures
        read_knew(s, recs, x),
{
    let v = super::super::listed::lemma_read_listed_terms(s, recs, x);
    assert(recs[v.0].k == v.0) by {
        reveal(submissions_numbered);
    }
    assert(event_uses_slot(recs[v.0].ws, v.1, x.src.addrs()));
    assert(uses(recs, x.src.addrs(), v));
    reveal(own_readback);
    assert(own_readback(s, recs, x, v));
    reveal(read_knew);
}

/// The evidence of an outbox stays the evidence of its last use as the logs grow.
pub proof fn lemma_box_grew<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: Outbox<B>,
    d: usize,
)
    requires
        slot_uses_knew_earlier(s.0, l) && entries_stay(s.0, s.1),
        box_last(s.0, l, x, d),
    ensures
        box_last(s.1, l, x, d),
{
    assert(l.0.subrange(0, l.0.len() as int) =~= l.0);
    assert(l.1.subrange(0, l.1.len() as int) =~= l.1);
    lemma_box_grows(s, l, l, x, d);
}

/// What `log_owner_of` is, for readers outside this module.
pub proof fn lemma_owner_of_is<'a>(recs: Seq<InvocationSubmission<'a>>, u: (int, int))
    ensures
        log_owner_of(recs, u) == recs[u.0].ws[u.1].owner,
{
}

/// What `read_done` is, for readers outside this module.
pub proof fn lemma_read_done_entry<B: Backend>(s: Sides<B>, x: LoggedHostRead)
    ensures
        read_done(s, x) == entry_dones(
            s.sid(),
            s.hosts()[x.j as int].host(),
            s.hosts()[x.j as int].log()[x.n as int],
        ),
{
}

} // verus!
