//! **What every use of a slot knew, in the words of the logs** (`lemma_slots_in_logs`): from
//! `slot_uses_knew_earlier`, two uses of one slot or outbox are joined through the logs
//! (`range_waits`), and the entry of the later one knew the `Done` of the earlier one, or of a
//! later use on its log (`range_knew`).
//!
//! The uses are named by any `t: Touches` that is the list's (`touches_are`): a placed item touches
//! what `item_touch` says, a listed host read reads its outbox, and nothing else touches. Every
//! place of a log that holds a touched occurrence is then the place of a listed use
//! (`lemma_place_used`), so what the list says of the use is said of the entry.
//!
//! A kept slot is filled by a copy and read by copies: `lemma_keep_known` and `lemma_back_known`.
//!
//! One lemma for each two kinds of use that must know each other: an upload before a fill or an
//! upload (`lemma_upload_known`), a fill before an upload (`lemma_fill_known`), a readback before a
//! host read (`lemma_readback_known`), a host read before a readback (`lemma_read_known`). Two
//! writers of one range are on one log.
use super::*;
#[cfg(verus_keep_ghost)]
use super::kept_last::{lemma_back_knew, lemma_refill_knew};
#[cfg(verus_keep_ghost)]
use super::super::edges_logged::{holder, lemma_holder, recs_in_order};
#[cfg(verus_keep_ghost)]
use super::super::kept::{entries_placed, submissions_held, submissions_logged, submissions_numbered};
#[cfg(verus_keep_ghost)]
use super::super::listed::{lemma_listed_entries, listed};
#[cfg(verus_keep_ghost)]
use super::super::owner_order::lemma_owner_log;
#[cfg(verus_keep_ghost)]
use crate::runner::order::buffers::{
    joined_occurrences, knew_from, must_know, range_knew, range_one_queue, range_waits, staged_in,
    Touch, Touches,
};
#[cfg(verus_keep_ghost)]
use crate::runner::order::logs::{lemma_logged_order, lemma_sides_in_order, logs_in_order};
#[cfg(verus_keep_ghost)]
use crate::runner::order::parts::occurrence_seen_by_log;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::SubmittedInvocation;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{entry_num, entry_stream, knew_done, logged, Run};

verus! {

// ---------------------------------------------------------------- The touches of the list
/// What item `i` of record `x` does with a staging slot or an outbox.
// verus-lint: allow(no-new-open-spec): opaque: one case for each kind of item; the giver of the touches reveals it
#[verifier::opaque]
pub open spec fn item_touch<'a>(x: InvocationSubmission<'a>, i: int) -> Option<Touch> {
    match x.ws[i].work {
        Doing::Launch(_) => None,
        Doing::Host { dst, .. } => Some(Touch { range: dst.addrs(), writes: true }),
        Doing::Upload { fill, .. } => match x.ws[fill as int].work {
            Doing::Host { dst, .. } => Some(Touch { range: dst.addrs(), writes: false }),
            _ => None,
        },
        Doing::Read { dst, .. } => Some(Touch { range: dst.addrs(), writes: true }),
        Doing::Keep { dst, .. } => Some(Touch { range: dst.addrs(), writes: true }),
        Doing::RestoreCopy { src, .. } => Some(Touch { range: src.addrs(), writes: false }),
    }
}

/// Item `i` of the listed record `q` is occurrence `e`, and its call was made.
// verus-lint: allow(no-new-open-spec): one item against one occurrence, read as is by the giver of the touches
pub open spec fn sent_item<'a>(
    recs: Seq<InvocationSubmission<'a>>,
    q: int,
    i: int,
    e: EventRef,
) -> bool {
    0 <= q < recs.len() && 0 <= i < recs[q].placed.len() && i < recs[q].ws.len() && occurrence(
        recs[q].k,
        recs[q].ws[i],
    ) == e
}

/// **`t` is what the list `l` did with its slots and outboxes**: a placed item touches what
/// `item_touch` says, a listed host read reads its outbox, and no other occurrence touches one.
///
/// The proof that gives `t` chooses an item for an occurrence, so it needs two facts of the plans:
/// two items of one occurrence are launches (an item that is no launch runs on one device or host),
/// and no item has the occurrence of a host read.
// verus-lint: allow(no-new-open-spec): opaque: the giver of the touches shows it; a proof reveals it
#[verifier::opaque]
pub open spec fn touches_are<'a>(
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    t: Touches,
) -> bool {
    &&& forall|q: int, i: int, e: EventRef| #[trigger]
        sent_item(l.0, q, i, e) ==> t(e) == item_touch(l.0[q], i)
    &&& forall|x: int|
        0 <= x < l.1.len() ==> t((#[trigger] l.1[x]).at) == Some(
            Touch { range: l.1[x].src.addrs(), writes: false },
        )
    &&& forall|e: EventRef|
        (#[trigger] t(e)) is Some ==> (exists|q: int, i: int| #[trigger] sent_item(l.0, q, i, e))
            || exists|x: int| 0 <= x < l.1.len() && (#[trigger] l.1[x]).at == e
}

// ---------------------------------------------------------------- Where a use stands
/// The occurrence of event `u` of the list.
closed spec fn occ_of<'a>(recs: Seq<InvocationSubmission<'a>>, u: (int, int)) -> EventRef {
    occurrence(recs[u.0].k, recs[u.0].ws[u.1])
}

/// The device id of the log that event `u` of the list went to, and its place there.
closed spec fn place_of<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    u: (int, int),
) -> (DeviceId, int) {
    (owner_id(s, log_owner_of(recs, u)), recs[u.0].placed[u.1].1 as int)
}

/// The log and the place in it of host read `x`.
closed spec fn read_place<B: Backend>(s: Sides<B>, x: LoggedHostRead) -> (DeviceId, int) {
    (s.hosts()[x.j as int].host(), x.n as int)
}

/// One use of a slot or an outbox: an event of the list, or a host read.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: proofs name it only"))]
ghost enum Used {
    /// Event `.0.1` of record `.0.0`.
    Event((int, int)),
    /// Host read `.0`.
    Read(int),
}

/// Use `x` of the range `at` is occurrence `e`, at place `p`.
closed spec fn used_at<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    at: ISet<Addr>,
    x: Used,
    p: (DeviceId, int),
    e: EventRef,
) -> bool {
    match x {
        Used::Event(u) => {
            let here = p == place_of(s, l.0, u);
            uses(l.0, at, u) && here && e == occ_of(l.0, u)
        },
        Used::Read(q) => 0 <= q < l.1.len() && l.1[q].src.addrs() == at && p == read_place(
            s,
            l.1[q],
        ) && e == l.1[q].at,
    }
}

/// The item copies a slot to the GPU: an upload, or a copy out of a kept slot.
closed spec fn sends(w: Doing) -> bool {
    w is Upload || w is RestoreCopy
}

/// Use `x` copies a slot to the GPU (`sends`).
closed spec fn used_upload<'a>(recs: Seq<InvocationSubmission<'a>>, x: Used) -> bool {
    x matches Used::Event(u) && sends(listed_action(recs, u))
}

/// Use `x` writes its range: a fill or a readback.
closed spec fn used_writes<'a>(recs: Seq<InvocationSubmission<'a>>, x: Used) -> bool {
    x is Event && !used_upload(recs, x)
}

/// What the lemmas of this file read: the list, its touches, and the logs of `r` as those of the
/// sides, in order.
#[verifier::opaque]
closed spec fn pairs_ctx<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    t: Touches,
    r: Run,
) -> bool {
    &&& s.inv() && slot_uses_knew_earlier(s, l) && touches_are(l, t)
    &&& submissions_numbered(l.0) && recs_in_order(l.0)
    &&& s.logs_are(r.logs) && logs_in_order(r)
}

/// Event `u` stands in the logs as an `Op` of its occurrence, and touches its slot.
proof fn lemma_event_stands<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    t: Touches,
    r: Run,
    at: ISet<Addr>,
    u: (int, int),
)
    requires
        pairs_ctx(s, l, t, r),
        uses(l.0, at, u),
    ensures
        ({
            let (p, e) = (place_of(s, l.0, u), occ_of(l.0, u));
            &&& logged(r.logs, p.0, p.1, e) && r.logs[p.0][p.1] == entry_of(s, l.0, u)
            &&& r.logs[p.0][p.1] is Op && r.logs[p.0][p.1]->Op_at == e && entry_stream(
                r.logs[p.0][p.1],
            ) == Some(queue_of(s.uses_copy_stream(), listed_action(l.0, u)))
            &&& t(e) == Some(Touch { range: at, writes: !sends(listed_action(l.0, u)) })
            &&& e.step == u.0
        }),
        use_knew(s, l, at, u),
        owner_in(s, log_owner_of(l.0, u)),
{
    reveal(pairs_ctx);
    lemma_knew_at(s, l, at, u);
    lemma_owner_log(s, log_owner_of(l.0, u), r.logs);
    let e = occ_of(l.0, u);
    assert(entry_of(s, l.0, u) is Op && entry_of(s, l.0, u)->Op_at == e && entry_stream(
        entry_of(s, l.0, u),
    ) == Some(queue_of(s.uses_copy_stream(), listed_action(l.0, u)))) by {
        reveal(use_knew);
    }
    assert(entry_has(entry_of(s, l.0, u), e)) by {
        reveal(coral_spec::execution::run::entry_has);
    }
    assert(t(e) == item_touch(l.0[u.0], u.1)) by {
        reveal(touches_are);
        assert(sent_item(l.0, u.0, u.1, e));
    }
    reveal(item_touch);
    assert(l.0[u.0].k == u.0) by {
        reveal(submissions_numbered);
    }
}

/// Host read `q` stands in the logs as an `Op` of its occurrence, and reads its range.
proof fn lemma_read_stands<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    t: Touches,
    r: Run,
    q: int,
)
    requires
        pairs_ctx(s, l, t, r),
        0 <= q < l.1.len(),
    ensures
        ({
            let (p, x) = (read_place(s, l.1[q]), l.1[q]);
            &&& logged(r.logs, p.0, p.1, x.at) && r.logs[p.0][p.1] == read_entry_of(s, x)
            &&& r.logs[p.0][p.1] is Op && r.logs[p.0][p.1]->Op_at == x.at && entry_stream(
                r.logs[p.0][p.1],
            ) == Some(STEPS as nat)
            &&& t(x.at) == Some(Touch { range: x.src.addrs(), writes: false })
        }),
        read_knew(s, l.0, l.1[q]),
        l.1[q].j < s.hosts().len(),
{
    reveal(pairs_ctx);
    lemma_read_knew_at(s, l, q);
    let x = l.1[q];
    assert(owner_in(s, LogOwner::Host(x.j)));
    lemma_owner_log(s, LogOwner::Host(x.j), r.logs);
    assert(read_entry_of(s, x) is Op && read_entry_of(s, x)->Op_at == x.at) by {
        reveal(read_knew);
    }
    assert(entry_has(read_entry_of(s, x), x.at)) by {
        reveal(coral_spec::execution::run::entry_has);
    }
    s.lemma_host_queue(x.j as int, x.n as int);
    assert(t(x.at) == Some(Touch { range: x.src.addrs(), writes: false })) by {
        reveal(touches_are);
        assert(l.1[q] == x);
    }
}

/// Two devices or hosts of `s` with one id are the same one.
pub proof fn lemma_one_owner_id<B: Backend>(s: Sides<B>, a: LogOwner, b: LogOwner)
    requires
        s.inv(),
        owner_in(s, a) && owner_in(s, b),
        owner_id(s, a) == owner_id(s, b),
    ensures
        a == b,
{
    s.lemma_owners_apart();
    match (a, b) {
        (LogOwner::Device(x), LogOwner::Device(y)) => {
            if x != y {
                assert(s.devices()[x as int].view().device != s.devices()[y as int].view().device);
            }
        },
        (LogOwner::Host(x), LogOwner::Host(y)) => {
            if x != y {
                assert(s.hosts()[x as int].host() != s.hosts()[y as int].host());
            }
        },
        (LogOwner::Device(x), LogOwner::Host(y)) => assert(s.hosts()[y as int].host()
            != s.devices()[x as int].view().device),
        (LogOwner::Host(x), LogOwner::Device(y)) => assert(s.hosts()[x as int].host()
            != s.devices()[y as int].view().device),
    }
}

/// Two fills of one slot run on one host, the slot's own.
proof fn lemma_fills_one_owner<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    at: ISet<Addr>,
    u: (int, int),
    v: (int, int),
)
    requires
        s.inv(),
        slot_uses_knew_earlier(s, l),
        uses(l.0, at, u) && uses(l.0, at, v),
        listed_action(l.0, u) is Host && listed_action(l.0, v) is Host,
    ensures
        log_owner_of(l.0, u) == log_owner_of(l.0, v),
{
    lemma_knew_at(s, l, at, u);
    lemma_knew_at(s, l, at, v);
    reveal(use_knew);
    let a = choose|a: Addr| #[trigger] at.contains(a);
    assert(a.device == owner_id(s, log_owner_of(l.0, u)) && a.device == owner_id(
        s,
        log_owner_of(l.0, v),
    ));
    lemma_one_owner_id(s, log_owner_of(l.0, u), log_owner_of(l.0, v));
}

/// On one log, an `Op` whose occurrence is another's or an earlier one stands at or before it.
proof fn lemma_no_later_place(r: Run, y: DeviceId, a: (int, EventRef), b: (int, EventRef))
    requires
        logs_in_order(r),
        logged(r.logs, y, a.0, a.1) && logged(r.logs, y, b.0, b.1),
        a.1 == b.1 || ref_lt(a.1, b.1),
    ensures
        a.0 <= b.0,
{
    if b.0 < a.0 {
        lemma_logged_order(r, y, b.0, a.0, b.1, a.1);
    }
}

/// Of two uses of one slot in this order, the first not a fill, the second is of a later record: in
/// one record only a fill comes before another use of its slot.
proof fn lemma_later_record<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    t: Touches,
    r: Run,
    at: ISet<Addr>,
    u: (int, int),
    v: (int, int),
)
    requires
        pairs_ctx(s, l, t, r),
        uses(l.0, at, u) && uses(l.0, at, v),
        !(listed_action(l.0, u) is Host),
        ref_lt(occ_of(l.0, u), occ_of(l.0, v)),
    ensures
        u.0 < v.0,
{
    lemma_event_stands(s, l, t, r, at, u);
    lemma_event_stands(s, l, t, r, at, v);
    reveal(pairs_ctx);
    if u.0 == v.0 {
        lemma_agree_at(s, l, at, u, v);
        reveal(uses_agree);
        assert(v.1 < u.1 && listed_action(l.0, v) is Host);
        assert(log_owner_of(l.0, v) is Host) by {
            reveal(use_knew);
        }
        lemma_record_order(l.0, v, u);
    }
}

/// Two events of one record that are not on two devices have their occurrences in the order of the
/// events.
proof fn lemma_record_order<'a>(recs: Seq<InvocationSubmission<'a>>, u: (int, int), v: (int, int))
    requires
        recs_in_order(recs),
        0 <= u.0 < recs.len() && u.0 == v.0,
        0 <= u.1 < v.1 < recs[u.0].ws.len(),
        log_owner_of(recs, u) is Host || log_owner_of(recs, u) == log_owner_of(recs, v),
    ensures
        ref_lt(occ_of(recs, u), occ_of(recs, v)),
{
    reveal(recs_in_order);
    let x = recs[u.0];
    assert(events_in_order(x.k, x.ws));
    assert(ref_lt(occurrence(x.k, x.ws[u.1]), occurrence(x.k, x.ws[v.1])) || (
    x.ws[u.1].owner is Device && x.ws[u.1].owner != x.ws[v.1].owner));
}

// ---------------------------------------------------------------- What the later entry holds
/// **Entry `p2` knew the use `e` at place `p` or a later touch on its log**: it holds that one's
/// `Done` and waits on it.
#[verifier::opaque]
closed spec fn knew_use(
    sid: SessionId,
    t: Touches,
    logs: IMap<DeviceId, SubmitLog>,
    p2: (DeviceId, int),
    e: EventRef,
    p: (DeviceId, int),
) -> bool {
    exists|m: int, o: EventRef, num: nat|
        p.1 <= m && ((p.1 < m && entry_stream(logs[p.0][p.1]) == entry_stream(logs[p.0][m])) || o
            == e) && #[trigger] logged(logs, p.0, m, o) && t(o) is Some && #[trigger] entry_known(
            logs[p2.0][p2.1],
        ).contains(Know::Done(sid, num, o, p.0)) && entry_waits(logs[p2.0][p2.1]).contains(
            Wait::HostObserved(o, p.0),
        )
}

/// `knew_use` from the entry whose `Done` was held.
proof fn lemma_knew_use(
    sid: SessionId,
    t: Touches,
    r: Run,
    p2: (DeviceId, int),
    e: EventRef,
    p: (DeviceId, int),
    m: int,
)
    requires
        logs_in_order(r),
        logged(r.logs, p.0, p.1, e),
        p.1 <= m < r.logs[p.0].len(),
        r.logs[p.0][m] is Op,
        t(r.logs[p.0][m]->Op_at) is Some,
        entry_known(r.logs[p2.0][p2.1]).contains(
            Know::Done(sid, entry_num(r.logs[p.0][m]), r.logs[p.0][m]->Op_at, p.0),
        ),
        entry_waits(r.logs[p2.0][p2.1]).contains(Wait::HostObserved(r.logs[p.0][m]->Op_at, p.0)),
        entry_stream(r.logs[p.0][p.1]) == entry_stream(r.logs[p.0][m]),
    ensures
        knew_use(sid, t, r.logs, p2, e, p),
{
    reveal(knew_use);
    reveal(coral_spec::execution::run::entry_has);
    assert(logged(r.logs, p.0, m, r.logs[p.0][m]->Op_at));
}

/// A call that held the `Done` of `Op` entry `x` of log `y` knew its occurrence done and waited on
/// it.
proof fn lemma_held_known(sid: SessionId, y: DeviceId, x: Submission, h: HeldSets)
    requires
        x is Op,
        h.1.contains(entry_dones(sid, y, x)),
    ensures
        known_of(h.0, h.1).contains(Know::Done(sid, entry_num(x), x->Op_at, y)),
        waits_of(sid, h.0, h.1).contains(Wait::HostObserved(x->Op_at, y)),
{
    let i = choose|i: int| 0 <= i < h.1.len() && h.1[i] == entry_dones(sid, y, x);
    let k = Know::Done(sid, entry_num(x), x->Op_at, y);
    assert(h.1[i].contains(k)) by {
        reveal(coral_spec::execution::run::entry_has);
        reveal(entry_dones);
        assert(entry_has(x, x->Op_at));
    }
    assert(known_of(h.0, h.1).contains(k)) by {
        reveal(known_of);
    }
    reveal(waits_of);
    let w = Wait::HostObserved(x->Op_at, y);
    let (ts, ds) = (h.0, h.1);
    assert(ds[i].contains(Know::Done(sid, entry_num(x), x->Op_at, y)));
    assert(exists|i2: int, n: nat|
        0 <= i2 < ds.len() && #[trigger] ds[i2].contains(Know::Done(sid, n, x->Op_at, y)));
    assert(waits_of(sid, ts, ds).contains(w) <==> match w {
        Wait::Device(e, dev) => exists|i: int, n: nat|
            0 <= i < ts.len() && #[trigger] ts[i].contains(Know::Submitted(sid, n, e, dev)),
        Wait::HostObserved(e, dev) => exists|i: int, n: nat|
            0 <= i < ds.len() && #[trigger] ds[i].contains(Know::Done(sid, n, e, dev)),
    });
}

/// **An upload, then a fill of its slot or the next upload from it**: the later one held the `Done`
/// of the slot's last upload before its record.
proof fn lemma_upload_known<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    t: Touches,
    r: Run,
    at: ISet<Addr>,
    u: (int, int),
    v: (int, int),
)
    requires
        pairs_ctx(s, l, t, r),
        uses(l.0, at, u) && uses(l.0, at, v),
        listed_action(l.0, u) is Upload,
        !(listed_action(l.0, v) is Read),
        ref_lt(occ_of(l.0, u), occ_of(l.0, v)),
    ensures
        knew_use(s.sid(), t, r.logs, place_of(s, l.0, v), occ_of(l.0, u), place_of(s, l.0, u)),
{
    lemma_event_stands(s, l, t, r, at, u);
    lemma_event_stands(s, l, t, r, at, v);
    lemma_later_record(s, l, t, r, at, u, v);
    let h = l.0[v.0].held[v.1];
    assert(knew_uploads(s, l.0, at, v.0, h.1)) by {
        assert(slot_uses_knew_earlier(s, l)) by {
            reveal(pairs_ctx);
        }
        lemma_agree_at(s, l, at, u, v);
        reveal(uses_agree);
        reveal(use_knew);
    }
    let w = choose|w: (int, int)| #[trigger] upload_since(s, l.0, at, (u, v.0), w, h.1);
    assert(upload_since(s, l.0, at, (u, v.0), w, h.1)) by {
        reveal(knew_uploads);
    }
    reveal(upload_since);
    lemma_event_stands(s, l, t, r, at, w);
    // In one record a slot has one upload, so w is u or belongs to a later record.
    assert(w == u || u.0 < w.0) by {
        reveal(pairs_ctx);
        lemma_agree_at(s, l, at, u, w);
        reveal(uses_agree);
    }
    let (p, m) = (place_of(s, l.0, u), place_of(s, l.0, w).1);
    assert(logs_in_order(r)) by {
        reveal(pairs_ctx);
    }
    lemma_no_later_place(r, p.0, (p.1, occ_of(l.0, u)), (m, occ_of(l.0, w)));
    lemma_held_known(s.sid(), p.0, entry_of(s, l.0, w), h);
    assert(entry_known(entry_of(s, l.0, v)) == known_of(h.0, h.1) && entry_waits(
        entry_of(s, l.0, v),
    ) == waits_of(s.sid(), h.0, h.1)) by {
        reveal(use_knew);
    }
    assert(logs_in_order(r)) by {
        reveal(pairs_ctx);
    }
    lemma_knew_use(s.sid(), t, r, place_of(s, l.0, v), occ_of(l.0, u), p, m);
}

/// **A fill, then an upload from its slot**: the upload held the `Done` of its own fill, or of a
/// later host unit on its log.
proof fn lemma_fill_known<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    t: Touches,
    r: Run,
    at: ISet<Addr>,
    u: (int, int),
    v: (int, int),
)
    requires
        pairs_ctx(s, l, t, r),
        uses(l.0, at, u) && uses(l.0, at, v),
        listed_action(l.0, u) is Host,
        listed_action(l.0, v) is Upload,
        ref_lt(occ_of(l.0, u), occ_of(l.0, v)),
    ensures
        knew_use(s.sid(), t, r.logs, place_of(s, l.0, v), occ_of(l.0, u), place_of(s, l.0, u)),
{
    lemma_event_stands(s, l, t, r, at, u);
    lemma_event_stands(s, l, t, r, at, v);
    let x = l.0[v.0];
    let h = x.held[v.1];
    let fill = x.ws[v.1].work->Upload_fill as int;
    assert(0 <= fill < v.1 && knew_fill(s, x, v.1, h.1) && entry_known(entry_of(s, l.0, v))
        == known_of(h.0, h.1) && entry_waits(entry_of(s, l.0, v)) == waits_of(s.sid(), h.0, h.1))
        by {
        reveal(use_knew);
    }
    let j = choose|j: (int, int)| #[trigger] fill_since(s, x, v.1, j, h.1);
    assert(fill_since(s, x, v.1, j, h.1)) by {
        reveal(knew_fill);
    }
    reveal(fill_since);
    // The fill of v, the latest host unit before v, and the one whose Done v held: all are on the
    // slot's own host, as u is.
    let (f, j0, j1) = ((v.0, fill), (v.0, j.0), (v.0, j.1));
    assert(uses(l.0, at, f));
    assert(s.inv() && slot_uses_knew_earlier(s, l) && logs_in_order(r) && recs_in_order(l.0)) by {
        reveal(pairs_ctx);
    }
    lemma_fills_one_owner(s, l, at, u, f);
    let (at0, at1) = (x.ws[j.0].work->Host_dst.addrs(), x.ws[j.1].work->Host_dst.addrs());
    assert(uses(l.0, at0, j0) && uses(l.0, at1, j1));
    lemma_event_stands(s, l, t, r, at0, j0);
    lemma_event_stands(s, l, t, r, at1, j1);
    let p = place_of(s, l.0, u);
    let (m0, m) = (place_of(s, l.0, j0).1, place_of(s, l.0, j1).1);
    if u.0 < v.0 {
        lemma_no_later_place(r, p.0, (p.1, occ_of(l.0, u)), (m, occ_of(l.0, j1)));
    } else {
        if v.1 < u.1 {
            lemma_agree_at(s, l, at, u, v);
            reveal(uses_agree);
        }
        assert(u.1 < v.1);
        assert(u.1 <= j.0) by {
            if j.0 < u.1 {
                assert(x.ws[u.1].work is Host);
            }
        }
        if u.1 < j.0 {
            lemma_record_order(l.0, u, j0);
        }
        lemma_no_later_place(r, p.0, (p.1, occ_of(l.0, u)), (m0, occ_of(l.0, j0)));
    }
    lemma_held_known(s.sid(), p.0, entry_of(s, l.0, j1), h);
    assert(logs_in_order(r)) by {
        reveal(pairs_ctx);
    }
    lemma_knew_use(s.sid(), t, r, place_of(s, l.0, v), occ_of(l.0, u), p, m);
}

/// **A copy out of a kept slot, then the next copy into it or out of it**: the later one held its
/// `Done`, or that of a later use of the slot.
proof fn lemma_back_known<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    t: Touches,
    r: Run,
    at: ISet<Addr>,
    u: (int, int),
    v: (int, int),
)
    requires
        pairs_ctx(s, l, t, r),
        uses(l.0, at, u) && uses(l.0, at, v),
        listed_action(l.0, u) is RestoreCopy && ref_lt(occ_of(l.0, u), occ_of(l.0, v)),
    ensures
        knew_use(s.sid(), t, r.logs, place_of(s, l.0, v), occ_of(l.0, u), place_of(s, l.0, u)),
{
    lemma_event_stands(s, l, t, r, at, u);
    lemma_event_stands(s, l, t, r, at, v);
    lemma_later_record(s, l, t, r, at, u, v);
    assert(slot_uses_knew_earlier(s, l)) by {
        reveal(pairs_ctx);
    }
    let w = lemma_refill_knew(s, l, at, u, v);
    lemma_kept_use_known(s, l, t, r, at, (u, w), v);
}

/// **A copy into a kept slot, then a copy out of it**: the later one held its `Done`, or that of a
/// later copy into the slot.
proof fn lemma_keep_known<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    t: Touches,
    r: Run,
    at: ISet<Addr>,
    u: (int, int),
    v: (int, int),
)
    requires
        pairs_ctx(s, l, t, r),
        uses(l.0, at, u) && uses(l.0, at, v),
        listed_action(l.0, u) is Keep && listed_action(l.0, v) is RestoreCopy && ref_lt(
            occ_of(l.0, u),
            occ_of(l.0, v),
        ),
    ensures
        knew_use(s.sid(), t, r.logs, place_of(s, l.0, v), occ_of(l.0, u), place_of(s, l.0, u)),
{
    lemma_event_stands(s, l, t, r, at, u);
    lemma_event_stands(s, l, t, r, at, v);
    lemma_later_record(s, l, t, r, at, u, v);
    assert(slot_uses_knew_earlier(s, l)) by {
        reveal(pairs_ctx);
    }
    let w = lemma_back_knew(s, l, at, v);
    lemma_agree_at(s, l, at, u, w);
    reveal(uses_agree);
    lemma_kept_use_known(s, l, t, r, at, (u, w), v);
}

/// Event `v`, whose call held the `Done` of `uw.1`, knew `uw.0`, which is that use of the slot or
/// an earlier one on its log.
proof fn lemma_kept_use_known<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    t: Touches,
    r: Run,
    at: ISet<Addr>,
    uw: ((int, int), (int, int)),
    v: (int, int),
)
    requires
        pairs_ctx(s, l, t, r),
        uses(l.0, at, uw.0) && uses(l.0, at, uw.1) && uses(l.0, at, v),
        !(listed_action(l.0, uw.0) is Host),
        no_later(uw.0, uw.1) && log_owner_of(l.0, uw.1) == log_owner_of(l.0, uw.0),
        l.0[v.0].held[v.1].1.contains(done_of(s, l.0, uw.1)),
    ensures
        knew_use(
            s.sid(),
            t,
            r.logs,
            place_of(s, l.0, v),
            occ_of(l.0, uw.0),
            place_of(s, l.0, uw.0),
        ),
{
    let (u, w) = uw;
    lemma_event_stands(s, l, t, r, at, u);
    lemma_event_stands(s, l, t, r, at, v);
    lemma_event_stands(s, l, t, r, at, w);
    assert(logs_in_order(r)) by {
        reveal(pairs_ctx);
    }
    // One record uses a kept slot once, so w is u or belongs to a later record; and both are on one
    // queue, as both are copies of kept slots or neither is.
    assert((w == u || u.0 < w.0) && is_host_cache_copy(listed_action(l.0, u)) == is_host_cache_copy(
        listed_action(l.0, w),
    )) by {
        reveal(pairs_ctx);
        lemma_agree_at(s, l, at, u, w);
        reveal(uses_agree);
    }
    let h = l.0[v.0].held[v.1];
    let (p, m) = (place_of(s, l.0, u), place_of(s, l.0, w).1);
    lemma_no_later_place(r, p.0, (p.1, occ_of(l.0, u)), (m, occ_of(l.0, w)));
    lemma_held_known(s.sid(), p.0, entry_of(s, l.0, w), h);
    assert(entry_known(entry_of(s, l.0, v)) == known_of(h.0, h.1) && entry_waits(
        entry_of(s, l.0, v),
    ) == waits_of(s.sid(), h.0, h.1)) by {
        reveal(use_knew);
    }
    assert(logs_in_order(r)) by {
        reveal(pairs_ctx);
    }
    lemma_knew_use(s.sid(), t, r, place_of(s, l.0, v), occ_of(l.0, u), p, m);
}

/// **A readback, then a host read of its outbox**: the read held the `Done` of its own record's
/// readback, which is on the log of every readback into that outbox.
proof fn lemma_readback_known<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    t: Touches,
    r: Run,
    at: ISet<Addr>,
    u: (int, int),
    q: int,
)
    requires
        pairs_ctx(s, l, t, r),
        uses(l.0, at, u) && listed_action(l.0, u) is Read,
        0 <= q < l.1.len() && l.1[q].src.addrs() == at,
        ref_lt(occ_of(l.0, u), l.1[q].at),
    ensures
        knew_use(s.sid(), t, r.logs, read_place(s, l.1[q]), occ_of(l.0, u), place_of(s, l.0, u)),
{
    let x = l.1[q];
    lemma_event_stands(s, l, t, r, at, u);
    lemma_read_stands(s, l, t, r, q);
    let v = lemma_own_readback(s, l, t, r, q);
    reveal(own_readback);
    assert(slot_uses_knew_earlier(s, l) && logs_in_order(r)) by {
        reveal(pairs_ctx);
    }
    lemma_agree_at(s, l, at, u, v);
    lemma_event_stands(s, l, t, r, at, v);
    assert(log_owner_of(l.0, u) == log_owner_of(l.0, v) && (u == v || u.0 < v.0)) by {
        reveal(uses_agree);
    }
    let (p, m) = (place_of(s, l.0, u), place_of(s, l.0, v).1);
    lemma_no_later_place(r, p.0, (p.1, occ_of(l.0, u)), (m, occ_of(l.0, v)));
    assert(done_of(s, l.0, v).contains(
        Know::Done(s.sid(), entry_num(entry_of(s, l.0, v)), occ_of(l.0, v), p.0),
    )) by {
        reveal(coral_spec::execution::run::entry_has);
        reveal(entry_dones);
        assert(entry_has(entry_of(s, l.0, v), occ_of(l.0, v)));
    }
    assert(logs_in_order(r)) by {
        reveal(pairs_ctx);
    }
    lemma_knew_use(s.sid(), t, r, read_place(s, x), occ_of(l.0, u), p, m);
}

/// The readback of its own record that host read `q` waited for, which stands in the logs.
proof fn lemma_own_readback<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    t: Touches,
    r: Run,
    q: int,
) -> (v: (int, int))
    requires
        pairs_ctx(s, l, t, r),
        0 <= q < l.1.len(),
    ensures
        own_readback(s, l.0, l.1[q], v),
        uses(l.0, l.1[q].src.addrs(), v) && listed_action(l.0, v) is Read && v.0 == l.1[q].at.step,
        occ_of(l.0, v).step == v.0,
        ref_lt(occ_of(l.0, v), l.1[q].at),
        logged(r.logs, place_of(s, l.0, v).0, place_of(s, l.0, v).1, occ_of(l.0, v)),
        r.logs[place_of(s, l.0, v).0][place_of(s, l.0, v).1] == entry_of(s, l.0, v),
        entry_of(s, l.0, v) is Op && entry_of(s, l.0, v)->Op_at == occ_of(l.0, v),
        t(occ_of(l.0, v)) is Some,
{
    lemma_read_stands(s, l, t, r, q);
    reveal(read_knew);
    let v = choose|v: (int, int)| #[trigger] own_readback(s, l.0, l.1[q], v);
    reveal(own_readback);
    lemma_event_stands(s, l, t, r, l.1[q].src.addrs(), v);
    v
}

/// **A host read, then the next readback into its outbox**: the readback held the `Done` of the
/// last host read of that outbox before its record.
proof fn lemma_read_known<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    t: Touches,
    r: Run,
    at: ISet<Addr>,
    q: int,
    v: (int, int),
)
    requires
        pairs_ctx(s, l, t, r),
        0 <= q < l.1.len() && l.1[q].src.addrs() == at,
        uses(l.0, at, v) && listed_action(l.0, v) is Read,
        ref_lt(l.1[q].at, occ_of(l.0, v)),
    ensures
        knew_use(s.sid(), t, r.logs, place_of(s, l.0, v), l.1[q].at, read_place(s, l.1[q])),
{
    lemma_read_stands(s, l, t, r, q);
    lemma_event_stands(s, l, t, r, at, v);
    assert(slot_uses_knew_earlier(s, l) && s.inv()) by {
        reveal(pairs_ctx);
    }
    // The read is of an earlier record than v: otherwise v itself would be the readback that it
    // waited for.
    let own = lemma_own_readback(s, l, t, r, q);
    assert(l.1[q].at.step < v.0) by {
        lemma_agree_at(s, l, at, own, v);
        reveal(uses_agree);
        assert(own.0 == v.0 ==> own == v);
    }
    let h = l.0[v.0].held[v.1];
    assert(knew_reads(s, l.1, at, v.0, h.1) && entry_known(entry_of(s, l.0, v)) == known_of(
        h.0,
        h.1,
    ) && entry_waits(entry_of(s, l.0, v)) == waits_of(s.sid(), h.0, h.1)) by {
        reveal(use_knew);
    }
    let q2 = choose|q2: int| #[trigger] read_since(s, l.1, at, q, q2, h.1);
    assert(read_since(s, l.1, at, q, q2, h.1)) by {
        reveal(knew_reads);
        assert(l.1[q].src.addrs() == at);
    }
    reveal(read_since);
    lemma_read_stands(s, l, t, r, q2);
    lemma_reads_one_owner(s, l, q, q2);
    let (p, m) = (read_place(s, l.1[q]), read_place(s, l.1[q2]).1);
    assert(p.1 <= m) by {
        reveal(slot_uses_knew_earlier);
        assert(l.1[q].j == l.1[q2].j);
    }
    lemma_held_known(s.sid(), p.0, read_entry_of(s, l.1[q2]), h);
    assert(logs_in_order(r)) by {
        reveal(pairs_ctx);
    }
    lemma_knew_use(s.sid(), t, r, place_of(s, l.0, v), l.1[q].at, p, m);
}

/// Two host reads of one range are on one host, the range's own.
proof fn lemma_reads_one_owner<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    q: int,
    q2: int,
)
    requires
        s.inv(),
        slot_uses_knew_earlier(s, l),
        0 <= q < l.1.len() && 0 <= q2 < l.1.len(),
        l.1[q].src.addrs() == l.1[q2].src.addrs(),
    ensures
        l.1[q].j == l.1[q2].j,
{
    lemma_read_knew_at(s, l, q);
    lemma_read_knew_at(s, l, q2);
    reveal(read_knew);
    lemma_first_byte(l.1[q].src);
    lemma_first_byte(l.1[q2].src);
    let a = choose|a: Addr| #[trigger] l.1[q].src.addrs().contains(a);
    assert(a.device == l.1[q].src.device() && a.device == l.1[q2].src.device());
    lemma_one_owner_id(s, LogOwner::Host(l.1[q].j), LogOwner::Host(l.1[q2].j));
}

/// A range that a host read reads is used by readbacks only.
proof fn lemma_read_range<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    t: Touches,
    r: Run,
    at: ISet<Addr>,
    u: (int, int),
    q: int,
)
    requires
        pairs_ctx(s, l, t, r),
        uses(l.0, at, u),
        0 <= q < l.1.len() && l.1[q].src.addrs() == at,
    ensures
        listed_action(l.0, u) is Read,
{
    let v = lemma_own_readback(s, l, t, r, q);
    assert(slot_uses_knew_earlier(s, l)) by {
        reveal(pairs_ctx);
    }
    lemma_agree_at(s, l, at, u, v);
    reveal(uses_agree);
}

// ---------------------------------------------------------------- Any two uses of one range
/// **The later of two uses of one range knew the earlier one**, when one writes and one reads, or
/// both are uploads.
proof fn lemma_later_knew<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    t: Touches,
    r: Run,
    at: ISet<Addr>,
    a: (Used, (DeviceId, int), EventRef),
    b: (Used, (DeviceId, int), EventRef),
)
    requires
        pairs_ctx(s, l, t, r),
        used_at(s, l, at, a.0, a.1, a.2),
        used_at(s, l, at, b.0, b.1, b.2),
        ref_lt(a.2, b.2),
        used_writes(l.0, a.0) != used_writes(l.0, b.0) || (used_upload(l.0, a.0) && used_upload(
            l.0,
            b.0,
        )),
    ensures
        knew_use(s.sid(), t, r.logs, b.1, a.2, a.1),
{
    assert(slot_uses_knew_earlier(s, l)) by {
        reveal(pairs_ctx);
    }
    match (a.0, b.0) {
        (Used::Event(u), Used::Event(v)) => {
            lemma_event_stands(s, l, t, r, at, u);
            lemma_event_stands(s, l, t, r, at, v);
            lemma_agree_at(s, l, at, u, v);
            assert(listed_action(l.0, u) is Upload && !(listed_action(l.0, v) is Read)
                || listed_action(l.0, u) is Host && listed_action(l.0, v) is Upload
                || listed_action(l.0, u) is RestoreCopy || listed_action(l.0, u) is Keep
                && listed_action(l.0, v) is RestoreCopy) by {
                reveal(uses_agree);
                reveal(use_knew);
            }
            if listed_action(l.0, u) is RestoreCopy {
                lemma_back_known(s, l, t, r, at, u, v);
            } else if listed_action(l.0, u) is Keep {
                lemma_keep_known(s, l, t, r, at, u, v);
            } else if listed_action(l.0, u) is Upload {
                lemma_upload_known(s, l, t, r, at, u, v);
            } else {
                lemma_fill_known(s, l, t, r, at, u, v);
            }
        },
        (Used::Event(u), Used::Read(q)) => {
            lemma_read_range(s, l, t, r, at, u, q);
            lemma_readback_known(s, l, t, r, at, u, q);
        },
        (Used::Read(q), Used::Event(v)) => {
            lemma_read_range(s, l, t, r, at, v, q);
            lemma_read_known(s, l, t, r, at, q, v);
        },
        (Used::Read(_), Used::Read(_)) => {},
    }
}

/// **Two writers of one range are on one log**: its fills are on the range's own host, its
/// readbacks on one device.
proof fn lemma_writers_one_log<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    t: Touches,
    r: Run,
    at: ISet<Addr>,
    a: (Used, (DeviceId, int), EventRef),
    b: (Used, (DeviceId, int), EventRef),
)
    requires
        pairs_ctx(s, l, t, r),
        used_at(s, l, at, a.0, a.1, a.2),
        used_at(s, l, at, b.0, b.1, b.2),
        used_writes(l.0, a.0) && used_writes(l.0, b.0),
    ensures
        a.1.0 == b.1.0,
        entry_stream(r.logs[a.1.0][a.1.1]) == entry_stream(r.logs[b.1.0][b.1.1]),
{
    let (u, v) = (a.0->Event_0, b.0->Event_0);
    lemma_event_stands(s, l, t, r, at, u);
    lemma_event_stands(s, l, t, r, at, v);
    assert(slot_uses_knew_earlier(s, l) && s.inv()) by {
        reveal(pairs_ctx);
    }
    lemma_knew_at(s, l, at, u);
    lemma_knew_at(s, l, at, v);
    lemma_agree_at(s, l, at, u, v);
    assert((listed_action(l.0, u) is Host && listed_action(l.0, v) is Host) || (listed_action(
        l.0,
        u,
    ) is Read && listed_action(l.0, v) is Read) || (listed_action(l.0, u) is Keep && listed_action(
        l.0,
        v,
    ) is Keep)) by {
        reveal(uses_agree);
        reveal(use_knew);
    }
    if listed_action(l.0, u) is Host {
        lemma_fills_one_owner(s, l, at, u, v);
    } else {
        reveal(uses_agree);
    }
}

/// Use `x` stands in the logs at its place, and touches its range as its kind does.
proof fn lemma_used_stands<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    t: Touches,
    r: Run,
    at: ISet<Addr>,
    a: (Used, (DeviceId, int), EventRef),
)
    requires
        pairs_ctx(s, l, t, r),
        used_at(s, l, at, a.0, a.1, a.2),
    ensures
        logged(r.logs, a.1.0, a.1.1, a.2),
        t(a.2) == Some(Touch { range: at, writes: used_writes(l.0, a.0) }),
{
    match a.0 {
        Used::Event(u) => lemma_event_stands(s, l, t, r, at, u),
        Used::Read(q) => lemma_read_stands(s, l, t, r, q),
    }
}

// ---------------------------------------------------------------- Every touched occurrence is a
// listed use
/// A touched occurrence is one of the list's uses.
proof fn lemma_touch_used<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    t: Touches,
    r: Run,
    e: EventRef,
) -> (a: (Used, (DeviceId, int), EventRef))
    requires
        pairs_ctx(s, l, t, r),
        t(e) is Some,
    ensures
        a.2 == e && used_at(s, l, t(e)->Some_0.range, a.0, a.1, e),
        used_writes(l.0, a.0) == t(e)->Some_0.writes,
{
    let at = t(e)->Some_0.range;
    reveal(pairs_ctx);
    reveal(touches_are);
    reveal(item_touch);
    if exists|q: int, i: int| #[trigger] sent_item(l.0, q, i, e) {
        let (q, i) = choose|q: int, i: int| #[trigger] sent_item(l.0, q, i, e);
        assert(uses(l.0, at, (q, i)));
        (Used::Event((q, i)), place_of(s, l.0, (q, i)), e)
    } else {
        let q = choose|q: int| 0 <= q < l.1.len() && (#[trigger] l.1[q]).at == e;
        (Used::Read(q), read_place(s, l.1[q]), e)
    }
}

/// The device or host whose log is the run's log at `x`.
proof fn lemma_owner_at<B: Backend>(
    s: Sides<B>,
    logs: IMap<DeviceId, SubmitLog>,
    x: DeviceId,
) -> (owner: LogOwner)
    requires
        s.inv(),
        s.logs_are(logs),
        logs.contains_key(x),
    ensures
        owner_in(s, owner) && owner_id(s, owner) == x && logs[x] == log_of(s, owner),
{
    s.lemma_owners_fit();
    reveal(Sides::logs_are);
    let owner = if exists|i: int|
        0 <= i < s.devices().len() && #[trigger] s.devices()[i].view().device == x {
        let i = choose|i: int|
            0 <= i < s.devices().len() && #[trigger] s.devices()[i].view().device == x;
        LogOwner::Device(i as usize)
    } else {
        let j = choose|j: int| 0 <= j < s.hosts().len() && #[trigger] s.hosts()[j].host() == x;
        LogOwner::Host(j as usize)
    };
    lemma_owner_log(s, owner, logs);
    owner
}

/// **A place of a log that holds a touched occurrence is a listed use's place**: the list placed
/// the entry (`lemma_holder`).
proof fn lemma_place_used<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    t: Touches,
    r: Run,
    p: (DeviceId, int),
    e: EventRef,
) -> (a: (Used, (DeviceId, int), EventRef))
    requires
        pairs_ctx(s, l, t, r),
        entries_placed(k, s, l.0, l.1),
        submissions_logged(s, l.0),
        submissions_held(s, l.0),
        logged(r.logs, p.0, p.1, e),
        t(e) is Some,
    ensures
        a.1 == p && a.2 == e && used_at(s, l, t(e)->Some_0.range, a.0, p, e),
        used_writes(l.0, a.0) == t(e)->Some_0.writes,
{
    let at = t(e)->Some_0.range;
    assert(s.inv() && recs_in_order(l.0) && s.logs_are(r.logs) && logs_in_order(r)) by {
        reveal(pairs_ctx);
    }
    let owner = lemma_owner_at(s, r.logs, p.0);
    let here = (owner, p.1, e);
    lemma_holder(k, s, l.0, l.1, r, here);
    if exists|q: int, i: int| #[trigger] holder(s, l.0, here, (q, i)) {
        let (q, i) = choose|q: int, i: int| #[trigger] holder(s, l.0, here, (q, i));
        assert(t(e) == item_touch(l.0[q], i)) by {
            reveal(pairs_ctx);
            reveal(touches_are);
            assert(sent_item(l.0, q, i, e));
        }
        reveal(item_touch);
        assert(uses(l.0, at, (q, i)));
        (Used::Event((q, i)), p, e)
    } else {
        let q = choose|q: int|
            0 <= q < l.1.len() && owner == LogOwner::Host(l.1[q].j) && (#[trigger] l.1[q]).at == e;
        lemma_read_stands(s, l, t, r, q);
        lemma_logged_order(r, p.0, p.1, l.1[q].n as int, e, e);
        (Used::Read(q), p, e)
    }
}

// ---------------------------------------------------------------- The two facts
/// What the later entry held, as `range_knew` and `range_waits` say it.
proof fn lemma_knew_in_logs(
    sid: SessionId,
    t: Touches,
    logs: IMap<DeviceId, SubmitLog>,
    b: ((DeviceId, int), EventRef),
    a: ((DeviceId, int), EventRef),
)
    requires
        logged(logs, a.0.0, a.0.1, a.1) && logged(logs, b.0.0, b.0.1, b.1),
        knew_use(sid, t, logs, b.0, a.1, a.0),
    ensures
        knew_from(logs, sid, t, b.0.0, b.0.1, a.1, a.0.0),
        joined_occurrences(logs, a.1, b.1),
{
    let (p, e, p2) = (a.0, a.1, b.0);
    reveal(knew_use);
    let (m, o, num) = choose|m: int, o: EventRef, num: nat|
        p.1 <= m && ((p.1 < m && entry_stream(logs[p.0][p.1]) == entry_stream(logs[p.0][m])) || o
            == e) && #[trigger] logged(logs, p.0, m, o) && t(o) is Some && #[trigger] entry_known(
            logs[p2.0][p2.1],
        ).contains(Know::Done(sid, num, o, p.0)) && entry_waits(logs[p2.0][p2.1]).contains(
            Wait::HostObserved(o, p.0),
        );
    assert(knew_from(logs, sid, t, p2.0, p2.1, e, p.0)) by {
        reveal(knew_from);
        assert(logged(logs, p.0, p.1, e));
    }
    assert(occurrence_seen_by_log(logs, p.0, o, p2.0, p2.1)) by {
        reveal(occurrence_seen_by_log);
    }
    reveal(joined_occurrences);
    assert(logged(logs, p.0, p.1, e) && logged(logs, p2.0, p2.1, b.1) && logged(logs, p.0, m, o));
}

/// `range_waits`, from the list's uses.
proof fn lemma_uses_wait<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    t: Touches,
    r: Run,
)
    requires
        pairs_ctx(s, l, t, r),
    ensures
        range_waits(r.logs, t),
{
    reveal(range_waits);
    assert forall|e1: EventRef, e2: EventRef|
        e1.step < e2.step && (#[trigger] t(e1)) is Some && (#[trigger] t(e2)) is Some && t(
            e1,
        )->Some_0.range == t(e2)->Some_0.range && (t(e1)->Some_0.writes || t(
            e2,
        )->Some_0.writes) implies joined_occurrences(r.logs, e1, e2) by {
        let at = t(e1)->Some_0.range;
        let a = lemma_touch_used(s, l, t, r, e1);
        let b = lemma_touch_used(s, l, t, r, e2);
        lemma_used_stands(s, l, t, r, at, a);
        lemma_used_stands(s, l, t, r, at, b);
        if t(e1)->Some_0.writes && t(e2)->Some_0.writes {
            lemma_writers_one_log(s, l, t, r, at, a, b);
            reveal(joined_occurrences);
            assert(logged(r.logs, a.1.0, a.1.1, e1) && logged(r.logs, a.1.0, b.1.1, e2));
            reveal(pairs_ctx);
            reveal(logs_in_order);
        } else {
            lemma_later_knew(s, l, t, r, at, a, b);
            lemma_knew_in_logs(s.sid(), t, r.logs, (b.1, e2), (a.1, e1));
        }
    }
}

/// A host read's entry stages nothing.
proof fn lemma_read_unstaged<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    t: Touches,
    r: Run,
    q: int,
)
    requires
        pairs_ctx(s, l, t, r),
        0 <= q < l.1.len(),
    ensures
        !staged_in(r.logs, read_place(s, l.1[q]).0, read_place(s, l.1[q]).1),
{
    lemma_read_stands(s, l, t, r, q);
    let x = l.1[q];
    assert(s.inv() && slot_uses_knew_earlier(s, l)) by {
        reveal(pairs_ctx);
    }
    lemma_read_knew_at(s, l, q);
    s.lemma_logs_kept();
    assert(s.hosts()[x.j as int].log()[x.n as int]->Op_staged is None);
}

/// `range_knew`, from the list's uses and what its entries hold.
proof fn lemma_uses_knew<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    t: Touches,
    r: Run,
)
    requires
        pairs_ctx(s, l, t, r),
        entries_placed(k, s, l.0, l.1),
        submissions_logged(s, l.0),
        submissions_held(s, l.0),
    ensures
        range_knew(r.logs, s.sid(), t),
{
    reveal(range_knew);
    assert forall|y: DeviceId, na: int, x: DeviceId, n2: int, e1: EventRef, e2: EventRef|
     #[trigger]
        logged(r.logs, y, na, e1) && #[trigger] logged(r.logs, x, n2, e2) && ref_lt(e1, e2) && t(
            e1,
        ) is Some && t(e2) is Some && must_know(
            t(e1)->Some_0,
            staged_in(r.logs, y, na),
            t(e2)->Some_0,
            staged_in(r.logs, x, n2),
        ) implies knew_from(r.logs, s.sid(), t, x, n2, e1, y) by {
        let at = t(e1)->Some_0.range;
        let a = lemma_place_used(k, s, l, t, r, (y, na), e1);
        let b = lemma_place_used(k, s, l, t, r, (x, n2), e2);
        if t(e1)->Some_0.writes == t(e2)->Some_0.writes {
            // Two staged reads: neither is a host read, so both are uploads.
            if let Used::Read(q) = a.0 {
                lemma_read_unstaged(s, l, t, r, q);
            }
            if let Used::Read(q) = b.0 {
                lemma_read_unstaged(s, l, t, r, q);
            }
        }
        lemma_later_knew(s, l, t, r, at, a, b);
        lemma_knew_in_logs(s.sid(), t, r.logs, (b.1, e2), (a.1, e1));
    }
}

/// Two uses of one range stand on one queue, each as an `Op`: both are copies between a page and
/// its place in the host's memory, or neither is (`uses_agree`), and the host of a host read has
/// the steps' queue alone.
proof fn lemma_uses_queue<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    t: Touches,
    r: Run,
    at: ISet<Addr>,
    a: (Used, (DeviceId, int), EventRef),
    b: (Used, (DeviceId, int), EventRef),
)
    requires
        pairs_ctx(s, l, t, r),
        used_at(s, l, at, a.0, a.1, a.2),
        used_at(s, l, at, b.0, b.1, b.2),
    ensures
        r.logs[a.1.0][a.1.1] is Op,
        entry_stream(r.logs[a.1.0][a.1.1]) == entry_stream(r.logs[b.1.0][b.1.1]),
{
    assert(slot_uses_knew_earlier(s, l)) by {
        reveal(pairs_ctx);
    }
    match (a.0, b.0) {
        (Used::Event(u), Used::Event(v)) => {
            lemma_event_stands(s, l, t, r, at, u);
            lemma_event_stands(s, l, t, r, at, v);
            lemma_agree_at(s, l, at, u, v);
            reveal(uses_agree);
        },
        (Used::Event(u), Used::Read(q)) => {
            lemma_event_stands(s, l, t, r, at, u);
            lemma_read_stands(s, l, t, r, q);
            lemma_read_range(s, l, t, r, at, u, q);
        },
        (Used::Read(q), Used::Event(u)) => {
            lemma_event_stands(s, l, t, r, at, u);
            lemma_read_stands(s, l, t, r, q);
            lemma_read_range(s, l, t, r, at, u, q);
        },
        (Used::Read(q), Used::Read(q2)) => {
            lemma_read_stands(s, l, t, r, q);
            lemma_read_stands(s, l, t, r, q2);
        },
    }
}

/// `range_one_queue`, from the list's uses.
proof fn lemma_uses_one_queue<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    t: Touches,
    r: Run,
)
    requires
        pairs_ctx(s, l, t, r),
        entries_placed(k, s, l.0, l.1),
        submissions_logged(s, l.0),
        submissions_held(s, l.0),
    ensures
        range_one_queue(r.logs, t),
{
    reveal(range_one_queue);
    assert forall|x: DeviceId, n: int, e: EventRef, x2: DeviceId, n2: int, e2: EventRef| #[trigger]
        logged(r.logs, x, n, e) && #[trigger] logged(r.logs, x2, n2, e2) && t(e) is Some && t(
            e2,
        ) is Some && t(e)->Some_0.range == t(e2)->Some_0.range implies r.logs[x][n] is Op
        && entry_stream(r.logs[x][n]) == entry_stream(r.logs[x2][n2]) by {
        let a = lemma_place_used(k, s, l, t, r, (x, n), e);
        let b = lemma_place_used(k, s, l, t, r, (x2, n2), e2);
        lemma_uses_queue(s, l, t, r, t(e)->Some_0.range, a, b);
    }
}

/// The run whose logs are the sides', with what the lemmas of this file read, from the premises of
/// the two public ones.
proof fn lemma_ctx<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    t: Touches,
) -> (r: Run)
    requires
        s.inv(),
        listed(k, s, l, d),
        slot_uses_knew_earlier(s, (l.0, l.1)),
        touches_are((l.0, l.1), t),
    ensures
        r.logs == s.logs(),
        pairs_ctx(s, (l.0, l.1), t, r),
        entries_placed(k, s, l.0, l.1),
        submissions_logged(s, l.0),
        submissions_held(s, l.0),
{
    let r = Run { logs: s.logs(), ..arbitrary() };
    let l2 = (l.0, l.1);
    s.lemma_logs_are_logs(r.logs);
    lemma_sides_in_order(&s, r);
    lemma_listed_entries(k, s, l, d);
    assert(submissions_numbered(l.0) && submissions_logged(s, l.0) && submissions_held(s, l.0)) by {
        reveal(listed);
    }
    assert(recs_in_order(l.0)) by {
        reveal(recs_in_order);
    }
    assert(pairs_ctx(s, l2, t, r)) by {
        reveal(pairs_ctx);
    }
    r
}

/// **The slots' waits, in the words of the logs**: when `t` is what the list did with its slots and
/// outboxes (`touches_are`), what every listed use knew (`slot_uses_knew_earlier`) says that two
/// uses of one range are joined through the sides' logs (`range_waits`), that each entry knew the
/// earlier uses of its range that it must know (`range_knew`), and that all uses of one range are
/// on one queue (`range_one_queue`).
pub proof fn lemma_slots_in_logs<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    t: Touches,
)
    requires
        s.inv(),
        listed(k, s, l, d),
        slot_uses_knew_earlier(s, (l.0, l.1)),
        touches_are((l.0, l.1), t),
    ensures
        range_waits(s.logs(), t),
        range_knew(s.logs(), s.sid(), t),
        range_one_queue(s.logs(), t),
{
    let l2 = (l.0, l.1);
    let r = lemma_ctx(k, s, l, d, t);
    lemma_uses_wait(s, l2, t, r);
    lemma_uses_knew(k, s, l2, t, r);
    lemma_uses_one_queue(k, s, l2, t, r);
}

// ---------------------------------------------------------------- What the touches say of the
// slots
/// A touched range is not empty, and an event of the list used it: a fill, an upload or a readback.
/// A host read's range is its own readback's.
proof fn lemma_touch_range<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    t: Touches,
    r: Run,
    e: EventRef,
)
    requires
        pairs_ctx(s, l, t, r),
        t(e) is Some,
    ensures
        exists|u: (int, int)| 0 <= u.0 < l.0.len() && #[trigger] uses(l.0, t(e)->Some_0.range, u),
        exists|a: Addr| #[trigger] t(e)->Some_0.range.contains(a),
{
    let at = t(e)->Some_0.range;
    let a = lemma_touch_used(s, l, t, r, e);
    let u = match a.0 {
        Used::Event(u) => u,
        Used::Read(q) => lemma_own_readback(s, l, t, r, q),
    };
    assert(uses(l.0, at, u));
    lemma_event_stands(s, l, t, r, at, u);
    reveal(use_knew);
}

/// **Two uses of one range that both write, or both read, are on one log**: a range that a host
/// read reads has readbacks as its only other uses, so two that read are two uploads or two host
/// reads.
proof fn lemma_same_kind_one_log<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    t: Touches,
    r: Run,
    at: ISet<Addr>,
    a: (Used, (DeviceId, int), EventRef),
    b: (Used, (DeviceId, int), EventRef),
)
    requires
        pairs_ctx(s, l, t, r),
        used_at(s, l, at, a.0, a.1, a.2),
        used_at(s, l, at, b.0, b.1, b.2),
        used_writes(l.0, a.0) == used_writes(l.0, b.0),
    ensures
        a.1.0 == b.1.0,
{
    if used_writes(l.0, a.0) {
        lemma_writers_one_log(s, l, t, r, at, a, b);
        return;
    }
    assert(slot_uses_knew_earlier(s, l) && s.inv()) by {
        reveal(pairs_ctx);
    }
    match (a.0, b.0) {
        (Used::Event(u), Used::Event(v)) => {
            lemma_agree_at(s, l, at, u, v);
            reveal(uses_agree);
        },
        (Used::Event(u), Used::Read(q)) => lemma_read_range(s, l, t, r, at, u, q),
        (Used::Read(q), Used::Event(u)) => lemma_read_range(s, l, t, r, at, u, q),
        (Used::Read(q), Used::Read(q2)) => lemma_reads_one_owner(s, l, q, q2),
    }
}

/// **The slots of the touches, in the words of the logs**, from what `lemma_slots_in_logs` reads: a
/// touched range is not empty and is a slot that an event of the list used (`uses`), and all the
/// entries that write one range, or all that read it, are on one log.
pub proof fn lemma_uses_in_logs<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    t: Touches,
)
    requires
        s.inv(),
        listed(k, s, l, d),
        slot_uses_knew_earlier(s, (l.0, l.1)),
        touches_are((l.0, l.1), t),
    ensures
        forall|e: EventRef|
            (#[trigger] t(e)) is Some ==> (exists|u: (int, int)|
                0 <= u.0 < l.0.len() && #[trigger] uses(l.0, t(e)->Some_0.range, u)) && exists|
                a: Addr,
            | #[trigger]
                t(e)->Some_0.range.contains(a),
        forall|x: DeviceId, n: int, e: EventRef, x2: DeviceId, n2: int, e2: EventRef| #[trigger]
            logged(s.logs(), x, n, e) && #[trigger] logged(s.logs(), x2, n2, e2) && t(e) is Some
                && t(e2) is Some && t(e)->Some_0.range == t(e2)->Some_0.range && t(e)->Some_0.writes
                == t(e2)->Some_0.writes ==> x == x2,
{
    let l2 = (l.0, l.1);
    let r = lemma_ctx(k, s, l, d, t);
    assert forall|e: EventRef| (#[trigger] t(e)) is Some implies (exists|u: (int, int)|
        0 <= u.0 < l.0.len() && #[trigger] uses(l.0, t(e)->Some_0.range, u)) && exists|a: Addr|
     #[trigger]
        t(e)->Some_0.range.contains(a) by {
        lemma_touch_range(s, l2, t, r, e);
    }
    assert forall|x: DeviceId, n: int, e: EventRef, x2: DeviceId, n2: int, e2: EventRef| #[trigger]
        logged(s.logs(), x, n, e) && #[trigger] logged(s.logs(), x2, n2, e2) && t(e) is Some && t(
            e2,
        ) is Some && t(e)->Some_0.range == t(e2)->Some_0.range && t(e)->Some_0.writes == t(
            e2,
        )->Some_0.writes implies x == x2 by {
        let a = lemma_place_used(k, s, l2, t, r, (x, n), e);
        let b = lemma_place_used(k, s, l2, t, r, (x2, n2), e2);
        lemma_same_kind_one_log(s, l2, t, r, t(e)->Some_0.range, a, b);
    }
}

// ---------------------------------------------------------------- One use, in core's words
/// **Use `u` of a slot stands in the run's logs** as an `Op` of its occurrence, at its place in the
/// log of its device or host.
pub proof fn lemma_use_logged<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    r: Run,
    at: ISet<Addr>,
    u: (int, int),
)
    requires
        slot_uses_knew_earlier(s, l) && s.logs_are(r.logs),
        uses(l.0, at, u),
    ensures
        ({
            let (x, e) = (l.0[u.0], occurrence(l.0[u.0].k, l.0[u.0].ws[u.1]));
            let (dev, n) = (owner_id(s, log_owner_of(l.0, u)), x.placed[u.1].1 as int);
            logged(r.logs, dev, n, e) && r.logs[dev][n] is Op && r.logs[dev][n]->Op_at == e
                && r.logs[dev][n] == entry_of(s, l.0, u)
        }),
{
    lemma_knew_at(s, l, at, u);
    lemma_owner_log(s, log_owner_of(l.0, u), r.logs);
    reveal(use_knew);
    reveal(coral_spec::execution::run::entry_has);
}

/// **What use `uw.0` held of use `uw.1`**: its call held completion evidence of that occurrence, on
/// that one's device or host.
pub proof fn lemma_held_use_logged<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    r: Run,
    at: ISet<Addr>,
    uw: ((int, int), (int, int)),
)
    requires
        slot_uses_knew_earlier(s, l) && s.logs_are(r.logs) && s.sid() == r.sid,
        uses(l.0, at, uw.0) && uses(l.0, at, uw.1),
        l.0[uw.0.0].held[uw.0.1].1.contains(done_of(s, l.0, uw.1)),
    ensures
        knew_done(
            r,
            owner_id(s, log_owner_of(l.0, uw.0)),
            l.0[uw.0.0].placed[uw.0.1].1 as int,
            occurrence(l.0[uw.1.0].k, l.0[uw.1.0].ws[uw.1.1]),
            owner_id(s, log_owner_of(l.0, uw.1)),
        ),
{
    let (u, w) = uw;
    lemma_use_logged(s, l, r, at, u);
    lemma_use_logged(s, l, r, at, w);
    let h = l.0[u.0].held[u.1];
    let (e, y) = (entry_of(s, l.0, w), owner_id(s, log_owner_of(l.0, w)));
    lemma_held_known(s.sid(), y, e, h);
    assert(entry_known(entry_of(s, l.0, u)) == known_of(h.0, h.1)) by {
        lemma_knew_at(s, l, at, u);
        reveal(use_knew);
    }
    reveal(knew_done);
    let k = Know::Done(r.sid, entry_num(e), e->Op_at, y);
    assert(coral_spec::execution::run::knew(
        r,
        owner_id(s, log_owner_of(l.0, u)),
        l.0[u.0].placed[u.1].1 as int,
        k,
    ));
}

/// **Two uses of a slot on one device or host, of two records**, stand in the log there in the
/// records' order, on one queue: a slot is used by copies of host cache slots alone or by none
/// (`uses_agree`), and the kind says the queue (`queue_of`).
pub proof fn lemma_uses_ordered<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    r: Run,
    at: ISet<Addr>,
    uw: ((int, int), (int, int)),
)
    requires
        s.inv() && slot_uses_knew_earlier(s, l) && s.logs_are(r.logs) && submissions_numbered(l.0),
        uses(l.0, at, uw.0) && uses(l.0, at, uw.1),
        uw.0.0 < uw.1.0 && log_owner_of(l.0, uw.0) == log_owner_of(l.0, uw.1),
    ensures
        ({
            let dev = owner_id(s, log_owner_of(l.0, uw.0));
            let (n, m) = (l.0[uw.0.0].placed[uw.0.1].1 as int, l.0[uw.1.0].placed[uw.1.1].1 as int);
            &&& n < m && entry_stream(r.logs[dev][n]) is Some && entry_stream(r.logs[dev][m])
                == entry_stream(r.logs[dev][n])
            &&& ref_lt(
                occurrence(l.0[uw.0.0].k, l.0[uw.0.0].ws[uw.0.1]),
                occurrence(l.0[uw.1.0].k, l.0[uw.1.0].ws[uw.1.1]),
            )
        }),
{
    let (u, w) = uw;
    lemma_use_logged(s, l, r, at, u);
    lemma_use_logged(s, l, r, at, w);
    let dev = owner_id(s, log_owner_of(l.0, u));
    let (n, m) = (l.0[u.0].placed[u.1].1 as int, l.0[w.0].placed[w.1].1 as int);
    let (e, f) = (occ_of(l.0, u), occ_of(l.0, w));
    assert(e.step == u.0 && f.step == w.0) by {
        reveal(submissions_numbered);
    }
    lemma_sides_in_order(&s, r);
    if m < n {
        lemma_logged_order(r, dev, m, n, f, e);
    }
    lemma_agree_at(s, l, at, u, w);
    lemma_knew_at(s, l, at, u);
    lemma_knew_at(s, l, at, w);
    lemma_owner_log(s, log_owner_of(l.0, u), r.logs);
    assert(entry_stream(r.logs[dev][n]) is Some && entry_stream(r.logs[dev][m]) == entry_stream(
        r.logs[dev][n],
    )) by {
        reveal(uses_agree);
        reveal(use_knew);
    }
}

} // verus!
