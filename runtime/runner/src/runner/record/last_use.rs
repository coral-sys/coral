//! **A slot's evidence is the `Done` of its LAST use** (`slots_last`), and what every use of a slot
//! then knew (`slot_uses_knew_earlier`), said of the session's list of records and host reads.
//!
//! The runner refills a staging slot only when the last upload from it finished, and reads back
//! into an outbox only after the host read of its last bytes. It holds that fact beside the slot
//! (`StagingSlot::last`, `Outbox::last`), and the calls that use the slot next hold it. Any `Done`
//! of the slot's past would not do: with an older one, the upload in between may still read the
//! bytes. So the evidence is bound to the last listed use:
//! - a staging slot: no listed upload read its range and it has no evidence, or its evidence is the
//!   `Done` of the last listed upload from its range (`stage_last`); no readback ever landed in it;
//! - an outbox: the same with the last listed host read of its range (`box_last`); no host unit
//!   ever filled it;
//! - a host cache slot: the ends of the last listed copy into it and of the last listed copy out of
//!   it (`kept_last`).
//!
//! `slot_uses_knew_earlier` is what follows for the list: every fill and every upload held the
//! `Done` of the last upload from its slot before its record, an upload also the `Done` of its own
//! fill or of a later fill of its record, and a readback the `Done` of the last host read of its
//! outbox. `last_use::pairs` says it in the words of the logs (`range_waits`, `range_knew`).
//!
//! One lemma a step: nothing submitted (`lemma_last_open`), a record submitted, whole or half
//! (`lemma_last_record`), a slot back from its ticket (`lemma_stage_back`), a host read
//! (`lemma_last_read`), and any call that added no use (`lemma_last_kept`). What a slot in flight
//! keeps meanwhile is `upload_is_last_use` and `readback_is_last_use`.
//!
//! It names none of the six facts that rest on the submitter's rules (`device_respects_waits`,
//! `completion_reports_truthful`, `device_ran_logged_calls`, `device_trace_wf_ok`, `device_safe`,
//! `device_ok`): only the logs and the runner's contracts.
use super::*;
#[cfg(verus_keep_ghost)]
use kept_last::{lemma_kept_knew, lemma_kept_use_grows};
#[cfg(verus_keep_ghost)]
use super::kept::{lemma_new_entry_placed, LoggedHostRead, InvocationSubmission};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::Addr;

pub mod fills_seen;
mod kept_controls;
pub mod kept_last;
pub mod pairs;
pub mod sent;
pub mod steps;

verus! {

// ---------------------------------------------------------------- Uses of a slot in the list
/// The slot event `i` of `ws` uses: a host unit fills its `dst`, an upload reads its fill's `dst`,
/// a readback writes its `dst`; a copy into a kept slot uses its `dst`, one out of it its `src`;
/// another event uses none.
pub closed spec fn slot_range_used(ws: Seq<EventWork>, i: int) -> Option<DevRange> {
    match ws[i].work {
        Doing::Host { dst, .. } => Some(dst),
        Doing::Upload { fill, .. } => match ws[fill as int].work {
            Doing::Host { dst, .. } => Some(dst),
            _ => None,
        },
        Doing::Read { dst, .. } => Some(dst),
        Doing::Keep { dst, .. } => Some(dst),
        Doing::RestoreCopy { src, .. } => Some(src),
        _ => None,
    }
}

/// Event `i` of `ws` uses the slot whose bytes are `at`.
pub closed spec fn event_uses_slot(ws: Seq<EventWork>, i: int, at: ISet<Addr>) -> bool {
    slot_range_used(ws, i) matches Some(r) && r.addrs() == at
}

/// Event `u.1` of record `u.0` of the list was placed and uses the slot at `at`.
pub closed spec fn uses<'a>(
    recs: Seq<InvocationSubmission<'a>>,
    at: ISet<Addr>,
    u: (int, int),
) -> bool {
    &&& 0 <= u.0 < recs.len() && 0 <= u.1 < recs[u.0].placed.len() && u.1 < recs[u.0].ws.len()
    &&& event_uses_slot(recs[u.0].ws, u.1, at)
}

/// A placed host unit uses the slot it fills, a placed readback the outbox it writes, and a placed
/// copy the kept slot it writes or reads, for a reader outside this module.
pub proof fn lemma_item_uses<'a>(recs: Seq<InvocationSubmission<'a>>, u: (int, int))
    requires
        0 <= u.0 < recs.len(),
        0 <= u.1 < recs[u.0].placed.len(),
        u.1 < recs[u.0].ws.len(),
    ensures
        recs[u.0].ws[u.1].work matches Doing::Host { dst, .. } ==> uses(recs, dst.addrs(), u),
        recs[u.0].ws[u.1].work matches Doing::Read { dst, .. } ==> uses(recs, dst.addrs(), u),
        recs[u.0].ws[u.1].work matches Doing::Keep { dst, .. } ==> uses(recs, dst.addrs(), u),
        recs[u.0].ws[u.1].work matches Doing::RestoreCopy { src, .. } ==> uses(
            recs,
            src.addrs(),
            u,
        ),
{
}

/// The converse of `lemma_item_uses`: a use of the slot at `at` is a placed item, and a copy into a
/// kept slot or out of one that uses it is of those bytes.
pub proof fn lemma_use_item<'a>(recs: Seq<InvocationSubmission<'a>>, at: ISet<Addr>, u: (int, int))
    requires
        uses(recs, at, u),
    ensures
        0 <= u.0 < recs.len() && 0 <= u.1 < recs[u.0].placed.len() && u.1 < recs[u.0].ws.len(),
        recs[u.0].ws[u.1].work matches Doing::Keep { dst, .. } ==> dst.addrs() == at,
        recs[u.0].ws[u.1].work matches Doing::RestoreCopy { src, .. } ==> src.addrs() == at,
{
}

/// The work of event `u` of the list.
pub closed spec fn listed_action<'a>(recs: Seq<InvocationSubmission<'a>>, u: (int, int)) -> Doing<
    'a,
> {
    recs[u.0].ws[u.1].work
}

/// The device or host whose log event `u` of the list went to.
pub closed spec fn log_owner_of<'a>(
    recs: Seq<InvocationSubmission<'a>>,
    u: (int, int),
) -> LogOwner {
    recs[u.0].ws[u.1].owner
}

/// The entry of event `u` of the list.
pub closed spec fn entry_of<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    u: (int, int),
) -> Submission {
    log_of(s, log_owner_of(recs, u))[recs[u.0].placed[u.1].1 as int]
}

/// The `Done` of event `u`'s entry, on the event's own device or host.
pub closed spec fn done_of<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    u: (int, int),
) -> ISet<Know> {
    entry_dones(s.sid(), owner_id(s, log_owner_of(recs, u)), entry_of(s, recs, u))
}

/// The entry of host read `x`.
pub closed spec fn read_entry_of<B: Backend>(s: Sides<B>, x: LoggedHostRead) -> Submission {
    s.hosts()[x.j as int].log()[x.n as int]
}

/// The `Done` of host read `x`'s entry, on its host.
pub closed spec fn read_done<B: Backend>(s: Sides<B>, x: LoggedHostRead) -> ISet<Know> {
    entry_dones(s.sid(), s.hosts()[x.j as int].host(), read_entry_of(s, x))
}

/// Event `u` is `v` or comes before it: an earlier record, or an earlier event of the same record.
pub closed spec fn no_later(u: (int, int), v: (int, int)) -> bool {
    u.0 < v.0 || (u.0 == v.0 && u.1 <= v.1)
}

/// Event `u` is the last listed upload from the slot at `at`, and every one before it went to the
/// same log.
pub closed spec fn last_upload<'a>(
    recs: Seq<InvocationSubmission<'a>>,
    at: ISet<Addr>,
    u: (int, int),
) -> bool {
    let last = forall|v: (int, int)| #[trigger]
        uses(recs, at, v) && listed_action(recs, v) is Upload ==> no_later(v, u) && log_owner_of(
            recs,
            v,
        ) == log_owner_of(recs, u);
    uses(recs, at, u) && listed_action(recs, u) is Upload && last
}

/// Host read `q` is the last listed one of the range `at`.
pub closed spec fn is_last_read_at(reads: Seq<LoggedHostRead>, at: ISet<Addr>, q: int) -> bool {
    &&& 0 <= q < reads.len() && reads[q].src.addrs() == at
    &&& forall|q2: int|
        0 <= q2 < reads.len() && (#[trigger] reads[q2]).src.addrs() == at ==> q2 <= q
}

/// No listed readback landed at `at`, and no copy used it as a kept slot.
pub closed spec fn no_box<'a>(recs: Seq<InvocationSubmission<'a>>, at: ISet<Addr>) -> bool {
    forall|v: (int, int)| #[trigger]
        uses(recs, at, v) ==> !(listed_action(recs, v) is Read) && !is_host_cache_copy(
            listed_action(recs, v),
        )
}

/// Every listed use of `at` is a readback of device `d`: no host unit filled it and no upload read
/// it.
pub closed spec fn slot_only_outbox_of<'a>(
    recs: Seq<InvocationSubmission<'a>>,
    at: ISet<Addr>,
    d: usize,
) -> bool {
    forall|v: (int, int)| #[trigger]
        uses(recs, at, v) ==> listed_action(recs, v) is Read && log_owner_of(recs, v)
            == LogOwner::Device(d)
}

// ---------------------------------------------------------------- The evidence is of the last use
/// **The evidence of staging slot `x` of device `d` is the `Done` of the last listed upload from
/// it**; with none listed, it has none. No readback landed in it.
#[verifier::opaque]
pub closed spec fn stage_last<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    x: StagingSlot<B>,
    d: usize,
) -> bool {
    let at = B::slot(&x.slot).range.addrs();
    &&& no_box(recs, at)
    &&& match x.last@ {
        None => {
            let unused = forall|v: (int, int)| #[trigger]
                uses(recs, at, v) ==> !(listed_action(recs, v) is Upload);
            unused
        },
        Some(c) => exists|u: (int, int)| #[trigger]
            last_upload(recs, at, u) && log_owner_of(recs, u) == LogOwner::Device(d)
                && c.done().tokens() == done_of(s, recs, u),
    }
}

/// **The evidence of outbox `x` of device `d` is the `Done` of the last listed host read of it**;
/// with none listed, it has none. Only readbacks of `d` landed in it.
#[verifier::opaque]
pub closed spec fn box_last<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: Outbox<B>,
    d: usize,
) -> bool {
    let at = B::slot(&x.slot).range.addrs();
    &&& slot_only_outbox_of(l.0, at, d)
    &&& match x.last@ {
        None => forall|q: int| 0 <= q < l.1.len() ==> (#[trigger] l.1[q]).src.addrs() != at,
        Some(dn) => exists|q: int| #[trigger]
            is_last_read_at(l.1, at, q) && dn.tokens() == read_done(s, l.1[q]),
    }
}

/// **Every slot of `sl` carries the evidence of its last use** (`stage_last`, `box_last`).
#[verifier::opaque]
pub closed spec fn slots_last<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    sl: Seq<TransferSlots<B>>,
) -> bool {
    &&& forall|d: usize, j: int|
        d < sl.len() && 0 <= j < sl[d as int].stage@.len() ==> stage_last(
            s,
            l.0,
            #[trigger] sl[d as int].stage@[j],
            d,
        )
    &&& forall|d: usize, j: int|
        d < sl.len() && 0 <= j < sl[d as int].reads@.len() ==> box_last(
            s,
            l,
            #[trigger] sl[d as int].reads@[j],
            d,
        )
}

/// The slot at `at`, in the ticket of upload `u`: `u` is still the last upload from it, and no
/// readback landed in it.
#[verifier::opaque]
pub closed spec fn upload_is_last_use<'a>(
    recs: Seq<InvocationSubmission<'a>>,
    at: ISet<Addr>,
    u: (int, int),
) -> bool {
    last_upload(recs, at, u) && no_box(recs, at)
}

/// The outbox at `at`, in the ticket of readback `v` on device `d`: `v` is still the last use of
/// it.
#[verifier::opaque]
pub closed spec fn readback_is_last_use<'a>(
    recs: Seq<InvocationSubmission<'a>>,
    at: ISet<Addr>,
    v: (int, int),
) -> bool {
    &&& uses(recs, at, v) && log_owner_of(recs, v) is Device && slot_only_outbox_of(
        recs,
        at,
        log_owner_of(recs, v)->Device_0,
    )
    &&& forall|w: (int, int)| #[trigger] uses(recs, at, w) ==> no_later(w, v)
}

/// The slots `sl` hold no range twice, and none is empty.
#[verifier::opaque]
pub closed spec fn slots_apart<B: Backend>(sl: Seq<TransferSlots<B>>) -> bool {
    &&& forall|d: int, j: int|
        0 <= d < sl.len() && 0 <= j < sl[d].stage@.len() ==> B::slot(
            &(#[trigger] sl[d].stage@[j]).slot,
        ).range.len() > 0
    &&& forall|d: int, j: int|
        0 <= d < sl.len() && 0 <= j < sl[d].reads@.len() ==> B::slot(
            &(#[trigger] sl[d].reads@[j]).slot,
        ).range.len() > 0
    &&& forall|d: int, j: int, d2: int, j2: int|
        0 <= d < sl.len() && 0 <= d2 < sl.len() && 0 <= j < sl[d].stage@.len() && 0 <= j2
            < sl[d2].stage@.len() && B::slot(&(#[trigger] sl[d].stage@[j]).slot).range.addrs()
            == B::slot(&(#[trigger] sl[d2].stage@[j2]).slot).range.addrs() ==> d == d2 && j == j2
    &&& forall|d: int, j: int, d2: int, j2: int|
        0 <= d < sl.len() && 0 <= d2 < sl.len() && 0 <= j < sl[d].reads@.len() && 0 <= j2
            < sl[d2].reads@.len() && B::slot(&(#[trigger] sl[d].reads@[j]).slot).range.addrs()
            == B::slot(&(#[trigger] sl[d2].reads@[j2]).slot).range.addrs() ==> d == d2 && j == j2
    &&& forall|d: int, j: int, d2: int, j2: int|
        0 <= d < sl.len() && 0 <= d2 < sl.len() && 0 <= j < sl[d].stage@.len() && 0 <= j2
            < sl[d2].reads@.len() ==> B::slot(&(#[trigger] sl[d].stage@[j]).slot).range.addrs()
            != B::slot(&(#[trigger] sl[d2].reads@[j2]).slot).range.addrs()
}

/// A range that is not empty holds its first byte, and all its bytes are on its device.
proof fn lemma_first_byte(r: DevRange)
    ensures
        r.len() > 0 ==> exists|a: Addr| #[trigger] r.addrs().contains(a),
        on_host_owner(r.addrs(), r.device()),
{
    if r.len() > 0 {
        assert(r.addrs().contains(r.addr()));
    }
}

// ---------------------------------------------------------------- What every use knew
/// Upload `w` from `at` is `up.0` or a later one on its log, of a record before `up.1`, and the
/// sets `ts` hold its `Done`. Opaque, so that a proof looks for a later upload once and not for a
/// later one of that one again.
#[verifier::opaque]
pub closed spec fn upload_since<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    at: ISet<Addr>,
    up: ((int, int), int),
    w: (int, int),
    ts: Seq<ISet<Know>>,
) -> bool {
    uses(recs, at, w) && listed_action(recs, w) is Upload && no_later(up.0, w) && w.0 < up.1
        && log_owner_of(recs, w) == log_owner_of(recs, up.0) && ts.contains(done_of(s, recs, w))
}

/// The sets `ts` hold, for every upload from `at` of a record before `p`, the `Done` of it or of a
/// later one, on its log.
#[verifier::opaque]
pub closed spec fn knew_uploads<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    at: ISet<Addr>,
    p: int,
    ts: Seq<ISet<Know>>,
) -> bool {
    let knew = forall|u: (int, int)| #[trigger]
        uses(recs, at, u) && listed_action(recs, u) is Upload && u.0 < p ==> exists|w: (int, int)|
         #[trigger]
            upload_since(s, recs, at, (u, p), w, ts);
    knew
}

/// Host read `q2` of `at` is `q` or a later one, and the sets `ts` hold its `Done`.
#[verifier::opaque]
pub closed spec fn read_since<B: Backend>(
    s: Sides<B>,
    reads: Seq<LoggedHostRead>,
    at: ISet<Addr>,
    q: int,
    q2: int,
    ts: Seq<ISet<Know>>,
) -> bool {
    q <= q2 < reads.len() && reads[q2].src.addrs() == at && ts.contains(read_done(s, reads[q2]))
}

/// The sets `ts` hold, for every host read of `at` for a record before `p`, the `Done` of it or of
/// a later one.
#[verifier::opaque]
pub closed spec fn knew_reads<B: Backend>(
    s: Sides<B>,
    reads: Seq<LoggedHostRead>,
    at: ISet<Addr>,
    p: int,
    ts: Seq<ISet<Know>>,
) -> bool {
    forall|q: int|
        0 <= q < reads.len() && (#[trigger] reads[q]).src.addrs() == at && reads[q].at.step < p
            ==> exists|q2: int| #[trigger] read_since(s, reads, at, q, q2, ts)
}

/// Host unit `j.0` of record `x` is the latest one before upload `i` (its fill or a later one),
/// host unit `j.1` stands at or after it on their log, and the sets `ts` hold the `Done` of `j.1`.
#[verifier::opaque]
pub closed spec fn fill_since<'a, B: Backend>(
    s: Sides<B>,
    x: InvocationSubmission<'a>,
    i: int,
    j: (int, int),
    ts: Seq<ISet<Know>>,
) -> bool {
    &&& x.ws[i].work matches Doing::Upload { fill, .. } && fill <= j.0 < i && x.ws[j.0].owner
        == x.ws[fill as int].owner
    &&& 0 <= j.1 < x.placed.len() && j.1 < x.ws.len() && x.ws[j.0].work is Host
        && x.ws[j.1].work is Host && x.ws[j.1].owner == x.ws[j.0].owner
    &&& x.placed[j.0].1 <= x.placed[j.1].1 && no_host_between(x.ws, j.0, i)
    &&& ts.contains(
        entry_dones(
            s.sid(),
            owner_id(s, x.ws[j.1].owner),
            log_of(s, x.ws[j.1].owner)[x.placed[j.1].1 as int],
        ),
    )
}

/// The sets `ts` hold the `Done` of upload `i`'s fill, or of a later host unit (`fill_since`).
#[verifier::opaque]
pub closed spec fn knew_fill<'a, B: Backend>(
    s: Sides<B>,
    x: InvocationSubmission<'a>,
    i: int,
    ts: Seq<ISet<Know>>,
) -> bool {
    exists|j: (int, int)| #[trigger] fill_since(s, x, i, j, ts)
}

/// Event `v` is the readback of host read `x`'s own record that landed in its range before it, and
/// the read waited for it and knew exactly its `Done`.
#[verifier::opaque]
pub closed spec fn own_readback<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    x: LoggedHostRead,
    v: (int, int),
) -> bool {
    &&& uses(recs, x.src.addrs(), v) && listed_action(recs, v) is Read && v.0 == x.at.step
        && ref_lt(occurrence(recs[v.0].k, recs[v.0].ws[v.1]), x.at)
    &&& entry_waits(read_entry_of(s, x)).contains(
        Wait::HostObserved(
            occurrence(recs[v.0].k, recs[v.0].ws[v.1]),
            owner_id(s, log_owner_of(recs, v)),
        ),
    )
    &&& entry_known(read_entry_of(s, x)) == done_of(s, recs, v)
}

/// The bytes `at` are in the memory of host `h`.
pub closed spec fn on_host_owner(at: ISet<Addr>, h: DeviceId) -> bool {
    forall|a: Addr| #[trigger] at.contains(a) ==> a.device == h
}

/// **What use `u` of the slot at `at` is**: its slot is not empty, its entry is an `Op` on the
/// queue of its kind that waits on and knows exactly what its call held, and the call held the
/// `Done`s of the slot's earlier uses (`knew_uploads`, `knew_fill`, `knew_reads`). A fill runs on
/// the owner its slot is on.
#[verifier::opaque]
pub closed spec fn use_knew<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    at: ISet<Addr>,
    u: (int, int),
) -> bool {
    let h = l.0[u.0].held[u.1];
    let e = entry_of(s, l.0, u);
    &&& u.1 < l.0[u.0].held.len() && exists|a: Addr| #[trigger] at.contains(a)
    &&& owner_in(s, log_owner_of(l.0, u)) && l.0[u.0].placed[u.1].1 < log_of(
        s,
        log_owner_of(l.0, u),
    ).len()
    &&& e is Op && e->Op_at == occurrence(l.0[u.0].k, l.0[u.0].ws[u.1]) && entry_waits(e)
        == waits_of(s.sid(), h.0, h.1) && entry_known(e) == known_of(h.0, h.1)
    &&& entry_stream(e) == Some(queue_of(s.uses_copy_stream(), listed_action(l.0, u)))
    &&& match listed_action(l.0, u) {
        Doing::Host { .. } => log_owner_of(l.0, u) is Host && on_host_owner(
            at,
            owner_id(s, log_owner_of(l.0, u)),
        ) && knew_uploads(s, l.0, at, u.0, h.1),
        Doing::Upload { fill, .. } => log_owner_of(l.0, u) is Device && 0 <= fill < u.1
            && knew_uploads(s, l.0, at, u.0, h.1) && knew_fill(s, l.0[u.0], u.1, h.1),
        Doing::Read { .. } => log_owner_of(l.0, u) is Device && knew_reads(s, l.1, at, u.0, h.1),
        Doing::Keep { .. } => log_owner_of(l.0, u) is Device && refill_knew(s, l, at, u, h.1),
        Doing::RestoreCopy { .. } => log_owner_of(l.0, u) is Device && sent_back_knew(
            s,
            l,
            at,
            u,
            h.1,
        ),
        _ => false,
    }
}

/// Two uses `u`, `v` of one slot: both are of a kept slot or neither is; both are readbacks or
/// neither is; two uploads, or two readbacks, are on one log; and in one record only a host unit
/// may come before another use of its slot.
#[verifier::opaque]
pub closed spec fn uses_agree<'a>(
    recs: Seq<InvocationSubmission<'a>>,
    u: (int, int),
    v: (int, int),
) -> bool {
    &&& (listed_action(recs, u) is Read) == (listed_action(recs, v) is Read)
    &&& !(listed_action(recs, u) is Host) && !(listed_action(recs, v) is Host) ==> log_owner_of(
        recs,
        u,
    ) == log_owner_of(recs, v)
    &&& u.0 == v.0 && u.1 < v.1 ==> listed_action(recs, u) is Host
    &&& is_host_cache_copy(listed_action(recs, u)) == is_host_cache_copy(listed_action(recs, v))
}

/// Host read `x` is an `Op` of its occurrence on its owner, the owner its range is on, and it held
/// the `Done` of the readback of its own record that landed in that range before it.
#[verifier::opaque]
pub closed spec fn read_knew<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    x: LoggedHostRead,
) -> bool {
    &&& x.j < s.hosts().len() && x.n < s.hosts()[x.j as int].log().len()
        && s.hosts()[x.j as int].host() == x.src.device() && x.src.len() > 0
    &&& read_entry_of(s, x) is Op && read_entry_of(s, x)->Op_at == x.at
    &&& exists|v: (int, int)| #[trigger] own_readback(s, recs, x, v)
}

/// The host reads on one host are in the order of its log.
pub closed spec fn reads_in_order(reads: Seq<LoggedHostRead>) -> bool {
    forall|q: int, q2: int|
        0 <= q < q2 < reads.len() && (#[trigger] reads[q]).j == (#[trigger] reads[q2]).j
            ==> reads[q].n < reads[q2].n
}

/// Of any two host reads on one host the earlier listed one is earlier in the log.
pub proof fn lemma_reads_in_order<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
)
    requires
        slot_uses_knew_earlier(s, l),
    ensures
        forall|q: int, q2: int|
            0 <= q < q2 < l.1.len() && (#[trigger] l.1[q]).j == (#[trigger] l.1[q2]).j ==> l.1[q].n
                < l.1[q2].n,
{
    reveal(slot_uses_knew_earlier);
}

/// **Every listed use of a slot knew the uses before it** (`use_knew`, `read_knew`), and the uses
/// of one slot agree (`uses_agree`).
#[verifier::opaque]
pub closed spec fn slot_uses_knew_earlier<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
) -> bool {
    &&& forall|at: ISet<Addr>, u: (int, int)| #[trigger] uses(l.0, at, u) ==> use_knew(s, l, at, u)
    &&& forall|at: ISet<Addr>, u: (int, int), v: (int, int)| #[trigger]
        uses(l.0, at, u) && #[trigger] uses(l.0, at, v) ==> uses_agree(l.0, u, v)
    &&& forall|q: int| 0 <= q < l.1.len() ==> read_knew(s, l.0, #[trigger] l.1[q])
    &&& reads_in_order(l.1)
}

// ---------------------------------------------------------------- Kept slots (`kept_last`)
/// Every listed use of `at` is a copy on device `d` into it or out of it: no host unit filled it,
/// and no host read took it.
pub closed spec fn kept_of<'a>(
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    at: ISet<Addr>,
    d: usize,
) -> bool {
    &&& forall|v: (int, int)| #[trigger]
        uses(l.0, at, v) ==> is_host_cache_copy(listed_action(l.0, v)) && log_owner_of(l.0, v)
            == LogOwner::Device(d)
    &&& forall|q: int| 0 <= q < l.1.len() ==> (#[trigger] l.1[q]).src.addrs() != at
}

/// Event `v` is the last listed copy into the slot at `at`, of the records before `p`.
pub closed spec fn is_last_offload<'a>(
    recs: Seq<InvocationSubmission<'a>>,
    at: ISet<Addr>,
    p: int,
    v: (int, int),
) -> bool {
    &&& uses(recs, at, v) && listed_action(recs, v) is Keep && v.0 < p
    &&& forall|w: (int, int)| #[trigger]
        uses(recs, at, w) && listed_action(recs, w) is Keep && w.0 < p ==> no_later(w, v)
}

/// Event `u` is the last listed copy out of the slot at `at`, of the records before `p`.
pub closed spec fn last_back<'a>(
    recs: Seq<InvocationSubmission<'a>>,
    at: ISet<Addr>,
    p: int,
    u: (int, int),
) -> bool {
    &&& uses(recs, at, u) && listed_action(recs, u) is RestoreCopy && u.0 < p
    &&& forall|w: (int, int)| #[trigger]
        uses(recs, at, w) && listed_action(recs, w) is RestoreCopy && w.0 < p ==> no_later(w, u)
}

/// `c` is the completion of the last listed copy into `at` of the records before `p`; none if there
/// is none.
pub closed spec fn fill_is<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    at: ISet<Addr>,
    p: int,
    c: Option<B::Completed>,
) -> bool {
    match c {
        None => forall|v: (int, int)| #[trigger]
            uses(recs, at, v) && v.0 < p ==> !(listed_action(recs, v) is Keep),
        Some(c) => exists|v: (int, int)| #[trigger]
            is_last_offload(recs, at, p, v) && c.done().tokens() == done_of(s, recs, v),
    }
}

/// `c` is the completion of the last listed copy out of `at` of the records before `p`; none if
/// there is none.
pub closed spec fn back_is<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    at: ISet<Addr>,
    p: int,
    c: Option<B::Completed>,
) -> bool {
    match c {
        None => forall|u: (int, int)| #[trigger]
            uses(recs, at, u) && u.0 < p ==> !(listed_action(recs, u) is RestoreCopy),
        Some(c) => exists|u: (int, int)| #[trigger]
            last_back(recs, at, p, u) && c.done().tokens() == done_of(s, recs, u),
    }
}

/// **The evidence of kept slot `x` of device `d`**: which copy filled it last and which copy out of
/// it was the last, the end of each seen.
#[verifier::opaque]
pub closed spec fn kept_last<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: TrackedHostCacheSlot<B>,
    d: usize,
) -> bool {
    let at = B::slot(&x.slot).range.addrs();
    let p = l.0.len() as int;
    kept_of(l, at, d) && fill_is(s, l.0, at, p, x.filled@) && back_is(s, l.0, at, p, x.sent@)
}

/// **A filled kept slot holds what its last fill brought** (trust assumption `record-op`: a slot
/// with this `holds` has the bytes that the occurrence left there).
#[verifier::opaque]
pub closed spec fn kept_holds<'a, B: Backend>(
    recs: Seq<InvocationSubmission<'a>>,
    x: TrackedHostCacheSlot<B>,
) -> bool {
    x.filled@ is Some ==> exists|v: (int, int)| #[trigger]
        is_last_offload(recs, B::slot(&x.slot).range.addrs(), recs.len() as int, v) && B::slot(
            &x.slot,
        ).holds == Some(occurrence(recs[v.0].k, recs[v.0].ws[v.1]))
}

/// Every kept slot of `sl` carries the evidence of its last fill and of the last copy out of it,
/// and holds what came.
#[verifier::opaque]
pub closed spec fn host_cache_evidences_are_last<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    sl: Seq<TransferSlots<B>>,
) -> bool {
    forall|d: usize, j: int|
        d < sl.len() && 0 <= j < sl[d as int].kept@.len() ==> kept_last(
            s,
            l,
            #[trigger] sl[d as int].kept@[j],
            d,
        ) && kept_holds(l.0, sl[d as int].kept@[j])
}

/// The slot at `at`, in the ticket of copy `u` on device `d`: `u` is still the last use of it.
#[verifier::opaque]
pub closed spec fn host_cache_copy_is_last<'a>(
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    at: ISet<Addr>,
    u: (int, int),
    d: usize,
) -> bool {
    &&& uses(l.0, at, u) && kept_of(l, at, d)
    &&& forall|w: (int, int)| #[trigger] uses(l.0, at, w) ==> w == u || w.0 < u.0
}

/// Copy `w` out of `at` is `up.0` or a later one, of a record before `up.1`, on its log, and the
/// sets `ts` hold its `Done`.
#[verifier::opaque]
pub closed spec fn back_since<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    at: ISet<Addr>,
    up: ((int, int), int),
    w: (int, int),
    ts: Seq<ISet<Know>>,
) -> bool {
    uses(recs, at, w) && listed_action(recs, w) is RestoreCopy && no_later(up.0, w) && w.0 < up.1
        && log_owner_of(recs, w) == log_owner_of(recs, up.0) && ts.contains(done_of(s, recs, w))
}

/// The sets `ts` hold, for every copy out of `at` of a record before `p`, the `Done` of it or of a
/// later one, on its log. As `knew_uploads`.
#[verifier::opaque]
pub closed spec fn knew_backs<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    at: ISet<Addr>,
    p: int,
    ts: Seq<ISet<Know>>,
) -> bool {
    forall|u: (int, int)| #[trigger]
        uses(recs, at, u) && listed_action(recs, u) is RestoreCopy && u.0 < p ==> exists|
            w: (int, int),
        | #[trigger]
            back_since(s, recs, at, (u, p), w, ts)
}

/// No listed host read is of `at`.
pub closed spec fn no_read(reads: Seq<LoggedHostRead>, at: ISet<Addr>) -> bool {
    forall|q: int| 0 <= q < reads.len() ==> (#[trigger] reads[q]).src.addrs() != at
}

/// **The copy into the slot knew every copy out of it before**, and no host read took it.
#[verifier::opaque]
pub closed spec fn refill_knew<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    at: ISet<Addr>,
    v: (int, int),
    ts: Seq<ISet<Know>>,
) -> bool {
    no_read(l.1, at) && knew_backs(s, l.0, at, v.0, ts)
}

/// Copy `v` is the last one into `at` of a record before `p`, on owner `owner`, and the sets `ts`
/// hold its `Done`.
#[verifier::opaque]
pub closed spec fn fill_seen<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    at: ISet<Addr>,
    pr: (int, LogOwner),
    v: (int, int),
    ts: Seq<ISet<Know>>,
) -> bool {
    is_last_offload(recs, at, pr.0, v) && log_owner_of(recs, v) == pr.1 && ts.contains(
        done_of(s, recs, v),
    )
}

/// **The copy out of the slot knew its fill and every copy out of it before**, and no host read
/// took it.
#[verifier::opaque]
pub closed spec fn sent_back_knew<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    at: ISet<Addr>,
    u: (int, int),
    ts: Seq<ISet<Know>>,
) -> bool {
    &&& no_read(l.1, at) && knew_backs(s, l.0, at, u.0, ts)
    &&& exists|v: (int, int)| #[trigger] fill_seen(s, l.0, at, (u.0, log_owner_of(l.0, u)), v, ts)
}

/// **`x`, the slot as copy `u` took it, carried the evidence of the uses before `u`**, and held
/// what its last fill brought: what a session keeps beside the ticket until its end is seen.
#[verifier::opaque]
pub closed spec fn taken_slot_evidence_is_last<'a, B: Backend>(
    s: Sides<B>,
    recs: Seq<InvocationSubmission<'a>>,
    x: TrackedHostCacheSlot<B>,
    u: (int, int),
) -> bool {
    let at = B::slot(&x.slot).range.addrs();
    &&& fill_is(s, recs, at, u.0, x.filled@) && back_is(s, recs, at, u.0, x.sent@)
    &&& x.filled@ is Some ==> exists|v: (int, int)| #[trigger]
        is_last_offload(recs, at, u.0, v) && B::slot(&x.slot).holds == Some(
            occurrence(recs[v.0].k, recs[v.0].ws[v.1]),
        )
}

/// The kept slots of `sl` are not empty, none lies where another does, and none where a staging
/// slot or an outbox lies.
#[verifier::opaque]
pub closed spec fn kept_apart<B: Backend>(sl: Seq<TransferSlots<B>>) -> bool {
    &&& forall|d: int, j: int|
        0 <= d < sl.len() && 0 <= j < sl[d].kept@.len() ==> B::slot(
            &(#[trigger] sl[d].kept@[j]).slot,
        ).range.len() > 0
    &&& forall|d: int, j: int, d2: int, j2: int|
        0 <= d < sl.len() && 0 <= d2 < sl.len() && 0 <= j < sl[d].kept@.len() && 0 <= j2
            < sl[d2].kept@.len() && B::slot(&(#[trigger] sl[d].kept@[j]).slot).range.addrs()
            == B::slot(&(#[trigger] sl[d2].kept@[j2]).slot).range.addrs() ==> d == d2 && j == j2
    &&& forall|d: int, j: int, d2: int, j2: int|
        0 <= d < sl.len() && 0 <= d2 < sl.len() && 0 <= j < sl[d].kept@.len() && 0 <= j2
            < sl[d2].stage@.len() ==> B::slot(&(#[trigger] sl[d].kept@[j]).slot).range.addrs()
            != B::slot(&(#[trigger] sl[d2].stage@[j2]).slot).range.addrs()
    &&& forall|d: int, j: int, d2: int, j2: int|
        0 <= d < sl.len() && 0 <= d2 < sl.len() && 0 <= j < sl[d].kept@.len() && 0 <= j2
            < sl[d2].reads@.len() ==> B::slot(&(#[trigger] sl[d].kept@[j]).slot).range.addrs()
            != B::slot(&(#[trigger] sl[d2].reads@[j2]).slot).range.addrs()
}

/// Each of the first `n` events that is a copy out of a kept slot takes one that a copy has filled.
#[verifier::opaque]
pub closed spec fn backs_filled<B: Backend>(
    sl: Seq<TransferSlots<B>>,
    ws: Seq<EventWork>,
    n: int,
) -> bool {
    forall|i: int|
        0 <= i < n && i < ws.len() && (#[trigger] ws[i]).work is RestoreCopy
            ==> host_cache_slot_of_event(sl, ws, i).filled@ is Some
}

/// **Ticket `t` is that of copy `u`**, the last use of the slot that it holds: its tokens are those
/// of the copy's entry.
#[verifier::opaque]
pub closed spec fn is_host_cache_ticket<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    t: (usize, B::Ticket),
    u: (int, int),
) -> bool {
    &&& B::ticket_slot(&t.1) is Some && host_cache_copy_is_last(
        l,
        B::ticket_slot(&t.1)->Some_0.range.addrs(),
        u,
        t.0,
    )
    &&& tokens(&t.1) == entry_tokens(
        s.sid(),
        owner_id(s, log_owner_of(l.0, u)),
        entry_of(s, l.0, u),
    )
}

/// What the list says of one use, and that the use is at a place in the log of a device or host of
/// `s`.
proof fn lemma_knew_at<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    at: ISet<Addr>,
    u: (int, int),
)
    requires
        slot_uses_knew_earlier(s, l),
        uses(l.0, at, u),
    ensures
        use_knew(s, l, at, u),
        u.1 < l.0[u.0].held.len(),
        owner_in(s, log_owner_of(l.0, u)) && l.0[u.0].placed[u.1].1 < log_of(
            s,
            log_owner_of(l.0, u),
        ).len(),
{
    reveal(slot_uses_knew_earlier);
    assert(use_knew(s, l, at, u));
    reveal(use_knew);
}

/// What the list says of one host read.
proof fn lemma_read_knew_at<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    q: int,
)
    requires
        slot_uses_knew_earlier(s, l),
        0 <= q < l.1.len(),
    ensures
        read_knew(s, l.0, l.1[q]),
        l.1[q].j < s.hosts().len() && l.1[q].n < s.hosts()[l.1[q].j as int].log().len(),
{
    reveal(slot_uses_knew_earlier);
    assert(read_knew(s, l.0, l.1[q]));
    reveal(read_knew);
}

/// **What the list says of one host read**, in open terms for a reader outside this module: its
/// entry is an `Op` of its occurrence, on the host that its range is on.
pub proof fn lemma_read_place<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    q: int,
)
    requires
        slot_uses_knew_earlier(s, l),
        0 <= q < l.1.len(),
    ensures
        ({
            let x = l.1[q];
            let h = s.hosts()[x.j as int];
            &&& x.j < s.hosts().len() && x.n < h.log().len() && h.host() == x.src.device()
            &&& h.log()[x.n as int] is Op && h.log()[x.n as int]->Op_at == x.at
        }),
{
    lemma_read_knew_at(s, l, q);
    reveal(read_knew);
}

/// A listed host read reads some byte.
pub proof fn lemma_read_some<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    q: int,
)
    requires
        slot_uses_knew_earlier(s, l),
        0 <= q < l.1.len(),
    ensures
        l.1[q].src.len() > 0,
{
    lemma_read_knew_at(s, l, q);
    reveal(read_knew);
}

/// A use of a slot is of some byte.
pub proof fn lemma_use_some<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    at: ISet<Addr>,
    u: (int, int),
)
    requires
        slot_uses_knew_earlier(s, l),
        uses(l.0, at, u),
    ensures
        exists|a: Addr| #[trigger] at.contains(a),
{
    lemma_knew_at(s, l, at, u);
    reveal(use_knew);
}

/// A listed host read's range is the outbox that a readback of its record used.
pub proof fn lemma_read_used<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    q: int,
) -> (v: (int, int))
    requires
        slot_uses_knew_earlier(s, l),
        0 <= q < l.1.len(),
    ensures
        uses(l.0, l.1[q].src.addrs(), v),
        0 <= v.0 < l.0.len(),
        v.0 == l.1[q].at.step,
{
    lemma_read_knew_at(s, l, q);
    reveal(read_knew);
    reveal(own_readback);
    choose|v: (int, int)| #[trigger] own_readback(s, l.0, l.1[q], v)
}

/// Any two uses of one slot agree (`uses_agree`), in either order.
proof fn lemma_agree_at<'a, B: Backend>(
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    at: ISet<Addr>,
    u: (int, int),
    v: (int, int),
)
    requires
        slot_uses_knew_earlier(s, l),
        uses(l.0, at, u),
        uses(l.0, at, v),
    ensures
        uses_agree(l.0, u, v),
        uses_agree(l.0, v, u),
{
    reveal(slot_uses_knew_earlier);
}

// ---------------------------------------------------------------- The runner's logs only grow
/// Every device, host and log entry of `s0` is in `s1` as it was.
pub closed spec fn entries_stay<B: Backend>(s0: Sides<B>, s1: Sides<B>) -> bool {
    &&& s1.sid() == s0.sid() && s1.uses_copy_stream() == s0.uses_copy_stream() && s1.hosts().len()
        == s0.hosts().len()
    &&& forall|owner: LogOwner| #[trigger]
        owner_in(s0, owner) ==> owner_in(s1, owner) && owner_id(s1, owner) == owner_id(s0, owner)
            && log_of(s0, owner).len() <= log_of(s1, owner).len()
    &&& forall|owner: LogOwner, n: int|
        owner_in(s0, owner) && 0 <= n < log_of(s0, owner).len() ==> #[trigger] log_of(s1, owner)[n]
            == log_of(s0, owner)[n]
}

/// With the same devices and hosts and logs that only grew, every entry stays.
pub proof fn lemma_entries_stay<B: Backend>(s0: Sides<B>, s1: Sides<B>)
    requires
        same_owners(s0, s1),
        forall|owner: LogOwner| #[trigger]
            owner_in(s0, owner) ==> log_of(s0, owner).is_prefix_of(log_of(s1, owner)),
    ensures
        entries_stay(s0, s1),
{
    assert forall|owner: LogOwner| #[trigger] owner_in(s0, owner) implies owner_in(s1, owner)
        && owner_id(s1, owner) == owner_id(s0, owner) && log_of(s0, owner).len() <= log_of(
        s1,
        owner,
    ).len() by {
        match owner {
            LogOwner::Device(d) => {
                reveal(same_handle);
                assert(same_handle(s0.devices()[d as int].view(), s1.devices()[d as int].view()));
            },
            LogOwner::Host(j) => assert(s1.hosts()[j as int].host() == s0.hosts()[j as int].host()),
        }
    }
    assert forall|owner: LogOwner, n: int|
        owner_in(s0, owner) && 0 <= n < log_of(s0, owner).len() implies #[trigger] log_of(
        s1,
        owner,
    )[n] == log_of(s0, owner)[n] by {
        assert(log_of(s0, owner).is_prefix_of(log_of(s1, owner)));
    }
}

/// A record's submission keeps every entry.
proof fn lemma_placed_stay<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    x: InvocationSubmission<'a>,
    n: int,
)
    requires
        placed_ok(s, x.k, x.ws, x.placed, n),
        same_owners(s.0, s.1),
    ensures
        entries_stay(s.0, s.1),
{
    assert forall|owner: LogOwner| #[trigger] owner_in(s.0, owner) implies log_of(
        s.0,
        owner,
    ).is_prefix_of(log_of(s.1, owner)) by {
        match owner {
            LogOwner::Device(d) => assert(grew_by(
                s,
                LogOwner::Device(d as int as usize),
                x.placed,
                n,
            )),
            LogOwner::Host(j) => assert(grew_by(s, LogOwner::Host(j as int as usize), x.placed, n)),
        }
    }
    lemma_entries_stay(s.0, s.1);
}

/// The uses of a longer list that are of the old records are the old uses, with the same work, log
/// and `Done`.
proof fn lemma_uses_grow<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    recs: Seq<InvocationSubmission<'a>>,
    recs2: Seq<InvocationSubmission<'a>>,
    at: ISet<Addr>,
    u: (int, int),
)
    requires
        recs.is_prefix_of(recs2),
        u.0 < recs.len(),
    ensures
        uses(recs2, at, u) == uses(recs, at, u),
        uses(recs, at, u) ==> recs2[u.0] == recs[u.0] && listed_action(recs2, u) == listed_action(
            recs,
            u,
        ) && log_owner_of(recs2, u) == log_owner_of(recs, u),
        uses(recs, at, u) && entries_stay(s.0, s.1) && owner_in(s.0, log_owner_of(recs, u))
            && recs[u.0].placed[u.1].1 < log_of(s.0, log_owner_of(recs, u)).len() ==> entry_of(
            s.1,
            recs2,
            u,
        ) == entry_of(s.0, recs, u) && done_of(s.1, recs2, u) == done_of(s.0, recs, u),
{
    if u.0 >= 0 {
        assert(recs2[u.0] == recs[u.0]);
    }
}

/// A host read's `Done` stays its `Done`.
proof fn lemma_read_done_stays<B: Backend>(s: (Sides<B>, Sides<B>), x: LoggedHostRead)
    requires
        entries_stay(s.0, s.1),
        x.j < s.0.hosts().len() && x.n < s.0.hosts()[x.j as int].log().len(),
    ensures
        x.j < s.1.hosts().len() && x.n < s.1.hosts()[x.j as int].log().len(),
        s.1.hosts()[x.j as int].host() == s.0.hosts()[x.j as int].host(),
        read_entry_of(s.1, x) == read_entry_of(s.0, x),
        read_done(s.1, x) == read_done(s.0, x),
{
    let owner = LogOwner::Host(x.j);
    assert(owner_in(s.0, owner));
    assert(log_of(s.1, owner)[x.n as int] == log_of(s.0, owner)[x.n as int]);
}

/// The list `l2` is `l` with more records and more host reads after them.
pub closed spec fn list_grew<'a>(
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    l2: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
) -> bool {
    l.0.is_prefix_of(l2.0) && l.1.is_prefix_of(l2.1)
}

/// An old use still knows the uploads that it knew.
proof fn lemma_uploads_grow<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    recs2: Seq<InvocationSubmission<'a>>,
    at: ISet<Addr>,
    p: int,
    ts: Seq<ISet<Know>>,
)
    requires
        slot_uses_knew_earlier(s.0, l),
        entries_stay(s.0, s.1),
        l.0.is_prefix_of(recs2),
        p <= l.0.len(),
        knew_uploads(s.0, l.0, at, p, ts),
    ensures
        knew_uploads(s.1, recs2, at, p, ts),
{
    reveal(knew_uploads);
    assert forall|v: (int, int)| #[trigger]
        uses(recs2, at, v) && listed_action(recs2, v) is Upload && v.0 < p implies exists|
        w: (int, int),
    | #[trigger]
        upload_since(s.1, recs2, at, (v, p), w, ts) by {
        lemma_uses_grow(s, l.0, recs2, at, v);
        let w = choose|w: (int, int)| #[trigger] upload_since(s.0, l.0, at, (v, p), w, ts);
        reveal(upload_since);
        lemma_knew_at(s.0, l, at, w);
        lemma_uses_grow(s, l.0, recs2, at, w);
        assert(upload_since(s.1, recs2, at, (v, p), w, ts));
    }
}

/// An old use still knows the host reads that it knew; every new one of its range is of record `p`
/// or a later one.
proof fn lemma_reads_grow<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    reads2: Seq<LoggedHostRead>,
    at: ISet<Addr>,
    p: int,
    ts: Seq<ISet<Know>>,
)
    requires
        slot_uses_knew_earlier(s.0, l),
        entries_stay(s.0, s.1),
        l.1.is_prefix_of(reads2),
        forall|q: int|
            l.1.len() <= q < reads2.len() && (#[trigger] reads2[q]).src.addrs() == at
                ==> reads2[q].at.step >= p,
        knew_reads(s.0, l.1, at, p, ts),
    ensures
        knew_reads(s.1, reads2, at, p, ts),
{
    reveal(knew_reads);
    assert forall|q: int|
        0 <= q < reads2.len() && (#[trigger] reads2[q]).src.addrs() == at && reads2[q].at.step
            < p implies exists|q2: int| #[trigger] read_since(s.1, reads2, at, q, q2, ts) by {
        assert(q < l.1.len());
        assert(reads2[q] == l.1[q]);
        let q2 = choose|q2: int| #[trigger] read_since(s.0, l.1, at, q, q2, ts);
        reveal(read_since);
        assert(reads2[q2] == l.1[q2]);
        lemma_read_knew_at(s.0, l, q2);
        lemma_read_done_stays(s, l.1[q2]);
        assert(read_since(s.1, reads2, at, q, q2, ts));
    }
}

/// An old use still knows what it knew: every new host read of a readback's range is of its record
/// or a later one, and none is of a kept slot.
proof fn lemma_use_grows<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    l2: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    at: ISet<Addr>,
    u: (int, int),
)
    requires
        slot_uses_knew_earlier(s.0, l),
        entries_stay(s.0, s.1),
        list_grew(l, l2),
        uses(l.0, at, u),
        listed_action(l.0, u) is Read ==> forall|q: int|
            l.1.len() <= q < l2.1.len() && (#[trigger] l2.1[q]).src.addrs() == at
                ==> l2.1[q].at.step >= u.0,
        is_host_cache_copy(listed_action(l.0, u)) ==> forall|q: int|
            l.1.len() <= q < l2.1.len() ==> (#[trigger] l2.1[q]).src.addrs() != at,
    ensures
        use_knew(s.1, l2, at, u),
{
    lemma_knew_at(s.0, l, at, u);
    lemma_uses_grow(s, l.0, l2.0, at, u);
    let x = l.0[u.0];
    let h = x.held[u.1];
    reveal(use_knew);
    if listed_action(l.0, u) is Read {
        lemma_reads_grow(s, l, l2.1, at, u.0, h.1);
    } else if is_host_cache_copy(listed_action(l.0, u)) {
        lemma_kept_use_grows(s, l, l2, at, u, h.1);
    } else {
        lemma_uploads_grow(s, l, l2.0, at, u.0, h.1);
        if listed_action(l.0, u) is Upload {
            assert forall|j: int|
                0 <= j < x.placed.len() && j < x.ws.len() && (
                #[trigger] x.ws[j]).work is Host implies owner_in(s.0, x.ws[j].owner)
                && x.placed[j].1 < log_of(s.0, x.ws[j].owner).len() by {
                let atj = x.ws[j].work->Host_dst.addrs();
                assert(uses(l.0, atj, (u.0, j)));
                lemma_knew_at(s.0, l, atj, (u.0, j));
            }
            lemma_fill_grows(s, x, u.1, h.1);
        }
    }
}

/// An upload still knows the fill that it knew.
proof fn lemma_fill_grows<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    x: InvocationSubmission<'a>,
    i: int,
    ts: Seq<ISet<Know>>,
)
    requires
        knew_fill(s.0, x, i, ts),
        entries_stay(s.0, s.1),
        forall|j: int|
            0 <= j < x.placed.len() && j < x.ws.len() && (#[trigger] x.ws[j]).work is Host
                ==> owner_in(s.0, x.ws[j].owner) && x.placed[j].1 < log_of(
                s.0,
                x.ws[j].owner,
            ).len(),
    ensures
        knew_fill(s.1, x, i, ts),
{
    reveal(knew_fill);
    reveal(fill_since);
    let j = choose|j: (int, int)| #[trigger] fill_since(s.0, x, i, j, ts);
    assert(x.ws[j.1].work is Host);
    assert(log_of(s.1, x.ws[j.1].owner)[x.placed[j.1].1 as int] == log_of(
        s.0,
        x.ws[j.1].owner,
    )[x.placed[j.1].1 as int]);
    assert(fill_since(s.1, x, i, j, ts));
}

/// A host read still knows what it knew.
proof fn lemma_read_grows<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    recs: Seq<InvocationSubmission<'a>>,
    recs2: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
    x: LoggedHostRead,
)
    requires
        slot_uses_knew_earlier(s.0, (recs, reads)),
        read_knew(s.0, recs, x),
        entries_stay(s.0, s.1),
        recs.is_prefix_of(recs2),
    ensures
        read_knew(s.1, recs2, x),
{
    reveal(read_knew);
    lemma_read_done_stays(s, x);
    let v = choose|v: (int, int)| #[trigger] own_readback(s.0, recs, x, v);
    reveal(own_readback);
    lemma_uses_grow(s, recs, recs2, x.src.addrs(), v);
    lemma_knew_at(s.0, (recs, reads), x.src.addrs(), v);
    assert(own_readback(s.1, recs2, x, v));
}

/// The evidence of a staging slot that no new upload read and no new readback landed in stays that
/// of its last use.
proof fn lemma_stage_grows<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    recs2: Seq<InvocationSubmission<'a>>,
    x: StagingSlot<B>,
    d: usize,
)
    requires
        slot_uses_knew_earlier(s.0, l),
        stage_last(s.0, l.0, x, d),
        entries_stay(s.0, s.1),
        l.0.is_prefix_of(recs2),
        forall|v: (int, int)| #[trigger]
            uses(recs2, B::slot(&x.slot).range.addrs(), v) && v.0 >= l.0.len() ==> listed_action(
                recs2,
                v,
            ) is Host,
    ensures
        stage_last(s.1, recs2, x, d),
{
    reveal(stage_last);
    let at = B::slot(&x.slot).range.addrs();
    let recs = l.0;
    assert forall|v: (int, int)| #[trigger] uses(recs2, at, v) && v.0 < recs.len() implies uses(
        recs,
        at,
        v,
    ) && listed_action(recs2, v) == listed_action(recs, v) && log_owner_of(recs2, v)
        == log_owner_of(recs, v) by {
        lemma_uses_grow(s, recs, recs2, at, v);
    }
    if let Some(c) = x.last@ {
        let u = choose|u: (int, int)| #[trigger]
            last_upload(recs, at, u) && log_owner_of(recs, u) == LogOwner::Device(d)
                && c.done().tokens() == done_of(s.0, recs, u);
        lemma_uses_grow(s, recs, recs2, at, u);
        lemma_knew_at(s.0, l, at, u);
        assert(last_upload(recs2, at, u));
    }
}

/// The evidence of an outbox that no new event used and no new host read read stays that of its
/// last use.
proof fn lemma_box_grows<'a, B: Backend>(
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    l2: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    x: Outbox<B>,
    d: usize,
)
    requires
        slot_uses_knew_earlier(s.0, l),
        box_last(s.0, l, x, d),
        entries_stay(s.0, s.1),
        list_grew(l, l2),
        forall|v: (int, int)| #[trigger]
            uses(l2.0, B::slot(&x.slot).range.addrs(), v) ==> v.0 < l.0.len(),
        forall|q: int|
            l.1.len() <= q < l2.1.len() ==> (#[trigger] l2.1[q]).src.addrs() != B::slot(
                &x.slot,
            ).range.addrs(),
    ensures
        box_last(s.1, l2, x, d),
{
    reveal(box_last);
    let at = B::slot(&x.slot).range.addrs();
    assert forall|v: (int, int)| #[trigger] uses(l2.0, at, v) implies listed_action(l2.0, v) is Read
        && log_owner_of(l2.0, v) == LogOwner::Device(d) by {
        lemma_uses_grow(s, l.0, l2.0, at, v);
        assert(uses(l.0, at, v));
    }
    assert forall|q: int| 0 <= q < l2.1.len() && (#[trigger] l2.1[q]).src.addrs() == at implies q
        < l.1.len() && l2.1[q] == l.1[q] by {}
    if let Some(dn) = x.last@ {
        let q = choose|q: int| #[trigger]
            is_last_read_at(l.1, at, q) && dn.tokens() == read_done(s.0, l.1[q]);
        lemma_read_knew_at(s.0, l, q);
        lemma_read_done_stays(s, l.1[q]);
        assert(l2.1[q] == l.1[q]);
        assert(is_last_read_at(l2.1, at, q));
    }
}

} // verus!
