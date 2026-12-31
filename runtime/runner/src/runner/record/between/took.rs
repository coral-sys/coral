//! **The tickets of a whole record hold the slots that it was given**, each slot in one ticket: for
//! each device, the ranges of the slots before the record are those of the slots left and those in
//! the tickets (`lemma_tickets_took`). And what a path keeps between two records stays as the logs
//! grow: tickets in flight (`lemma_record_tickets_grew`), and slots put together or taken apart
//! (`lemma_rest_of`).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports))]
use super::*;
#[cfg(verus_keep_ghost)]
use super::last_use::{entries_stay, lemma_entries_stay};
use coral_runtime_plugin::plugin::backend::DevRange;
#[cfg(verus_keep_ghost)]
use vstd::multiset::group_multiset_axioms;
#[cfg(verus_keep_ghost)]
use vstd::seq_lib::to_multiset_build;

verus! {

// ---------------------------------------------------------------- The ranges of slots, in lists
// and in tickets
/// Where a staging slot lies.
// verus-lint: allow(no-new-open-spec): one field; a named function, so that two lists mapped by it are one list
pub open spec fn stage_at<B: Backend>() -> spec_fn(StagingSlot<B>) -> DevRange {
    |x: StagingSlot<B>| B::slot(&x.slot).range
}

/// Where an outbox lies.
// verus-lint: allow(no-new-open-spec): one field, named as `stage_at` is
pub open spec fn box_at<B: Backend>() -> spec_fn(Outbox<B>) -> DevRange {
    |x: Outbox<B>| B::slot(&x.slot).range
}

/// The ticket is on device `d`.
// verus-lint: allow(no-new-open-spec): one comparison, named as `stage_at` is
pub open spec fn tickets_on<B: Backend>(d: int) -> spec_fn((usize, B::Ticket)) -> bool {
    |t: (usize, B::Ticket)| t.0 == d
}

/// Where the slot of the ticket lies.
// verus-lint: allow(no-new-open-spec): one field, named as `stage_at` is
pub open spec fn back_at<B: Backend>() -> spec_fn((usize, B::Ticket)) -> DevRange {
    |t: (usize, B::Ticket)| B::ticket_slot(&t.1)->Some_0.range
}

/// Where the staging slots of `s` lie, in order.
// verus-lint: allow(no-new-open-spec): one map, which the session's counts read as stated
pub open spec fn stage_ranges<B: Backend>(s: TransferSlots<B>) -> Seq<DevRange> {
    s.stage@.map_values(stage_at::<B>())
}

/// Where the outboxes of `s` lie, in order.
// verus-lint: allow(no-new-open-spec): one map, which the session's counts read as stated
pub open spec fn box_ranges<B: Backend>(s: TransferSlots<B>) -> Seq<DevRange> {
    s.reads@.map_values(box_at::<B>())
}

/// Where the staging slots lie that the tickets `f` hold on device `d`.
// verus-lint: allow(no-new-open-spec): one filter and one map, which the session's counts read as stated
pub open spec fn up_ranges<B: Backend>(f: DeviceTickets<B>, d: int) -> Seq<DevRange> {
    f.uploads@.filter(tickets_on::<B>(d)).map_values(back_at::<B>())
}

/// Where the outboxes lie that the tickets `f` hold on device `d`.
// verus-lint: allow(no-new-open-spec): one filter and one map, which the session's counts read as stated
pub open spec fn readback_ticket_ranges<B: Backend>(f: DeviceTickets<B>, d: int) -> Seq<DevRange> {
    f.reads@.filter(tickets_on::<B>(d)).map_values(back_at::<B>())
}

// ---------------------------------------------------------------- One ticket, one event
/// The ticket of upload `j`: its event, the slot, which is the one the event's fill wrote, and the
/// entry its tokens are of.
pub proof fn lemma_up_ticket<B: Backend>(
    x: SubmissionStates<B>,
    ws: Seq<EventWork>,
    t: InvocationTickets<B>,
    f: DeviceTickets<B>,
    j: int,
)
    requires
        submission_matches_record(x, ws, t),
        same_tickets(ws, t, f),
        0 <= j < f.uploads@.len(),
    ensures
        f.uploads@.len() == listed_events(ws, false, ws.len() as int).len(),
        B::ticket_slot(&f.uploads@[j].1) is Some,
        ({
            let i = listed_events(ws, false, ws.len() as int)[j] as int;
            let r = B::ticket_slot(&f.uploads@[j].1)->Some_0.range;
            &&& 0 <= i < ws.len() && ws[i].owner == LogOwner::Device(f.uploads@[j].0)
                && f.uploads@[j].0 < x.s.1.devices().len()
            &&& ws[i].work matches Doing::Upload { fill, .. }
                && ws[fill as int].work matches Doing::Host { dst, .. } && r == dst
            &&& tokens(&f.uploads@[j].1) == entry_tokens(
                x.s.1.sid(),
                owner_id(x.s.1, ws[i].owner),
                log_of(x.s.1, ws[i].owner)[t.placed@[i].1 as int],
            )
        }),
{
    reveal(submission_matches_record);
    reveal(handed);
    reveal(same_tickets);
    reveal(tickets_slots);
    lemma_listed(ws, false, ws.len() as int);
    let ats = t.ticket_events@;
    assert(ats.1 == listed_events(ws, false, ws.len() as int));
    assert(f.uploads@[j].1 == t.uploads@[j]);
    assert(ats.1[j] < ws.len());
}

/// The ticket of readback `j`: its event, and the outbox, which is the one that the event names.
pub proof fn lemma_back_ticket<B: Backend>(
    x: SubmissionStates<B>,
    ws: Seq<EventWork>,
    t: InvocationTickets<B>,
    f: DeviceTickets<B>,
    j: int,
)
    requires
        submission_matches_record(x, ws, t),
        same_tickets(ws, t, f),
        0 <= j < f.reads@.len(),
    ensures
        f.reads@.len() == listed_events(ws, true, ws.len() as int).len(),
        B::ticket_slot(&f.reads@[j].1) is Some,
        ({
            let i = listed_events(ws, true, ws.len() as int)[j] as int;
            let r = B::ticket_slot(&f.reads@[j].1)->Some_0.range;
            &&& 0 <= i < ws.len() && ws[i].owner == LogOwner::Device(f.reads@[j].0) && f.reads@[j].0
                < x.s.1.devices().len()
            &&& ws[i].work matches Doing::Read { dst, .. } && r == dst
        }),
{
    reveal(submission_matches_record);
    reveal(handed);
    reveal(same_tickets);
    reveal(tickets_slots);
    lemma_listed(ws, true, ws.len() as int);
    let ats = t.ticket_events@;
    assert(ats.2 == listed_events(ws, true, ws.len() as int));
    assert(f.reads@[j].1 == t.reads@[j]);
    assert(ats.2[j] < ws.len());
}

// ---------------------------------------------------------------- All tickets of one device
/// The events listed before `n` are the first of those listed before `m`.
proof fn lemma_listed_prefix(ws: Seq<EventWork>, reads: bool, n: int, m: int)
    requires
        0 <= n <= m <= ws.len(),
    ensures
        listed_events(ws, reads, n).len() <= listed_events(ws, reads, m).len(),
        listed_events(ws, reads, m).take(listed_events(ws, reads, n).len() as int) == listed_events(
            ws,
            reads,
            n,
        ),
    decreases m,
{
    let (a, b) = (listed_events(ws, reads, n), listed_events(ws, reads, m));
    if n == m {
        assert(b.take(a.len() as int) =~= a);
    } else {
        lemma_listed_prefix(ws, reads, n, m - 1);
        let c = listed_events(ws, reads, m - 1);
        assert(b.take(a.len() as int) =~= c.take(a.len() as int));
    }
}

/// A filter after one more element.
proof fn lemma_filter_push<X>(s: Seq<X>, x: X, p: spec_fn(X) -> bool)
    ensures
        s.push(x).filter(p) == if p(x) {
            s.filter(p).push(x)
        } else {
            s.filter(p)
        },
{
    reveal(Seq::filter);
    assert(s.push(x).drop_last() =~= s);
}

/// Ticket `j` of `xs` is that of listed event `j`. It is one of device `d`'s (`of.0`) exactly when
/// that event is on `d`, and then it lies at the place in `rs` that the events before its own leave
/// on top.
spec fn on_top<X>(
    ws: Seq<EventWork>,
    reads: bool,
    xs: Seq<X>,
    of: (spec_fn(X) -> bool, spec_fn(X) -> DevRange),
    rs: Seq<DevRange>,
    d: usize,
    j: int,
) -> bool {
    let i = listed_events(ws, reads, ws.len() as int)[j] as int;
    let kk = transfers_on_device_before(ws, d, i, !reads) as int;
    of.0(xs[j]) == (ws[i].owner == LogOwner::Device(d)) && (of.0(xs[j]) ==> kk < rs.len() && of.1(
        xs[j],
    ) == rs[rs.len() - 1 - kk])
}

/// The list `r` holds the last `n` places of `rs`, from the end.
spec fn from_top(r: Seq<DevRange>, rs: Seq<DevRange>, n: nat) -> bool {
    &&& r.len() == n && n <= rs.len()
    &&& forall|q: int| 0 <= q < r.len() ==> #[trigger] r[q] == rs[rs.len() - 1 - q]
}

/// One more ticket: one of device `d` takes the next place, one of another device takes none.
proof fn lemma_top_push<X>(
    s: Seq<X>,
    x: X,
    of: (spec_fn(X) -> bool, spec_fn(X) -> DevRange),
    rs: Seq<DevRange>,
    n: nat,
)
    requires
        from_top(s.filter(of.0).map_values(of.1), rs, n),
        of.0(x) ==> n < rs.len() && of.1(x) == rs[rs.len() - 1 - n],
    ensures
        from_top(
            s.push(x).filter(of.0).map_values(of.1),
            rs,
            if of.0(x) {
                n + 1
            } else {
                n
            },
        ),
{
    lemma_filter_push(s, x, of.0);
    if of.0(x) {
        assert(s.push(x).filter(of.0).map_values(of.1) =~= s.filter(of.0).map_values(of.1).push(
            of.1(x),
        ));
    }
}

/// Event `n` adds one place to the list if it is of the kind that is listed, and none otherwise.
proof fn lemma_listed_next(ws: Seq<EventWork>, reads: bool, n: int)
    requires
        0 <= n < ws.len(),
    ensures
        ({
            let (all, m) = (
                listed_events(ws, reads, ws.len() as int),
                listed_events(ws, reads, n).len(),
            );
            if (reads && ws[n].work is Read) || (!reads && ws[n].work is Upload) {
                listed_events(ws, reads, n + 1).len() == m + 1 && m < all.len() && all[m as int]
                    == n
            } else {
                listed_events(ws, reads, n + 1).len() == m
            }
        }),
{
    let (a, b, all) = (
        listed_events(ws, reads, n),
        listed_events(ws, reads, n + 1),
        listed_events(ws, reads, ws.len() as int),
    );
    lemma_listed_prefix(ws, reads, n + 1, ws.len() as int);
    if (reads && ws[n].work is Read) || (!reads && ws[n].work is Upload) {
        assert(b == a.push(n as nat));
        assert(all.take(b.len() as int)[a.len() as int] == all[a.len() as int]);
    }
}

/// The tickets of device `d` among the first `n` events hold the last slots of `rs`, from the end.
proof fn lemma_from_top<X>(
    ws: Seq<EventWork>,
    reads: bool,
    xs: Seq<X>,
    of: (spec_fn(X) -> bool, spec_fn(X) -> DevRange),
    rs: Seq<DevRange>,
    d: usize,
    n: int,
)
    requires
        0 <= n <= ws.len(),
        xs.len() == listed_events(ws, reads, ws.len() as int).len(),
        forall|j: int| 0 <= j < xs.len() ==> #[trigger] on_top(ws, reads, xs, of, rs, d, j),
    ensures
        from_top(
            xs.take(listed_events(ws, reads, n).len() as int).filter(of.0).map_values(of.1),
            rs,
            transfers_on_device_before(ws, d, n, !reads),
        ),
    decreases n,
{
    if n == 0 {
        assert(xs.take(0) =~= Seq::empty());
        reveal(Seq::filter);
    } else {
        let m = listed_events(ws, reads, n - 1).len() as int;
        lemma_from_top(ws, reads, xs, of, rs, d, n - 1);
        lemma_listed_next(ws, reads, n - 1);
        if (reads && ws[n - 1].work is Read) || (!reads && ws[n - 1].work is Upload) {
            assert(on_top(ws, reads, xs, of, rs, d, m));
            assert(xs.take(m + 1) =~= xs.take(m).push(xs[m]));
            lemma_top_push(
                xs.take(m),
                xs[m],
                of,
                rs,
                transfers_on_device_before(ws, d, n - 1, !reads),
            );
        }
    }
}

/// A list is its first part and its last elements, taken from the end.
proof fn lemma_split_top(rs: Seq<DevRange>, r: Seq<DevRange>)
    requires
        r.len() <= rs.len(),
        forall|q: int| 0 <= q < r.len() ==> #[trigger] r[q] == rs[rs.len() - 1 - q],
    ensures
        rs.to_multiset() == rs.take(rs.len() - r.len()).to_multiset().add(r.to_multiset()),
    decreases r.len(),
{
    broadcast use group_multiset_axioms;

    if r.len() == 0 {
        assert(rs.take(rs.len() as int) =~= rs);
        r.to_multiset_ensures();
        assert(r.to_multiset() =~= vstd::multiset::Multiset::empty());
        assert(rs.to_multiset() =~= rs.to_multiset().add(r.to_multiset()));
    } else {
        let less = r.drop_last();
        lemma_split_top(rs, less);
        let (a, b) = (rs.take(rs.len() - less.len()), rs.take(rs.len() - r.len()));
        assert(a =~= b.push(r.last()));
        assert(r =~= less.push(r.last()));
        to_multiset_build(b, r.last());
        to_multiset_build(less, r.last());
        assert(rs.to_multiset() =~= b.to_multiset().add(r.to_multiset()));
    }
}

/// **The slots that device `d` had before a whole record are those left and those in its tickets**,
/// by range.
pub proof fn lemma_tickets_took<B: Backend>(
    x: SubmissionStates<B>,
    ws: Seq<EventWork>,
    t: InvocationTickets<B>,
    f: DeviceTickets<B>,
    held: Seq<HeldSets>,
    d: usize,
)
    requires
        submission_matches_record(x, ws, t),
        same_tickets(ws, t, f),
        evidence_held(x.sl.0, ws, held) && held.len() == ws.len(),
        d < x.sl.0.len(),
        staging_slots_preserved(x.sl.0[d as int], x.sl.1[d as int])
            && x.sl.1[d as int].reads@.is_prefix_of(x.sl.0[d as int].reads@),
        slots_used(x.sl.0[d as int], x.sl.1[d as int], ws, d),
    ensures
        stage_ranges(x.sl.0[d as int]).to_multiset() == stage_ranges(
            x.sl.1[d as int],
        ).to_multiset().add(up_ranges(f, d as int).to_multiset()),
        box_ranges(x.sl.0[d as int]).to_multiset() == box_ranges(
            x.sl.1[d as int],
        ).to_multiset().add(readback_ticket_ranges(f, d as int).to_multiset()),
{
    let (s0, s1, n) = (x.sl.0[d as int], x.sl.1[d as int], ws.len() as int);
    lemma_used_terms(s0, s1, ws, d);
    lemma_uploads_took(x, ws, t, f, held, d);
    lemma_took_backs(x, ws, t, f, held, d);
    lemma_split_top(stage_ranges(s0), up_ranges(f, d as int));
    lemma_split_top(box_ranges(s0), readback_ticket_ranges(f, d as int));
    assert(stage_ranges(s0).take(s1.stage@.len() as int) =~= stage_ranges(s1));
    assert(box_ranges(s0).take(s1.reads@.len() as int) =~= box_ranges(s1));
}

/// The staging slots in the uploads' tickets of device `d` are the last of those it was given.
proof fn lemma_uploads_took<B: Backend>(
    x: SubmissionStates<B>,
    ws: Seq<EventWork>,
    t: InvocationTickets<B>,
    f: DeviceTickets<B>,
    held: Seq<HeldSets>,
    d: usize,
)
    requires
        submission_matches_record(x, ws, t) && same_tickets(ws, t, f),
        evidence_held(x.sl.0, ws, held) && held.len() == ws.len(),
        d < x.sl.0.len(),
    ensures
        ({
            let (r, rs) = (up_ranges(f, d as int), stage_ranges(x.sl.0[d as int]));
            &&& r.len() == transfers_on_device_before(ws, d, ws.len() as int, true) && r.len()
                <= rs.len()
            &&& forall|q: int| 0 <= q < r.len() ==> #[trigger] r[q] == rs[rs.len() - 1 - q]
        }),
{
    let (n, rs) = (ws.len() as int, stage_ranges(x.sl.0[d as int]));
    let of = (tickets_on::<B>(d as int), back_at::<B>());
    lemma_same_len(x, ws, t, f);
    assert forall|j: int| 0 <= j < f.uploads@.len() implies #[trigger] on_top(
        ws,
        false,
        f.uploads@,
        of,
        rs,
        d,
        j,
    ) by {
        lemma_up_ticket(x, ws, t, f, j);
        let i = listed_events(ws, false, n)[j] as int;
        assert(event_holds_evidence(x.sl.0, ws, held, i));
        lemma_event_evidence_terms(x.sl.0, ws, held, i);
    }
    lemma_from_top(ws, false, f.uploads@, of, rs, d, n);
    assert(f.uploads@.take(f.uploads@.len() as int) =~= f.uploads@);
}

/// The outboxes in the readbacks' tickets of device `d` are the last of those it was given.
proof fn lemma_took_backs<B: Backend>(
    x: SubmissionStates<B>,
    ws: Seq<EventWork>,
    t: InvocationTickets<B>,
    f: DeviceTickets<B>,
    held: Seq<HeldSets>,
    d: usize,
)
    requires
        submission_matches_record(x, ws, t) && same_tickets(ws, t, f),
        evidence_held(x.sl.0, ws, held) && held.len() == ws.len(),
        d < x.sl.0.len(),
    ensures
        ({
            let (r, rs) = (readback_ticket_ranges(f, d as int), box_ranges(x.sl.0[d as int]));
            &&& r.len() == transfers_on_device_before(ws, d, ws.len() as int, false) && r.len()
                <= rs.len()
            &&& forall|q: int| 0 <= q < r.len() ==> #[trigger] r[q] == rs[rs.len() - 1 - q]
        }),
{
    let (n, rs) = (ws.len() as int, box_ranges(x.sl.0[d as int]));
    let of = (tickets_on::<B>(d as int), back_at::<B>());
    lemma_same_len(x, ws, t, f);
    assert forall|j: int| 0 <= j < f.reads@.len() implies #[trigger] on_top(
        ws,
        true,
        f.reads@,
        of,
        rs,
        d,
        j,
    ) by {
        lemma_back_ticket(x, ws, t, f, j);
        let i = listed_events(ws, true, n)[j] as int;
        assert(event_holds_evidence(x.sl.0, ws, held, i));
        lemma_event_evidence_terms(x.sl.0, ws, held, i);
    }
    lemma_from_top(ws, true, f.reads@, of, rs, d, n);
    assert(f.reads@.take(f.reads@.len() as int) =~= f.reads@);
}

/// Where the kept slots of `s` lie, in order.
// verus-lint: allow(no-new-open-spec): one map, which the session's counts read as stated
pub open spec fn host_cache_slot_ranges<B: Backend>(s: TransferSlots<B>) -> Seq<DevRange> {
    s.kept@.map_values(|x: TrackedHostCacheSlot<B>| B::slot(&x.slot).range)
}

/// Where the kept slots lie that the tickets `ks` hold on device `d`.
// verus-lint: allow(no-new-open-spec): one filter and one map, which the session's counts read as stated
pub open spec fn host_cache_ticket_ranges<B: Backend>(ks: Seq<(usize, B::Ticket)>, d: int) -> Seq<
    DevRange,
> {
    ks.filter(tickets_on::<B>(d)).map_values(back_at::<B>())
}

/// The copies listed before `n` are the first of those listed before `m`.
proof fn lemma_kept_events_prefix(ws: Seq<EventWork>, n: int, m: int)
    requires
        0 <= n <= m <= ws.len(),
    ensures
        kept_events(ws, n).len() <= kept_events(ws, m).len(),
        forall|j: int|
            0 <= j < kept_events(ws, n).len() ==> #[trigger] kept_events(ws, m)[j] == kept_events(
                ws,
                n,
            )[j],
    decreases m,
{
    if n < m {
        lemma_kept_events_prefix(ws, n, m - 1);
    }
}

/// The tickets of device `d` among the copies before event `n` hold the last of the slots that the
/// device was given, from the end.
proof fn lemma_kept_from_top<B: Backend>(
    x: SubmissionStates<B>,
    ws: Seq<EventWork>,
    t: InvocationTickets<B>,
    d: usize,
    n: int,
)
    requires
        submission_matches_record(x, ws, t),
        d < x.sl.0.len() && 0 <= n <= ws.len(),
    ensures
        kept_events(ws, n).len() <= t.kept@.len(),
        from_top(
            host_cache_ticket_ranges::<B>(t.kept@.take(kept_events(ws, n).len() as int), d as int),
            host_cache_slot_ranges(x.sl.0[d as int]),
            host_cache_copies_before(ws, d, n),
        ),
    decreases n,
{
    let rs = host_cache_slot_ranges(x.sl.0[d as int]);
    let ks = t.kept@;
    assert(t.kept_events@ == kept_events(ws, ws.len() as int) && ks.len() == t.kept_events@.len())
        by {
        reveal(submission_matches_record);
        reveal(handed);
        reveal(kept_so_far);
    }
    lemma_kept_events_prefix(ws, n, ws.len() as int);
    if n == 0 {
        assert(ks.take(0) =~= Seq::empty());
        reveal(Seq::filter);
        assert(host_cache_ticket_ranges::<B>(ks.take(0), d as int) =~= Seq::empty());
    } else {
        let m = kept_events(ws, n - 1).len() as int;
        lemma_kept_from_top(x, ws, t, d, n - 1);
        if is_host_cache_copy(ws[n - 1].work) {
            assert(kept_events(ws, n)[m] == n - 1);
            assert(t.kept_events@[m] == n - 1);
            lemma_kept_right(x, ws, t, m);
            let e = ks[m];
            assert(ks.take(m + 1) =~= ks.take(m).push(e));
            let given = x.sl.0[d as int].kept@;
            if e.0 == d {
                assert(rs[rs.len() - 1 - host_cache_copies_before(ws, d, n - 1)] == B::slot(
                    &given[given.len() - 1 - host_cache_copies_before(ws, d, n - 1)].slot,
                ).range);
            }
            lemma_top_push(
                ks.take(m),
                e,
                (tickets_on::<B>(d as int), back_at::<B>()),
                rs,
                host_cache_copies_before(ws, d, n - 1),
            );
        }
    }
}

/// **The kept slots that device `d` had before a whole record are those left and those in its
/// tickets**, by range: none is lost and none is there twice. Each ticket holds one, of one of the
/// devices.
pub proof fn lemma_kept_ranges<B: Backend>(
    x: SubmissionStates<B>,
    ws: Seq<EventWork>,
    t: InvocationTickets<B>,
    d: usize,
)
    requires
        submission_matches_record(x, ws, t),
        d < x.sl.0.len(),
    ensures
        host_cache_slot_ranges(x.sl.0[d as int]).to_multiset() == host_cache_slot_ranges(
            x.sl.1[d as int],
        ).to_multiset().add(host_cache_ticket_ranges::<B>(t.kept@, d as int).to_multiset()),
        forall|j: int|
            0 <= j < t.kept@.len() ==> (#[trigger] t.kept@[j]).0 < x.sl.0.len() && B::ticket_slot(
                &t.kept@[j].1,
            ) is Some,
{
    let n = ws.len() as int;
    let (s0, s1) = (x.sl.0[d as int], x.sl.1[d as int]);
    let r = host_cache_ticket_ranges::<B>(t.kept@, d as int);
    lemma_kept_from_top(x, ws, t, d, n);
    assert(t.kept@.len() == kept_events(ws, n).len() && s1.kept@.len() + host_cache_copies_before(
        ws,
        d,
        n,
    ) == s0.kept@.len() && s1.kept@.is_prefix_of(s0.kept@)) by {
        reveal(submission_matches_record);
        reveal(handed);
        reveal(kept_so_far);
    }
    assert(t.kept@.take(t.kept@.len() as int) =~= t.kept@);
    lemma_split_top(host_cache_slot_ranges(s0), r);
    assert(host_cache_slot_ranges(s0).take(s1.kept@.len() as int) =~= host_cache_slot_ranges(s1));
    assert forall|j: int| 0 <= j < t.kept@.len() implies (#[trigger] t.kept@[j]).0 < x.sl.0.len()
        && B::ticket_slot(&t.kept@[j].1) is Some by {
        lemma_kept_right(x, ws, t, j);
    }
}

/// There are as many tickets of uploads and of readbacks as listed events.
proof fn lemma_same_len<B: Backend>(
    x: SubmissionStates<B>,
    ws: Seq<EventWork>,
    t: InvocationTickets<B>,
    f: DeviceTickets<B>,
)
    requires
        submission_matches_record(x, ws, t) && same_tickets(ws, t, f),
    ensures
        f.uploads@.len() == listed_events(ws, false, ws.len() as int).len() && f.reads@.len()
            == listed_events(ws, true, ws.len() as int).len(),
{
    lemma_listed_sent(x, ws, t);
    reveal(same_tickets);
}

// ---------------------------------------------------------------- As the logs grow
/// Every entry of the logs stays as they grow.
pub proof fn lemma_grew_stay<B: Backend>(s0: Sides<B>, s1: Sides<B>)
    requires
        grew(s0, s1),
    ensures
        entries_stay(s0, s1),
{
    reveal(grew);
    assert forall|owner: LogOwner| #[trigger] owner_in(s0, owner) implies log_of(
        s0,
        owner,
    ).is_prefix_of(log_of(s1, owner)) by {
        match owner {
            LogOwner::Device(d) => assert(run_log(s0.devices()[d as int].view()).is_prefix_of(
                run_log(s1.devices()[d as int].view()),
            )),
            LogOwner::Host(j) => assert(s0.hosts()[j as int].log().is_prefix_of(
                s1.hosts()[j as int].log(),
            )),
        }
    }
    lemma_entries_stay(s0, s1);
}

/// **The tickets of a record in flight stay its own** as later records go out.
pub proof fn lemma_record_tickets_grew<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    k: nat,
    ws: Seq<EventWork>,
    f: DeviceTickets<B>,
)
    requires
        flying_ok(s0, k, ws, f),
        grew(s0, s1),
    ensures
        flying_ok(s1, k, ws, f),
{
    reveal(flying_ok);
    let rs = listed_events(ws, true, ws.len() as int);
    assert forall|j: int| 0 <= j < f.lasts@.len() implies of_record(
        s1,
        k,
        #[trigger] f.lasts@[j],
    ) by {
        lemma_of_record_grew(s0, s1, k, f.lasts@[j]);
    }
    assert forall|j: int| 0 <= j < f.kept@.len() implies of_record(
        s1,
        k,
        #[trigger] f.kept@[j],
    ) by {
        lemma_of_record_grew(s0, s1, k, f.kept@[j]);
    }
    assert forall|j: int| 0 <= j < f.uploads@.len() implies is_upload_ticket(
        s1,
        k,
        #[trigger] f.uploads@[j],
    ) by {
        lemma_upload_grew(s0, s1, k, f.uploads@[j]);
    }
    assert forall|j: int| 0 <= j < rs.len() implies is_readback_ticket(
        s1,
        #[trigger] f.reads@[j],
        occurrence(k, ws[rs[j] as int]),
        ws[rs[j] as int].work->Read_dst,
    ) by {
        lemma_readback_ticket_grew(
            s0,
            s1,
            f.reads@[j],
            occurrence(k, ws[rs[j] as int]),
            ws[rs[j] as int].work->Read_dst,
        );
    }
    assert(last_events_have_tickets(s1, k, ws, f)) by {
        reveal(last_events_have_tickets);
        assert forall|i: int|
            #![trigger ws[i]]
            0 <= i < ws.len() && ws[i].owner is Device && (forall|i2: int|
                i < i2 < ws.len() ==> (#[trigger] ws[i2]).owner != ws[i].owner) implies has_ticket(
            s1,
            f,
            ws[i].owner->Device_0,
            occurrence(k, ws[i]),
        ) by {
            lemma_has_ticket_grew(s0, s1, f, ws[i].owner->Device_0, occurrence(k, ws[i]));
        }
    }
}

/// Each upload's and each readback's ticket is of one of the sides' devices.
pub proof fn lemma_record_tickets_devices<B: Backend>(
    s: Sides<B>,
    k: nat,
    ws: Seq<EventWork>,
    f: DeviceTickets<B>,
)
    requires
        flying_ok(s, k, ws, f),
    ensures
        forall|j: int|
            0 <= j < f.uploads@.len() ==> (#[trigger] f.uploads@[j]).0 < s.devices().len(),
        forall|j: int| 0 <= j < f.reads@.len() ==> (#[trigger] f.reads@[j]).0 < s.devices().len(),
{
    lemma_record_tickets(s, k, ws, f);
    reveal(is_readback_ticket);
    reveal(of_record);
    reveal(ticket_in);
}

/// An event's ticket stays among the record's as the logs grow (`has_ticket`).
proof fn lemma_has_ticket_grew<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    f: DeviceTickets<B>,
    d: usize,
    at: EventRef,
)
    requires
        has_ticket(s0, f, d, at),
        grew(s0, s1),
    ensures
        has_ticket(s1, f, d, at),
{
    if exists|j: int|
        0 <= j < f.lasts@.len() && f.lasts@[j].0 == d && #[trigger] ticket_in(
            s0,
            f.lasts@[j],
            at,
            false,
        ) {
        let j = choose|j: int|
            0 <= j < f.lasts@.len() && f.lasts@[j].0 == d && #[trigger] ticket_in(
                s0,
                f.lasts@[j],
                at,
                false,
            );
        lemma_ticket_grew(s0, s1, f.lasts@[j], at, false);
    } else if exists|j: int|
        0 <= j < f.uploads@.len() && f.uploads@[j].0 == d && #[trigger] ticket_in(
            s0,
            f.uploads@[j],
            at,
            false,
        ) {
        let j = choose|j: int|
            0 <= j < f.uploads@.len() && f.uploads@[j].0 == d && #[trigger] ticket_in(
                s0,
                f.uploads@[j],
                at,
                false,
            );
        lemma_ticket_grew(s0, s1, f.uploads@[j], at, false);
    } else if exists|j: int|
        0 <= j < f.kept@.len() && f.kept@[j].0 == d && #[trigger] ticket_in(
            s0,
            f.kept@[j],
            at,
            false,
        ) {
        let j = choose|j: int|
            0 <= j < f.kept@.len() && f.kept@[j].0 == d && #[trigger] ticket_in(
                s0,
                f.kept@[j],
                at,
                false,
            );
        lemma_ticket_grew(s0, s1, f.kept@[j], at, false);
    } else {
        let j = choose|j: int|
            0 <= j < f.reads@.len() && f.reads@[j].0 == d && #[trigger] ticket_in(
                s0,
                f.reads@[j],
                at,
                false,
            );
        lemma_ticket_grew(s0, s1, f.reads@[j], at, false);
    }
}

/// **Slots put together or taken apart still fit their devices** (`slots_ready_for_record`): each
/// of `c` is one of `a` or of `b`, on the same device.
pub proof fn lemma_rest_of<B: Backend>(
    s: Sides<B>,
    a: Seq<TransferSlots<B>>,
    b: Seq<TransferSlots<B>>,
    c: Seq<TransferSlots<B>>,
    k: nat,
)
    requires
        slots_ready_for_record(s, a, k) && slots_ready_for_record(s, b, k),
        c.len() == a.len(),
        forall|d: int, j: int|
            0 <= d < c.len() && 0 <= j < c[d].stage@.len() ==> a[d].stage@.contains(
                #[trigger] c[d].stage@[j],
            ) || b[d].stage@.contains(c[d].stage@[j]),
        forall|d: int, j: int|
            0 <= d < c.len() && 0 <= j < c[d].reads@.len() ==> a[d].reads@.contains(
                #[trigger] c[d].reads@[j],
            ) || b[d].reads@.contains(c[d].reads@[j]),
    ensures
        slots_ready_for_record(s, c, k),
{
    reveal(slots_ready_for_record);
}

} // verus!
