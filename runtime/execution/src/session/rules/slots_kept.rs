//! The staging slots are kept (`slots_kept`), from what the runner's calls held. The runner proves
//! of its list (`record::last_use::pairs::lemma_slots_in_logs`) what each entry knew
//! (`buffers::range_knew`): an entry that touches a slot or an outbox knows the `Done` of every
//! earlier use of the other kind, and an upload also that of every earlier upload from its slot. It
//! knows each one itself, or through a later entry on the same queue. This is so because a fill
//! holds the `Done` of the slot's last upload, and an upload holds that one and its fill's (or a
//! later host unit's).
//!
//! `lemma_slots_kept_from` derives `slots_kept` from this and three more facts: every staged entry
//! reads its touched range (`staged_reads`, from the entries and the binding), the plans' static
//! facts on staging slots (`slot_cover`), and every earlier writer of a staged entry's range was
//! submitted (`earlier_logged`, from the runner's list).
//!
//! An occurrence that the runner touched is only on the log of its kind's uses (`one_entry`), which
//! the session shows for its logs.
//!
//! This file proves a submission rule, so it uses none of the facts that rest on those rules
//! (`device_respects_waits`, `completion_reports_truthful`, `device_ran_logged_calls`,
//! `device_trace_wf_ok`, `device_safe`, `device_ok`): only the logs, the touches and the plans'
//! static facts.
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::buffers::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// **A touched occurrence is on one log only**: that of the uses of its kind of its range.
// verus-lint: allow(no-new-open-spec): opaque: the session's fact of its logs; a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn one_entry(logs: IMap<DeviceId, SubmitLog>, t: Touches, uses: SlotUses) -> bool {
    forall|x: DeviceId, n: int, e: EventRef| #[trigger]
        logged(logs, x, n, e) && t(e) is Some ==> last_use(
            last_uses_of(uses, t(e)->Some_0.range),
            t(e)->Some_0.writes,
        ) is Some && last_use(last_uses_of(uses, t(e)->Some_0.range), t(e)->Some_0.writes)->Some_0.0
            == x
}

/// **Every staged entry reads its touched range, which holds its host bytes**: the entry's slot,
/// whose range its copy reads, is the contract's host buffer at the record's arguments. This comes
/// from what the entry says (`entry_says`) and the record builder's binding, not from the plans'
/// static check.
// verus-lint: allow(no-new-open-spec): opaque: the entries' and the binding's conclusion; a proof reveals it
#[verifier::opaque]
pub open spec fn staged_reads(d: Deployment, r: Run, t: Touches) -> bool {
    forall|x: DeviceId, n: int, e: EventRef| #[trigger]
        logged(r.logs, x, n, e) && staged_at(r, x, n) ==> t(e) is Some && !t(e)->Some_0.writes
            && host_bytes(d, r, e).subset_of(t(e)->Some_0.range)
}

/// **An event before a staged entry that may write its range was submitted**: only the last record
/// can be cut short, and a record's events are submitted in the order of its work list. This is not
/// a static fact of the plans. It comes from the runner's list, in which each record's entries are
/// a prefix of its events.
// verus-lint: allow(no-new-open-spec): opaque: the runner's conclusion; a proof reveals it
#[verifier::opaque]
pub open spec fn earlier_logged(d: Deployment, r: Run, t: Touches) -> bool {
    forall|dev: DeviceId, n: int, e: EventRef, e2: EventRef| #[trigger]
        logged(r.logs, dev, n, e) && staged_at(r, dev, n) && is_event(d, r, e2) && ref_lt(e2, e)
            && t(e) is Some && !(#[trigger] event_write_bytes(d, r, e2)).disjoint(
            t(e)->Some_0.range,
        ) ==> exists|x: DeviceId, n2: int| #[trigger] logged(r.logs, x, n2, e2)
}

/// **The plans' static facts on staging slots, at the runner's touches**: a logged occurrence that
/// may write a touched range is a writer of that range (a slot's writers are its fills). An upload
/// whose host bytes overlap a touched range is a staged read of it. Every logged occurrence is an
/// event, and the only part of a touched one is on its log's device.
// verus-lint: allow(no-new-open-spec): opaque: the plans' conclusion at the runner's touches; a proof reveals it
#[verifier::opaque]
pub open spec fn slot_cover(d: Deployment, r: Run, t: Touches) -> bool {
    &&& forall|x: DeviceId, n: int, e: EventRef, e2: EventRef| #[trigger]
        logged(r.logs, x, n, e2) && (#[trigger] t(e)) is Some && !event_write_bytes(
            d,
            r,
            e2,
        ).disjoint(t(e)->Some_0.range) ==> t(e2) is Some && t(e2)->Some_0.writes && t(
            e2,
        )->Some_0.range == t(e)->Some_0.range
    &&& forall|x: DeviceId, n: int, e: EventRef, e2: EventRef| #[trigger]
        logged(r.logs, x, n, e) && is_upload(d, r, e) && (#[trigger] t(e2)) is Some && !host_bytes(
            d,
            r,
            e,
        ).disjoint(t(e2)->Some_0.range) ==> t(e) is Some && !t(e)->Some_0.writes && t(
            e,
        )->Some_0.range == t(e2)->Some_0.range && staged_at(r, x, n)
    &&& forall|x: DeviceId, n: int, e: EventRef| #[trigger]
        logged(r.logs, x, n, e) ==> is_event(d, r, e) && (t(e) is Some ==> event_of(
            d,
            r,
            e,
        ).launches.len() > 0 && forall|y: DeviceId| #[trigger]
            parts(d, r, e).contains(y) <==> y == x)
}

/// What an entry knew through the logs gives `knew_or_later`: the `Done` of `e` itself, or of a
/// later entry of `e`'s stream whose only part is on that log's device.
proof fn lemma_knew_or_later_from(
    d: Deployment,
    r: Run,
    t: Touches,
    at2: (DeviceId, int),
    e: EventRef,
    dev: DeviceId,
)
    requires
        knew_from(r.logs, r.sid, t, at2.0, at2.1, e, dev),
        r.logs.contains_key(at2.0) && 0 <= at2.1 < r.logs[at2.0].len(),
        slot_cover(d, r, t),
    ensures
        knew_or_later(d, r, at2.0, at2.1, e, dev),
{
    let (x, n2) = at2;
    reveal(knew_from);
    reveal(knew_or_later);
    reveal(knew_done);
    let (n, m, o, num) = choose|n: int, m: int, o: EventRef, num: nat|
        ((n < m && entry_stream(r.logs[dev][n]) == entry_stream(r.logs[dev][m])) || o == e)
            && #[trigger] logged(r.logs, dev, n, e) && #[trigger] logged(r.logs, dev, m, o) && t(
            o,
        ) is Some && #[trigger] entry_known(r.logs[x][n2]).contains(Know::Done(r.sid, num, o, dev));
    assert(knew(r, x, n2, Know::Done(r.sid, num, o, dev)));
    assert(knew_done(r, x, n2, o, dev));
    if o != e {
        reveal(entry_has);
        reveal(slot_cover);
        assert(entry_stream(r.logs[dev][n]) is Some && entry_stream(r.logs[dev][m]) == entry_stream(
            r.logs[dev][n],
        ));
        if x != dev {
            reveal(complete);
            assert forall|y: DeviceId| #[trigger] parts(d, r, o).contains(y) implies done_at(
                r,
                x,
                n2,
            ).contains((r.sid, o, y)) by {
                assert(y == dev);
            }
            assert(complete(d, r, r.sid, done_at(r, x, n2), o));
        }
    }
}

/// **The staging slots are kept** (`slots_kept`) if every touch knew what it must (`range_knew`),
/// every staged entry reads its touched range (`staged_reads`), every logged writer of a slot is a
/// touch of it by the plans' static facts (`slot_cover`), and every earlier writer of a staged
/// entry's range was submitted (`earlier_logged`).
pub proof fn lemma_slots_kept_from(d: Deployment, r: Run, t: Touches)
    requires
        range_knew(r.logs, r.sid, t),
        staged_reads(d, r, t),
        slot_cover(d, r, t),
        earlier_logged(d, r, t),
    ensures
        slots_kept(d, r),
{
    reveal(slots_kept);
    reveal(range_knew);
    assert forall|dev: DeviceId, n: int, x: DeviceId, n2: int, e: EventRef, e2: EventRef|
     #[trigger]
        logged(r.logs, dev, n, e) && #[trigger] logged(r.logs, x, n2, e2) && staged_at(r, dev, n)
            && ref_lt(e, e2) && !event_write_bytes(d, r, e2).disjoint(
            host_bytes(d, r, e),
        ) implies knew_or_later(d, r, x, n2, e, dev) by {
        lemma_cover_write(d, r, t, (dev, n, e), (x, n2, e2));
        assert(knew_from(r.logs, r.sid, t, x, n2, e, dev));
        lemma_knew_or_later_from(d, r, t, (x, n2), e, dev);
    }
    assert forall|dev: DeviceId, n: int, x: DeviceId, n2: int, e: EventRef, e2: EventRef|
     #[trigger]
        logged(r.logs, dev, n, e) && #[trigger] logged(r.logs, x, n2, e2) && is_upload(d, r, e)
            && staged_at(r, x, n2) && ref_lt(e, e2) && !host_bytes(d, r, e).disjoint(
            host_bytes(d, r, e2),
        ) implies knew_or_later(d, r, x, n2, e, dev) by {
        lemma_cover_uploads(d, r, t, (dev, n, e), (x, n2, e2));
        assert(knew_from(r.logs, r.sid, t, x, n2, e, dev));
        lemma_knew_or_later_from(d, r, t, (x, n2), e, dev);
    }
    assert forall|dev: DeviceId, n: int, e: EventRef, e2: EventRef| #[trigger]
        logged(r.logs, dev, n, e) && staged_at(r, dev, n) && is_event(d, r, e2) && ref_lt(e2, e)
            && !(#[trigger] event_write_bytes(d, r, e2)).disjoint(
            host_bytes(d, r, e),
        ) implies event_of(d, r, e2).launches.len() > 0 && forall|y: DeviceId| #[trigger]
        parts(d, r, e2).contains(y) ==> knew_or_later(d, r, dev, n, e2, y) by {
        let (x2, n3) = lemma_cover_earlier(d, r, t, (dev, n, e), e2);
        assert(knew_from(r.logs, r.sid, t, dev, n, e2, x2));
        lemma_knew_or_later_from(d, r, t, (dev, n), e2, x2);
        assert forall|y: DeviceId| #[trigger] parts(d, r, e2).contains(y) implies knew_or_later(
            d,
            r,
            dev,
            n,
            e2,
            y,
        ) by {
            assert(y == x2);
        }
    }
}

/// For a staged read `a` and a later logged occurrence `b` that may write its host bytes: `b`
/// writes `a`'s range, so `must_know` holds for the two.
proof fn lemma_cover_write(
    d: Deployment,
    r: Run,
    t: Touches,
    a: (DeviceId, int, EventRef),
    b: (DeviceId, int, EventRef),
)
    requires
        staged_reads(d, r, t),
        slot_cover(d, r, t),
        logged(r.logs, a.0, a.1, a.2),
        logged(r.logs, b.0, b.1, b.2),
        staged_at(r, a.0, a.1),
        !event_write_bytes(d, r, b.2).disjoint(host_bytes(d, r, a.2)),
    ensures
        t(a.2) is Some && t(b.2) is Some && must_know(
            t(a.2)->Some_0,
            staged_in(r.logs, a.0, a.1),
            t(b.2)->Some_0,
            staged_in(r.logs, b.0, b.1),
        ),
{
    reveal(slot_cover);
    reveal(staged_reads);
    assert(t(a.2) is Some && host_bytes(d, r, a.2).subset_of(t(a.2)->Some_0.range));
    assert(is_event(d, r, b.2));
    assert(!event_write_bytes(d, r, b.2).disjoint(t(a.2)->Some_0.range));
}

/// For an upload `a` and a later staged read `b` whose host bytes overlap: both are staged reads of
/// one range.
proof fn lemma_cover_uploads(
    d: Deployment,
    r: Run,
    t: Touches,
    a: (DeviceId, int, EventRef),
    b: (DeviceId, int, EventRef),
)
    requires
        staged_reads(d, r, t),
        slot_cover(d, r, t),
        logged(r.logs, a.0, a.1, a.2),
        logged(r.logs, b.0, b.1, b.2),
        is_upload(d, r, a.2),
        staged_at(r, b.0, b.1),
        !host_bytes(d, r, a.2).disjoint(host_bytes(d, r, b.2)),
    ensures
        t(a.2) is Some && t(b.2) is Some && must_know(
            t(a.2)->Some_0,
            staged_in(r.logs, a.0, a.1),
            t(b.2)->Some_0,
            staged_in(r.logs, b.0, b.1),
        ),
{
    reveal(slot_cover);
    reveal(staged_reads);
    assert(t(b.2) is Some && host_bytes(d, r, b.2).subset_of(t(b.2)->Some_0.range));
    assert(!host_bytes(d, r, a.2).disjoint(t(b.2)->Some_0.range));
    assert(staged_at(r, a.0, a.1));
    lemma_uploads_must_know(t(a.2)->Some_0, t(b.2)->Some_0);
}

/// For a staged read `a` and an earlier event `e2` that may write its host bytes: `e2` was
/// submitted (`earlier_logged`), so it is a writer of `a`'s range (`slot_cover`), and its only part
/// is on its log's device.
proof fn lemma_cover_earlier(
    d: Deployment,
    r: Run,
    t: Touches,
    a: (DeviceId, int, EventRef),
    e2: EventRef,
) -> (b: (DeviceId, int))
    requires
        staged_reads(d, r, t),
        slot_cover(d, r, t),
        earlier_logged(d, r, t),
        logged(r.logs, a.0, a.1, a.2),
        staged_at(r, a.0, a.1),
        is_event(d, r, e2),
        ref_lt(e2, a.2),
        !event_write_bytes(d, r, e2).disjoint(host_bytes(d, r, a.2)),
    ensures
        logged(r.logs, b.0, b.1, e2),
        t(e2) is Some && t(a.2) is Some && must_know(
            t(e2)->Some_0,
            staged_in(r.logs, b.0, b.1),
            t(a.2)->Some_0,
            staged_in(r.logs, a.0, a.1),
        ),
        event_of(d, r, e2).launches.len() > 0,
        forall|y: DeviceId| #[trigger] parts(d, r, e2).contains(y) ==> y == b.0,
{
    reveal(slot_cover);
    reveal(staged_reads);
    assert(t(a.2) is Some && host_bytes(d, r, a.2).subset_of(t(a.2)->Some_0.range));
    reveal(earlier_logged);
    assert(!event_write_bytes(d, r, e2).disjoint(t(a.2)->Some_0.range));
    let (x, n) = choose|x: DeviceId, n: int| #[trigger] logged(r.logs, x, n, e2);
    assert(logged(r.logs, x, n, e2));
    (x, n)
}

} // verus!
