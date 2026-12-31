//! **A slot that a readback filled goes back to the card as it is** (`kept_uploads_ok`): what an
//! upload out of a kept source (`host_static::kept_source`) owes. Its bytes are those that one
//! readback of this very card left in that very slot, whose end the call had seen, and nothing else
//! has been written there since. All of it is said of the logs, which are ours: that the call then
//! read what the readback had left is the driver's to say, a trusted assumption
//! (`crate::execution::host::kept_slots_truthful`).
//!
//! Whose value they are is not said here: the invocation's names and its plan's facts say it, as
//! for every value.
use crate::execution::run::submit::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::host_static::{driver_copy, kept_source};
use vstd::prelude::*;

verus! {

/// Entry `n` of `dev`'s log uploads, as `e`, out of a kept source of its plan.
#[verifier::opaque]
pub open spec fn kept_upload(d: Deployment, r: Run, dev: DeviceId, n: int, e: EventRef) -> bool {
    &&& logged(r.logs, dev, n, e) && r.logs[dev][n] is Op && is_event(d, r, e) && is_upload(d, r, e)
    &&& exists|b: BufferId| #[trigger]
        kept_source(d, r.invocations[e.step as int].plan, b) && event_touches(event_of(d, r, e), b)
}

/// Occurrence `e` is a readback of card `dev`: one driver copy between that card and a host, which
/// writes no buffer of a card.
#[verifier::opaque]
pub open spec fn is_readback(d: Deployment, r: Run, dev: DeviceId, e: EventRef) -> bool {
    &&& is_event(d, r, e) && driver_copy(d, event_of(d, r, e)) && event_of(
        d,
        r,
        e,
    ).launches[0].device == dev
    &&& !is_upload(d, r, e) && forall|x: Addr| #[trigger]
        event_write_bytes(d, r, e).contains(x) ==> is_host(d.devices, x.device)
}

/// Entry `n0` of the same log, before entry `n`, is the readback `e0` into the slot that `e` sends:
/// into all of it, and into nothing else. One log is one card of one session.
#[verifier::opaque]
pub open spec fn filled_by(
    d: Deployment,
    r: Run,
    dev: DeviceId,
    at: (int, EventRef),
    from: (int, EventRef),
) -> bool {
    let ((n, e), (n0, e0)) = (at, from);
    &&& n0 < n && logged(r.logs, dev, n0, e0) && r.logs[dev][n0] is Op && is_readback(d, r, dev, e0)
        && ref_lt(e0, e)
    &&& event_write_bytes(d, r, e0) == host_bytes(d, r, e) && host_bytes(d, r, e) != ISet::<
        Addr,
    >::empty()
}

/// The upload `e`, whose entry is `s`, copies the slot as it is: its one call copies just the bytes
/// of the slot to just the bytes that the plan's event writes. What those bytes are is no word of a
/// log: `sent_what_was_left`.
#[verifier::opaque]
pub open spec fn sends_the_slot(d: Deployment, r: Run, s: Submission, e: EventRef) -> bool {
    s matches Submission::Op { staged: Some(_), sent, .. } && sent.len() == 1 && exists|
        c: (Addr, Addr, nat),
    | #[trigger]
        one_copy(sent[0], c) && byte_range(c.0, c.2) == host_bytes(d, r, e) && byte_range(c.1, c.2)
            == event_write_bytes(d, r, e)
}

/// The bytes that the call of `s` sent are those that `left` has at its source: byte `i` of the one
/// is byte `i` of the other.
#[verifier::opaque]
pub open spec fn sent_what_was_left(s: Submission, left: Mem) -> bool {
    s matches Submission::Op { staged: Some(b), sent, .. } && sent.len() == 1 && forall|
        c: (Addr, Addr, nat),
        i: int,
    |
        #![trigger one_copy(sent[0], c), addr_plus(c.0, i)]
        one_copy(sent[0], c) && 0 <= i < c.2 ==> {
            let (x, y) = (addr_plus(c.0, i), addr_plus(c.1, i));
            left.bytes.contains_key(x) && b.bytes.contains_key(y) && b.bytes[y] == left.bytes[x]
        }
}

/// The call copies `c.2` bytes from `c.0` to `c.1`.
pub open spec fn one_copy(s: Sent, c: (Addr, Addr, nat)) -> bool {
    s.words == seq![
        SlotWord::Ptr(Some(c.0)),
        SlotWord::Ptr(Some(c.1)),
        SlotWord::Scalar(Some(c.2 as int), 8),
    ]
}

/// No other event writes the slot after the readback `e0` and before the end of the upload `e` was
/// seen: one that comes between them writes none of its bytes, and a later one that does was handed
/// over by a call that held the upload's `Done`, or that of a later entry of its stream.
#[verifier::opaque]
pub open spec fn slot_untouched(
    d: Deployment,
    r: Run,
    dev: DeviceId,
    e: EventRef,
    e0: EventRef,
) -> bool {
    forall|x: DeviceId, n2: int, e2: EventRef| #[trigger]
        logged(r.logs, x, n2, e2) && is_event(d, r, e2) && ref_lt(e0, e2) && !event_write_bytes(
            d,
            r,
            e2,
        ).disjoint(host_bytes(d, r, e)) ==> ref_lt(e, e2) && knew_or_later(d, r, x, n2, e, dev)
}

/// The upload `at.1`, entry `at.0`, sends back what the readback `from.1` brought.
#[verifier::opaque]
pub open spec fn kept_from(
    d: Deployment,
    r: Run,
    dev: DeviceId,
    at: (int, EventRef),
    from: (int, EventRef),
) -> bool {
    &&& filled_by(
        d,
        r,
        dev,
        at,
        from,
    )
    // The call had seen its end, or that of a later entry of its stream: without an abort in the
    // session, since then nobody gets a `Done` (assumption `observe-done`).
    &&& knew_or_later(d, r, dev, at.0, from.1, dev)
    &&& sends_the_slot(d, r, r.logs[dev][at.0], at.1)
    &&& slot_untouched(d, r, dev, at.1, from.1)
}

/// **Engine half, Obligation, one upload at a time, so a slot may be sent as often as wanted: every
/// upload out of a kept source sends a slot that one readback filled**, whole, whose end was seen,
/// and which nothing has written over.
#[verifier::opaque]
pub open spec fn kept_uploads_ok(d: Deployment, r: Run) -> bool {
    forall|dev: DeviceId, n: int, e: EventRef| #[trigger]
        kept_upload(d, r, dev, n, e) ==> exists|from: (int, EventRef)| #[trigger]
            kept_from(d, r, dev, (n, e), from)
}

} // verus!
