//! A staging slot is kept while a copy uses it (`slots_kept`), in the form that needs only a slot's
//! latest neighbours: the `Done` of an entry, or of a later entry of its stream.
use crate::execution::run::submit::*;

verus! {

/// Entry `n` of `dev`'s log is a staged `Op`.
pub open spec fn staged_at(r: Run, dev: DeviceId, n: int) -> bool {
    match r.logs[dev][n] {
        Submission::Op { staged, .. } => staged is Some,
        _ => false,
    }
}

/// The call of `x`'s entry `n2` held the `Done` of part `(e, dev)`, or AT entry `n2` the `Done` of
/// a later entry of `dev`'s log on the same stream as `e`'s entry there (a stream, `Some`; a `Saw`
/// never stands in). A stand-in on another log than `dev`'s must be complete at `n2` (every part of
/// it done), since a collective's `Done` on one device says nothing of its other parts.
#[verifier::opaque]
pub open spec fn knew_or_later(
    d: Deployment,
    r: Run,
    x: DeviceId,
    n2: int,
    e: EventRef,
    dev: DeviceId,
) -> bool {
    ||| knew_done(r, x, n2, e, dev)
    ||| exists|n: int, n1: int, e1: EventRef|
        n < n1 && #[trigger] logged(r.logs, dev, n, e) && #[trigger] logged(r.logs, dev, n1, e1)
            && entry_stream(r.logs[dev][n]) is Some && entry_stream(r.logs[dev][n1])
            == entry_stream(r.logs[dev][n]) && #[trigger] knew_done(r, x, n2, e1, dev) && (x == dev
            || complete(d, r, r.sid, done_at(r, x, n2), e1))
}

/// Engine half, Obligation: a staging slot is unchanged while a copy uses it. Every later
/// occurrence (by `EventRef`) that may write the host bytes a staged upload reads is submitted by a
/// call holding `Done` for that upload's part, or for a later entry of the upload's stream
/// (`knew_or_later`); every later staged upload whose host bytes overlap those of an earlier upload
/// holds the same for the earlier one's part; and a staged upload whose host bytes an earlier
/// occurrence may write is submitted holding the same for every part of that occurrence. A slot
/// used many times needs only its latest neighbours' `Done`s: the later entry's completion covers
/// the earlier one (one stream runs in log order, `device_respects_waits`; a host log,
/// `host_order_ok`). (That the host itself waited for that `Done` before writing the slot, which no
/// log entry shows, rests on the copy's ticket, which holds the slot until then: the trust
/// assumption of each backend's memory. That the write itself is logged is by type: only the call
/// that logs it can fill a slot.) What an occurrence may write is read statically, from its write
/// views at its invocation's arguments (`event_write_bytes`), not from what it stored: an
/// occurrence that has not run counts with all it may write. The write views are read at the
/// occurrence's start memory, so for a view that loads a table word the bytes depend on that word;
/// for views without index words, which every writer of a staging slot has, nothing under the rule
/// changes when an invocation's work finishes.
#[verifier::opaque]
pub open spec fn slots_kept(d: Deployment, r: Run) -> bool {
    &&& forall|dev: DeviceId, n: int, x: DeviceId, n2: int, e: EventRef, e2: EventRef| #[trigger]
        logged(r.logs, dev, n, e) && #[trigger] logged(r.logs, x, n2, e2) && staged_at(r, dev, n)
            && ref_lt(e, e2) && !event_write_bytes(d, r, e2).disjoint(host_bytes(d, r, e))
            ==> knew_or_later(d, r, x, n2, e, dev)
    &&& forall|dev: DeviceId, n: int, x: DeviceId, n2: int, e: EventRef, e2: EventRef| #[trigger]
        logged(r.logs, dev, n, e) && #[trigger] logged(r.logs, x, n2, e2) && is_upload(d, r, e)
            && staged_at(r, x, n2) && ref_lt(e, e2) && !host_bytes(d, r, e).disjoint(
            host_bytes(d, r, e2),
        ) ==> knew_or_later(d, r, x, n2, e, dev)
    &&& forall|dev: DeviceId, n: int, e: EventRef, e2: EventRef| #[trigger]
        logged(r.logs, dev, n, e) && staged_at(r, dev, n) && is_event(d, r, e2) && ref_lt(e2, e)
            && !(#[trigger] event_write_bytes(d, r, e2)).disjoint(host_bytes(d, r, e)) ==> event_of(
            d,
            r,
            e2,
        ).launches.len() > 0 && forall|y: DeviceId| #[trigger]
            parts(d, r, e2).contains(y) ==> knew_or_later(d, r, dev, n, e2, y)
}

} // verus!
