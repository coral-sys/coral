//! **What the calls that use a host cache slot had seen**, in terms of the logs: two of the four
//! facts that `kept_uploads_ok` requires of an upload out of a kept source.
//!
//! `lemma_back_waited`: the last copy that filled the slot before the upload is earlier on the same
//! log, and the upload's call held its `Done` or that of a later entry of its stream.
//!
//! `lemma_back_untouched`: nothing else wrote the slot between the two, and each later write was
//! submitted by a call that held the upload's `Done` or that of a later entry (`slot_untouched`).
//!
//! Both rest on the list (`slot_uses_knew_earlier`: what each use of a slot knew about the uses
//! before it). Which events could write the slot's bytes at all is a premise (`users_write`), which
//! the path proves from its homes.
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::kept::{
    submissions_numbered, LoggedHostRead, InvocationSubmission,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::last_use::kept_last::{
    lemma_back_knew, lemma_kept_uses, lemma_none_between, lemma_refill_knew,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::last_use::pairs::{
    lemma_held_use_logged, lemma_use_logged, lemma_uses_ordered,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::last_use::{
    no_later, log_owner_of, slot_uses_knew_earlier, uses, listed_action,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::{lemma_listed_logged, listed};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{occurrence, owner_id};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::sides::Sides;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{is_host, Deployment};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Addr, DeviceId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::SubmittedInvocation;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The occurrence of event `u` of the list.
// verus-lint: allow(no-new-open-spec): one name for two lookups
pub open spec fn event_at(recs: Seq<InvocationSubmission>, u: (int, int)) -> EventRef {
    occurrence(recs[u.0].k, recs[u.0].ws[u.1])
}

/// The index of event `u`'s entry in the log of its device.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn entry_at(recs: Seq<InvocationSubmission>, u: (int, int)) -> int {
    recs[u.0].placed[u.1].1 as int
}

/// **Only copies into the slot at `at` write its bytes**: a logged event that may write one of them
/// is a placed `Keep` of the list into that slot, at that entry. A copy out of the slot uses it
/// too, but writes none of its bytes.
#[verifier::opaque]
pub open spec fn users_write<B: Backend>(
    d: Deployment,
    r: Run,
    s: Sides<B>,
    recs: Seq<InvocationSubmission>,
    at: ISet<Addr>,
) -> bool {
    forall|x: DeviceId, n: int, e: EventRef| #[trigger]
        logged(r.logs, x, n, e) && is_event(d, r, e) && !event_write_bytes(d, r, e).disjoint(at)
            ==> exists|u: (int, int)| #[trigger]
            uses(recs, at, u) && listed_action(recs, u) is Keep && event_at(recs, u) == e
                && entry_at(recs, u) == n && owner_id(s, log_owner_of(recs, u)) == x
}

/// `users_write` holds for every slot that a copy restores from.
#[verifier::opaque]
pub open spec fn restored_slot_users_write<B: Backend>(
    d: Deployment,
    r: Run,
    s: Sides<B>,
    recs: Seq<InvocationSubmission>,
) -> bool {
    forall|at: ISet<Addr>, u: (int, int)| #[trigger]
        uses(recs, at, u) && listed_action(recs, u) is RestoreCopy ==> users_write(
            d,
            r,
            s,
            recs,
            at,
        )
}

/// **For every restore, the slot is exactly the host memory that the copy's event names**, it is on
/// a host, and it is not empty. A plan's list does not say this, since a copy may move only a part
/// of its host buffer. The path proves it: the buffer lies in one home, and the slot that the call
/// took is a whole home.
#[verifier::opaque]
pub open spec fn restored_slots_whole(
    d: Deployment,
    r: Run,
    recs: Seq<InvocationSubmission>,
) -> bool {
    forall|at: ISet<Addr>, u: (int, int)| #[trigger]
        uses(recs, at, u) && listed_action(recs, u) is RestoreCopy ==> {
            &&& host_bytes(d, r, event_at(recs, u)) == at && at != ISet::<Addr>::empty()
            &&& forall|a: Addr| #[trigger] at.contains(a) ==> is_host(d.devices, a.device)
        }
}

/// `v` is the last copy into the slot at `at` before the copy `u` out of it.
#[verifier::opaque]
pub open spec fn last_fill(
    recs: Seq<InvocationSubmission>,
    at: ISet<Addr>,
    u: (int, int),
    v: (int, int),
) -> bool {
    &&& uses(recs, at, v) && listed_action(recs, v) is Keep && v.0 < u.0 && log_owner_of(recs, v)
        == log_owner_of(recs, u)
    &&& forall|w: (int, int)| #[trigger]
        uses(recs, at, w) && listed_action(recs, w) is Keep && w.0 < u.0 ==> no_later(w, v)
}

/// **The call of an upload out of a host cache slot had seen the end of the copy that filled the
/// slot.**
pub proof fn lemma_back_waited<'a, B: Backend, K: HostKernel<B>>(
    sides: Sides<B>,
    d: Deployment,
    r: Run,
    host: (K, Seq<K::Unit>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    at: ISet<Addr>,
    u: (int, int),
) -> (v: (int, int))
    requires
        sides.inv() && sides.logs_are(r.logs) && sides.sid() == r.sid,
        listed(host, sides, l, d) && slot_uses_knew_earlier(sides, (l.0, l.1)),
        uses(l.0, at, u) && listed_action(l.0, u) is RestoreCopy,
    ensures
        last_fill(l.0, at, u, v),
        ({
            let (dev, n, n0) = (
                owner_id(sides, log_owner_of(l.0, u)),
                entry_at(l.0, u),
                entry_at(l.0, v),
            );
            let (e, e0) = (event_at(l.0, u), event_at(l.0, v));
            &&& logged(r.logs, dev, n, e) && r.logs[dev][n] is Op && logged(r.logs, dev, n0, e0)
                && r.logs[dev][n0] is Op
            &&& n0 < n && ref_lt(e0, e) && knew_or_later(d, r, dev, n, e0, dev)
        }),
{
    let l2 = (l.0, l.1);
    lemma_listed_logged(host, sides, l, d);
    let v = lemma_back_knew(sides, l2, at, u);
    lemma_use_logged(sides, l2, r, at, u);
    lemma_use_logged(sides, l2, r, at, v);
    lemma_held_use_logged(sides, l2, r, at, (u, v));
    lemma_uses_ordered(sides, l2, r, at, (v, u));
    reveal(last_fill);
    reveal(knew_or_later);
    v
}

/// **Nothing else wrote the slot between the two, and every later writer had seen the end of the
/// upload.**
pub proof fn lemma_back_untouched<'a, B: Backend, K: HostKernel<B>>(
    sides: Sides<B>,
    d: Deployment,
    r: Run,
    host: (K, Seq<K::Unit>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    at: ISet<Addr>,
    uv: ((int, int), (int, int)),
)
    requires
        sides.inv() && sides.logs_are(r.logs) && sides.sid() == r.sid,
        listed(host, sides, l, d) && slot_uses_knew_earlier(sides, (l.0, l.1)),
        uses(l.0, at, uv.0) && listed_action(l.0, uv.0) is RestoreCopy && last_fill(
            l.0,
            at,
            uv.0,
            uv.1,
        ),
        host_bytes(d, r, event_at(l.0, uv.0)) == at && users_write(d, r, sides, l.0, at),
    ensures
        slot_untouched(
            d,
            r,
            owner_id(sides, log_owner_of(l.0, uv.0)),
            event_at(l.0, uv.0),
            event_at(l.0, uv.1),
        ),
{
    let (u, v) = uv;
    let l2 = (l.0, l.1);
    let dev = owner_id(sides, log_owner_of(l.0, u));
    let (e, e0) = (event_at(l.0, u), event_at(l.0, v));
    lemma_listed_logged(host, sides, l, d);
    reveal(slot_untouched);
    assert forall|x: DeviceId, n2: int, e2: EventRef| #[trigger]
        logged(r.logs, x, n2, e2) && is_event(d, r, e2) && ref_lt(e0, e2) && !event_write_bytes(
            d,
            r,
            e2,
        ).disjoint(host_bytes(d, r, e)) implies ref_lt(e, e2) && knew_or_later(
        d,
        r,
        x,
        n2,
        e,
        dev,
    ) by {
        reveal(users_write);
        let w = choose|w: (int, int)| #[trigger]
            uses(l.0, at, w) && listed_action(l.0, w) is Keep && event_at(l.0, w) == e2 && entry_at(
                l.0,
                w,
            ) == n2 && owner_id(sides, log_owner_of(l.0, w)) == x;
        lemma_later_writer(sides, d, r, l2, at, (u, v), w);
    }
}

/// One writer `w` of the slot whose occurrence comes after the fill `uv.1`. It comes after the copy
/// `uv.0` out of the slot, and its call had seen the end of that copy or of a later copy out of the
/// slot.
proof fn lemma_later_writer<'a, B: Backend>(
    sides: Sides<B>,
    d: Deployment,
    r: Run,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>),
    at: ISet<Addr>,
    uv: ((int, int), (int, int)),
    w: (int, int),
)
    requires
        sides.inv() && sides.logs_are(r.logs) && sides.sid() == r.sid,
        slot_uses_knew_earlier(sides, l) && submissions_numbered(l.0),
        uses(l.0, at, uv.0) && listed_action(l.0, uv.0) is RestoreCopy && last_fill(
            l.0,
            at,
            uv.0,
            uv.1,
        ),
        uses(l.0, at, w) && listed_action(l.0, w) is Keep && ref_lt(
            event_at(l.0, uv.1),
            event_at(l.0, w),
        ),
    ensures
        ref_lt(event_at(l.0, uv.0), event_at(l.0, w)),
        knew_or_later(
            d,
            r,
            owner_id(sides, log_owner_of(l.0, w)),
            entry_at(l.0, w),
            event_at(l.0, uv.0),
            owner_id(sides, log_owner_of(l.0, uv.0)),
        ),
{
    let (u, v) = uv;
    reveal(last_fill);
    lemma_kept_uses(sides, l, at, u, v);
    lemma_kept_uses(sides, l, at, u, w);
    lemma_kept_uses(sides, l, at, w, v);
    lemma_none_between(sides, l, at, (u, v), w);
    // `w` is not an earlier fill: those come before the last one, and the last one does not come
    // after itself.
    if no_later(w, v) && w != v {
        lemma_uses_ordered(sides, l, r, at, (w, v));
    }
    assert(u.0 < w.0);
    lemma_uses_ordered(sides, l, r, at, (u, w));
    let b = lemma_refill_knew(sides, l, at, u, w);
    lemma_held_use_logged(sides, l, r, at, (w, b));
    lemma_use_logged(sides, l, r, at, u);
    lemma_use_logged(sides, l, r, at, b);
    lemma_kept_uses(sides, l, at, u, b);
    reveal(knew_or_later);
    if b != u {
        lemma_uses_ordered(sides, l, r, at, (u, b));
    }
}

} // verus!
