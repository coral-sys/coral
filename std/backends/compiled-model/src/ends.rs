//! **An end is known only once it has come** (`theorem_ends`): the last of the five statements of
//! the history. The backend gives evidence of an end only when the driver told of it and of all
//! before it (`may_tell`), so whatever any log knows to have ended stands in the history, ended,
//! and before all that was begun with that knowledge (`ends_in_time`).
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use crate::history::*;
use vstd::prelude::*;

verus! {

/// Call `i` of the history is occurrence `e`, and has ended.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn ended_as(h: History, i: int, e: EventRef) -> bool {
    0 <= i < h.acts.len() && h.acts[i].at == e && ended(h.acts[i])
}

/// Call `j` of the history stands in log `x` at entry `n` or behind it.
#[verifier::opaque]
pub open spec fn begun_from(r: Run, h: History, x: DeviceId, n: int, j: int) -> bool {
    exists|n2: int| n <= n2 && #[trigger] logged(r.logs, x, n2, h.acts[j].at)
}

/// **What is known to have ended has**: if entry `n` of log `x` was made with evidence that part
/// `e` of the device ended, the history has that call, ended, and it stands before every call that
/// log `x` has from entry `n` on.
///
/// Of the device's own log this is the order of the queue. Of a host's log it is how the run is
/// written down: a call of the device stands where its end was told, and the host's work where the
/// host began it.
#[verifier::opaque]
pub open spec fn ends_in_time(d: Deployment, r: Run, h: History, dev: DeviceId) -> bool {
    forall|x: DeviceId, n: int, e: EventRef, y: DeviceId| #[trigger]
        knew_done(r, x, n, e, y) && !is_host(d.devices, y) ==> y == dev && exists|i: int|
         #[trigger]
            ended_as(h, i, e) && forall|j: int|
                0 <= j < h.acts.len() && #[trigger] begun_from(r, h, x, n, j) ==> i < j
}

/// The first call from `k` on that log `x` has at entry `n` or behind it; the number of calls when
/// there is none.
pub closed spec fn first_begun(r: Run, h: History, x: DeviceId, n: int, k: int) -> int
    decreases h.acts.len() - k,
{
    if k >= h.acts.len() {
        h.acts.len() as int
    } else if begun_from(r, h, x, n, k) {
        k
    } else {
        first_begun(r, h, x, n, k + 1)
    }
}

/// It is the first one.
proof fn lemma_first(r: Run, h: History, x: DeviceId, n: int, k: int)
    requires
        0 <= k <= h.acts.len(),
    ensures
        ({
            let f = first_begun(r, h, x, n, k);
            &&& k <= f <= h.acts.len()
            &&& f < h.acts.len() ==> begun_from(r, h, x, n, f)
            &&& forall|j: int|
                k <= j < h.acts.len() && #[trigger] begun_from(r, h, x, n, j) ==> f <= j
        }),
    decreases h.acts.len() - k,
{
    if k < h.acts.len() && !begun_from(r, h, x, n, k) {
        lemma_first(r, h, x, n, k + 1);
    }
}

/// How many calls had begun when entry `n` of log `x` was made: those before the first that the log
/// has from there on.
pub closed spec fn begun_at(r: Run, h: History) -> spec_fn(DeviceId, int) -> int {
    |x: DeviceId, n: int| first_begun(r, h, x, n, 0)
}

/// **An end is reported only once it has come** (`ends_reported_late`).
pub proof fn theorem_ends(d: Deployment, r: Run, h: History, dev: DeviceId)
    requires
        ends_in_time(d, r, h, dev),
    ensures
        ends_reported_late(d, r, h, dev, begun_at(r, h)),
{
    reveal(ends_reported_late);
    let made = begun_at(r, h);
    assert forall|x: DeviceId, n: int, n2: int, j: int|
        #![trigger logged(r.logs, x, n2, h.acts[j].at), made(x, n)]
        0 <= j < h.acts.len() && 0 <= n <= n2 && logged(r.logs, x, n2, h.acts[j].at) implies made(
        x,
        n,
    ) <= j by {
        lemma_first(r, h, x, n, 0);
        assert(begun_from(r, h, x, n, j)) by {
            reveal(begun_from);
        }
    }
    assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId| #[trigger]
        knew_done(r, x, n, e, y) && !is_host(d.devices, y) implies y == dev && exists|i: int|
        0 <= i < h.acts.len() && i < made(x, n) && #[trigger] h.acts[i].at == e && ended(
            h.acts[i],
        ) by {
        reveal(ends_in_time);
        lemma_first(r, h, x, n, 0);
        let i = choose|i: int| #[trigger]
            ended_as(h, i, e) && forall|j: int|
                0 <= j < h.acts.len() && #[trigger] begun_from(r, h, x, n, j) ==> i < j;
        assert(h.acts[i].at == e);
        assert(i < made(x, n));
    }
}

} // verus!
