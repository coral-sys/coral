//! **Every wait is known to its call** (`waits_backed_by_tokens`), from the session's logs and what
//! its calls held. A device wait is backed by the `Submitted` of the waited part, and a
//! host-observed wait by its `Done` (`waits_backed`, from `holds_run`). A host-observed wait on a
//! part of another device needs the whole occurrence observed (`complete`). The occurrence has only
//! that part (`host_waits_single`), so its `Done` covers all of it. No `Saw` lists an occurrence
//! (`saws_list_nothing`). Every clause is read per log entry, so the rule holds for any number of
//! devices.
//!
//! Two premises are proved elsewhere. `waits_named`: the waited occurrence is an event of the run,
//! and the waited part is one of its parts. `host_waits_single`, by `lemma_host_waits_single`
//! (`host_waits.rs`) from the session's list: the session holds the `Done` only of events that run
//! on one device, so of a launch only if it has one device.
//!
//! This file proves a submission rule, so it uses none of the facts that rest on those rules.
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::Lineage;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::held::waits_backed;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::logs::saws_list_nothing;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::sides::Sides;
#[cfg(verus_keep_ghost)]
use crate::session::producer::{holds_run, lemma_holds_run};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::Backend;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// An occurrence for whose completion a call on another device waited has one part: the waited
/// part.
// verus-lint: allow(no-new-open-spec): opaque: the one fact that `waits_backed_by_tokens` takes from the session; a proof reveals it
#[verifier::opaque]
pub open spec fn host_waits_single(d: Deployment, r: Run) -> bool {
    forall|dev: DeviceId, n: int, e: EventRef, x: DeviceId, y: DeviceId|
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() && #[trigger] entry_waits(
            r.logs[dev][n],
        ).contains(Wait::HostObserved(e, x)) && x != dev && #[trigger] parts(d, r, e).contains(y)
            ==> y == x
}

/// **Every wait of the session's run is known to the call that made it.**
pub proof fn lemma_session_waits_known<B: Backend>(
    sides: &Sides<B>,
    steps: &Lineage,
    d: Deployment,
    r: Run,
)
    requires
        holds_run(sides, steps, d, r),
        waits_named(d, r),
        host_waits_single(d, r),
    ensures
        waits_backed_by_tokens(d, r),
{
    lemma_holds_run(sides, steps, d, r);
    reveal(waits_backed_by_tokens);
    reveal(waits_backed);
    reveal(waits_named);
    reveal(host_waits_single);
    reveal(knew_done);
    reveal(complete);
    reveal(saws_list_nothing);
    assert forall|dev: DeviceId, n: int, e: EventRef, x: DeviceId|
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() && #[trigger] entry_waits(
            r.logs[dev][n],
        ).contains(Wait::HostObserved(e, x)) implies if x == dev {
        knew_done(r, dev, n, e, dev)
    } else {
        complete(d, r, r.sid, done_at(r, dev, n), e)
    } by {
        let w = Wait::HostObserved(e, x);
        assert(wait_ref(w) == e && wait_dev(w) == x);
        let num = choose|num: nat| #[trigger] knew(r, dev, n, Know::Done(r.sid, num, e, x));
        assert(knew_done(r, dev, n, e, x));
        if x != dev {
            assert(is_event(d, r, e) && parts(d, r, e).contains(x));
            let l = choose|l: int|
                0 <= l < event_of(d, r, e).launches.len() && (#[trigger] event_of(
                    d,
                    r,
                    e,
                ).launches[l]).device == x;
            assert forall|y: DeviceId| #[trigger] parts(d, r, e).contains(y) implies done_at(
                r,
                dev,
                n,
            ).contains((r.sid, e, y)) by {
                assert(y == x);
            }
        }
    }
    assert forall|dev: DeviceId, n: int, e: EventRef|
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() && #[trigger] entry_saw(
            r.logs[dev][n],
        ).contains(e) implies complete(d, r, r.sid, done_at(r, dev, n), e) by {
        assert(entry_saw(r.logs[dev][n]) == ISet::<EventRef>::empty());
    }
}

} // verus!
