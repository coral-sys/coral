//! **What the session's list says of the calls inside one graph**, where the graph keeps the plan's
//! order and no more (`logs::graphs_keep_plan`). An order between two calls of one graph may lead
//! through another GPU and back. Four facts say how it leaves and how it comes back:
//!
//! - a GPU that holds a later event holds every earlier one that has a part there
//!   (`earlier_logged`), so what stands between two calls of a graph and has a part on the GPU is
//!   in the graph;
//! - a graph holds launches and no copy (`graphs_launch`), so no order leaves it through a host's
//!   memory;
//! - nobody waits from another owner for a call inside a graph, unless the run has one GPU
//!   (`graphs_unwatched`);
//! - and the plan orders any two calls that run on several GPUs and share one (the core's
//!   `joints_ordered`).
//!
//! So an order that leaves the GPU leaves at a collective and comes back at one, and the plan
//! orders the two.
#[cfg(verus_keep_ghost)]
use {
    coral_spec::execution::plan_verifier::{is_host, Deployment},
    coral_spec::execution::memory::DeviceId,
    coral_spec::execution::run::*,
};
use vstd::prelude::*;

verus! {

/// **No earlier part is left out**: a GPU whose log holds a part of an event holds its part of
/// every earlier event of the run that has one there.
// verus-lint: allow(no-new-open-spec): opaque: one quantifier over the logs; a proof reveals it
#[verifier::opaque]
pub open spec fn earlier_logged(d: Deployment, r: Run) -> bool {
    forall|y: DeviceId, e1: EventRef, e2: EventRef|
        #![trigger parts(d, r, e1).contains(y), part_logged(r.logs, (e2, y))]
        !is_host(d.devices, y) && is_event(d, r, e1) && is_event(d, r, e2) && ref_lt(e1, e2)
            && parts(d, r, e1).contains(y) && part_logged(r.logs, (e2, y)) ==> part_logged(
            r.logs,
            (e1, y),
        )
}

/// **A graph holds launches and no copy**: no event of a replay names a peer.
// verus-lint: allow(no-new-open-spec): opaque: one quantifier over the logs; a proof reveals it
#[verifier::opaque]
pub open spec fn graphs_launch(d: Deployment, r: Run) -> bool {
    forall|x: DeviceId, n: int, e: EventRef, l: int|
        #![trigger logged(r.logs, x, n, e), event_of(d, r, e).launches[l]]
        logged(r.logs, x, n, e) && r.logs[x][n] is Replay && 0 <= l < event_of(
            d,
            r,
            e,
        ).launches.len() ==> event_of(d, r, e).launches[l].peer is None
}

/// Each event of the run that has a part on a GPU has that one part.
// verus-lint: allow(no-new-open-spec): opaque: one quantifier over the run's events; a proof reveals it
#[verifier::opaque]
pub open spec fn lone_parts(d: Deployment, r: Run) -> bool {
    forall|e: EventRef, y: DeviceId, z: DeviceId|
        #![trigger parts(d, r, e).contains(y), parts(d, r, e).contains(z)]
        is_event(d, r, e) && !is_host(d.devices, y) && parts(d, r, e).contains(y) && parts(
            d,
            r,
            e,
        ).contains(z) ==> z == y
}

/// **Nobody waits from another owner for a call inside a graph**, unless every event of the run has
/// one part (a session with one GPU). A step's end is told by its last call's own owner.
// verus-lint: allow(no-new-open-spec): opaque: one quantifier over the logs; a proof reveals it
#[verifier::opaque]
pub open spec fn graphs_unwatched(d: Deployment, r: Run) -> bool {
    forall|y: DeviceId, m: int, w: Wait, n: int|
        #![trigger entry_waits(r.logs[y][m]).contains(w), logged(r.logs, wait_dev(w), n, wait_ref(w))]
        r.logs.contains_key(y) && 0 <= m < r.logs[y].len() && entry_waits(r.logs[y][m]).contains(w)
            && wait_dev(w) != y && logged(r.logs, wait_dev(w), n, wait_ref(w)) && r.logs[wait_dev(
            w,
        )][n] is Replay ==> lone_parts(d, r)
}

} // verus!
