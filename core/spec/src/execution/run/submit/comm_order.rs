//! The order of a communicator's collective calls (`comm_ordered`): each GPU makes them in one
//! order and skips none, so the calls that the library joins are parts of one event.
use crate::execution::run::submit::*;

verus! {

/// Step `k` of a path of one device's own order: its stream runs the two entries in log order, or
/// an edge of one replayed graph joins them. No wait that the host or another device backs counts.
pub open spec fn call_link(logs: IMap<DeviceId, SubmitLog>, path: Seq<Part>, k: int) -> bool {
    stream_wait(logs, path[k], path[k + 1]) || captured_wait(logs, path[k], path[k + 1])
}

/// The device itself makes the call of part `a` before that of part `b`: a chain of `call_link`s
/// joins them.
#[verifier::opaque]
pub open spec fn call_path(logs: IMap<DeviceId, SubmitLog>, a: Part, b: Part) -> bool {
    exists|path: Seq<Part>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == a && path.last() == b && forall|k: int|
            0 <= k < path.len() - 1 ==> #[trigger] call_link(logs, path, k)
}

/// Engine half, Obligation: **every GPU makes its collective calls on a communicator in one order,
/// and skips none**. The library joins the n-th calls of a communicator's GPUs, whatever events
/// they were made for. So for two events of one communicator with a part on GPU `y`: when the later
/// one's part is logged, the earlier one's is too, and the GPU's own order (`call_path`) puts it
/// first. Then the calls of each GPU are a beginning of one sequence, and the n-th calls are parts
/// of one event. It holds in the last invocation too, however far that was submitted. (Events on
/// different communicators may overlap.)
///
/// The n-th calls match only if each event makes one call on each GPU of the communicator: a clause
/// of the seal (`collectives_call_every_device`, `lemma_comm_calls`), which stands beside this rule
/// wherever the calls are joined.
///
/// **Limit.** No plan says that the GPUs which name one communicator joined one vendor group, and
/// that no other communicator names that group. That is checked when the session opens
/// (`handles_cover_collectives`, `plugin::open`). The engine then proves of its run that the GPUs
/// are one whole group and that each collective has one launch for each rank of it
/// (`lemma_every_rank_called`).
#[verifier::opaque]
pub open spec fn comm_ordered(d: Deployment, r: Run) -> bool {
    forall|e1: EventRef, e2: EventRef, y: DeviceId|
        #![trigger parts(d, r, e1).contains(y), parts(d, r, e2).contains(y)]
        ref_lt(e1, e2) && is_event(d, r, e1) && is_event(d, r, e2) && comm_of(d, r, e1) is Some
            && comm_of(d, r, e1) == comm_of(d, r, e2) && parts(d, r, e1).contains(y) && parts(
            d,
            r,
            e2,
        ).contains(y) && !is_host(d.devices, y) && part_logged(r.logs, (e2, y)) ==> part_logged(
            r.logs,
            (e1, y),
        ) && call_path(r.logs, (e1, y), (e2, y))
}

} // verus!
