//! Proofs about what `coral_spec::execution::run::submit::comm_order` defines, and what only they
//! name.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
use coral_spec::execution::run::submit::comm_order::*;
use crate::execution::run::submit::*;
use coral_spec::execution::run::submit::*;

verus! {

/// Two parts whose entries stand on one stream, the entry of `a` first, are joined by the device's
/// own order (`call_path`).
pub proof fn lemma_stream_calls(logs: IMap<DeviceId, SubmitLog>, a: Part, b: Part)
    requires
        stream_wait(logs, a, b),
    ensures
        call_path(logs, a, b),
{
    reveal(call_path);
    let path = seq![a, b];
    assert(call_link(logs, path, 0));
    assert(path.len() == 2 && path[0] == a && path.last() == b);
}

/// The device's own order is one of the orders that the waits give.
pub proof fn lemma_calls_part_path(logs: IMap<DeviceId, SubmitLog>, a: Part, b: Part)
    requires
        call_path(logs, a, b),
    ensures
        part_path(logs, a, b),
{
    reveal(call_path);
    let path = choose|path: Seq<Part>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == a && path.last() == b && forall|k: int|
            0 <= k < path.len() - 1 ==> #[trigger] call_link(logs, path, k);
    assert forall|k: int| 0 <= k < path.len() - 1 implies #[trigger] part_link(logs, path, k) by {
        assert(call_link(logs, path, k));
        reveal(waits_for);
        reveal(wait_kind);
    }
    assert(path.len() >= 2 && path[0] == a && path.last() == b);
}

/// **Two events of one communicator make one call each on the same devices**, in sealed plans
/// (`collectives_call_every_device`).
pub proof fn lemma_comm_calls(d: Deployment, r: Run, e1: EventRef, e2: EventRef)
    requires
        seal_physical(d),
        is_event(d, r, e1) && is_event(d, r, e2),
        comm_of(d, r, e1) is Some && comm_of(d, r, e1) == comm_of(d, r, e2),
    ensures
        parts(d, r, e1) == parts(d, r, e2),
        one_launch_each(event_of(d, r, e1)) && one_launch_each(event_of(d, r, e2)),
{
    reveal(collectives_call_every_device);
    reveal(same_devices);
    assert(plan_event(d, r.invocations[e1.step as int].plan, e1.unit as int, e1.local as int));
    assert(plan_event(d, r.invocations[e2.step as int].plan, e2.unit as int, e2.local as int));
    assert(parts(d, r, e1) =~= parts(d, r, e2));
}

} // verus!
