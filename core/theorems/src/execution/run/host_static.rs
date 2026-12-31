//! Proofs about what `coral_spec::execution::run::host_static` defines, and what only they name.
#![allow(
    unused_imports,
    reason = "statements only: every item here is erased by plain cargo"
)]
use coral_spec::execution::run::host_static::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::ev_of;
use crate::execution::run::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// Copies `e` and `e2` run on different devices, each from its one launch with the same peer, a
/// host, and `e` writes buffer `b` on that host while `e2` touches or states a fact about buffer
/// `b2` of the same allocation.
#[verifier::opaque]
pub open spec fn copies_share_alloc(
    f: ArgFrame,
    devices: Seq<DeviceInfo>,
    e: AtomicEvent,
    e2: AtomicEvent,
    b: BufferId,
    b2: BufferId,
) -> bool {
    &&& e.launches.len() == 1 && e2.launches.len() == 1
    &&& e.launches[0].device != e2.launches[0].device
    &&& e.launches[0].peer is Some && e2.launches[0].peer == e.launches[0].peer
    &&& is_host(devices, e.launches[0].peer->0)
    &&& f.buffers.contains_key(b) && f.buffers.contains_key(b2)
    &&& buffer_device(f, b) == e.launches[0].peer->0
    &&& f.buffers[b].alloc == f.buffers[b2].alloc
    &&& event_writes_buffer(e, b)
    &&& event_touches(e2, b2) || event_states(e2, b2)
}

/// **Two copies on two devices never share a host allocation that one of them writes** (static; the
/// plan verifier's `host_static` refuses a plan with such a pair, by name). With it, two events of
/// a plan where one writes an allocation the other touches or states a fact about share a device
/// (`share_card`): so an edge that the event-level filter drops because its two events stand on two
/// devices never orders a conflict.
#[verifier::opaque]
pub open spec fn host_copies_meet(d: Deployment) -> bool {
    forall|q: int, u: int, j: int, u2: int, j2: int, b: BufferId, b2: BufferId|
        #![trigger copies_share_alloc(d.plans[q].frame, d.devices, contract_of(d, q as nat, u).events[j], contract_of(d, q as nat, u2).events[j2], b, b2)]
        0 <= q < d.plans.len() && plan_event(d, q as nat, u, j) && plan_event(d, q as nat, u2, j2)
            ==> !copies_share_alloc(
            d.plans[q].frame,
            d.devices,
            contract_of(d, q as nat, u).events[j],
            contract_of(d, q as nat, u2).events[j2],
            b,
            b2,
        )
}

/// **No op the engine built is a collective.** `collective_on_participants` speaks of the device's
/// collectives alone, so without this a store of an engine-built collective on a device that takes
/// no part in it would be in no assumption.
#[verifier::opaque]
pub open spec fn built_launch_once(d: Deployment, r: Run) -> bool {
    forall|i: int|
        0 <= i < r.trace.ops.len() && op_engine_built(d, #[trigger] r.trace.ops[i]) ==> ev_of(
            d,
            r,
            i,
        ).launches.len() == 1
}

/// **`built_launch_once` from the static fact**: an op of a unit with host work by
/// `host_units_launch_once`, and a staged op of any other unit because it is an upload, which has
/// one launch.
pub proof fn lemma_built_launch_once(d: Deployment, r: Run)
    requires
// Giver: the plan verifier's `host_one`.

        host_units_launch_once(d),
        device_trace_ops_wf(d, r.trace),
        submission_prefix_rules(d, r),
        // Giver: the engine's `lemma_staged_is_upload`.
        forall|i: int|
            0 <= i < r.trace.ops.len() && (#[trigger] r.trace.ops[i]).staged is Some
                && !unit_host_built(d, r.trace.ops[i].plan, r.trace.ops[i].unit as int)
                ==> is_upload(d, r, op_ref(r.trace.ops[i])),
    ensures
        built_launch_once(d, r),
{
    reveal(built_launch_once);
    lemma_ops_name_events(d, r);
    assert forall|i: int|
        0 <= i < r.trace.ops.len() && op_engine_built(d, #[trigger] r.trace.ops[i]) implies ev_of(
        d,
        r,
        i,
    ).launches.len() == 1 by {
        let o = r.trace.ops[i];
        assert(op_in_plan(d, o));
        if unit_host_built(d, o.plan, o.unit as int) {
            reveal(host_units_launch_once);
            assert(plan_event(d, o.plan, o.unit as int, o.local as int));
        } else {
            reveal(is_upload);
            assert(event_of(d, r, op_ref(o)) == ev_of(d, r, i));
        }
    }
}

} // verus!
