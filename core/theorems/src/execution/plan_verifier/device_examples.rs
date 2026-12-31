//! Where an event's integer facts may live (`event_on_devices`). A collective of two launches may
//! state facts about each of its launches' devices (`example_collective_facts_accepted`). An event
//! of two launches that both run on one device may not state a fact about a buffer on another
//! (`example_fact_off_device_refused`). Only an event of one launch, a copy, may touch a device
//! that it does not run on: its peer (`may_touch`).
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// **A fact about another device is refused**: an event of two launches, both on device `d1`, with
/// a fact about buffer `b` on device `d2`.
proof fn example_fact_off_device_refused(
    f: ArgFrame,
    e: AtomicEvent,
    b: BufferId,
    k: int,
    d1: DeviceId,
    d2: DeviceId,
)
    requires
        e.launches.len() == 2,
        e.launches[0].device == d1,
        e.launches[1].device == d1,
        d1 != d2,
        f.buffers.contains_key(b),
        buffer_device(f, b) == d2,
        0 <= k < e.int_pre.len(),
        fact_loads(e.int_pre[k], b),
    ensures
        !event_on_devices(f, e),
{
    assert(event_states(e, b));
    assert(!launched_on(e, d2));
    assert(!may_touch(e, d2));
}

/// **A collective's facts about its own devices are accepted**: launches on `d1` and `d2`, every
/// buffer it touches or states a fact about on one of them.
proof fn example_collective_facts_accepted(f: ArgFrame, e: AtomicEvent, d1: DeviceId, d2: DeviceId)
    requires
        e.launches.len() == 2,
        e.launches[0].device == d1,
        e.launches[1].device == d2,
        forall|b: BufferId|
            #![trigger event_touches(e, b)]
            event_touches(e, b) ==> f.buffers.contains_key(b) && (buffer_device(f, b) == d1
                || buffer_device(f, b) == d2),
        forall|b: BufferId|
            #![trigger event_states(e, b)]
            event_states(e, b) ==> f.buffers.contains_key(b) && (buffer_device(f, b) == d1
                || buffer_device(f, b) == d2),
    ensures
        event_on_devices(f, e),
{
    assert(launched_on(e, d1)) by {
        assert(e.launches[0].device == d1);
    }
    assert(launched_on(e, d2)) by {
        assert(e.launches[1].device == d2);
    }
}

} // verus!
