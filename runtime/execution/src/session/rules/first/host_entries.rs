//! **The log of a host names only events of that device** (`host_entries_own`), which both
//! trusted statements about host work (`host_thread_logged`, `host_memory_truthful`) require first.
//! An entry's event has a part on the entry's device (`submitted_launches_ok`). That it has no
//! other part is a fact of the plans: an event with launches on two devices reads a buffer on each
//! (`events_touch_own_devices`), so one with a launch on a host names a host buffer, and only an
//! event of one launch may do that (`host_buffers_have_one_use`).
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::host_entries_own;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{BufferId, DeviceId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// No event has launches on several devices of which one is a host: it would read a host buffer,
/// and so have only one launch.
proof fn lemma_host_launch_alone(d: Deployment, q: nat, u: int, j: int, h: DeviceId, y: DeviceId)
    requires
        events_touch_own_devices(d),
        host_buffers_have_one_use(d),
        q < d.plans.len(),
        plan_event(d, q, u, j),
        is_host(d.devices, h),
        launched_on(contract_of(d, q, u).events[j], h),
        launched_on(contract_of(d, q, u).events[j], y),
    ensures
        y == h,
{
    let f = d.plans[q as int].frame;
    let e = contract_of(d, q, u).events[j];
    if y != h {
        let l = choose|l: int| 0 <= l < e.launches.len() && (#[trigger] e.launches[l]).device == h;
        let l2 = choose|l: int| 0 <= l < e.launches.len() && (#[trigger] e.launches[l]).device == y;
        let qi = q as int;
        assert(contract_of(d, qi as nat, u).events[j] == e);
        assert(event_on_devices(f, e) && event_launches_ok(d.devices, f, e));
        assert(launches_span_devices(e)) by {
            reveal(launches_span_devices);
            assert(e.launches[l].device != e.launches[l2].device);
        }
        assert(reads_and_writes_on(f, e, e.launches[l].device)) by {
            reveal(event_launches_ok);
        }
        reveal(reads_and_writes_on);
        let (v, b) = choose|v: int, b: BufferId|
            0 <= v < e.reads.len() && #[trigger] view_touches(e.reads[v], b) && buffer_device(f, b)
                == h;
        assert(event_touches(e, b));
        assert(names_host_buffer(d, q, u, j, b)) by {
            reveal(names_host_buffer);
        }
        reveal(host_buffers_have_one_use);
        reveal(host_buffer_users);
        assert(host_buffer_users(d, q, b));
        assert(e.launches.len() == 1);
    }
}

/// **Every host entry names an event whose only part is on the entry's device.**
pub proof fn lemma_host_entries_own(d: Deployment, r: Run)
    requires
        submitted_launches_ok(d, r),
        events_touch_own_devices(d),
        host_buffers_have_one_use(d),
    ensures
        host_entries_own(d, r),
{
    reveal(host_entries_own);
    assert forall|h: DeviceId, n: int, e: EventRef|
        is_host(d.devices, h) && #[trigger] logged(r.logs, h, n, e) implies is_event(d, r, e)
        && forall|y: DeviceId| #[trigger] parts(d, r, e).contains(y) <==> y == h by {
        reveal(entry_has);
        let s = r.logs[h][n];
        assert(s is Op && s->Op_at == e);
        assert(is_event(d, r, e) && parts(d, r, e).contains(h));
        assert forall|y: DeviceId| #[trigger] parts(d, r, e).contains(y) implies y == h by {
            lemma_host_launch_alone(
                d,
                r.invocations[e.step as int].plan,
                e.unit as int,
                e.local as int,
                h,
                y,
            );
        }
    }
}

} // verus!
