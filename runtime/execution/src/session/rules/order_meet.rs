//! **In an accepted plan, two logged parts that need an order may touch common memory**
//! (`lemma_order_meet_meets`: `order_meet` implies `meet`). The submission rules require waits
//! where `order_meet` holds. The facts about the waits for host buffers (`host_parts_ordered`) are
//! stated for parts for which `meet` holds and that share a host byte, as two parts do that overlap
//! on no GPU (`lemma_meet_on_host`).
//!
//! The two conditions differ for a host byte that an event reads without its part naming the host:
//! `meet` asks that both parts touch the host, `order_meet` only that the bytes of the
//! events overlap. In an accepted plan an event that names a host buffer has one launch, which runs
//! on that host or has it as its peer (`host_buffers_have_one_use`, `events_touch_own_devices`),
//! and a buffer that a fact reads is one that the event touches. So its one part touches the host,
//! and nothing more is required of the runner.
//!
//! This file belongs to the submission rules, and uses no trusted statement about devices.
#[cfg(verus_keep_ghost)]
use super::early_parts::lemma_logged_event;
#[cfg(verus_keep_ghost)]
use super::same_record::lemma_write_touched;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::host_live::gpu_meet;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Addr, BufferId, DeviceId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::plan_edges::lemma_logged_part;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

verus! {

/// If event `e` names a buffer that holds host byte `x`, its one part touches the host of
/// `x`, and `x` is among its host bytes.
proof fn lemma_named_on_host(d: Deployment, r: Run, p: Part, b: BufferId, x: Addr)
    requires
        events_touch_own_devices(d),
        host_buffers_have_one_use(d),
        invocations_args_ok(d, r),
        is_event(d, r, p.0),
        parts(d, r, p.0).contains(p.1),
        event_touches(event_of(d, r, p.0), b) || event_states(event_of(d, r, p.0), b),
        is_host(d.devices, x.device),
        buffer_bytes(
            r.invocations[p.0.step as int].args,
            d.plans[r.invocations[p.0.step as int].plan as int].frame,
            b,
        ).contains(x),
    ensures
        touches(d, r, p.0, p.1).contains(x.device),
        host_bytes(d, r, p.0).contains(x),
{
    let e = p.0;
    let q = r.invocations[e.step as int].plan;
    let qi = q as int;
    let f = d.plans[qi].frame;
    let args = r.invocations[e.step as int].args;
    let ae = contract_of(d, qi as nat, e.unit as int).events[e.local as int];
    assert(event_of(d, r, e) == ae);
    assert(event_on_devices(f, ae));
    assert(f.buffers.contains_key(b) && may_touch(ae, buffer_device(f, b)));
    assert(invocation_args_ok(d, r.invocations[e.step as int]));
    assert(args_ok(d, q, args));
    assert(x.device == buffer_device(f, b)) by {
        assert(args.base[b].device == buffer_device(f, b));
    }
    assert(names_host_buffer(d, q, e.unit as int, e.local as int, b)) by {
        reveal(names_host_buffer);
    }
    assert(ae.launches.len() == 1 && event_touches(ae, b)) by {
        reveal(host_buffers_have_one_use);
        reveal(host_buffer_users);
        assert(host_buffer_users(d, q, b));
    }
    assert(ae.launches[0].device == p.1);
    assert(event_of(d, r, e).launches[0].device == p.1);
    reveal(host_bytes);
}

/// The same for a host byte that the event may write or access.
proof fn lemma_byte_on_host(d: Deployment, r: Run, p: Part, x: Addr)
    requires
        events_touch_own_devices(d),
        host_buffers_have_one_use(d),
        invocations_args_ok(d, r),
        is_event(d, r, p.0),
        parts(d, r, p.0).contains(p.1),
        host_write_bytes(d, r, p.0).contains(x) || host_access_bytes(d, r, p.0).contains(x),
    ensures
        is_host(d.devices, x.device),
        touches(d, r, p.0, p.1).contains(x.device),
        host_bytes(d, r, p.0).contains(x),
{
    let (k, e) = (p.0.step as int, event_of(d, r, p.0));
    let f = d.plans[r.invocations[k].plan as int].frame;
    reveal(host_write_bytes);
    reveal(host_access_bytes);
    let b = if host_write_bytes(d, r, p.0).contains(x) {
        let b = choose|b: BufferId| #[trigger]
            event_writes_buffer(e, b) && buffer_bytes(r.invocations[k].args, f, b).contains(x);
        lemma_write_touched(e, b);
        b
    } else {
        let b = choose|b: BufferId| #[trigger]
            event_accesses(e, b) && buffer_bytes(r.invocations[k].args, f, b).contains(x);
        lemma_access_touches(e, b);
        b
    };
    lemma_named_on_host(d, r, p, b, x);
}

/// **Two logged parts that need an order may touch common memory.**
pub proof fn lemma_order_meet_meets(d: Deployment, r: Run, a: Part, b: Part)
    requires
        events_touch_own_devices(d),
        host_buffers_have_one_use(d),
        invocations_args_ok(d, r),
        submitted_launches_ok(d, r),
        part_logged(r.logs, a),
        part_logged(r.logs, b),
        order_meet(d, r, a, b),
    ensures
        meet(d, r, a, b),
{
    lemma_part_named(d, r, a);
    lemma_part_named(d, r, b);
    reveal(order_meet);
    reveal(meet);
    if !host_write_bytes(d, r, a.0).disjoint(host_access_bytes(d, r, b.0)) {
        let x = choose|x: Addr| #[trigger]
            host_write_bytes(d, r, a.0).contains(x) && host_access_bytes(d, r, b.0).contains(x);
        lemma_byte_on_host(d, r, a, x);
        lemma_byte_on_host(d, r, b, x);
    } else if !host_write_bytes(d, r, b.0).disjoint(host_access_bytes(d, r, a.0)) {
        let x = choose|x: Addr| #[trigger]
            host_write_bytes(d, r, b.0).contains(x) && host_access_bytes(d, r, a.0).contains(x);
        lemma_byte_on_host(d, r, a, x);
        lemma_byte_on_host(d, r, b, x);
    }
}

/// Two parts that may touch common memory, but on no GPU, share a byte of a host's memory.
pub(super) proof fn lemma_meet_on_host(d: Deployment, r: Run, a: Part, b: Part)
    requires
        meet(d, r, a, b),
        !gpu_meet(d, r, a, b),
    ensures
        !host_bytes(d, r, a.0).disjoint(host_bytes(d, r, b.0)),
{
    reveal(meet);
    reveal(gpu_meet);
}

/// A logged part is a part of an event of the run.
proof fn lemma_part_named(d: Deployment, r: Run, p: Part)
    requires
        submitted_launches_ok(d, r),
        part_logged(r.logs, p),
    ensures
        is_event(d, r, p.0),
        parts(d, r, p.0).contains(p.1),
{
    reveal(part_logged);
    let n = choose|n: int| #[trigger] logged(r.logs, p.1, n, p.0);
    lemma_logged_event(d, r, p.1, n, p.0);
    lemma_logged_part(d, r, p.1, n, p.0);
}

} // verus!
