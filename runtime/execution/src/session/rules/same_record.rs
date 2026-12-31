//! **Two logged parts of one record that the plan orders and that share memory are joined by a part
//! path** (`record_parts_ordered`). `early_parts_apart` requires this of an early part and the
//! trace ops of its own record.
//!
//! The argument depends on where the two parts are:
//!
//! - On one device, so in one log: the log orders them. Two entries of one record are on one queue,
//!   even if the GPU has two (`records_on_one`). Two events of one replay that the plan orders are
//!   joined by a path of the entry's own edges (`graphs_keep_plan`). Two
//!   parts that share a GPU always belong here: no copy has a GPU as its peer (`copy_peers_host`),
//!   so both run on that GPU.
//!
//! - On two devices: they share only host bytes, and one of them writes (`order_meet`), as a
//!   staging fill and its upload do, or a readback and the host read of its bytes. This is
//!   `host_writes_waited`: such a pair is an edge of the plan, which the logs' waits join
//!   (`plan_edges_joined`), and an event that uses a host buffer has one part.
//!
//! This file belongs to the submission rules. It uses no trusted statement about devices and no
//! lemma that rests on one. Its premises are the logs' order (`logs_in_order`, from the session),
//! `submitted_launches_ok`, `waits_named`, `invocations_args_ok`, the plans' static facts, and
//! `plan_edges_joined`.
#[cfg(verus_keep_ghost)]
use super::early_parts::{lemma_logged_event, lemma_touch_gpu};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::logs::{
    graphs_keep_plan, lemma_one_log_path, logs_in_order, parts_joined, plan_edges_joined,
    saws_list_nothing,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::two_queues::{lemma_record_queue, records_on_one};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::AtomicEvent;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Addr, BufferId, DeviceId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::plan_edges::{fully_logged, plan_edge};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::plan_edges::lemma_logged_part;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

verus! {

/// **Two logged parts of one record that need an order (`order_meet`), and whose two events the
/// plan orders, are joined by a part path**, one way or the other.
// verus-lint: allow(no-new-open-spec): opaque: one quantifier, the lemma's conclusion; early_parts.rs reveals it
#[verifier::opaque]
pub open spec fn record_parts_ordered(d: Deployment, r: Run) -> bool {
    forall|a: Part, b: Part| #[trigger]
        part_logged(r.logs, a) && #[trigger] part_logged(r.logs, b) && a.0 != b.0 && plan_ordered(
            d,
            r,
            b.0,
            a.0,
        ) && order_meet(d, r, a, b) ==> part_path(r.logs, a, b) || part_path(r.logs, b, a)
}

/// **The case of two devices**: two logged parts of one record on two devices, whose events the
/// plan orders and of which one may write a host byte that the other accesses, are joined by a part
/// path. Examples are an upload with its fill, and a host read with its readback
/// (`lemma_host_writes_waited`).
#[verifier::opaque]
pub open spec fn host_writes_waited(d: Deployment, r: Run) -> bool {
    forall|a: Part, b: Part| #[trigger]
        part_logged(r.logs, a) && #[trigger] part_logged(r.logs, b) && a.1 != b.1 && plan_ordered(
            d,
            r,
            b.0,
            a.0,
        ) && (!host_write_bytes(d, r, a.0).disjoint(host_access_bytes(d, r, b.0))
            || !host_write_bytes(d, r, b.0).disjoint(host_access_bytes(d, r, a.0))) ==> part_path(
            r.logs,
            a,
            b,
        ) || part_path(r.logs, b, a)
}

/// Two parts of one record in one log, of two events that the plan orders, are joined by a path
/// along that log.
proof fn lemma_one_row(d: Deployment, r: Run, a: Part, b: Part)
    requires
        logs_in_order(r) && records_on_one(r) && graphs_keep_plan(d, r),
        a.0.step == b.0.step && plan_ordered(d, r, b.0, a.0),
        part_logged(r.logs, a),
        part_logged(r.logs, b),
        a.0 != b.0,
        a.1 == b.1,
    ensures
        part_path(r.logs, a, b) || part_path(r.logs, b, a),
{
    reveal(part_logged);
    let na = choose|n: int| #[trigger] logged(r.logs, a.1, n, a.0);
    let nb = choose|n: int| #[trigger] logged(r.logs, b.1, n, b.0);
    lemma_record_queue(r, a.1, (na, nb), (a.0, b.0));
    if ref_lt(a.0, b.0) {
        lemma_plan_ordered_sym(d, r, a.0, b.0);
        lemma_one_log_path(d, r, a.1, na, nb, a.0, b.0);
    } else {
        lemma_one_log_path(d, r, a.1, nb, na, b.0, a.0);
    }
}

/// Two logged parts that touch one GPU are both on it.
proof fn lemma_shared_gpu_row(d: Deployment, r: Run, a: Part, b: Part, g: DeviceId)
    requires
        copy_peers_host(d),
        submitted_launches_ok(d, r),
        part_logged(r.logs, a),
        part_logged(r.logs, b),
        !is_host(d.devices, g),
        touches(d, r, a.0, a.1).contains(g),
        touches(d, r, b.0, b.1).contains(g),
    ensures
        a.1 == b.1,
{
    reveal(part_logged);
    let na = choose|n: int| #[trigger] logged(r.logs, a.1, n, a.0);
    let nb = choose|n: int| #[trigger] logged(r.logs, b.1, n, b.0);
    lemma_logged_event(d, r, a.1, na, a.0);
    lemma_logged_event(d, r, b.1, nb, b.0);
    lemma_touch_gpu(d, r, a.0, a.1, g);
    lemma_touch_gpu(d, r, b.0, b.1, g);
}

/// **An event that names a host buffer has one part.** The buffer holds a host byte at the record's
/// arguments, so it is on a host. Only host code or a copy by the driver, each with one
/// launch, names a host buffer (`host_buffers_have_one_use`).
pub proof fn lemma_host_buffer_one_part(d: Deployment, r: Run, e: EventRef, b: BufferId, x: Addr)
    requires
        events_touch_own_devices(d),
        host_buffers_have_one_use(d),
        invocations_args_ok(d, r),
        is_event(d, r, e),
        event_touches(event_of(d, r, e), b) || event_states(event_of(d, r, e), b),
        is_host(d.devices, x.device),
        buffer_bytes(
            r.invocations[e.step as int].args,
            d.plans[r.invocations[e.step as int].plan as int].frame,
            b,
        ).contains(x),
    ensures
        event_of(d, r, e).launches.len() == 1,
        forall|y: DeviceId, z: DeviceId| #[trigger]
            parts(d, r, e).contains(y) && #[trigger] parts(d, r, e).contains(z) ==> y == z,
{
    let q = r.invocations[e.step as int].plan;
    let qi = q as int;
    let f = d.plans[qi].frame;
    let args = r.invocations[e.step as int].args;
    let ae = contract_of(d, qi as nat, e.unit as int).events[e.local as int];
    assert(event_of(d, r, e) == ae);
    assert(event_on_devices(f, ae));
    assert(f.buffers.contains_key(b));
    assert(invocation_args_ok(d, r.invocations[e.step as int]));
    assert(args_ok(d, q, args));
    assert(x.device == buffer_device(f, b)) by {
        assert(args.base[b].device == buffer_device(f, b));
    }
    assert(names_host_buffer(d, q, e.unit as int, e.local as int, b)) by {
        reveal(names_host_buffer);
    }
    reveal(host_buffers_have_one_use);
    reveal(host_buffer_users);
    assert(host_buffer_users(d, q, b));
}

/// An event that writes a buffer touches it.
pub proof fn lemma_write_touched(e: AtomicEvent, b: BufferId)
    requires
        event_writes_buffer(e, b),
    ensures
        event_touches(e, b),
{
    reveal(event_writes_buffer);
    let k = choose|k: int|
        0 <= k < e.writes.len() && cells_in(#[trigger] e.writes[k].write_units, b);
    let c = choose|c: int|
        0 <= c < e.writes[k].write_units.len() && (#[trigger] e.writes[k].write_units[c]).buffer
            == b;
    assert(cells_touch(e.writes[k].write_units, b));
    assert(view_touches(e.writes[k], b));
}

/// **An event that may write or access a host byte has one part** (`lemma_host_buffer_one_part`,
/// for the buffer that holds the byte).
pub proof fn lemma_host_event_one_part(d: Deployment, r: Run, e: EventRef, x: Addr)
    requires
        events_touch_own_devices(d),
        host_buffers_have_one_use(d),
        invocations_args_ok(d, r),
        is_event(d, r, e),
        host_write_bytes(d, r, e).contains(x) || host_access_bytes(d, r, e).contains(x),
    ensures
        event_of(d, r, e).launches.len() == 1,
        forall|y: DeviceId, z: DeviceId| #[trigger]
            parts(d, r, e).contains(y) && #[trigger] parts(d, r, e).contains(z) ==> y == z,
{
    let k = e.step as int;
    let f = d.plans[r.invocations[k].plan as int].frame;
    let b = if host_write_bytes(d, r, e).contains(x) {
        reveal(host_write_bytes);
        let b = choose|b: BufferId| #[trigger]
            event_writes_buffer(event_of(d, r, e), b) && buffer_bytes(
                r.invocations[k].args,
                f,
                b,
            ).contains(x);
        lemma_write_touched(event_of(d, r, e), b);
        b
    } else {
        reveal(host_access_bytes);
        let b = choose|b: BufferId| #[trigger]
            event_accesses(event_of(d, r, e), b) && buffer_bytes(
                r.invocations[k].args,
                f,
                b,
            ).contains(x);
        lemma_access_touches(event_of(d, r, e), b);
        b
    };
    assert(is_host(d.devices, x.device)) by {
        reveal(host_write_bytes);
        reveal(host_access_bytes);
    }
    lemma_host_buffer_one_part(d, r, e, b, x);
}

/// The two ends of a part path are parts of their events, since a wait names a part that a log
/// holds.
proof fn lemma_path_ends(d: Deployment, r: Run, a: Part, b: Part)
    requires
        submitted_launches_ok(d, r),
        waits_named(d, r),
        saws_list_nothing(r.logs),
        part_path(r.logs, a, b),
    ensures
        parts(d, r, a.0).contains(a.1),
        parts(d, r, b.0).contains(b.1),
{
    let p = choose|p: Seq<Part>|
        #![trigger p.len(), p[0]]
        p.len() >= 2 && p[0] == a && p.last() == b && forall|k: int|
            0 <= k < p.len() - 1 ==> #[trigger] part_link(r.logs, p, k);
    assert(part_link(r.logs, p, 0));
    assert(part_link(r.logs, p, p.len() - 2));
    lemma_wait_ends(d, r, a, p[1]);
    lemma_wait_ends(d, r, p[p.len() - 2], b);
}

/// The two ends of one wait are parts of their events.
pub(super) proof fn lemma_wait_ends(d: Deployment, r: Run, a: Part, b: Part)
    requires
        submitted_launches_ok(d, r),
        waits_named(d, r),
        saws_list_nothing(r.logs),
        waits_for(r.logs, a, b),
    ensures
        parts(d, r, a.0).contains(a.1),
        parts(d, r, b.0).contains(b.1),
{
    reveal(waits_for);
    reveal(wait_kind);
    if stream_wait(r.logs, a, b) {
        reveal(stream_wait);
        let (n1, n2) = choose|n1: int, n2: int|
            n1 < n2 && #[trigger] logged(r.logs, a.1, n1, a.0) && #[trigger] logged(
                r.logs,
                b.1,
                n2,
                b.0,
            ) && entry_stream(r.logs[a.1][n1]) == entry_stream(r.logs[a.1][n2]);
        lemma_logged_part(d, r, a.1, n1, a.0);
        lemma_logged_part(d, r, b.1, n2, b.0);
    } else if captured_wait(r.logs, a, b) {
        reveal(captured_wait);
        let n = choose|n: int| #[trigger]
            logged(r.logs, a.1, n, a.0) && logged(r.logs, a.1, n, b.0) && entry_edges(
                r.logs[a.1][n],
            ).contains((a.0, b.0));
        lemma_logged_part(d, r, a.1, n, a.0);
        lemma_logged_part(d, r, a.1, n, b.0);
    } else if device_wait(r.logs, a, b) {
        reveal(device_wait);
        let n = choose|n: int| #[trigger]
            logged(r.logs, b.1, n, b.0) && entry_waits(r.logs[b.1][n]).contains(
                Wait::Device(a.0, a.1),
            );
        lemma_logged_part(d, r, b.1, n, b.0);
        reveal(waits_named);
        assert(parts(d, r, wait_ref(Wait::Device(a.0, a.1))).contains(
            wait_dev(Wait::Device(a.0, a.1)),
        ));
    } else {
        reveal(host_seen_wait);
        reveal(saws_list_nothing);
        let n = choose|n: int| #[trigger]
            logged(r.logs, b.1, n, b.0) && (entry_waits(r.logs[b.1][n]).contains(
                Wait::HostObserved(a.0, a.1),
            ) || exists|n0: int|
                0 <= n0 < n && #[trigger] entry_saw(r.logs[b.1][n0]).contains(a.0));
        lemma_logged_part(d, r, b.1, n, b.0);
        assert(entry_waits(r.logs[b.1][n]).contains(Wait::HostObserved(a.0, a.1)));
        reveal(waits_named);
        assert(parts(d, r, wait_ref(Wait::HostObserved(a.0, a.1))).contains(
            wait_dev(Wait::HostObserved(a.0, a.1)),
        ));
    }
}

/// If the plan has an edge between two events of one part each, and the later one is logged, a path
/// joins their parts.
pub(super) proof fn lemma_edge_between(d: Deployment, r: Run, a: Part, b: Part)
    requires
        submitted_launches_ok(d, r),
        waits_named(d, r),
        saws_list_nothing(r.logs),
        plan_edges_joined(d, r),
        plan_edge(d, r, a.0, b.0),
        part_logged(r.logs, b),
        event_of(d, r, b.0).launches.len() > 0,
        forall|y: DeviceId| #[trigger] parts(d, r, a.0).contains(y) ==> y == a.1,
        forall|y: DeviceId| #[trigger] parts(d, r, b.0).contains(y) ==> y == b.1,
    ensures
        part_path(r.logs, a, b),
{
    assert(fully_logged(d, r, b.0)) by {
        reveal(fully_logged);
        reveal(part_logged);
    }
    reveal(plan_edges_joined);
    assert(parts_joined(r, a.0, b.0));
    reveal(parts_joined);
    let (x, y) = choose|x: DeviceId, y: DeviceId| #[trigger] part_path(r.logs, (a.0, x), (b.0, y));
    lemma_path_ends(d, r, (a.0, x), (b.0, y));
    assert((a.0, x) == a && (b.0, y) == b);
}

/// **`host_writes_waited` from the plan's edges in the logs.** Two events that the plan orders are
/// one of its edges (`plan_hb` is the direct relation). The logs join every edge by a part path,
/// and each of the two events has one part, so the path is between these parts. No fact about where
/// memory lies is used: the plan gives the order, and the shared byte is not needed to find it.
pub proof fn lemma_host_writes_waited(d: Deployment, r: Run)
    requires
        events_touch_own_devices(d),
        host_buffers_have_one_use(d),
        invocations_args_ok(d, r),
        submitted_launches_ok(d, r),
        waits_named(d, r),
        saws_list_nothing(r.logs),
        plan_edges_joined(d, r),
    ensures
        host_writes_waited(d, r),
{
    reveal(host_writes_waited);
    assert forall|a: Part, b: Part| #[trigger]
        part_logged(r.logs, a) && #[trigger] part_logged(r.logs, b) && a.1 != b.1 && plan_ordered(
            d,
            r,
            b.0,
            a.0,
        ) && (!host_write_bytes(d, r, a.0).disjoint(host_access_bytes(d, r, b.0))
            || !host_write_bytes(d, r, b.0).disjoint(
            host_access_bytes(d, r, a.0),
        )) implies part_path(r.logs, a, b) || part_path(r.logs, b, a) by {
        lemma_writes_pair_waited(d, r, a, b);
    }
}

/// `host_writes_waited` for one pair.
proof fn lemma_writes_pair_waited(d: Deployment, r: Run, a: Part, b: Part)
    requires
        events_touch_own_devices(d),
        host_buffers_have_one_use(d),
        invocations_args_ok(d, r),
        submitted_launches_ok(d, r),
        waits_named(d, r),
        saws_list_nothing(r.logs),
        plan_edges_joined(d, r),
        part_logged(r.logs, a),
        part_logged(r.logs, b),
        plan_ordered(d, r, b.0, a.0),
        !host_write_bytes(d, r, a.0).disjoint(host_access_bytes(d, r, b.0)) || !host_write_bytes(
            d,
            r,
            b.0,
        ).disjoint(host_access_bytes(d, r, a.0)),
    ensures
        part_path(r.logs, a, b) || part_path(r.logs, b, a),
{
    let x = if !host_write_bytes(d, r, a.0).disjoint(host_access_bytes(d, r, b.0)) {
        choose|x: Addr| #[trigger]
            host_write_bytes(d, r, a.0).contains(x) && host_access_bytes(d, r, b.0).contains(x)
    } else {
        choose|x: Addr| #[trigger]
            host_write_bytes(d, r, b.0).contains(x) && host_access_bytes(d, r, a.0).contains(x)
    };
    lemma_part_alone(d, r, a, x);
    lemma_part_alone(d, r, b, x);
    reveal(plan_ordered);
    if plan_edge(d, r, a.0, b.0) {
        lemma_edge_between(d, r, a, b);
    } else {
        assert(plan_edge(d, r, b.0, a.0));
        lemma_edge_between(d, r, b, a);
    }
}

/// A logged part of an event that may write or access a host byte is that event's only part.
proof fn lemma_part_alone(d: Deployment, r: Run, p: Part, x: Addr)
    requires
        events_touch_own_devices(d),
        host_buffers_have_one_use(d),
        invocations_args_ok(d, r),
        submitted_launches_ok(d, r),
        part_logged(r.logs, p),
        host_write_bytes(d, r, p.0).contains(x) || host_access_bytes(d, r, p.0).contains(x),
    ensures
        is_event(d, r, p.0),
        event_of(d, r, p.0).launches.len() > 0,
        forall|y: DeviceId| #[trigger] parts(d, r, p.0).contains(y) ==> y == p.1,
{
    reveal(part_logged);
    let n = choose|n: int| #[trigger] logged(r.logs, p.1, n, p.0);
    lemma_logged_event(d, r, p.1, n, p.0);
    lemma_logged_part(d, r, p.1, n, p.0);
    lemma_host_event_one_part(d, r, p.0, x);
}

/// **`record_parts_ordered` from the logs**: on one device by the order of its log, on two devices
/// by `host_writes_waited`.
pub proof fn lemma_record_parts_ordered(d: Deployment, r: Run)
    requires
        logs_in_order(r) && records_on_one(r) && graphs_keep_plan(d, r),
        copy_peers_host(d),
        submitted_launches_ok(d, r),
        host_writes_waited(d, r),
    ensures
        record_parts_ordered(d, r),
{
    reveal(record_parts_ordered);
    assert forall|a: Part, b: Part| #[trigger]
        part_logged(r.logs, a) && #[trigger] part_logged(r.logs, b) && a.0 != b.0 && plan_ordered(
            d,
            r,
            b.0,
            a.0,
        ) && order_meet(d, r, a, b) implies part_path(r.logs, a, b) || part_path(r.logs, b, a) by {
        assert(a.0.step == b.0.step) by {
            reveal(plan_ordered);
        }
        if a.1 == b.1 {
            lemma_one_row(d, r, a, b);
        } else {
            reveal(order_meet);
            if exists|g: DeviceId|
                !is_host(d.devices, g) && #[trigger] touches(d, r, a.0, a.1).contains(g) && touches(
                    d,
                    r,
                    b.0,
                    b.1,
                ).contains(g) {
                let g = choose|g: DeviceId|
                    !is_host(d.devices, g) && #[trigger] touches(d, r, a.0, a.1).contains(g)
                        && touches(d, r, b.0, b.1).contains(g);
                lemma_shared_gpu_row(d, r, a, b, g);
            }
            reveal(host_writes_waited);
        }
    }
}

} // verus!
