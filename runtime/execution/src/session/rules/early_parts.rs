//! **No early part writes, without an order, what a trace op of another record uses**
//! (`early_parts_apart`, from the logs).
//!
//! An early part is a submitted part whose occurrence has no op in the trace yet. If it needs an
//! order with a part of a trace op of another record (`order_meet`), a part path joins the two, one
//! way or the other, or that part of the op is in no log. The argument depends on where they
//! overlap:
//!
//! - On a GPU g: no copy has a GPU as its peer (`copy_peers_host`), so both parts are on g. Both
//!   are in g's log, in two entries, since they belong to two records and the launches of a replay
//!   belong to one. The early part is a half of a collective (`runs_early`), and if a GPU uses a
//!   second queue there is no collective (`copy_stream_needs_lone_launches`). So the two are on one
//!   queue, and a stream wait joins them in log order.
//!
//! - Only in host bytes: `host_parts_ordered` (`host_parts.rs`, from the buffer history). It is
//!   stated for parts that may touch common memory (`meet`), which `order_meet` implies in an
//!   accepted plan (`order_meet.rs`).
//!
//! For a part of a trace op of the same record, if the plan orders the two, see `same_record.rs`.
//!
//! This file proves a submission rule. It uses no trusted statement about devices and no lemma that
//! rests on one. Its premises are facts of the logs (`logs_on_streams`,
//! `copy_stream_needs_lone_launches`, `submitted_launches_ok`), the records' arguments, the plans'
//! static facts (`copy_peers_host`, `events_touch_own_devices`, `host_buffers_have_one_use`),
//! `record_parts_ordered` and `host_parts_ordered`.
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::host_live::{gpu_meet, host_parts_ordered};
#[cfg(verus_keep_ghost)]
use super::order_meet::{lemma_meet_on_host, lemma_order_meet_meets};
#[cfg(verus_keep_ghost)]
use super::same_record::record_parts_ordered;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::{
    logs::lemma_queue_path,
    parts::logs_on_streams,
    two_queues::{copy_stream_needs_lone_launches, lemma_one_off_step_stream, lone_launches},
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::plan_edges::lemma_logged_part;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    contract_of, is_host, events_touch_own_devices, plan_event, Deployment,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::{copy_peers_host, host_buffers_have_one_use};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

mod controls;

verus! {

/// A logged occurrence is an event of the run.
pub(in crate::session) proof fn lemma_logged_event(
    d: Deployment,
    r: Run,
    x: DeviceId,
    n: int,
    e: EventRef,
)
    requires
        submitted_launches_ok(d, r),
        logged(r.logs, x, n, e),
    ensures
        is_event(d, r, e),
{
    reveal(entry_has);
    match r.logs[x][n] {
        Submission::Op { at, .. } => {
            assert(at == e);
        },
        Submission::Replay { launches: at, .. } => {
            let j = choose|j: int| 0 <= j < at.len() && (#[trigger] at[j]).0 == e;
        },
        Submission::Saw { .. } => {},
    }
}

/// A part that touches GPU `g` is on `g`, since no launch has a GPU as its peer.
pub(super) proof fn lemma_touch_gpu(d: Deployment, r: Run, e: EventRef, x: DeviceId, g: DeviceId)
    requires
        copy_peers_host(d),
        is_event(d, r, e),
        !is_host(d.devices, g),
        touches(d, r, e, x).contains(g),
    ensures
        x == g,
{
    if x != g {
        let l = choose|l: int|
            0 <= l < event_of(d, r, e).launches.len() && (#[trigger] event_of(
                d,
                r,
                e,
            ).launches[l]).device == x && event_of(d, r, e).launches[l].peer == Some(g);
        reveal(copy_peers_host);
        let qi: int = r.invocations[e.step as int].plan as int;
        assert(event_of(d, r, e) == contract_of(
            d,
            qi as nat,
            e.unit as int,
        ).events[e.local as int]);
        assert(0 <= qi < d.plans.len() && 0 <= e.unit < d.plans[qi].units.len());
        assert(contract_of(d, qi as nat, e.unit as int).events[e.local as int].launches[l].peer
            == Some(g));
    }
}

/// Two occurrences of different records are in different entries of one log.
proof fn lemma_two_entries(
    d: Deployment,
    r: Run,
    g: DeviceId,
    n1: int,
    n2: int,
    e1: EventRef,
    e2: EventRef,
)
    requires
        submitted_launches_ok(d, r),
        logged(r.logs, g, n1, e1),
        logged(r.logs, g, n2, e2),
        e1.step != e2.step,
    ensures
        n1 != n2,
{
    reveal(entry_has);
    if n1 == n2 {
        match r.logs[g][n1] {
            Submission::Replay { launches: at, .. } => {
                let j1 = choose|j: int| 0 <= j < at.len() && (#[trigger] at[j]).0 == e1;
                let j2 = choose|j: int| 0 <= j < at.len() && (#[trigger] at[j]).0 == e2;
                assert(at[j1].0.step == at[0].0.step && at[j2].0.step == at[0].0.step);
            },
            _ => {},
        }
    }
}

/// **If a GPU has entries on two queues, every event of every plan is one launch.** One of the two
/// entries is on the copy stream, and there is such an entry only if that holds
/// (`copy_stream_needs_lone_launches`).
pub(super) proof fn lemma_two_queues_lone(
    d: Deployment,
    r: Run,
    g: DeviceId,
    n: (int, int),
    e1: EventRef,
    e2: EventRef,
)
    requires
        logs_on_streams(r),
        copy_stream_needs_lone_launches(d, r),
        !is_host(d.devices, g),
        logged(r.logs, g, n.0, e1) && logged(r.logs, g, n.1, e2),
        entry_stream(r.logs[g][n.0]) != entry_stream(r.logs[g][n.1]),
    ensures
        lone_launches(d),
{
    lemma_one_off_step_stream(r, g, n.0, n.1, e1, e2);
    reveal(copy_stream_needs_lone_launches);
}

/// If every event of every plan is one launch, so is each event of the run.
pub(super) proof fn lemma_lone_event(d: Deployment, r: Run, e: EventRef)
    requires
        lone_launches(d),
        is_event(d, r, e),
    ensures
        event_of(d, r, e).launches.len() == 1,
{
    reveal(lone_launches);
    assert(plan_event(d, r.invocations[e.step as int].plan, e.unit as int, e.local as int));
}

/// If work on a GPU may have stored something before its event is in the trace, its event does not
/// have exactly one launch: it is a half of a collective, since our own host code runs on a host.
proof fn lemma_early_on_gpu(d: Deployment, r: Run, e: EventRef, g: DeviceId)
    requires
        runs_early(d, event_of(d, r, e)),
        !is_host(d.devices, g),
        parts(d, r, e).contains(g),
    ensures
        event_of(d, r, e).launches.len() != 1,
{
    let l = choose|l: int|
        0 <= l < event_of(d, r, e).launches.len() && (#[trigger] event_of(
            d,
            r,
            e,
        ).launches[l]).device == g;
    assert(event_of(d, r, e).launches[l].device == g);
}

/// **A half of a collective and a part of another record that touch the same GPU are joined by a
/// part path**, one way or the other, since no GPU uses a second queue if a plan has a collective.
proof fn lemma_gpu_parts_ordered(d: Deployment, r: Run, a: Part, b: Part)
    requires
        logs_on_streams(r),
        copy_stream_needs_lone_launches(d, r),
        copy_peers_host(d),
        submitted_launches_ok(d, r),
        part_logged(r.logs, a),
        part_logged(r.logs, b),
        a.0.step != b.0.step,
        runs_early(d, event_of(d, r, b.0)),
        gpu_meet(d, r, a, b),
    ensures
        part_path(r.logs, a, b) || part_path(r.logs, b, a),
{
    reveal(gpu_meet);
    reveal(part_logged);
    let g = choose|g: DeviceId|
        !is_host(d.devices, g) && #[trigger] touches(d, r, a.0, a.1).contains(g) && touches(
            d,
            r,
            b.0,
            b.1,
        ).contains(g);
    let n1 = choose|n: int| #[trigger] logged(r.logs, a.1, n, a.0);
    let n2 = choose|n: int| #[trigger] logged(r.logs, b.1, n, b.0);
    lemma_logged_event(d, r, a.1, n1, a.0);
    lemma_logged_event(d, r, b.1, n2, b.0);
    lemma_touch_gpu(d, r, a.0, a.1, g);
    lemma_touch_gpu(d, r, b.0, b.1, g);
    lemma_two_entries(d, r, g, n1, n2, a.0, b.0);
    if entry_stream(r.logs[g][n1]) != entry_stream(r.logs[g][n2]) {
        lemma_two_queues_lone(d, r, g, (n1, n2), a.0, b.0);
        lemma_lone_event(d, r, b.0);
        lemma_logged_part(d, r, g, n2, b.0);
        lemma_early_on_gpu(d, r, b.0, g);
    }
    if n1 < n2 {
        lemma_queue_path(r.logs, g, (n1, n2), a.0, b.0);
    } else {
        lemma_queue_path(r.logs, g, (n2, n1), b.0, a.0);
    }
}

/// **`early_parts_apart` from the logs**: overlaps on a GPU are handled here, those in host memory
/// by `host_parts_ordered`, and the early part's own record by `record_parts_ordered`.
pub proof fn lemma_early_parts_apart(d: Deployment, r: Run)
    requires
        logs_on_streams(r),
        copy_stream_needs_lone_launches(d, r),
        copy_peers_host(d),
        events_touch_own_devices(d),
        host_buffers_have_one_use(d),
        invocations_args_ok(d, r),
        submitted_launches_ok(d, r),
        host_parts_ordered(d, r),
        record_parts_ordered(d, r),
    ensures
        early_parts_apart(d, r),
{
    reveal(early_parts_apart);
    assert forall|e: EventRef, x: DeviceId, i: int|
        #![trigger part_logged(r.logs, (e, x)), r.trace.ops[i]]
        part_logged(r.logs, (e, x)) && is_event(d, r, e) && runs_early(d, event_of(d, r, e))
            && !op_present(r, e) && 0 <= i < r.trace.ops.len() && r.trace.ops[i].step
            != e.step implies event_write_bytes(d, r, e).disjoint(contract_consults(d, r, i))
        || forall|y: DeviceId|
        parts(d, r, op_ref(r.trace.ops[i])).contains(y) && #[trigger] order_meet(
            d,
            r,
            (op_ref(r.trace.ops[i]), y),
            (e, x),
        ) ==> !part_logged(r.logs, (op_ref(r.trace.ops[i]), y)) || part_path(
            r.logs,
            (op_ref(r.trace.ops[i]), y),
            (e, x),
        ) || part_path(r.logs, (e, x), (op_ref(r.trace.ops[i]), y)) by {
        assert forall|y: DeviceId|
            parts(d, r, op_ref(r.trace.ops[i])).contains(y) && #[trigger] order_meet(
                d,
                r,
                (op_ref(r.trace.ops[i]), y),
                (e, x),
            ) implies !part_logged(r.logs, (op_ref(r.trace.ops[i]), y)) || part_path(
            r.logs,
            (op_ref(r.trace.ops[i]), y),
            (e, x),
        ) || part_path(r.logs, (e, x), (op_ref(r.trace.ops[i]), y)) by {
            let (a, b) = ((op_ref(r.trace.ops[i]), y), (e, x));
            if part_logged(r.logs, a) {
                assert(a.0.step != b.0.step);
                if gpu_meet(d, r, a, b) {
                    lemma_gpu_parts_ordered(d, r, a, b);
                } else {
                    lemma_order_meet_meets(d, r, a, b);
                    lemma_meet_on_host(d, r, a, b);
                    reveal(host_parts_ordered);
                }
            }
        }
    }
    assert forall|e: EventRef, x: DeviceId, i: int|
        #![trigger part_logged(r.logs, (e, x)), r.trace.ops[i]]
        part_logged(r.logs, (e, x)) && is_event(d, r, e) && !op_present(r, e) && 0 <= i
            < r.trace.ops.len() && r.trace.ops[i].step == e.step && plan_ordered(
            d,
            r,
            e,
            op_ref(r.trace.ops[i]),
        ) implies event_write_bytes(d, r, e).disjoint(contract_consults(d, r, i)) || forall|
        y: DeviceId,
    |
        parts(d, r, op_ref(r.trace.ops[i])).contains(y) && #[trigger] order_meet(
            d,
            r,
            (op_ref(r.trace.ops[i]), y),
            (e, x),
        ) ==> !part_logged(r.logs, (op_ref(r.trace.ops[i]), y)) || part_path(
            r.logs,
            (op_ref(r.trace.ops[i]), y),
            (e, x),
        ) || part_path(r.logs, (e, x), (op_ref(r.trace.ops[i]), y)) by {
        assert(op_ref(r.trace.ops[i]) != e) by {
            reveal(op_present);
        }
        reveal(record_parts_ordered);
    }
}

} // verus!
