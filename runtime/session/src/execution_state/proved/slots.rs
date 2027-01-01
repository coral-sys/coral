//! **What the logs may store in a staging slot or an outbox**: `lemma_slots_alike`,
//! `lemma_staging_slots_kept` and `lemma_slots_of_run`, as `steps` states them. The order of the
//! uses is `slots_order`'s.
//!
//! One fact carries the rest (`logged_ranges_used`): a logged event that writes a host buffer, or
//! an upload that reads one, has a use, and its range is the home that the event's record gives
//! that buffer. Two used ranges are whole entries of the homes at open, so they are one or apart. A
//! host byte that an event stores lies in a buffer that it writes, so a store that meets a used
//! range is a write of that very range.
//!
//! | Kind of logged event | What it stores on a host | Given by |
//! | --- | --- | --- |
//! | a host unit | its slot, in one buffer | the host kernel (`HostKernel::lemma_sent`) |
//! | a readback, a copy into a host cache slot | its outbox or the host cache slot, in one buffer | the plan's copy check, at the call's own words |
//! | an upload, a copy out of a host cache slot | nothing | the same check: it writes one buffer, which is not on a host |
//! | a launch | nothing | a host buffer is written by host code or by a driver copy alone |
//! | a host read | nothing | verified startup: its event writes nothing |
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
mod writers;
mod logged;

#[cfg(verus_keep_ghost)]
use super::super::clauses::*;
#[cfg(verus_keep_ghost)]
use super::super::steps::lines::read_at;
#[cfg(verus_keep_ghost)]
use super::super::steps::run::alike;
#[cfg(verus_keep_ghost)]
use super::launches::from_host;
#[cfg(verus_keep_ghost)]
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::slots_order::{lemma_slots_order, lemma_touches_known};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::built::{built_item, copy_right, to_host};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::planned::exits_of;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::homes::{allocation_bytes, lemma_placed_named};
use coral_runtime_execution::session::host_writes::SessionPlaces;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_writes::records_placed;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::staging_order_facts::staging_order_facts;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::restored_from_slot::{
    lemma_restored_slot_users_write, lemma_restored_slots_whole,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_ok::{opened_ok, plan_ok};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_path, lemma_state};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::run_same::lemma_same_sent;
use coral_runtime_execution::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::rules::host_cover::ranges_from_table;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::rules::host_homes::{
    buffer_allocation, lemma_ranges_table, touches_listed,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::rules::same_record::lemma_write_touched;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::rules::slots_kept::{one_entry, staged_reads};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::lemma_records_are;
use coral_runtime_runner::host_units::HostWork;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::host_units::{host_units_ok, lemma_work_reads};
use coral_runtime_runner::runner::order::buffers::{LastSlotUses, Touch, Touches, SlotUses};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::buffers::{last_use, same_or_apart, last_uses_of};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::host_live::host_parts_ordered;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::plan_meet::{lemma_read_of_at, read_of};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::between::lemma_runs_on;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::kept::{lemma_submission_logged, submissions_logged};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::last_use::pairs::{
    item_touch, lemma_uses_in_logs, sent_item, touches_are,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::one_owner::{item_single, one_owner};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::lemma_listed_number;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::listed;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::reads_planned::{
    lemma_read_planned_terms, lemma_reads_planned_at, reads_planned,
};
use coral_runtime_runner::runner::record::Doing;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{
    entry_matches_event, lemma_item_parts, occurrence, owner_id, owner_in,
};
use coral_runtime_runner::runner::sides::Sides;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::copies_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::meets::named::lemma_copy_reads_named;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::host_reads::host_read_unit;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::readout_facts;
use coral_runtime_plugin::plugin::backend::DevRange;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{frame_args, is_device};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::{AtomicEvent, Launch};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{views_footprint, views_write_bytes};
use coral_spec::execution::memory::{Addr, BufferId, DeviceId, Mem};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::{
    driver_copy, host_buffer_users, host_buffers_have_one_use, host_byte_in_buffer,
    host_bytes_in_buffers, host_run, names_host_buffer,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use logged::{
    lemma_byte_home, lemma_copy_event, lemma_fill_stores, lemma_item_copy, lemma_item_row,
    lemma_item_use, lemma_plans_some, lemma_range_home, lemma_readback_stores, lemma_stored_in,
};
#[cfg(verus_keep_ghost)]
pub(crate) use logged::lemma_copy_words;
#[cfg(verus_keep_ghost)]
pub(super) use logged::{lemma_item_event, lemma_logged_from, lemma_read_event};

#[cfg(verus_keep_ghost)]
pub(crate) use writers::lemma_path_kept;
#[cfg(verus_keep_ghost)]
pub(super) use writers::lemma_event_item;

verus! {

// ---------------------------------------------------------------- What the lemmas read
/// The plan checks that this file rests on, of the path's own plan data. The path's state gives the
/// first two (`opened_ok`).
pub(crate) open spec fn plan_facts<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
) -> bool {
    p.opened.1.raw.den() == d && readout_facts(p.opened.1.raw) && copies_ok(p.opened.1.raw)
        && events_touch_own_devices(d)
}

/// Event `e` moves bytes of host buffer `b` of its record's plan: it writes `b`, or it is an upload
/// that reads it.
pub(crate) open spec fn moves_host(d: Deployment, r: Run, e: EventRef, b: BufferId) -> bool {
    let f = d.plans[r.invocations[e.step as int].plan as int].frame;
    &&& f.buffers.contains_key(b) && is_host(d.devices, buffer_device(f, b))
    &&& event_writes_buffer(event_of(d, r, e), b) || is_upload(d, r, e) && event_touches(
        event_of(d, r, e),
        b,
    )
}

/// **The range that a logged event uses is the home of the host buffer that it writes or uploads**:
/// it has a use, a read for an upload and else a write.
#[verifier::opaque]
pub(crate) open spec fn logged_ranges_used(
    d: Deployment,
    r: Run,
    places: SessionPlaces,
    t: Touches,
) -> bool {
    forall|x: DeviceId, n: int, e: EventRef, b: BufferId| #[trigger]
        logged(r.logs, x, n, e) && #[trigger] moves_host(d, r, e, b) ==> t(e) is Some && t(
            e,
        )->Some_0.range == allocation_bytes(buffer_allocation(r, places, e.step as int, b)) && t(
            e,
        )->Some_0.writes == !is_upload(d, r, e)
}

/// Item `u.1` of the listed record `u.0` is occurrence `e` and stands in the log of device `x`.
pub(crate) open spec fn item_is<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    u: (int, int),
    x: DeviceId,
    e: EventRef,
) -> bool {
    let l = p.lists.0;
    &&& 0 <= u.0 < l.len() && 0 <= u.1 < l[u.0].ws.len() && l[u.0].k == u.0
    &&& occurrence(l[u.0].k, l[u.0].ws[u.1]) == e && owner_in(p.sides, l[u.0].ws[u.1].owner)
        && owner_id(p.sides, l[u.0].ws[u.1].owner) == x
}

/// The work of item `u`.
pub(super) open spec fn work_at<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    u: (int, int),
) -> Doing<'static> {
    p.lists.0[u.0].ws[u.1].work
}

/// The range of host memory that item `u` uses: what a host unit or a copy to the host fills, and
/// what a copy from the host reads. A launch has none.
pub(super) open spec fn host_end<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    u: (int, int),
) -> DevRange {
    match work_at(p, u) {
        Doing::Host { dst, .. } | Doing::Read { dst, .. } | Doing::Keep { dst, .. } => dst,
        Doing::RestoreCopy { src, .. } => src,
        Doing::Upload { fill, .. } => p.lists.0[u.0].ws[fill as int].work->Host_dst,
        Doing::Launch(_) => arbitrary(),
    }
}

/// The other end of a copy, on its GPU.
spec fn card_end(w: Doing) -> DevRange {
    match w {
        Doing::Upload { dst, .. } | Doing::RestoreCopy { dst, .. } => dst,
        Doing::Read { src, .. } | Doing::Keep { src, .. } => src,
        _ => arbitrary(),
    }
}

/// Entry `n` of device `x`'s log is item `u`'s: an `Op` that says what the item's call held, or a
/// replay, which holds launches alone.
pub(super) open spec fn entry_is<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    r: Run,
    u: (int, int),
    x: DeviceId,
    n: int,
) -> bool {
    let (y, s) = (p.lists.0[u.0], r.logs[x][n]);
    if s is Op {
        u.1 < y.placed.len() && u.1 < y.held.len() && entry_matches_event(
            p.host,
            (y.k, y.frame, y.ws),
            u.1,
            (p.sides.sid(), x, p.sides.uses_copy_stream()),
            s,
            y.held[u.1],
            y.left,
        )
    } else {
        s is Replay && work_at(p, u) is Launch
    }
}

/// Host read `q` of the list is occurrence `e`, on host `x`.
pub(super) open spec fn read_is<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    q: int,
    x: DeviceId,
    e: EventRef,
) -> bool {
    0 <= q < p.lists.1.len() && p.lists.1[q].at == e && p.lists.1[q].j < p.sides.hosts().len()
        && p.sides.hosts()[p.lists.1[q].j as int].host() == x
}

/// The event of item `u` in the run: it is its plan's, at arguments that fit, and one of its
/// launches is on the item's device.
pub(super) open spec fn item_event<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: (int, int),
    x: DeviceId,
    e: EventRef,
) -> bool {
    let st = r.invocations[e.step as int];
    &&& e.step == u.0 && is_event(d, r, e) && args_ok(d, st.plan, st.args) && st.args == frame_args(
        p.lists.0[u.0].frame,
    )
    &&& built_item::<B, K>(d, r, p.sides, p.host, u.0 as nat, p.lists.0[u.0].ws, u.1)
    &&& item_single(d, st.plan, p.lists.0[u.0].ws[u.1], x)
    &&& parts(d, r, e).contains(x) && event_of(d, r, e).launches.len() > 0
}

/// **A copy from the host is an upload in the core's sense, and copies its slot**: the range that
/// the item before it filled, or the host cache slot.
proof fn lemma_upload_slot<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: (int, int),
    x: DeviceId,
    e: EventRef,
)
    requires
        item_is(p, u, x, e),
        item_event(p, d, r, u, x, e),
        from_host(work_at(p, u)),
    ensures
        is_upload(d, r, e),
        copy_right::<B>(
            event_of(d, r, e).launches,
            x,
            r.invocations[e.step as int].args,
            host_end(p, u),
            card_end(work_at(p, u)),
        ),
{
    lemma_item_parts(p.sides, p.lists.0[u.0].k, p.lists.0[u.0].ws[u.1]);
    reveal(built_item);
}

/// An upload in the core's sense writes some buffer that is not on a host.
proof fn lemma_upload_buffer(d: Deployment, r: Run, e: EventRef) -> (c: BufferId)
    requires
        is_upload(d, r, e),
    ensures
        event_writes_buffer(event_of(d, r, e), c),
        !is_host(
            d.devices,
            buffer_device(d.plans[r.invocations[e.step as int].plan as int].frame, c),
        ),
{
    reveal(is_upload);
    let ev = event_of(d, r, e);
    let f = d.plans[r.invocations[e.step as int].plan as int].frame;
    let (w, c) = choose|w: int, c: BufferId|
        0 <= w < ev.writes.len() && #[trigger] cells_in(ev.writes[w].write_units, c) && !is_host(
            d.devices,
            buffer_device(f, c),
        );
    reveal(event_writes_buffer);
    assert(cells_in(ev.writes[w].write_units, c));
    c
}

/// **Each byte of the slot that a copy from the host reads lies in one host buffer that its event
/// touches and does not write.**
proof fn lemma_upload_reads<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: (int, int),
    x: DeviceId,
    e: EventRef,
    a: Addr,
) -> (c: BufferId)
    requires
        path_holds(p, d, r),
        plan_facts(p, d),
        item_is(p, u, x, e),
        item_event(p, d, r, u, x, e),
        from_host(work_at(p, u)),
        host_end(p, u).addrs().contains(a),
        is_host(d.devices, a.device),
    ensures
        moves_host(d, r, e, c) && event_touches(event_of(d, r, e), c) && !event_writes_buffer(
            event_of(d, r, e),
            c,
        ),
        buffer_bytes(
            r.invocations[e.step as int].args,
            d.plans[r.invocations[e.step as int].plan as int].frame,
            c,
        ).contains(a),
{
    let args = r.invocations[e.step as int].args;
    let ev = event_of(d, r, e);
    let s = host_end(p, u);
    let (kd, mv) = lemma_copy_event(p, d, r, u, x, e);
    lemma_upload_slot(p, d, r, u, x, e);
    // The one written buffer is not on a host, so what lies on a host is what is read.
    let w = lemma_upload_buffer(d, r, e);
    assert(w == mv.destination);
    let m: Mem = arbitrary();
    lemma_copy_words::<B>(ev.launches, x, args, s, card_end(work_at(p, u)), m);
    lemma_copy_reads_named(kd, args, m, s.addr(), s.len() as int);
    assert(views_footprint(m, args, ev.reads).contains(a));
    lemma_read_in(d, r, e, m, a)
}

/// **A copy from the host writes no host buffer, and the one that it reads has every byte of its
/// slot.**
proof fn lemma_upload_moves<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: (int, int),
    x: DeviceId,
    e: EventRef,
    b: BufferId,
)
    requires
        path_holds(p, d, r),
        plan_facts(p, d),
        item_is(p, u, x, e),
        item_event(p, d, r, u, x, e),
        from_host(work_at(p, u)),
        moves_host(d, r, e, b),
    ensures
        is_upload(d, r, e) && !event_writes_buffer(event_of(d, r, e), b),
        forall|a: Addr| #[trigger]
            host_end(p, u).addrs().contains(a) && is_host(d.devices, a.device) ==> buffer_bytes(
                r.invocations[e.step as int].args,
                d.plans[r.invocations[e.step as int].plan as int].frame,
                b,
            ).contains(a),
{
    let (kd, mv) = lemma_copy_event(p, d, r, u, x, e);
    lemma_upload_slot(p, d, r, u, x, e);
    // The upload's one written buffer is not on a host, so `b` is the one that it reads.
    let w = lemma_upload_buffer(d, r, e);
    assert(w == mv.destination && b != w && b == mv.source);
    assert forall|a: Addr| #[trigger]
        host_end(p, u).addrs().contains(a) && is_host(d.devices, a.device) implies buffer_bytes(
        r.invocations[e.step as int].args,
        d.plans[r.invocations[e.step as int].plan as int].frame,
        b,
    ).contains(a) by {
        let c = lemma_upload_reads(p, d, r, u, x, e, a);
        assert(c == mv.source);
    }
}

/// A host byte that an event may read lies in a host buffer that it touches.
proof fn lemma_read_in(d: Deployment, r: Run, e: EventRef, m: Mem, a: Addr) -> (b: BufferId)
    requires
        host_bytes_in_buffers(d) && host_buffers_have_one_use(d),
        is_event(d, r, e),
        args_ok(d, r.invocations[e.step as int].plan, r.invocations[e.step as int].args),
        views_footprint(m, r.invocations[e.step as int].args, event_of(d, r, e).reads).contains(a),
        is_host(d.devices, a.device),
    ensures
        event_touches(event_of(d, r, e), b),
        d.plans[r.invocations[e.step as int].plan as int].frame.buffers.contains_key(b),
        is_host(
            d.devices,
            buffer_device(d.plans[r.invocations[e.step as int].plan as int].frame, b),
        ),
        buffer_bytes(
            r.invocations[e.step as int].args,
            d.plans[r.invocations[e.step as int].plan as int].frame,
            b,
        ).contains(a),
{
    let (q, args) = (r.invocations[e.step as int].plan, r.invocations[e.step as int].args);
    let f = d.plans[q as int].frame;
    let ev = event_of(d, r, e);
    assert(host_byte_in_buffer(d, q, args, ev, m, a)) by {
        reveal(host_bytes_in_buffers);
        assert(plan_event(d, q, e.unit as int, e.local as int));
    }
    reveal(host_byte_in_buffer);
    let b = choose|b: BufferId|
        f.buffers.contains_key(b) && is_host(d.devices, buffer_device(f, b)) && event_accesses(
            ev,
            b,
        ) && #[trigger] buffer_bytes(args, f, b).contains(a) && (views_write_bytes(
            m,
            args,
            ev.writes,
        ).contains(a) ==> event_writes_buffer(ev, b));
    lemma_access_touches(ev, b);
    lemma_host_user(d, r, e, b);
    b
}

/// **What names a host buffer**: host code or a driver copy, which then reads or writes it.
proof fn lemma_host_user(d: Deployment, r: Run, e: EventRef, b: BufferId)
    requires
        host_buffers_have_one_use(d),
        is_event(d, r, e),
        d.plans[r.invocations[e.step as int].plan as int].frame.buffers.contains_key(b),
        is_host(
            d.devices,
            buffer_device(d.plans[r.invocations[e.step as int].plan as int].frame, b),
        ),
        event_touches(event_of(d, r, e), b) || event_states(event_of(d, r, e), b),
    ensures
        host_run(d, event_of(d, r, e)) || driver_copy(d, event_of(d, r, e)),
        event_touches(event_of(d, r, e), b),
{
    let q = r.invocations[e.step as int].plan;
    assert(host_buffer_users(d, q, b)) by {
        reveal(host_buffers_have_one_use);
    }
    assert(names_host_buffer(d, q, e.unit as int, e.local as int, b)) by {
        reveal(names_host_buffer);
    }
    reveal(host_buffer_users);
}

/// **A launch moves no byte of a host buffer**: host code runs on a host, and a driver copy is an
/// upload or a readback.
proof fn lemma_launch_moves<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: (int, int),
    x: DeviceId,
    e: EventRef,
    b: BufferId,
)
    requires
        path_holds(p, d, r),
        plan_facts(p, d),
        item_is(p, u, x, e),
        item_event(p, d, r, u, x, e),
        work_at(p, u) is Launch,
    ensures
        !moves_host(d, r, e, b),
{
    if moves_host(d, r, e, b) {
        let ev = event_of(d, r, e);
        if event_writes_buffer(ev, b) {
            lemma_write_touched(ev, b);
        }
        lemma_host_user(d, r, e, b);
        lemma_item_copy(p, d, r, u, x, e);
        lemma_path(p, d, r);
        lemma_item_row(p, d, u);
        lemma_item_parts(p.sides, p.lists.0[u.0].k, p.lists.0[u.0].ws[u.1]);
        lemma_state(p, d);
        lemma_runs_on(p.sides, d);
        assert(launched_on(ev, x));
        assert(is_device(d, x));
    }
}

/// **`logged_ranges_used`, for one logged occurrence.** `at`: its device and its place in that
/// device's log.
proof fn lemma_home_used<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    t: Touches,
    at: (DeviceId, int),
    e: EventRef,
    b: BufferId,
)
    requires
        path_holds(p, d, r),
        plan_facts(p, d),
        touches_are((p.lists.0, p.lists.1), t),
        touches_listed(t, p.homes.at_open()) && uses_on_host(d, t),
        t(e) is Some ==> exists|a: Addr| #[trigger] t(e)->Some_0.range.contains(a),
        logged(r.logs, at.0, at.1, e),
        moves_host(d, r, e, b),
    ensures
        t(e) is Some && t(e)->Some_0.range == allocation_bytes(
            buffer_allocation(r, p.placed, e.step as int, b),
        ) && t(e)->Some_0.writes == !is_upload(d, r, e),
{
    let (x, n) = at;
    lemma_path(p, d, r);
    let o = lemma_logged_from(p, d, r, x, n, e);
    if o is None {
        let q = choose|q: int| #[trigger] read_is(p, q, x, e);
        lemma_read_event(p, d, r, q, x, e);
        reveal(event_writes_buffer);
        assert(false);
    }
    let u = o->Some_0;
    lemma_item_event(p, d, r, u, x, e);
    if work_at(p, u) is Launch {
        lemma_launch_moves(p, d, r, u, x, e, b);
    }
    lemma_item_use(p, d, r, t, u, at, e);
    if from_host(work_at(p, u)) {
        lemma_upload_moves(p, d, r, u, x, e, b);
        let a = choose|a: Addr| #[trigger] t(e)->Some_0.range.contains(a);
        assert(host_end(p, u).addrs().contains(a));
        assert(is_host(d.devices, a.device)) by {
            reveal(uses_on_host);
        }
        lemma_range_home(p, d, r, t, e, (e.step as int, b), a);
    } else {
        lemma_writer_home(p, d, r, t, u, (x, n, e), b);
    }
}

/// `lemma_home_used` of a host unit or a copy to the host: it stores exactly its range, in one
/// buffer.
proof fn lemma_writer_home<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    t: Touches,
    u: (int, int),
    at: (DeviceId, int, EventRef),
    b: BufferId,
)
    requires
        path_holds(p, d, r),
        plan_facts(p, d),
        item_is(p, u, at.0, at.2),
        item_event(p, d, r, u, at.0, at.2),
        entry_is(p, r, u, at.0, at.1) && r.logs[at.0][at.1] is Op,
        touches_listed(t, p.homes.at_open()) && uses_on_host(d, t),
        t(at.2) is Some && exists|a: Addr| #[trigger] t(at.2)->Some_0.range.contains(a),
        t(at.2)->Some_0 == (Touch { range: host_end(p, u).addrs(), writes: true }),
        work_at(p, u) is Host || to_host(work_at(p, u)),
        moves_host(d, r, at.2, b),
    ensures
        t(at.2)->Some_0.range == allocation_bytes(
            buffer_allocation(r, p.placed, at.2.step as int, b),
        ) && !is_upload(d, r, at.2),
{
    let (x, n, e) = at;
    let m: Mem = arbitrary();
    lemma_path(p, d, r);
    if work_at(p, u) is Host {
        lemma_fill_stores(p, d, r, u, (x, n), e, m);
    } else {
        lemma_readback_stores(p, d, r, u, x, e, m);
    }
    let a = choose|a: Addr| #[trigger] t(e)->Some_0.range.contains(a);
    assert(stores_from(d, r, e, m).contains(a));
    assert(is_host(d.devices, a.device)) by {
        reveal(uses_on_host);
    }
    let c = lemma_stored_in(d, r, e, m, a);
    assert(c == b);
    lemma_range_home(p, d, r, t, e, (e.step as int, b), a);
}

proof fn lemma_logged_ranges_used<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    t: Touches,
)
    requires
        path_holds(p, d, r),
        plan_facts(p, d),
        touches_are((p.lists.0, p.lists.1), t),
        touches_listed(t, p.homes.at_open()) && uses_on_host(d, t),
    ensures
        logged_ranges_used(d, r, p.placed, t),
{
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_uses_in_logs(p.host, p.sides, p.lists, d, t);
    reveal(logged_ranges_used);
    assert forall|x: DeviceId, n: int, e: EventRef, b: BufferId| #[trigger]
        logged(r.logs, x, n, e) && #[trigger] moves_host(d, r, e, b) implies t(e) is Some && t(
        e,
    )->Some_0.range == allocation_bytes(buffer_allocation(r, p.placed, e.step as int, b)) && t(
        e,
    )->Some_0.writes == !is_upload(d, r, e) by {
        lemma_home_used(p, d, r, t, (x, n), e, b);
    }
}

// ---------------------------------------------------------------- The lines of `slots_right`
/// **Each logged occurrence is an event, and a used one has one part, on its log.** An upload's
/// entry staged its bytes, and no other's did.
#[verifier::opaque]
pub(crate) open spec fn entries_are(d: Deployment, r: Run, t: Touches) -> bool {
    forall|x: DeviceId, n: int, e: EventRef| #[trigger]
        logged(r.logs, x, n, e) ==> {
            &&& is_event(d, r, e) && args_ok(
                d,
                r.invocations[e.step as int].plan,
                r.invocations[e.step as int].args,
            )
            &&& t(e) is Some ==> event_of(d, r, e).launches.len() > 0 && forall|y: DeviceId|
             #[trigger]
                parts(d, r, e).contains(y) <==> y == x
            &&& staged_at(r, x, n) == is_upload(d, r, e)
            &&& is_upload(d, r, e) ==> t(e) is Some && !t(e)->Some_0.writes
        }
}

/// No logged upload writes a host buffer.
#[verifier::opaque]
spec fn uploads_off_hosts(d: Deployment, r: Run) -> bool {
    forall|x: DeviceId, n: int, e: EventRef, b: BufferId| #[trigger]
        logged(r.logs, x, n, e) && #[trigger] moves_host(d, r, e, b) && is_upload(d, r, e)
            ==> !event_writes_buffer(event_of(d, r, e), b)
}

proof fn lemma_uploads_off_hosts<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
)
    requires
        path_holds(p, d, r),
        plan_facts(p, d),
    ensures
        uploads_off_hosts(d, r),
{
    lemma_path(p, d, r);
    reveal(uploads_off_hosts);
    assert forall|x: DeviceId, n: int, e: EventRef, b: BufferId| #[trigger]
        logged(r.logs, x, n, e) && #[trigger] moves_host(d, r, e, b) && is_upload(
            d,
            r,
            e,
        ) implies !event_writes_buffer(event_of(d, r, e), b) by {
        let o = lemma_logged_from(p, d, r, x, n, e);
        if let Some(u) = o {
            lemma_item_event(p, d, r, u, x, e);
            assert(from_host(work_at(p, u))) by {
                lemma_item_parts(p.sides, p.lists.0[u.0].k, p.lists.0[u.0].ws[u.1]);
                reveal(built_item);
            }
            lemma_upload_moves(p, d, r, u, x, e, b);
        } else {
            let q = choose|q: int| #[trigger] read_is(p, q, x, e);
            lemma_read_event(p, d, r, q, x, e);
        }
    }
}

proof fn lemma_entries_are<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    t: Touches,
)
    requires
        path_holds(p, d, r),
        touches_are((p.lists.0, p.lists.1), t),
    ensures
        entries_are(d, r, t),
{
    lemma_path(p, d, r);
    reveal(entries_are);
    assert forall|x: DeviceId, n: int, e: EventRef| #[trigger] logged(r.logs, x, n, e) implies {
        &&& is_event(d, r, e) && args_ok(
            d,
            r.invocations[e.step as int].plan,
            r.invocations[e.step as int].args,
        )
        &&& t(e) is Some ==> event_of(d, r, e).launches.len() > 0 && forall|y: DeviceId| #[trigger]
            parts(d, r, e).contains(y) <==> y == x
        &&& staged_at(r, x, n) == is_upload(d, r, e)
        &&& is_upload(d, r, e) ==> t(e) is Some && !t(e)->Some_0.writes
    } by {
        let o = lemma_logged_from(p, d, r, x, n, e);
        if let Some(u) = o {
            lemma_item_event(p, d, r, u, x, e);
            lemma_item_staged(p, d, r, u, (x, n), e);
            if r.logs[x][n] is Op {
                lemma_item_use(p, d, r, t, u, (x, n), e);
            }
            reveal(built_item);
        } else {
            let q = choose|q: int| #[trigger] read_is(p, q, x, e);
            lemma_read_event(p, d, r, q, x, e);
            lemma_host_unstaged(p, d, r, (x, n), p.lists.1[q].j as int);
        }
        if t(e) is Some {
            lemma_use_part(p, d, r, t, x, e);
        }
    }
}

/// A host's log stages nothing.
proof fn lemma_host_unstaged<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    j: int,
)
    requires
        path_state(p, d),
        p.sides.logs_are(r.logs),
        0 <= j < p.sides.hosts().len(),
        p.sides.hosts()[j].host() == at.0,
        0 <= at.1 < r.logs[at.0].len(),
    ensures
        !staged_at(r, at.0, at.1),
{
    lemma_state(p, d);
    p.sides.lemma_logs_kept();
    assert(r.logs[at.0] == p.sides.hosts()[j].log()) by {
        reveal(Sides::logs_are);
    }
    assert(p.sides.hosts()[j].log()[at.1] == r.logs[at.0][at.1]);
}

/// **The entry of an item stages bytes exactly when the item is a copy from the host.**
proof fn lemma_item_staged<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: (int, int),
    at: (DeviceId, int),
    e: EventRef,
)
    requires
        path_state(p, d),
        p.sides.logs_are(r.logs),
        logged(r.logs, at.0, at.1, e),
        item_is(p, u, at.0, e),
        entry_is(p, r, u, at.0, at.1),
    ensures
        staged_at(r, at.0, at.1) == from_host(work_at(p, u)),
{
    let w = p.lists.0[u.0].ws[u.1];
    lemma_item_row(p, d, u);
    lemma_item_parts(p.sides, p.lists.0[u.0].k, w);
    if r.logs[at.0][at.1] is Op {
        if w.work is Host {
            lemma_host_unstaged(p, d, r, at, w.owner->Host_0 as int);
        } else {
            reveal(entry_matches_event);
        }
    }
}

/// **A used occurrence has one part**: the item that uses a slot runs on one device, and so does a
/// host read.
proof fn lemma_use_part<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    t: Touches,
    x: DeviceId,
    e: EventRef,
)
    requires
        path_holds(p, d, r),
        touches_are((p.lists.0, p.lists.1), t),
        t(e) is Some,
        parts(d, r, e).contains(x),
    ensures
        event_of(d, r, e).launches.len() > 0,
        forall|y: DeviceId| #[trigger] parts(d, r, e).contains(y) <==> y == x,
{
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_listed_number(p.host, p.sides, p.lists, d);
    let l = p.lists;
    if exists|q: int, i: int| #[trigger] sent_item(l.0, q, i, e) {
        let (q, i) = choose|q: int, i: int| #[trigger] sent_item(l.0, q, i, e);
        let w = l.0[q].ws[i];
        assert(t(e) == item_touch(l.0[q], i)) by {
            reveal(touches_are);
        }
        assert(!(w.work is Launch)) by {
            reveal(item_touch);
        }
        assert(submissions_logged(p.sides, l.0)) by {
            reveal(listed);
        }
        lemma_submission_logged(p.sides, l.0, q, i);
        let y = owner_id(p.sides, w.owner);
        assert(item_is(p, (q, i), y, e));
        lemma_item_event(p, d, r, (q, i), y, e);
        lemma_item_parts(p.sides, l.0[q].k, w);
        assert forall|z: DeviceId| #[trigger] parts(d, r, e).contains(z) implies z == y by {
            reveal(one_owner);
            assert(launched_on(event_of(d, r, e), z));
        }
    } else {
        let q = choose|q: int| 0 <= q < l.1.len() && (#[trigger] l.1[q]).at == e;
        assert(0 <= q < l.1.len() && l.1[q].at == e) by {
            reveal(touches_are);
        }
        assert(reads_planned(d, p.sides, l.2, l.1)) by {
            reveal(listed);
        }
        lemma_reads_planned_at(d, p.sides, l.2, l.1, q);
        lemma_read_planned_terms(d, p.sides, l.2, l.1[q]);
        let y = p.sides.hosts()[l.1[q].j as int].host();
        assert(read_is(p, q, y, e));
        lemma_read_event(p, d, r, q, y, e);
        assert(parts(d, r, e).contains(x));
    }
}

/// **A store into a used range, by any memory, is a write of that range; an upload that meets one
/// reads it.**
proof fn lemma_covered(d: Deployment, r: Run, places: SessionPlaces, t: Touches)
    requires
        host_bytes_in_buffers(d),
        records_placed(d, r, places),
        logged_ranges_used(d, r, places, t),
        entries_are(d, r, t) && uploads_off_hosts(d, r),
        ranges_from_table(t) && uses_on_host(d, t),
    ensures
        covered_always(d, r, t) && staged_reads(d, r, t),
{
    assert forall|x: DeviceId, n: int, e: EventRef, e2: EventRef, m: Mem|
        #![trigger logged(r.logs, x, n, e2), t(e), stores_from(d, r, e2, m)]
        logged(r.logs, x, n, e2) && t(e) is Some && !stores_from(d, r, e2, m).disjoint(
            t(e)->Some_0.range,
        ) implies t(e2) is Some && t(e2)->Some_0.writes && t(e2)->Some_0.range == t(
        e,
    )->Some_0.range by {
        lemma_store_covered(d, r, places, t, (x, n, e2), e, m);
    }
    assert forall|x: DeviceId, n: int, e: EventRef, e2: EventRef| #[trigger]
        logged(r.logs, x, n, e) && is_upload(d, r, e) && (#[trigger] t(e2)) is Some && !host_bytes(
            d,
            r,
            e,
        ).disjoint(t(e2)->Some_0.range) implies t(e) is Some && !t(e)->Some_0.writes && t(
        e,
    )->Some_0.range == t(e2)->Some_0.range && staged_at(r, x, n) by {
        reveal(entries_are);
        lemma_upload_bytes(d, r, places, t, (x, n), e);
        let (a, b) = (t(e)->Some_0.range, t(e2)->Some_0.range);
        let y = lemma_common(host_bytes(d, r, e), b);
        assert(a.contains(y) && b.contains(y));
        lemma_same_range(t, e, e2, y);
    }
    assert(covered_always(d, r, t)) by {
        reveal(covered_always);
        reveal(entries_are);
    }
    assert(staged_reads(d, r, t)) by {
        reveal(staged_reads);
        assert forall|x: DeviceId, n: int, e: EventRef| #[trigger]
            logged(r.logs, x, n, e) && staged_at(r, x, n) implies t(e) is Some && !t(
            e,
        )->Some_0.writes && host_bytes(d, r, e).subset_of(t(e)->Some_0.range) by {
            reveal(entries_are);
            lemma_upload_bytes(d, r, places, t, (x, n), e);
        }
    }
}

/// A byte that two sets share.
proof fn lemma_common(a: ISet<Addr>, b: ISet<Addr>) -> (y: Addr)
    requires
        !a.disjoint(b),
    ensures
        a.contains(y) && b.contains(y),
{
    if forall|y: Addr| !(a.contains(y) && b.contains(y)) {
        assert(a.disjoint(b));
    }
    choose|y: Addr| a.contains(y) && b.contains(y)
}

/// Two used ranges with a common byte are one.
proof fn lemma_same_range(t: Touches, e: EventRef, e2: EventRef, y: Addr)
    requires
        ranges_from_table(t),
        t(e) is Some && t(e2) is Some,
        t(e)->Some_0.range.contains(y) && t(e2)->Some_0.range.contains(y),
    ensures
        t(e)->Some_0.range == t(e2)->Some_0.range,
{
    reveal(ranges_from_table);
    assert(same_or_apart(t(e)->Some_0.range, t(e2)->Some_0.range));
    assert(!t(e)->Some_0.range.disjoint(t(e2)->Some_0.range));
}

/// Every host byte of a logged upload lies in the range that it reads.
proof fn lemma_upload_bytes(
    d: Deployment,
    r: Run,
    places: SessionPlaces,
    t: Touches,
    at: (DeviceId, int),
    e: EventRef,
)
    requires
        records_placed(d, r, places),
        logged_ranges_used(d, r, places, t),
        entries_are(d, r, t),
        logged(r.logs, at.0, at.1, e),
        is_upload(d, r, e),
    ensures
        t(e) is Some && host_bytes(d, r, e).subset_of(t(e)->Some_0.range),
{
    let k = e.step as int;
    let (args, f) = (r.invocations[k].args, d.plans[r.invocations[k].plan as int].frame);
    assert(is_event(d, r, e) && t(e) is Some && args_ok(d, r.invocations[k].plan, args)) by {
        reveal(entries_are);
    }
    assert forall|y: Addr| #[trigger] host_bytes(d, r, e).contains(y) implies t(
        e,
    )->Some_0.range.contains(y) by {
        reveal(host_bytes);
        let b = choose|b: BufferId| #[trigger]
            event_touches(event_of(d, r, e), b) && buffer_bytes(args, f, b).contains(y);
        lemma_byte_home(d, r, places, k, b, y);
        lemma_buffer_there(d, r, places, k, b, y);
        assert(moves_host(d, r, e, b));
        reveal(logged_ranges_used);
    }
}

/// A buffer with a byte of its own is in its plan's frame, on the byte's device.
proof fn lemma_buffer_there(
    d: Deployment,
    r: Run,
    places: SessionPlaces,
    k: int,
    b: BufferId,
    y: Addr,
)
    requires
        records_placed(d, r, places),
        0 <= k < r.invocations.len(),
        args_ok(d, r.invocations[k].plan, r.invocations[k].args),
        buffer_bytes(
            r.invocations[k].args,
            d.plans[r.invocations[k].plan as int].frame,
            b,
        ).contains(y),
    ensures
        d.plans[r.invocations[k].plan as int].frame.buffers.contains_key(b),
        buffer_device(d.plans[r.invocations[k].plan as int].frame, b) == y.device,
{
    let q = r.invocations[k].plan as int;
    reveal(records_placed);
    let fd = places.frames[q];
    assert(fd.den() == d.plans[q].frame);
    lemma_placed_named(
        fd,
        (places.invocation_homes)(k),
        (places.allocation_homes)(q),
        r.invocations[k].args,
        b,
    );
}

/// The first line of `covered_always`, for one store.
proof fn lemma_store_covered(
    d: Deployment,
    r: Run,
    places: SessionPlaces,
    t: Touches,
    at: (DeviceId, int, EventRef),
    e: EventRef,
    m: Mem,
)
    requires
        host_bytes_in_buffers(d),
        records_placed(d, r, places),
        logged_ranges_used(d, r, places, t),
        entries_are(d, r, t) && uploads_off_hosts(d, r),
        ranges_from_table(t) && uses_on_host(d, t),
        logged(r.logs, at.0, at.1, at.2),
        t(e) is Some,
        !stores_from(d, r, at.2, m).disjoint(t(e)->Some_0.range),
    ensures
        t(at.2) is Some && t(at.2)->Some_0.writes && t(at.2)->Some_0.range == t(e)->Some_0.range,
{
    let e2 = at.2;
    let y = lemma_common(stores_from(d, r, e2, m), t(e)->Some_0.range);
    assert(is_host(d.devices, y.device)) by {
        reveal(uses_on_host);
    }
    assert(is_event(d, r, e2) && args_ok(
        d,
        r.invocations[e2.step as int].plan,
        r.invocations[e2.step as int].args,
    )) by {
        reveal(entries_are);
    }
    let b = lemma_stored_in(d, r, e2, m, y);
    lemma_byte_home(d, r, places, e2.step as int, b, y);
    assert(t(e2) is Some && t(e2)->Some_0.range == allocation_bytes(
        buffer_allocation(r, places, e2.step as int, b),
    ) && t(e2)->Some_0.writes == !is_upload(d, r, e2)) by {
        reveal(logged_ranges_used);
    }
    lemma_same_range(t, e2, e, y);
    assert(!is_upload(d, r, e2)) by {
        reveal(uploads_off_hosts);
        assert(moves_host(d, r, e2, b));
    }
}

/// Entry `y.1` of log `y.0` holds occurrence `y.2`, which uses range `k`, as a write or not.
spec fn uses_as(
    logs: IMap<DeviceId, SubmitLog>,
    t: Touches,
    k: ISet<Addr>,
    writes: bool,
    y: (DeviceId, int, EventRef),
) -> bool {
    logged(logs, y.0, y.1, y.2) && t(y.2) == Some(Touch { range: k, writes })
}

/// **There is a last use of each range**: `lemma_uses_in_logs` has the uses of one kind of one
/// range on one log.
proof fn lemma_last_uses(logs: IMap<DeviceId, SubmitLog>, t: Touches) -> (u: SlotUses)
    requires
        forall|x: DeviceId, n: int, e: EventRef, x2: DeviceId, n2: int, e2: EventRef| #[trigger]
            logged(logs, x, n, e) && #[trigger] logged(logs, x2, n2, e2) && t(e) is Some && t(
                e2,
            ) is Some && t(e)->Some_0.range == t(e2)->Some_0.range && t(e)->Some_0.writes == t(
                e2,
            )->Some_0.writes ==> x == x2,
    ensures
        one_entry(logs, t, u),
{
    // One of the uses of each kind of each range. `None`: there is none.
    let some = |k: ISet<Addr>, writes: bool|
        if exists|y: (DeviceId, int, EventRef)| #[trigger] uses_as(logs, t, k, writes, y) {
            Some(choose|y: (DeviceId, int, EventRef)| #[trigger] uses_as(logs, t, k, writes, y))
        } else {
            None
        };
    let u: SlotUses = IMap::new(
        |k: ISet<Addr>| true,
        |k: ISet<Addr>| LastSlotUses { write: some(k, true), read: some(k, false) },
    );
    reveal(one_entry);
    assert forall|x: DeviceId, n: int, e: EventRef| #[trigger]
        logged(logs, x, n, e) && t(e) is Some implies last_use(
        last_uses_of(u, t(e)->Some_0.range),
        t(e)->Some_0.writes,
    ) is Some && last_use(last_uses_of(u, t(e)->Some_0.range), t(e)->Some_0.writes)->Some_0.0
        == x by {
        let (k, w) = (t(e)->Some_0.range, t(e)->Some_0.writes);
        assert(uses_as(logs, t, k, w, (x, n, e)));
        let y = some(k, w)->Some_0;
        assert(uses_as(logs, t, k, w, y));
        assert(logged(logs, y.0, y.1, y.2));
        assert(last_use(last_uses_of(u, k), w) == Some(y));
    }
    u
}

/// **The slots of one run of a path**: all that `slots_right` asks, with any last uses that agree
/// with the logs.
pub(crate) proof fn lemma_path_slots<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    t: Touches,
)
    requires
        path_holds(p, d, r),
        plan_facts(p, d),
        t == touch_of(p.lists),
    ensures
        covered_always(d, r, t) && staged_reads(d, r, t) && one_entry(
            r.logs,
            t,
            uses_of(p.sides, t),
        ) && uses_on_host(d, t) && host_parts_ordered(d, r),
{
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_touches_known(p, d);
    lemma_logged_ranges_used(p, d, r, t);
    lemma_entries_are(p, d, r, t);
    lemma_uploads_off_hosts(p, d, r);
    lemma_ranges(p, d, r, t);
    lemma_covered(d, r, p.placed, t);
    p.sides.lemma_logs_are_logs(r.logs);
    lemma_uses_in_logs(p.host, p.sides, p.lists, d, t);
    let u0 = lemma_last_uses(p.sides.logs(), t);
    let u = uses_of(p.sides, t);
    assert(one_entry(p.sides.logs(), t, u));
    assert forall|x: DeviceId, n: int, e: EventRef| #[trigger]
        logged(r.logs, x, n, e) implies is_event(d, r, e) by {
        reveal(entries_are);
    }
    lemma_slots_order(p, d, r, u);
}

/// Two used ranges are one or apart. If there is one, there is a record, and its plan's homes say
/// that the homes at open share no address.
proof fn lemma_ranges<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    t: Touches,
)
    requires
        path_holds(p, d, r),
        touches_are((p.lists.0, p.lists.1), t),
        touches_listed(t, p.homes.at_open()),
    ensures
        ranges_from_table(t),
{
    if exists|e: EventRef| (#[trigger] t(e)) is Some {
        let e = choose|e: EventRef| (#[trigger] t(e)) is Some;
        lemma_path(p, d, r);
        lemma_state(p, d);
        lemma_records_are(p.lists.2, r);
        lemma_listed_number(p.host, p.sides, p.lists, d);
        if !(exists|q: int, i: int| #[trigger] sent_item(p.lists.0, q, i, e)) {
            let q = choose|q: int| 0 <= q < p.lists.1.len() && (#[trigger] p.lists.1[q]).at == e;
            assert(0 <= q < p.lists.1.len()) by {
                reveal(touches_are);
            }
            assert(reads_planned(d, p.sides, p.lists.2, p.lists.1)) by {
                reveal(listed);
            }
            lemma_reads_planned_at(d, p.sides, p.lists.2, p.lists.1, q);
            lemma_read_planned_terms(d, p.sides, p.lists.2, p.lists.1[q]);
        }
        assert(r.invocations.len() > 0);
        lemma_plans_some(p, d, r, 0);
        p.homes.lemma_fits(p.opened.1.raw, r.invocations[0].plan as int);
        lemma_ranges_table(t, p.homes.at_open());
    } else {
        reveal(ranges_from_table);
    }
}

// ---------------------------------------------------------------- The three statements
/// `lemma_slots_of_run`.
pub(in crate::execution_state) proof fn lemma_slots_of_run<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served)
    requires
        s.state_holds(),
        s.is_run(w),
        path_holds(s.path.view(), w.d, w.r),
        records_right(w),
    ensures
        slots_right(s.session(), w),
{
    let p = s.path.view();
    lemma_plan_facts(s, w);
    lemma_path_slots(p, w.d, w.r, touch_of(p.lists));
    reveal(slots_right);
}

/// The session's state has the plan checks of the path's plan data.
pub(in crate::execution_state) proof fn lemma_plan_facts<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served)
    requires
        s.state_holds(),
        s.is_run(w),
    ensures
        plan_facts(s.path.view(), w.d),
{
    s.lemma_raw_is_deployment();
    s.lemma_readout_facts();
    s.lemma_copies_ok();
    s.lemma_verified();
    reveal(ExecutionState::is_run);
    s.path.lemma_view_opened();
}

/// What two runs that are alike share about one occurrence of a record: its event, whether it is
/// one, and the host bytes and devices that it reaches.
proof fn lemma_same_occurrence(a: Served, b: Served, e: EventRef)
    requires
        alike(a, b),
        is_event(a.d, a.r, e),
    ensures
        a.d == b.d && b.r.logs == a.r.logs && is_event(b.d, b.r, e),
        event_of(b.d, b.r, e) == event_of(a.d, a.r, e) && b.r.invocations[e.step as int].args
            == a.r.invocations[e.step as int].args,
        host_bytes(b.d, b.r, e) == host_bytes(a.d, a.r, e) && is_upload(b.d, b.r, e) == is_upload(
            a.d,
            a.r,
            e,
        ),
        parts(b.d, b.r, e) == parts(a.d, a.r, e),
        forall|x: DeviceId| #[trigger] touches(b.d, b.r, e, x) == touches(a.d, a.r, e, x),
        forall|m: Mem| #[trigger] stores_from(b.d, b.r, e, m) == stores_from(a.d, a.r, e, m),
{
    reveal(alike);
    lemma_same_sent(a.r, b.r);
    let k = e.step as int;
    assert(b.r.invocations[k].plan == a.r.invocations[k].plan && b.r.invocations[k].args
        == a.r.invocations[k].args);
    assert(b.r.invocations[k].units[e.unit as int].events.len()
        == a.r.invocations[k].units[e.unit as int].events.len());
    reveal(host_bytes);
    reveal(is_upload);
    assert(host_bytes(b.d, b.r, e) =~= host_bytes(a.d, a.r, e));
    assert(parts(b.d, b.r, e) =~= parts(a.d, a.r, e));
    assert forall|x: DeviceId| #[trigger] touches(b.d, b.r, e, x) == touches(a.d, a.r, e, x) by {
        assert(touches(b.d, b.r, e, x) =~= touches(a.d, a.r, e, x));
    }
}

/// `host_parts_ordered`, of another run.
proof fn lemma_parts_alike(a: Served, b: Served)
    requires
        alike(a, b),
        host_parts_ordered(a.d, a.r),
        forall|x: DeviceId, n: int, e: EventRef| #[trigger]
            logged(a.r.logs, x, n, e) ==> is_event(a.d, a.r, e),
    ensures
        host_parts_ordered(b.d, b.r),
{
    assert(b.r.logs == a.r.logs && b.d == a.d) by {
        reveal(alike);
        lemma_same_sent(a.r, b.r);
    }
    reveal(host_parts_ordered);
    assert forall|x: Part, y: Part| #[trigger]
        part_logged(b.r.logs, x) && #[trigger] part_logged(b.r.logs, y) && x.0.step != y.0.step
            && meet(b.d, b.r, x, y) && !host_bytes(b.d, b.r, x.0).disjoint(
            host_bytes(b.d, b.r, y.0),
        ) implies part_path(b.r.logs, x, y) || part_path(b.r.logs, y, x) by {
        assert(is_event(a.d, a.r, x.0) && is_event(a.d, a.r, y.0)) by {
            reveal(part_logged);
        }
        lemma_same_occurrence(a, b, x.0);
        lemma_same_occurrence(a, b, y.0);
        assert(meet(a.d, a.r, x, y)) by {
            reveal(meet);
        }
        assert(part_logged(a.r.logs, x) && part_logged(a.r.logs, y));
    }
}

/// `lemma_slots_alike`.
pub(crate) proof fn lemma_slots_alike<B: Backend, K: HostKernel<B>>(
    p: SessionParts<'static, B, K>,
    a: Served,
    b: Served,
)
    requires
        alike(a, b),
        slots_right(p, a),
    ensures
        slots_right(p, b),
{
    let t = p.uses.0;
    let (d, r0, r1) = (a.d, a.r, b.r);
    reveal(slots_right);
    assert(r1.logs == r0.logs && b.d == a.d) by {
        reveal(alike);
        lemma_same_sent(r0, r1);
    }
    assert forall|x: DeviceId, n: int, e: EventRef| #[trigger]
        logged(r0.logs, x, n, e) implies is_event(d, r0, e) by {
        reveal(covered_always);
    }
    assert(covered_always(d, r1, t)) by {
        reveal(covered_always);
        assert forall|x: DeviceId, n: int, e: EventRef, e2: EventRef, m: Mem|
            #![trigger logged(r1.logs, x, n, e2), t(e), stores_from(d, r1, e2, m)]
            logged(r1.logs, x, n, e2) && t(e) is Some && !stores_from(d, r1, e2, m).disjoint(
                t(e)->Some_0.range,
            ) implies t(e2) is Some && t(e2)->Some_0.writes && t(e2)->Some_0.range == t(
            e,
        )->Some_0.range by {
            assert(logged(r0.logs, x, n, e2));
            lemma_same_occurrence(a, b, e2);
            assert(stores_from(d, r1, e2, m) == stores_from(d, r0, e2, m));
        }
        assert forall|x: DeviceId, n: int, e: EventRef, e2: EventRef| #[trigger]
            logged(r1.logs, x, n, e) && is_upload(d, r1, e) && (#[trigger] t(e2)) is Some
                && !host_bytes(d, r1, e).disjoint(t(e2)->Some_0.range) implies t(e) is Some && !t(
            e,
        )->Some_0.writes && t(e)->Some_0.range == t(e2)->Some_0.range && staged_at(r1, x, n) by {
            assert(logged(r0.logs, x, n, e));
            lemma_same_occurrence(a, b, e);
        }
        assert forall|x: DeviceId, n: int, e: EventRef| #[trigger]
            logged(r1.logs, x, n, e) implies is_event(d, r1, e) && (t(e) is Some ==> event_of(
            d,
            r1,
            e,
        ).launches.len() > 0 && forall|y: DeviceId| #[trigger]
            parts(d, r1, e).contains(y) <==> y == x) by {
            assert(logged(r0.logs, x, n, e));
            lemma_same_occurrence(a, b, e);
        }
    }
    assert(staged_reads(d, r1, t)) by {
        reveal(staged_reads);
        assert forall|x: DeviceId, n: int, e: EventRef| #[trigger]
            logged(r1.logs, x, n, e) && staged_at(r1, x, n) implies t(e) is Some && !t(
            e,
        )->Some_0.writes && host_bytes(d, r1, e).subset_of(t(e)->Some_0.range) by {
            assert(logged(r0.logs, x, n, e));
            lemma_same_occurrence(a, b, e);
        }
    }
    lemma_parts_alike(a, b);
}

/// **A unit that verified startup listed as a read of an exit fact writes nothing.**
proof fn lemma_exit_writes_none<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    q: int,
    u: int,
)
    requires
        path_state(p, d),
        0 <= q < p.opened.1.raw.plans@.len(),
        read_of(exits_of(p.opened.0)(q), u),
    ensures
        contract_of(d, q as nat, u).events.len() == 1 && contract_of(
            d,
            q as nat,
            u,
        ).events[0].writes.len() == 0,
{
    lemma_state(p, d);
    reveal(opened_ok);
    let po = p.opened.0.spec_plans()[q];
    assert(plan_ok::<B, K>(po, p.opened.1, p.host.0, p.opened.0.spec_hosts(), q));
    reveal(plan_ok);
    let i = lemma_read_of_at(po.spec_plan_host_reads(), u);
    let hu = po.spec_host_units()[po.spec_read_hosts()[i] as int];
    assert(po.spec_plan_host_reads()[i].0 == u);
    assert(hu.has(u, HostWork::Read(po.spec_plan_host_reads()[i].1)));
    reveal(host_units_ok);
    let _ = lemma_work_reads::<B, K>(
        p.host.0,
        d,
        q as nat,
        u,
        hu.host(),
        po.spec_plan_host_reads()[i].1,
    );
    reveal(host_read_unit);
}

/// `lemma_staging_slots_kept`.
pub(in crate::execution_state) proof fn lemma_staging_slots_kept<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat)
    requires
        read_at(s, w, k),
    ensures
        staging_order_facts(s.session(), w.d, w.r),
{
    let p = s.path.view();
    let t = touch_of(p.lists);
    assert(s.state_holds() && s.run_holds(w));
    lemma_plan_facts(s, w);
    assert(path_holds(p, w.d, w.r) && slots_right(s.session(), w)) by {
        reveal(ExecutionState::run_holds);
    }
    reveal(slots_right);
    lemma_path_kept(p, w.d, w.r, t);
    lemma_restored_slot_users_write(p, w.d, w.r);
    lemma_restored_slots_whole(p, w.d, w.r);
    reveal(staging_order_facts);
}

} // verus!
