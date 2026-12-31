//! Who writes a host buffer, and that no other event of the record stores in its range before the
//! last use: from the plan's items to the log.
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::built::built;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::planned::{
    exits_of, lemma_planned_at, record_planned, works_planned,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_path, lemma_state};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::rules::same_record::lemma_write_touched;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::rules::slots_kept::{
    earlier_logged, lemma_slots_kept_from, slot_cover, staged_reads,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::lemma_records_are;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::buffers::{Touch, Touches};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::plan_meet::read_of;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{lemma_item_parts, occurrence, owner_id, owner_in};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::between::lemma_runs_on;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::built_of::lemma_events_in_order_lines;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::kept::{lemma_submission_logged, submissions_logged};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::last_use::pairs::touches_are;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::{all_but_last_placed, lemma_listed_entries, listed};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::lemma_listed_number;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::logged_all::{covers_parts, has_item_on_device};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::owner_order::lemma_owner_log;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::host_static::uses::one_writer::{host_buffers_apart, on_host};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::is_device;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Addr, BufferId, DeviceId, Mem};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::{
    host_buffer_one_use, host_buffer_users, host_buffers_have_one_use, host_run, names_host_buffer,
};
#[cfg(verus_keep_ghost)]
use super::{
    host_end, item_is, lemma_common, lemma_entries_are, lemma_exit_writes_none,
    lemma_host_unstaged, lemma_host_user, lemma_item_staged, lemma_upload_reads, lemma_upload_slot,
    moves_host, plan_facts, read_is, work_at,
};
#[cfg(verus_keep_ghost)]
use super::logged::{
    lemma_item_event, lemma_item_row, lemma_item_use, lemma_logged_from, lemma_plans_some,
    lemma_run_step, lemma_stored_in,
};
#[cfg(verus_keep_ghost)]
use super::super::launches::from_host;
#[cfg(verus_keep_ghost)]
use super::super::slots_order::lemma_touches_known;
#[cfg(verus_keep_ghost)]
use super::super::super::*;
#[cfg(verus_keep_ghost)]
use super::super::super::clauses::*;
use vstd::prelude::*;

verus! {

/// **An event of a listed record that writes has an item**, on the device of its first launch.
pub(in crate::execution_state::proved) proof fn lemma_event_item<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    e: EventRef,
) -> (o: (int, DeviceId))
    requires
        path_holds(p, d, r),
        plan_facts(p, d),
        is_event(d, r, e),
        event_of(d, r, e).writes.len() > 0,
    ensures
        item_is(p, (e.step as int, o.0), o.1, e),
{
    let q = e.step as int;
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_records_are(p.lists.2, r);
    lemma_listed_number(p.host, p.sides, p.lists, d);
    lemma_run_step(p, d, r, q);
    lemma_plans_some(p, d, r, q);
    let (y, plan) = (p.lists.0[q], r.invocations[q].plan);
    let ev = event_of(d, r, e);
    let xs = exits_of(p.opened.0)(plan as int);
    assert(covers_parts(d, p.sides, plan, xs, y.ws)) by {
        reveal(works_planned);
        let l = (p.lists.0, p.lists.2);
        assert(record_planned(d, p.sides, p.host, p.opened.0, l.0[q].k, l.1[q], l.0[q].ws));
        reveal(record_planned);
    }
    if read_of(xs, e.unit as int) {
        lemma_exit_writes_none(p, d, plan as int, e.unit as int);
    }
    assert(contract_of(d, plan, e.unit as int).events[e.local as int].launches.len() > 0);
    let x = ev.launches[0].device;
    assert(launched_on(contract_of(d, plan, e.unit as int).events[e.local as int], x));
    assert(has_item_on_device(p.sides, y.ws, e.unit as int, e.local as int, x)) by {
        reveal(covers_parts);
    }
    reveal(has_item_on_device);
    let i = choose|i: int|
        0 <= i < y.ws.len() && (#[trigger] y.ws[i]).unit == e.unit as int && y.ws[i].local
            == e.local as int && owner_in(p.sides, y.ws[i].owner) && owner_id(
            p.sides,
            y.ws[i].owner,
        ) == x;
    lemma_item_parts(p.sides, y.k, y.ws[i]);
    (i, x)
}

/// A placed item is in its device's log.
pub(super) proof fn lemma_placed_logged<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: (int, int),
) -> (at: (DeviceId, int))
    requires
        path_state(p, d),
        p.sides.logs_are(r.logs),
        0 <= u.0 < p.lists.0.len(),
        0 <= u.1 < p.lists.0[u.0].placed.len(),
    ensures
        u.1 < p.lists.0[u.0].ws.len(),
        logged(r.logs, at.0, at.1, occurrence(p.lists.0[u.0].k, p.lists.0[u.0].ws[u.1])),
        item_is(p, u, at.0, occurrence(p.lists.0[u.0].k, p.lists.0[u.0].ws[u.1])),
{
    lemma_state(p, d);
    lemma_listed_number(p.host, p.sides, p.lists, d);
    assert(submissions_logged(p.sides, p.lists.0)) by {
        reveal(listed);
    }
    lemma_submission_logged(p.sides, p.lists.0, u.0, u.1);
    let y = p.lists.0[u.0];
    lemma_owner_log(p.sides, y.ws[u.1].owner, r.logs);
    (owner_id(p.sides, y.ws[u.1].owner), y.placed[u.1].1 as int)
}

/// **Every writer of a staged upload's slot before it was submitted**: a record is placed in order,
/// and only the last one can be cut short. In the upload's own record a writer of the slot stands
/// before it in the list (`lemma_writer_before`).
pub(super) proof fn lemma_earlier<B: Backend, K: HostKernel<B>>(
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
        earlier_logged(d, r, t),
{
    lemma_path(p, d, r);
    lemma_touches_known(p, d);
    lemma_entries_are(p, d, r, t);
    reveal(earlier_logged);
    assert forall|dev: DeviceId, n: int, e: EventRef, e2: EventRef| #[trigger]
        logged(r.logs, dev, n, e) && staged_at(r, dev, n) && is_event(d, r, e2) && ref_lt(e2, e)
            && t(e) is Some && !(#[trigger] event_write_bytes(d, r, e2)).disjoint(
            t(e)->Some_0.range,
        ) implies exists|x: DeviceId, n2: int| #[trigger] logged(r.logs, x, n2, e2) by {
        let at = lemma_writer_logged(p, d, r, t, (dev, n, e), e2);
        assert(logged(r.logs, at.0, at.1, e2));
    }
}

/// **If an upload reads a host byte that another event of its record may write, that event is host
/// code**: one host buffer of the plan alone has the byte (`host_buffers_apart`), and only host
/// code writes a buffer that a copy reads (`host_buffer_one_use`). `rd`, `wr`: each event with the
/// buffer that it reads or writes there.
pub(super) proof fn lemma_shared_by_host(
    d: Deployment,
    r: Run,
    rd: (EventRef, BufferId),
    wr: (EventRef, BufferId),
    y: Addr,
)
    requires
        host_buffers_have_one_use(d) && host_buffers_apart(d),
        is_event(d, r, rd.0) && is_event(d, r, wr.0) && rd.0.step == wr.0.step,
        args_ok(d, r.invocations[rd.0.step as int].plan, r.invocations[rd.0.step as int].args),
        is_upload(d, r, rd.0) && moves_host(d, r, rd.0, rd.1) && !event_writes_buffer(
            event_of(d, r, rd.0),
            rd.1,
        ) && event_touches(event_of(d, r, rd.0), rd.1),
        moves_host(d, r, wr.0, wr.1) && event_writes_buffer(event_of(d, r, wr.0), wr.1),
        ({
            let st = r.invocations[rd.0.step as int];
            let f = d.plans[st.plan as int].frame;
            buffer_bytes(st.args, f, rd.1).contains(y) && buffer_bytes(st.args, f, wr.1).contains(y)
        }),
    ensures
        host_run(d, event_of(d, r, wr.0)),
{
    let ((e, c), (e2, b)) = (rd, wr);
    let q = r.invocations[e.step as int].plan;
    assert(b == c) by {
        reveal(host_buffers_apart);
        assert(on_host(d, q, b) && on_host(d, q, c) && args_ok(
            d,
            q,
            r.invocations[e.step as int].args,
        ));
    }
    lemma_write_touched(event_of(d, r, e2), b);
    lemma_host_user(d, r, e, b);
    lemma_host_user(d, r, e2, b);
    assert(!host_run(d, event_of(d, r, e))) by {
        reveal(is_upload);
    }
    assert(names_host_buffer(d, q, e.unit as int, e.local as int, b) && names_host_buffer(
        d,
        q,
        e2.unit as int,
        e2.local as int,
        b,
    )) by {
        reveal(names_host_buffer);
    }
    assert(host_buffer_one_use(d, q, b)) by {
        reveal(host_buffers_have_one_use);
        assert(host_buffer_users(d, q, b));
    }
    reveal(host_buffer_one_use);
}

/// **An item that stands after another of its record, but whose event is earlier, runs on a GPU**:
/// only items of two GPUs stand out of order (`events_in_order`). `a`, `b`: each item, its device
/// and its event.
pub(super) proof fn lemma_later_item_is_device<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    a: ((int, int), DeviceId, EventRef),
    b: ((int, int), DeviceId, EventRef),
)
    requires
        path_holds(p, d, r),
        item_is(p, a.0, a.1, a.2) && item_is(p, b.0, b.1, b.2),
        a.0.0 == b.0.0 && a.0.1 <= b.0.1,
        ref_lt(b.2, a.2),
    ensures
        is_device(d, b.1),
{
    let (u, v) = (a.0, b.0);
    let y = p.lists.0[u.0];
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_listed_entries(p.host, p.sides, p.lists, d);
    lemma_events_in_order_lines(y.k, y.ws);
    assert(occurrence(y.k, y.ws[u.1]) == a.2 && occurrence(y.k, y.ws[v.1]) == b.2 && u.1 != v.1);
    assert(y.ws[v.1].owner is Device);
    lemma_item_parts(p.sides, y.k, y.ws[v.1]);
    lemma_item_row(p, d, v);
    lemma_runs_on(p.sides, d);
}

/// An item's event is one of the run, at arguments that fit its plan, and its device launches it.
/// This is what the lemmas below read of `item_event`.
pub(super) proof fn lemma_item_fits<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: (int, int),
    x: DeviceId,
    e: EventRef,
)
    requires
        path_holds(p, d, r),
        item_is(p, u, x, e),
    ensures
        e.step == u.0 && is_event(d, r, e) && args_ok(
            d,
            r.invocations[e.step as int].plan,
            r.invocations[e.step as int].args,
        ),
        launched_on(event_of(d, r, e), x),
{
    lemma_item_event(p, d, r, u, x, e);
    assert(launched_on(event_of(d, r, e), x));
}

/// The host buffer that a copy from the host reads at a byte of its slot, of the plan alone.
pub(super) proof fn lemma_copy_buffer<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: (int, int),
    x: DeviceId,
    e: EventRef,
    y: Addr,
) -> (c: BufferId)
    requires
        path_holds(p, d, r) && plan_facts(p, d),
        item_is(p, u, x, e) && from_host(work_at(p, u)),
        host_end(p, u).addrs().contains(y) && is_host(d.devices, y.device),
    ensures
        is_upload(d, r, e) && moves_host(d, r, e, c) && !event_writes_buffer(event_of(d, r, e), c)
            && event_touches(event_of(d, r, e), c),
        buffer_bytes(
            r.invocations[e.step as int].args,
            d.plans[r.invocations[e.step as int].plan as int].frame,
            c,
        ).contains(y),
{
    lemma_item_event(p, d, r, u, x, e);
    lemma_upload_slot(p, d, r, u, x, e);
    lemma_upload_reads(p, d, r, u, x, e, y)
}

/// The host buffer that a writer of a byte writes there.
pub(super) proof fn lemma_writer_buffer<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: (int, int),
    at: (DeviceId, EventRef),
    by: (EventRef, Mem, Addr),
) -> (b: BufferId)
    requires
        path_holds(p, d, r) && plan_facts(p, d),
        item_is(p, u, at.0, at.1),
        is_event(d, r, by.0) && by.0.step == at.1.step,
        is_host(d.devices, by.2.device) && stores_from(d, r, by.0, by.1).contains(by.2),
    ensures
        moves_host(d, r, by.0, b) && event_writes_buffer(event_of(d, r, by.0), b) && event_of(
            d,
            r,
            by.0,
        ).writes.len() > 0,
        buffer_bytes(
            r.invocations[by.0.step as int].args,
            d.plans[r.invocations[by.0.step as int].plan as int].frame,
            b,
        ).contains(by.2),
{
    lemma_item_fits(p, d, r, u, at.0, at.1);
    let b = lemma_stored_in(d, r, by.0, by.1, by.2);
    assert(event_of(d, r, by.0).writes.len() > 0) by {
        reveal(event_writes_buffer);
    }
    b
}

/// An item that stands after another of its record, though its event comes before the other's, is
/// not host code.
pub(super) proof fn lemma_later_item_is_no_host<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    a: ((int, int), DeviceId, EventRef),
    b: ((int, int), DeviceId, EventRef),
)
    requires
        path_holds(p, d, r),
        item_is(p, a.0, a.1, a.2) && item_is(p, b.0, b.1, b.2),
        a.0.0 == b.0.0 && a.0.1 <= b.0.1 && ref_lt(b.2, a.2),
    ensures
        !host_run(d, event_of(d, r, b.2)),
{
    lemma_later_item_is_device(p, d, r, a, b);
    lemma_item_fits(p, d, r, b.0, b.1, b.2);
    assert(is_device(d, b.1) && !is_host(d.devices, b.1));
}

/// The writer does not stand after the copy, as item `v.0` on device `v.1`: there it would run on a
/// GPU, and only host code writes a byte that a copy reads.
pub(super) proof fn lemma_writer_is_not_later<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: (int, int),
    at: (DeviceId, EventRef),
    by: (EventRef, Mem, Addr),
    v: (int, DeviceId),
)
    requires
        path_holds(p, d, r),
        plan_facts(p, d),
        item_is(p, u, at.0, at.1),
        from_host(work_at(p, u)),
        is_event(d, r, by.0) && by.0.step == at.1.step && ref_lt(by.0, at.1),
        is_host(d.devices, by.2.device),
        host_end(p, u).addrs().contains(by.2) && stores_from(d, r, by.0, by.1).contains(by.2),
        item_is(p, (u.0, v.0), v.1, by.0) && u.1 <= v.0,
    ensures
        false,
{
    let ((x, e), (e2, m, y)) = (at, by);
    lemma_later_item_is_no_host(p, d, r, (u, x, e), ((u.0, v.0), v.1, e2));
    assert(e.step == u.0 && is_event(d, r, e) && args_ok(
        d,
        r.invocations[e.step as int].plan,
        r.invocations[e.step as int].args,
    )) by {
        lemma_item_fits(p, d, r, u, x, e);
    }
    let b = lemma_writer_buffer(p, d, r, u, at, by);
    let c = lemma_copy_buffer(p, d, r, u, x, e, y);
    lemma_shared_by_host(d, r, (e, c), (e2, b), y);
}

/// **In its own record, an event that may write a byte that a copy from the host reads stands
/// before the copy in the list.** `by`: the writer, a memory, and the byte that it stores from
/// there. Only items of two GPUs stand out of order in the list (`events_in_order`), and an item of
/// another GPU writes no such byte (`lemma_shared_by_host`).
pub(super) proof fn lemma_writer_before<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: (int, int),
    at: (DeviceId, EventRef),
    by: (EventRef, Mem, Addr),
) -> (o: (int, DeviceId))
    requires
        path_holds(p, d, r),
        plan_facts(p, d),
        item_is(p, u, at.0, at.1),
        from_host(work_at(p, u)),
        is_event(d, r, by.0) && by.0.step == at.1.step && ref_lt(by.0, at.1),
        is_host(d.devices, by.2.device),
        host_end(p, u).addrs().contains(by.2) && stores_from(d, r, by.0, by.1).contains(by.2),
    ensures
        0 <= o.0 < u.1 && item_is(p, (u.0, o.0), o.1, by.0),
{
    let e2 = by.0;
    let b = lemma_writer_buffer(p, d, r, u, at, by);
    let (i, x2) = lemma_event_item(p, d, r, e2);
    assert(e2.step == u.0) by {
        lemma_item_fits(p, d, r, u, at.0, at.1);
    }
    if i >= u.1 {
        lemma_writer_is_not_later(p, d, r, u, at, by, (i, x2));
    }
    (i, x2)
}

/// **An event of a record before the last one that writes is on some log.**
pub(super) proof fn lemma_older_logged<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    e: EventRef,
) -> (o: (DeviceId, int))
    requires
        path_holds(p, d, r),
        plan_facts(p, d),
        is_event(d, r, e) && event_of(d, r, e).writes.len() > 0,
        e.step + 1 < p.lists.0.len(),
    ensures
        logged(r.logs, o.0, o.1, e),
{
    lemma_path(p, d, r);
    lemma_state(p, d);
    let q = e.step as int;
    let i = lemma_event_item(p, d, r, e).0;
    assert(p.lists.0[q].placed.len() == p.lists.0[q].ws.len()) by {
        reveal(listed);
        reveal(all_but_last_placed);
    }
    lemma_placed_logged(p, d, r, (q, i))
}

/// The item of a staged entry: a copy from the host that was placed, whose slot is the range that
/// it uses.
pub(super) proof fn lemma_staged_item<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    t: Touches,
    at: (DeviceId, int),
    e: EventRef,
) -> (u: (int, int))
    requires
        path_holds(p, d, r),
        touches_are((p.lists.0, p.lists.1), t),
        logged(r.logs, at.0, at.1, e) && staged_at(r, at.0, at.1),
    ensures
        item_is(p, u, at.0, e) && u.0 == e.step && u.1 < p.lists.0[u.0].placed.len() && from_host(
            work_at(p, u),
        ),
        t(e) == Some(Touch { range: host_end(p, u).addrs(), writes: false }),
{
    lemma_path(p, d, r);
    let o = lemma_logged_from(p, d, r, at.0, at.1, e);
    if o is None {
        let q = choose|q: int| #[trigger] read_is(p, q, at.0, e);
        lemma_host_unstaged(p, d, r, at, p.lists.1[q].j as int);
    }
    let u = o->Some_0;
    lemma_item_parts(p.sides, p.lists.0[u.0].k, p.lists.0[u.0].ws[u.1]);
    lemma_item_staged(p, d, r, u, at, e);
    lemma_item_use(p, d, r, t, u, at, e);
    u
}

/// `lemma_earlier`, for one upload `at.2` and one writer `e2` before it.
pub(super) proof fn lemma_writer_logged<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    t: Touches,
    at: (DeviceId, int, EventRef),
    e2: EventRef,
) -> (o: (DeviceId, int))
    requires
        path_holds(p, d, r),
        plan_facts(p, d),
        touches_are((p.lists.0, p.lists.1), t) && uses_on_host(d, t),
        logged(r.logs, at.0, at.1, at.2) && staged_at(r, at.0, at.1),
        is_event(d, r, e2) && ref_lt(e2, at.2),
        t(at.2) is Some && !event_write_bytes(d, r, e2).disjoint(t(at.2)->Some_0.range),
    ensures
        logged(r.logs, o.0, o.1, e2),
{
    let e = at.2;
    let m = r.invocations[e2.step as int].units[e2.unit as int].events[e2.local as int].m0;
    assert(event_write_bytes(d, r, e2) =~= stores_from(d, r, e2, m)) by {
        reveal(event_write_bytes);
    }
    let y = lemma_common(event_write_bytes(d, r, e2), t(e)->Some_0.range);
    assert(is_host(d.devices, y.device)) by {
        reveal(uses_on_host);
    }
    let u = lemma_staged_item(p, d, r, t, (at.0, at.1), e);
    if e2.step < e.step {
        lemma_planned_step(p, d, r, e2.step as int);
        let b = lemma_stored_in(d, r, e2, m, y);
        assert(event_of(d, r, e2).writes.len() > 0) by {
            reveal(event_writes_buffer);
        }
        lemma_older_logged(p, d, r, e2)
    } else {
        let i = lemma_writer_before(p, d, r, u, (at.0, e), (e2, m, y)).0;
        lemma_path(p, d, r);
        lemma_placed_logged(p, d, r, (u.0, i))
    }
}

/// The arguments of a listed record fit its plan.
pub(super) proof fn lemma_planned_step<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    q: int,
)
    requires
        path_holds(p, d, r),
        0 <= q < p.lists.0.len(),
    ensures
        args_ok(d, r.invocations[q].plan, r.invocations[q].args),
{
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_run_step(p, d, r, q);
    lemma_planned_at(d, r, p.sides, p.host, p.opened.0, p.lists, q);
    reveal(built);
}

/// No slot is written while an upload may still read it, of the path alone.
pub(crate) proof fn lemma_path_kept<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    t: Touches,
)
    requires
        path_holds(p, d, r),
        plan_facts(p, d),
        t == touch_of(p.lists),
        covered_always(d, r, t) && staged_reads(d, r, t),
    ensures
        slots_kept(d, r) && slot_cover(d, r, t),
{
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_slot_cover(d, r, t);
    lemma_touches_known(p, d);
    p.sides.lemma_logs_are_logs(r.logs);
    p.sides.lemma_logs_on_streams(r);
    lemma_earlier(p, d, r, t);
    lemma_slots_kept_from(d, r, t);
}

} // verus!
