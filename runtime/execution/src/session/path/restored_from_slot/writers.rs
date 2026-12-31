//! **What can write a host byte** in a run that the path can have, without any assumption about
//! what the devices did. A logged event that may store there is a copy into a slot, a readback or a
//! host unit of the list, and the byte is in the slot that its work names (`lemma_logged_writer`).
//! A launch and a copy to a GPU write no host byte, by the plan checks that verified startup kept
//! (`opened_ok`), and a host read writes nothing. Conversely, an event of a completely submitted
//! record is logged if it writes a host byte (`lemma_writer_logged`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use {
    crate::session::control::built::{built, built_item},
    crate::session::control::planned::{
        exits_of, item_copies, lemma_planned_at, record_planned, runs_subs, works_planned,
    },
    crate::session::homes::opened::host_row,
    crate::session::homes::{allocation_bytes, one_memory_apart},
    crate::session::opened_ok::{opened_ok, plan_ok},
    crate::session::path::groups::{
        host_entry, lemma_path, lemma_state, path_holds, path_state, slots_at_ranges,
    },
    crate::session::path::view::PathView,
    crate::session::producer::lemma_steps_shape,
    crate::session::rules::kept_waits::{entry_at, event_at},
    crate::session::rules::same_record::lemma_write_touched,
    crate::session::session_run::lemma_records_are,
    coral_runtime_runner::host_units::{host_units_ok, lemma_work_reads, HostWork},
    coral_runtime_runner::runner::plan_meet::{lemma_read_of_at, read_of},
    coral_runtime_runner::runner::record::between::lemma_runs_on,
    coral_runtime_runner::runner::record::kept::{
        lemma_logged_entry, lemma_logged_replay, lemma_submission_logged,
    },
    coral_runtime_runner::runner::record::last_use::{log_owner_of, uses},
    coral_runtime_runner::runner::record::last_use::fills_seen::lemma_owner_of_is,
    coral_runtime_runner::runner::record::listed::owners::lemma_listed_number,
    coral_runtime_runner::runner::record::listed::{
        lemma_listed_entries, lemma_listed_item, lemma_listed_logged, lemma_log_of_owners, listed,
    },
    coral_runtime_runner::runner::record::logged_all::{covers_parts, has_item_on_device},
    coral_runtime_runner::runner::record::reads_planned::{
        lemma_read_planned_terms, lemma_reads_planned_at, reads_planned,
    },
    coral_runtime_runner::runner::record::replayed::{lemma_replay_lists, lemma_replay_lists_on},
    coral_runtime_runner::runner::record::owner_order::lemma_owner_log,
    coral_runtime_runner::runner::record::{
        captures_of, entry_matches_event, lemma_item_parts, log_of, occurrence, owner_id, owner_in,
        run_of_record, Doing, LogOwner,
    },
    coral_runtime_runner::runner::sides::Sides,
    coral_plan_ir::data::DeploymentData,
    coral_plan_devices::copy::copies_ok,
    coral_plan_devices::copy::meets::plan::lemma_copy_planned,
    coral_plan_devices::copy::meets::run::lemma_copy_touches,
    coral_plan_devices::devices::lemma_plan_den,
    coral_plan_devices::host_reads::host_read_unit,
    coral_plan_verifier::verify::readout_facts,
    coral_runtime_plugin::plugin::backend::{frame_args, is_device, Backend, DevRange, HostKernel},
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::views_write_bytes,
    coral_spec::execution::memory::{Addr, BufferId, DeviceId},
    coral_spec::execution::run::host_static::{
        driver_copy, host_buffer_users, host_buffers_have_one_use, host_byte_in_buffer,
        host_bytes_in_buffers, host_run, names_host_buffer,
    },
    coral_spec::execution::run::*,
};
use coral_runtime_runner::runner::record::EventWork;
use vstd::prelude::*;

verus! {

/// The slot whose bytes work item `w` writes: for a host unit, a readback, or a copy into a host
/// cache slot. No other item writes one.
// verus-lint: allow(no-new-open-spec): one case a kind of item, read as stated by the two lemmas on restored_from_slot
pub(super) open spec fn written_slot(w: EventWork) -> Option<DevRange> {
    match w.work {
        Doing::Host { dst, .. } | Doing::Read { dst, .. } | Doing::Keep { dst, .. } => Some(dst),
        _ => None,
    }
}

/// Item `u` of the list was placed as entry `n` of row `x`, for occurrence `e`.
// verus-lint: allow(no-new-open-spec): five equations
pub(super) open spec fn placed_as<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    u: (int, int),
    x: DeviceId,
    n: int,
    e: EventRef,
) -> bool {
    let l = p.lists.0;
    &&& 0 <= u.0 < l.len() && 0 <= u.1 < l[u.0].placed.len() && u.1 < l[u.0].ws.len()
    &&& event_at(l, u) == e && entry_at(l, u) == n && owner_id(p.sides, log_owner_of(l, u)) == x
}

/// The bytes that an occurrence may store, computed from the write views of the plan's event.
pub(super) proof fn lemma_write_bytes(d: Deployment, r: Run, e: EventRef)
    ensures
        event_write_bytes(d, r, e) == views_write_bytes(
            r.invocations[e.step as int].units[e.unit as int].events[e.local as int].m0,
            r.invocations[e.step as int].args,
            event_of(d, r, e).writes,
        ),
{
    reveal(event_write_bytes);
    assert(event_write_bytes(d, r, e) =~= views_write_bytes(
        r.invocations[e.step as int].units[e.unit as int].events[e.local as int].m0,
        r.invocations[e.step as int].args,
        event_of(d, r, e).writes,
    ));
}

/// The plan checks that verified startup kept, for the path's own plan data.
pub(super) proof fn lemma_plan_checks<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
)
    requires
        path_state(p, d),
    ensures
        p.opened.1.raw.den() == d && readout_facts(p.opened.1.raw) && copies_ok(p.opened.1.raw),
        host_bytes_in_buffers(d) && host_buffers_have_one_use(d),
{
    lemma_state(p, d);
    reveal(opened_ok);
}

/// What the run has at record `q`: the listed plan and arguments, the work list built from the
/// plan, and as many events as the plan.
pub(super) proof fn lemma_record<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    q: int,
)
    requires
        path_holds(p, d, r),
        0 <= q < p.lists.0.len(),
    ensures
        q < r.invocations.len() && p.lists.0[q].k == q && r.invocations[q].plan == p.lists.2[q].plan
            && r.invocations[q].args == frame_args(p.lists.0[q].frame),
        r.invocations[q].plan < d.plans.len() && args_ok(
            d,
            r.invocations[q].plan,
            r.invocations[q].args,
        ) && invocation_shape_ok(d, r.invocations[q]),
        built::<B, K>(d, r, p.sides, p.host, q as nat, p.lists.0[q].ws),
        record_planned(d, p.sides, p.host, p.opened.0, q as nat, p.lists.2[q], p.lists.0[q].ws),
        forall|u: int|
            0 <= u < r.invocations[q].units.len() ==> (
            #[trigger] r.invocations[q].units[u]).events.len() == contract_of(
                d,
                r.invocations[q].plan,
                u,
            ).events.len(),
{
    let l = p.lists;
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_records_are(l.2, r);
    lemma_listed_number(p.host, p.sides, l, d);
    lemma_steps_shape(d, r);
    assert(l.0[q].k == q && l.2[q].args == frame_args(l.0[q].frame));
    assert(l.2[q].plan == r.invocations[q].plan && invocation_shape_ok(d, r.invocations[q]));
    assert(runs_subs(r, l.2)) by {
        reveal(runs_subs);
    }
    lemma_planned_at(d, r, p.sides, p.host, p.opened.0, l, q);
    assert(args_ok(d, r.invocations[q].plan, r.invocations[q].args)) by {
        reveal(built);
    }
    let l2 = (l.0, l.2);
    assert(record_planned(d, p.sides, p.host, p.opened.0, l2.0[q].k, l2.1[q], l2.0[q].ws)) by {
        reveal(works_planned);
    }
}

/// An item of a listed record is an event of the run, and has what the builder states of it.
pub(super) proof fn lemma_item<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: (int, int),
)
    requires
        path_holds(p, d, r),
        0 <= u.0 < p.lists.0.len() && 0 <= u.1 < p.lists.0[u.0].ws.len(),
    ensures
        ({
            let (e, w) = (event_at(p.lists.0, u), p.lists.0[u.0].ws[u.1]);
            &&& is_event(d, r, e) && e.step == u.0 && p.lists.0[u.0].k == u.0 && args_ok(
                d,
                r.invocations[u.0].plan,
                r.invocations[u.0].args,
            )
            &&& r.invocations[u.0].args == frame_args(p.lists.0[u.0].frame)
            &&& event_of(d, r, e) == contract_of(
                d,
                r.invocations[u.0].plan,
                w.unit as int,
            ).events[w.local as int]
            &&& built_item::<B, K>(d, r, p.sides, p.host, u.0 as nat, p.lists.0[u.0].ws, u.1)
            &&& item_copies(d, r.invocations[u.0].plan, w)
        }),
{
    let (y, w) = (p.lists.0[u.0], p.lists.0[u.0].ws[u.1]);
    lemma_record(p, d, r, u.0);
    lemma_item_parts(p.sides, y.k, w);
    assert(built_item::<B, K>(d, r, p.sides, p.host, u.0 as nat, y.ws, u.1)) by {
        reveal(built);
    }
    assert(item_copies(d, r.invocations[u.0].plan, w)) by {
        reveal(record_planned);
    }
    reveal(built_item);
    assert(r.invocations[u.0].units[w.unit as int].events.len() == contract_of(
        d,
        r.invocations[u.0].plan,
        w.unit as int,
    ).events.len());
}

/// **A host byte that an event may store lies in a host buffer that it writes**, and the event is
/// one run of host code or one driver copy.
proof fn lemma_host_buffer(d: Deployment, r: Run, e: EventRef, z: Addr) -> (b: BufferId)
    requires
        host_bytes_in_buffers(d) && host_buffers_have_one_use(d),
        is_event(d, r, e) && args_ok(
            d,
            r.invocations[e.step as int].plan,
            r.invocations[e.step as int].args,
        ),
        event_write_bytes(d, r, e).contains(z) && is_host(d.devices, z.device),
    ensures
        event_writes_buffer(event_of(d, r, e), b) && is_host(
            d.devices,
            buffer_device(d.plans[r.invocations[e.step as int].plan as int].frame, b),
        ),
        host_run(d, event_of(d, r, e)) || driver_copy(d, event_of(d, r, e)),
{
    let (q, args) = (r.invocations[e.step as int].plan, r.invocations[e.step as int].args);
    let (f, ev) = (d.plans[q as int].frame, event_of(d, r, e));
    let m = r.invocations[e.step as int].units[e.unit as int].events[e.local as int].m0;
    lemma_write_bytes(d, r, e);
    assert(host_byte_in_buffer(d, q, args, ev, m, z)) by {
        reveal(host_bytes_in_buffers);
        assert(plan_event(d, q, e.unit as int, e.local as int));
    }
    reveal(host_byte_in_buffer);
    let b = choose|b: BufferId|
        f.buffers.contains_key(b) && is_host(d.devices, buffer_device(f, b)) && event_accesses(
            ev,
            b,
        ) && #[trigger] buffer_bytes(args, f, b).contains(z) && (views_write_bytes(
            m,
            args,
            ev.writes,
        ).contains(z) ==> event_writes_buffer(ev, b));
    lemma_write_touched(ev, b);
    assert(names_host_buffer(d, q, e.unit as int, e.local as int, b)) by {
        reveal(names_host_buffer);
    }
    assert(host_buffer_users(d, q, b)) by {
        reveal(host_buffers_have_one_use);
    }
    reveal(host_buffer_users);
    b
}

/// **A launch writes no host byte**: host code runs on a host, and a driver copy is no
/// launch item.
proof fn lemma_launch_none<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: (int, int),
    z: Addr,
)
    requires
        path_holds(p, d, r),
        0 <= u.0 < p.lists.0.len() && 0 <= u.1 < p.lists.0[u.0].ws.len(),
        p.lists.0[u.0].ws[u.1].work is Launch,
        is_host(d.devices, z.device),
    ensures
        !event_write_bytes(d, r, event_at(p.lists.0, u)).contains(z),
{
    let (e, w) = (event_at(p.lists.0, u), p.lists.0[u.0].ws[u.1]);
    if event_write_bytes(d, r, e).contains(z) {
        lemma_path(p, d, r);
        lemma_plan_checks(p, d);
        lemma_item(p, d, r, u);
        lemma_host_buffer(d, r, e, z);
        lemma_state(p, d);
        lemma_listed_item(p.host, p.sides, p.lists, d, u.0, u.1);
        lemma_runs_on(p.sides, d);
        lemma_item_parts(p.sides, p.lists.0[u.0].k, w);
        let (ev, x) = (event_of(d, r, e), owner_id(p.sides, w.owner));
        assert(launched_on(ev, x)) by {
            reveal(built_item);
        }
        assert(is_device(d, x));
        assert(peer_is_host(d, ev.launches[0])) by {
            reveal(peer_is_host);
        }
        reveal(item_copies);
    }
}

/// **A copy to a GPU writes no host byte**: a copy writes one buffer, and this one's is on the GPU.
proof fn lemma_up_none<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: (int, int),
    z: Addr,
)
    requires
        path_holds(p, d, r),
        0 <= u.0 < p.lists.0.len() && 0 <= u.1 < p.lists.0[u.0].ws.len(),
        p.lists.0[u.0].ws[u.1].work is Upload || p.lists.0[u.0].ws[u.1].work is RestoreCopy,
        is_host(d.devices, z.device),
    ensures
        !event_write_bytes(d, r, event_at(p.lists.0, u)).contains(z),
{
    let e = event_at(p.lists.0, u);
    if event_write_bytes(d, r, e).contains(z) {
        let raw = p.opened.1.raw;
        lemma_path(p, d, r);
        lemma_plan_checks(p, d);
        lemma_item(p, d, r, u);
        let b = lemma_host_buffer(d, r, e, z);
        let (q, ev) = (r.invocations[u.0].plan as int, event_of(d, r, e));
        assert(is_upload(d, r, e)) by {
            reveal(built_item);
        }
        let c = lemma_card_buffer(d, r, e);
        assert(raw.den().plans[q] == raw.plans@[q].den());
        lemma_plan_den(raw.plans@[q]);
        assert(ev.launches[0].peer is Some) by {
            reveal(is_upload);
            reveal(peer_is_host);
        }
        let (kd, f, mv) = lemma_copy_planned(
            raw,
            q,
            e.unit as int,
            r.invocations[u.0].args,
            e.local as int,
        );
        lemma_copy_touches(kd, mv);
        assert(b == mv.destination && c == mv.destination);
    }
}

/// An upload, as the core defines it, writes some buffer that is not on a host.
pub(super) proof fn lemma_card_buffer(d: Deployment, r: Run, e: EventRef) -> (c: BufferId)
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

/// **An item whose entry is an `Op` writes exactly the slot that its work names**, if it writes a
/// host byte at all.
proof fn lemma_item_writes<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: (int, int),
    who: (SessionId, DeviceId, bool),
    s: Submission,
    z: Addr,
)
    requires
        path_holds(p, d, r),
        0 <= u.0 < p.lists.0.len() && 0 <= u.1 < p.lists.0[u.0].ws.len() && u.1
            < p.lists.0[u.0].held.len(),
        s is Op,
        entry_matches_event(
            p.host,
            (p.lists.0[u.0].k, p.lists.0[u.0].frame, p.lists.0[u.0].ws),
            u.1,
            who,
            s,
            p.lists.0[u.0].held[u.1],
            p.lists.0[u.0].left,
        ),
        event_write_bytes(d, r, event_at(p.lists.0, u)).contains(z) && is_host(d.devices, z.device),
    ensures
        written_slot(p.lists.0[u.0].ws[u.1]) matches Some(dst) && event_write_bytes(
            d,
            r,
            event_at(p.lists.0, u),
        ) == dst.addrs(),
{
    let (y, e, w) = (p.lists.0[u.0], event_at(p.lists.0, u), p.lists.0[u.0].ws[u.1]);
    let m = r.invocations[u.0].units[e.unit as int].events[e.local as int].m0;
    lemma_item(p, d, r, u);
    lemma_write_bytes(d, r, e);
    match w.work {
        Doing::Launch(_) => lemma_launch_none(p, d, r, u, z),
        Doing::Upload { .. } | Doing::RestoreCopy { .. } => lemma_up_none(p, d, r, u, z),
        Doing::Read { .. } | Doing::Keep { .. } => {
            reveal(built_item);
        },
        Doing::Host { unit, from, dst, .. } => {
            lemma_item_parts(p.sides, y.k, w);
            reveal(built_item);
            reveal(entry_matches_event);
            p.host.0.lemma_sent(p.host.1[unit as int], frame_args(y.frame), from.range(), dst, m);
        },
    }
}

/// The log row whose log the run has for device `x`.
proof fn lemma_row_at<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    logs: IMap<DeviceId, SubmitLog>,
    x: DeviceId,
) -> (owner: LogOwner)
    requires
        p.sides.inv() && p.sides.logs_are(logs),
        logs.contains_key(x),
    ensures
        owner_in(p.sides, owner) && owner_id(p.sides, owner) == x && log_of(p.sides, owner)
            == logs[x],
        owner matches LogOwner::Host(j) ==> j < p.sides.hosts().len()
            && p.sides.hosts()[j as int].host() == x,
{
    let s = p.sides;
    reveal(Sides::logs_are);
    lemma_log_of_owners(s);
    s.lemma_owners_fit();
    let (ds, hs) = (s.devices(), s.hosts());
    if exists|i: int| 0 <= i < ds.len() && #[trigger] ds[i].view().device == x {
        let i = choose|i: int| 0 <= i < ds.len() && #[trigger] ds[i].view().device == x;
        assert(owner_in(s, LogOwner::Device(i as usize)));
        LogOwner::Device(i as usize)
    } else {
        let j = choose|j: int| 0 <= j < hs.len() && #[trigger] hs[j].host() == x;
        assert(owner_in(s, LogOwner::Host(j as usize)));
        LogOwner::Host(j as usize)
    }
}

/// A listed host read stores nothing.
proof fn lemma_read_none<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    q: int,
    z: Addr,
)
    requires
        path_holds(p, d, r),
        0 <= q < p.lists.1.len(),
    ensures
        !event_write_bytes(d, r, p.lists.1[q].at).contains(z),
{
    let y = p.lists.1[q];
    lemma_path(p, d, r);
    lemma_state(p, d);
    assert(reads_planned(d, p.sides, p.lists.2, p.lists.1)) by {
        reveal(listed);
    }
    lemma_reads_planned_at(d, p.sides, p.lists.2, p.lists.1, q);
    lemma_read_planned_terms(d, p.sides, p.lists.2, y);
    lemma_listed_number(p.host, p.sides, p.lists, d);
    lemma_record(p, d, r, y.at.step as int);
    assert(event_of(d, r, y.at).writes.len() == 0);
    reveal(event_write_bytes);
}

/// **A logged event that may store a host byte is a placed item of the list, and the byte is in the
/// slot that it writes**: that of a host unit, a readback or a copy into a host cache slot.
pub(super) proof fn lemma_logged_writer<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int, EventRef),
    z: Addr,
) -> (u: (int, int))
    requires
        path_holds(p, d, r),
        logged(r.logs, at.0, at.1, at.2),
        event_write_bytes(d, r, at.2).contains(z) && is_host(d.devices, z.device),
    ensures
        placed_as(p, u, at.0, at.1, at.2),
        written_slot(p.lists.0[u.0].ws[u.1]) matches Some(dst) && dst.addrs().contains(z),
{
    let (x, n, e) = at;
    let (s, l) = (p.sides, p.lists);
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_listed_entries(p.host, s, l, d);
    let owner = lemma_row_at(p, r.logs, x);
    let ent = r.logs[x][n];
    reveal(entry_has);
    if ent is Replay {
        // A replay contains only launches.
        let (q, i) = lemma_logged_replay(p.host, s, l.0, l.1, owner, n);
        let y = l.0[q];
        let rec = (y.k, y.frame, y.ws);
        let (first, run) = lemma_replay_lists(rec, i, x, ent, captures_of(s, owner), y.held);
        let j = choose|j: int|
            0 <= j < ent->Replay_launches.len() && (#[trigger] ent->Replay_launches[j]).0 == e;
        let i2 = lemma_replay_lists_on(rec, first, run, x, ent, j);
        assert(0 <= i2 < y.ws.len() && y.ws[i2].work is Launch) by {
            reveal(run_of_record);
            assert(run[i2 - first].ix == run[i2 - first].ix);
        }
        lemma_launch_none(p, d, r, (q, i2), z);
        return (q, i2);
    }
    lemma_logged_entry(p.host, s, l.0, l.1, owner, n);
    if exists|q: int, i: int|
        #![trigger l.0[q].placed[i]]
        0 <= q < l.0.len() && 0 <= i < l.0[q].placed.len() && i < l.0[q].held.len() && i
            < l.0[q].ws.len() && l.0[q].placed[i] == (owner, n as nat) && l.0[q].ws[i].owner
            == owner && entry_matches_event(
            p.host,
            (l.0[q].k, l.0[q].frame, l.0[q].ws),
            i,
            (s.sid(), x, s.uses_copy_stream()),
            ent,
            l.0[q].held[i],
            l.0[q].left,
        ) {
        let (q, i) = choose|q: int, i: int|
            #![trigger l.0[q].placed[i]]
            0 <= q < l.0.len() && 0 <= i < l.0[q].placed.len() && i < l.0[q].held.len() && i
                < l.0[q].ws.len() && l.0[q].placed[i] == (owner, n as nat) && l.0[q].ws[i].owner
                == owner && entry_matches_event(
                p.host,
                (l.0[q].k, l.0[q].frame, l.0[q].ws),
                i,
                (s.sid(), x, s.uses_copy_stream()),
                ent,
                l.0[q].held[i],
                l.0[q].left,
            );
        assert(event_at(l.0, (q, i)) == e) by {
            reveal(entry_matches_event);
        }
        lemma_item_writes(p, d, r, (q, i), (s.sid(), x, s.uses_copy_stream()), ent, z);
        lemma_owner_of_is(l.0, (q, i));
        (q, i)
    } else {
        let q = choose|q: int|
            #![trigger l.1[q]]
            0 <= q < l.1.len() && owner == LogOwner::Host(l.1[q].j) && ent is Op && ent->Op_at
                == l.1[q].at;
        lemma_read_none(p, d, r, q, z);
        arbitrary()
    }
}

/// A unit that verified startup listed as the read of an exit fact writes nothing.
proof fn lemma_exit_none<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    q: int,
    u: int,
)
    requires
        path_state(p, d),
        0 <= q < d.plans.len(),
        read_of(exits_of(p.opened.0)(q), u),
    ensures
        contract_of(d, q as nat, u).events.len() == 1 && contract_of(
            d,
            q as nat,
            u,
        ).events[0].writes.len() == 0,
{
    lemma_state(p, d);
    lemma_plan_checks(p, d);
    reveal(opened_ok);
    let po = p.opened.0.spec_plans()[q];
    assert(p.opened.1.raw.den().plans.len() == p.opened.1.raw.plans@.len());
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

/// **An event that may store a host byte is logged if its record was submitted completely.**
pub(super) proof fn lemma_writer_logged<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    e: EventRef,
    z: Addr,
) -> (at: (DeviceId, int))
    requires
        path_holds(p, d, r),
        is_event(d, r, e) && event_write_bytes(d, r, e).contains(z) && is_host(d.devices, z.device),
        e.step < p.lists.0.len() && p.lists.0[e.step as int].placed.len()
            == p.lists.0[e.step as int].ws.len(),
    ensures
        logged(r.logs, at.0, at.1, e),
{
    let (q, l) = (e.step as int, p.lists);
    lemma_path(p, d, r);
    lemma_plan_checks(p, d);
    lemma_record(p, d, r, q);
    let _ = lemma_host_buffer(d, r, e, z);
    let (y, plan, ev) = (l.0[q], r.invocations[q].plan, event_of(d, r, e));
    let xs = exits_of(p.opened.0)(plan as int);
    if read_of(xs, e.unit as int) {
        lemma_exit_none(p, d, plan as int, e.unit as int);
        reveal(event_write_bytes);
    }
    let x = ev.launches[0].device;
    assert(launched_on(contract_of(d, plan, e.unit as int).events[e.local as int], x));
    assert(has_item_on_device(p.sides, y.ws, e.unit as int, e.local as int, x)) by {
        reveal(record_planned);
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
    lemma_state(p, d);
    lemma_listed_logged(p.host, p.sides, l, d);
    lemma_submission_logged(p.sides, l.0, q, i);
    lemma_owner_log(p.sides, y.ws[i].owner, r.logs);
    (x, y.placed[i].1 as int)
}

/// The home of a used slot: a whole home made at startup, on a host.
pub(super) proof fn lemma_slot_home<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    at: ISet<Addr>,
    u: (int, int),
) -> (l: int)
    requires
        path_state(p, d),
        uses(p.lists.0, at, u) && 0 <= u.0 < p.lists.0.len(),
    ensures
        0 <= l < p.homes.at_open().len() && at == allocation_bytes(p.homes.at_open()[l]) && is_host(
            d.devices,
            DeviceId(p.homes.at_open()[l].device as nat),
        ),
{
    let (raw, made, recs) = (p.opened.1.raw, p.homes.at_open(), p.lists.0);
    lemma_plan_checks(p, d);
    lemma_state(p, d);
    reveal(slots_at_ranges);
    assert(uses(recs, at, u));
    let l = choose|l: int| #[trigger] host_entry(raw, made, l) && at == allocation_bytes(made[l]);
    assert(host_row(raw, made[l].device));
    assert(raw.den().devices[made[l].device as int] == raw.devices@[made[l].device as int].den())
        by {
        reveal(DeploymentData::den);
    }
    l
}

/// Every byte of a used slot is in the host's memory.
pub(super) proof fn lemma_slot_on_host<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    at: ISet<Addr>,
    u: (int, int),
    z: Addr,
)
    requires
        path_state(p, d),
        uses(p.lists.0, at, u) && 0 <= u.0 < p.lists.0.len() && at.contains(z),
    ensures
        is_host(d.devices, z.device),
{
    let made = p.homes.at_open();
    let l = lemma_slot_home(p, d, at, u);
    assert(allocation_bytes(made[l]).contains(z));
    assert(z.device == DeviceId(made[l].device as nat));
}

/// **Two uses that share a byte use the same slot**, whose bytes are in the host's memory: each
/// slot is one whole home made at startup, and no two of these share a byte.
pub(super) proof fn lemma_one_slot<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    a: (ISet<Addr>, (int, int)),
    b: (ISet<Addr>, (int, int)),
)
    requires
        path_holds(p, d, r),
        uses(p.lists.0, a.0, a.1) && 0 <= a.1.0 < p.lists.0.len(),
        uses(p.lists.0, b.0, b.1) && 0 <= b.1.0 < p.lists.0.len(),
    ensures
        forall|z: Addr| #[trigger] a.0.contains(z) ==> is_host(d.devices, z.device),
        !a.0.disjoint(b.0) ==> a.0 == b.0,
{
    let (raw, made) = (p.opened.1.raw, p.homes.at_open());
    lemma_path(p, d, r);
    lemma_plan_checks(p, d);
    lemma_state(p, d);
    lemma_record(p, d, r, a.1.0);
    let i = lemma_slot_home(p, d, a.0, a.1);
    let j = lemma_slot_home(p, d, b.0, b.1);
    assert(raw.den().plans.len() == raw.plans@.len());
    p.homes.lemma_fits(raw, r.invocations[a.1.0].plan as int);
    reveal(one_memory_apart);
    if i < j {
        assert(made[i].first + made[i].size <= made[j].first || made[j].first + made[j].size
            <= made[i].first);
    } else if j < i {
        assert(made[j].first + made[j].size <= made[i].first || made[i].first + made[i].size
            <= made[j].first);
    }
}

} // verus!
