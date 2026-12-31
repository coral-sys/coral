//! What one logged event is of its record: which item of the plan it ran, what it copies, and the
//! home of every byte that it stores.
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::built::{built, built_item, copy_right, to_host};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::planned::{
    item_copies, lemma_planned_at, record_planned, runs_subs, works_planned,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::homes::{
    allocation_bytes, allocation_fits_range, allocation_ranges_ok, buffer_placed, lemma_in_home,
    lemma_placed_named, placed,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_writes::{SessionPlaces, records_placed};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::kept_args::memory_of;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_path, lemma_state};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::restored_from_slot::lemma_home_entry;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::lemma_steps_shape;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::rules::host_homes::{buffer_allocation, touches_listed};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::lemma_records_are;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::entries::lemma_launches_on_range;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::buffers::{Touch, Touches};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{
    Doing, LogOwner, captures_of, entry_matches_event, lemma_item_parts, log_of, owner_id,
    owner_in, run_of_record,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::kept::{lemma_logged_entry, lemma_logged_replay};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::last_use::pairs::{item_touch, sent_item, touches_are};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::{
    lemma_listed_entries, lemma_listed_item, lemma_log_of_owners, listed,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::one_owner::item_single;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::lemma_listed_number;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::reads_planned::{
    lemma_read_planned_terms, lemma_reads_planned_at, reads_planned,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::replayed::{lemma_replay_lists, lemma_replay_lists_on};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::sides::Sides;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{ContractData, DeploymentData};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::copy_form;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::meets::CopyMove;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::meets::named::lemma_unit_writes_named;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::meets::plan::lemma_copy_planned;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::meets::run::lemma_copy_touches;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::devices::lemma_plan_den;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{DevRange, copy_sent, frame_args, packs};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::ptr_word;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{Launch, views_write_bytes};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Addr, Args, BufferId, DeviceId, Mem};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::{host_byte_in_buffer, host_bytes_in_buffers};
#[cfg(verus_keep_ghost)]
use super::{
    card_end, entry_is, host_end, item_event, item_is, moves_host, plan_facts, read_is, work_at,
};
#[cfg(verus_keep_ghost)]
use super::super::launches::from_host;
#[cfg(verus_keep_ghost)]
use super::super::super::*;
#[cfg(verus_keep_ghost)]
use super::super::super::clauses::*;
use vstd::prelude::*;

verus! {

/// **An item is a copy from the host or to it exactly when its event is one copy** that a GPU
/// launches with a host at the other end.
pub(super) proof fn lemma_item_copy<B: Backend, K: HostKernel<B>>(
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
        item_event(p, d, r, u, x, e),
    ensures
        ({
            let ls = event_of(d, r, e).launches;
            (from_host(work_at(p, u)) || to_host(work_at(p, u))) == (ls.len() == 1 && !is_host(
                d.devices,
                ls[0].device,
            ) && peer_is_host(d, ls[0]))
        }),
{
    let y = p.lists.0[u.0];
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_run_step(p, d, r, u.0);
    lemma_item_parts(p.sides, y.k, y.ws[u.1]);
    assert(item_copies(d, p.lists.2[u.0].plan, y.ws[u.1])) by {
        reveal(works_planned);
        let l = (p.lists.0, p.lists.2);
        assert(record_planned(d, p.sides, p.host, p.opened.0, l.0[u.0].k, l.1[u.0], l.0[u.0].ws));
        reveal(record_planned);
    }
    reveal(item_copies);
}

/// A host unit stands in the log of a host, and every other listed item in the log of a GPU.
pub(super) proof fn lemma_item_row<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    u: (int, int),
)
    requires
        path_state(p, d),
        0 <= u.0 < p.lists.0.len(),
        0 <= u.1 < p.lists.0[u.0].ws.len(),
    ensures
        match work_at(p, u) {
            Doing::Host { .. } => p.lists.0[u.0].ws[u.1].owner matches LogOwner::Host(j) && j
                < p.sides.hosts().len(),
            _ => p.lists.0[u.0].ws[u.1].owner matches LogOwner::Device(x) && x
                < p.sides.devices().len(),
        },
{
    lemma_state(p, d);
    lemma_listed_item(p.host, p.sides, p.lists, d, u.0, u.1);
}

/// An upload comes after its fill, a host unit.
pub(super) proof fn lemma_after_fill<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    u: (int, int),
)
    requires
        path_state(p, d),
        0 <= u.0 < p.lists.0.len(),
        0 <= u.1 < p.lists.0[u.0].ws.len(),
    ensures
        work_at(p, u) matches Doing::Upload { fill, .. } ==> fill < u.1
            && p.lists.0[u.0].ws[fill as int].work is Host,
{
    lemma_state(p, d);
    lemma_listed_item(p.host, p.sides, p.lists, d, u.0, u.1);
}

// ---------------------------------------------------------------- What a logged entry is
/// The owner whose log the run has at `x`.
pub(super) proof fn lemma_row_at<B: Backend>(
    s: Sides<B>,
    logs: IMap<DeviceId, SubmitLog>,
    x: DeviceId,
) -> (owner: LogOwner)
    requires
        s.inv(),
        s.logs_are(logs),
        logs.contains_key(x),
    ensures
        owner_in(s, owner) && owner_id(s, owner) == x && log_of(s, owner) == logs[x],
        owner matches LogOwner::Host(j) ==> j < s.hosts().len() && s.hosts()[j as int].host() == x,
{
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

/// **A logged occurrence is an item of the list or a host read.** `None`: a host read.
pub(in crate::execution_state::proved) proof fn lemma_logged_from<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    x: DeviceId,
    n: int,
    e: EventRef,
) -> (o: Option<(int, int)>)
    requires
        path_state(p, d),
        p.sides.logs_are(r.logs),
        logged(r.logs, x, n, e),
    ensures
        o matches Some(u) ==> item_is(p, u, x, e) && entry_is(p, r, u, x, n),
        o is None ==> exists|q: int| #[trigger] read_is(p, q, x, e),
{
    lemma_state(p, d);
    let (s, l) = (p.sides, p.lists);
    lemma_listed_entries(p.host, s, l, d);
    lemma_listed_number(p.host, s, l, d);
    let owner = lemma_row_at(s, r.logs, x);
    let ent = r.logs[x][n];
    reveal(entry_has);
    if ent is Replay {
        let (q, i) = lemma_logged_replay(p.host, s, l.0, l.1, owner, n);
        let y = l.0[q];
        let rec = (y.k, y.frame, y.ws);
        let (first, run) = lemma_replay_lists(rec, i, x, ent, captures_of(s, owner), y.held);
        let j = choose|j: int|
            0 <= j < ent->Replay_launches.len() && (#[trigger] ent->Replay_launches[j]).0 == e;
        let i2 = lemma_replay_lists_on(rec, first, run, x, ent, j);
        reveal(run_of_record);
        assert(run[i2 - first].ix == run[i2 - first].ix && run[i - first].ix == run[i - first].ix);
        assert(y.ws[first + (i2 - first)].owner == y.ws[first].owner && y.ws[first + (i
            - first)].owner == y.ws[first].owner);
        Some((q, i2))
    } else {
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
            reveal(entry_matches_event);
            Some((q, i))
        } else {
            assert(ent is Op);
            let q = choose|q: int|
                #![trigger l.1[q]]
                0 <= q < l.1.len() && owner == LogOwner::Host(l.1[q].j) && ent->Op_at == l.1[q].at;
            assert(read_is(p, q, x, e));
            None
        }
    }
}

/// What the run has at record `k`: the listed plan and arguments, and the units and events of the
/// plan.
pub(super) proof fn lemma_run_step<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    k: int,
)
    requires
        path_holds(p, d, r),
        0 <= k < p.lists.0.len(),
    ensures
        runs_subs(r, p.lists.2),
        k < r.invocations.len() && p.lists.0[k].k == k && r.invocations[k].plan == p.lists.2[k].plan
            && r.invocations[k].args == p.lists.2[k].args,
        r.invocations[k].args == frame_args(p.lists.0[k].frame),
        r.invocations[k].plan < d.plans.len() && r.invocations[k].units.len()
            == d.plans[r.invocations[k].plan as int].units.len(),
        forall|u: int|
            0 <= u < r.invocations[k].units.len() ==> (
            #[trigger] r.invocations[k].units[u]).events.len() == contract_of(
                d,
                r.invocations[k].plan,
                u,
            ).events.len(),
{
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_records_are(p.lists.2, r);
    lemma_listed_number(p.host, p.sides, p.lists, d);
    lemma_steps_shape(d, r);
    assert(invocation_shape_ok(d, r.invocations[k]));
    assert(runs_subs(r, p.lists.2)) by {
        reveal(runs_subs);
    }
    assert(p.lists.0[k].k == k && p.lists.2[k].args == frame_args(p.lists.0[k].frame));
    assert(p.lists.2[k].plan == r.invocations[k].plan);
}

/// **An item of the list is an event of the run.**
pub(in crate::execution_state::proved) proof fn lemma_item_event<B: Backend, K: HostKernel<B>>(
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
        item_event(p, d, r, u, x, e),
{
    let (q, i) = u;
    let y = p.lists.0[q];
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_run_step(p, d, r, q);
    lemma_planned_at(d, r, p.sides, p.host, p.opened.0, p.lists, q);
    lemma_item_parts(p.sides, y.k, y.ws[i]);
    assert(built_item::<B, K>(d, r, p.sides, p.host, q as nat, y.ws, i) && args_ok(
        d,
        r.invocations[q].plan,
        r.invocations[q].args,
    )) by {
        reveal(built);
    }
    assert(item_single(d, p.lists.2[q].plan, y.ws[i], x)) by {
        reveal(works_planned);
        let l = (p.lists.0, p.lists.2);
        assert(record_planned(d, p.sides, p.host, p.opened.0, l.0[q].k, l.1[q], l.0[q].ws));
        reveal(record_planned);
    }
    reveal(built_item);
    assert(launched_on(event_of(d, r, e), x));
    assert(r.invocations[q].units[e.unit as int].events.len() == contract_of(
        d,
        r.invocations[q].plan,
        e.unit as int,
    ).events.len());
}

/// **A host read of the list is an event of the run**, of one launch on its host. It writes
/// nothing.
pub(in crate::execution_state::proved) proof fn lemma_read_event<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    q: int,
    x: DeviceId,
    e: EventRef,
)
    requires
        path_holds(p, d, r),
        read_is(p, q, x, e),
    ensures
        is_event(d, r, e) && args_ok(
            d,
            r.invocations[e.step as int].plan,
            r.invocations[e.step as int].args,
        ),
        event_of(d, r, e).launches.len() == 1 && event_of(d, r, e).writes.len() == 0 && !is_upload(
            d,
            r,
            e,
        ),
        forall|y: DeviceId| #[trigger] parts(d, r, e).contains(y) <==> y == x,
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
    lemma_run_step(p, d, r, e.step as int);
    lemma_planned_at(d, r, p.sides, p.host, p.opened.0, p.lists, e.step as int);
    reveal(built);
    let ev = event_of(d, r, e);
    assert forall|z: DeviceId| #[trigger] parts(d, r, e).contains(z) <==> z == x by {
        assert(parts(d, r, e).contains(z) == launched_on(ev, z));
    }
    assert(!is_upload(d, r, e)) by {
        reveal(is_upload);
        assert(is_host(d.devices, p.sides.hosts()[y.j as int].host()));
    }
    assert(r.invocations[e.step as int].units[e.unit as int].events.len() == contract_of(
        d,
        r.invocations[e.step as int].plan,
        e.unit as int,
    ).events.len());
}

// ---------------------------------------------------------------- What a buffer's bytes are
/// **A host byte that an event may store lies in a host buffer that it writes**, whatever memory it
/// starts from.
pub(super) proof fn lemma_stored_in(d: Deployment, r: Run, e: EventRef, m: Mem, a: Addr) -> (b:
    BufferId)
    requires
        host_bytes_in_buffers(d),
        is_event(d, r, e),
        args_ok(d, r.invocations[e.step as int].plan, r.invocations[e.step as int].args),
        stores_from(d, r, e, m).contains(a),
        is_host(d.devices, a.device),
    ensures
        moves_host(d, r, e, b) && event_writes_buffer(event_of(d, r, e), b),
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
    choose|b: BufferId|
        f.buffers.contains_key(b) && is_host(d.devices, buffer_device(f, b)) && event_accesses(
            ev,
            b,
        ) && #[trigger] buffer_bytes(args, f, b).contains(a) && (views_write_bytes(
            m,
            args,
            ev.writes,
        ).contains(a) ==> event_writes_buffer(ev, b))
}

/// A byte of a buffer that record `k`'s plan has lies in the home that the record gives it.
pub(super) proof fn lemma_byte_home(
    d: Deployment,
    r: Run,
    places: SessionPlaces,
    k: int,
    b: BufferId,
    a: Addr,
)
    requires
        records_placed(d, r, places),
        0 <= k < r.invocations.len(),
        buffer_bytes(
            r.invocations[k].args,
            d.plans[r.invocations[k].plan as int].frame,
            b,
        ).contains(a),
    ensures
        allocation_bytes(buffer_allocation(r, places, k, b)).contains(a),
        ({
            let fd = places.frames[r.invocations[k].plan as int];
            &&& b.0 < fd.buffers@.len() && fd.buffers@[b.0 as int].alloc < (
            places.allocation_homes)(r.invocations[k].plan as int).len()
            &&& (places.allocation_homes)(
                r.invocations[k].plan as int,
            )[fd.buffers@[b.0 as int].alloc as int] < (places.invocation_homes)(k).len()
        }),
{
    let q = r.invocations[k].plan as int;
    let args = r.invocations[k].args;
    reveal(records_placed);
    let fd = places.frames[q];
    assert(fd.den() == d.plans[q].frame);
    assert(args.base.contains_key(b));
    lemma_placed_named(fd, (places.invocation_homes)(k), (places.allocation_homes)(q), args, b);
    let bi = b.0 as int;
    assert(BufferId(bi as nat) == b);
    lemma_in_home(fd, (places.invocation_homes)(k), (places.allocation_homes)(q), args, bi);
    reveal(placed);
    assert(buffer_placed(fd, (places.invocation_homes)(k), (places.allocation_homes)(q), args, bi));
    reveal(buffer_placed);
    reveal(allocation_ranges_ok);
    assert(allocation_fits_range(
        fd,
        (places.invocation_homes)(k),
        (places.allocation_homes)(q),
        fd.buffers@[bi].alloc as int,
    ));
}

/// Record `k`'s plan is one of the plan data's.
pub(super) proof fn lemma_plans_some<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    k: int,
)
    requires
        path_holds(p, d, r),
        0 <= k < r.invocations.len(),
    ensures
        0 <= r.invocations[k].plan < p.opened.1.raw.plans@.len(),
{
    lemma_path(p, d, r);
    reveal(records_placed);
    lemma_state(p, d);
    reveal(memory_of);
    assert(r.invocations[k] == r.invocations[k]);
}

/// **The home of a buffer that has a byte in the used range `at` is that range.** `kb`: the record
/// and its plan's buffer.
pub(super) proof fn lemma_range_home<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    t: Touches,
    e: EventRef,
    kb: (int, BufferId),
    a: Addr,
)
    requires
        path_holds(p, d, r),
        touches_listed(t, p.homes.at_open()),
        t(e) is Some,
        t(e)->Some_0.range.contains(a),
        0 <= kb.0 < r.invocations.len(),
        buffer_bytes(
            r.invocations[kb.0].args,
            d.plans[r.invocations[kb.0].plan as int].frame,
            kb.1,
        ).contains(a),
    ensures
        t(e)->Some_0.range == allocation_bytes(buffer_allocation(r, p.placed, kb.0, kb.1)),
{
    let (k, b) = kb;
    lemma_path(p, d, r);
    lemma_byte_home(d, r, p.placed, k, b, a);
    let made = p.homes.at_open();
    let l = choose|l: int|
        0 <= l < made.len() && t(e)->Some_0.range == allocation_bytes(#[trigger] made[l]);
    assert(0 <= l < made.len() && t(e)->Some_0.range == allocation_bytes(made[l])) by {
        reveal(touches_listed);
    }
    let q = r.invocations[k].plan as int;
    let i = (p.placed.allocation_homes)(
        q,
    )[p.placed.frames[q].buffers@[b.0 as int].alloc as int] as int;
    lemma_home_entry(p, d, r, (k, i), l, a);
}

// ---------------------------------------------------------------- What each kind of item stores
/// The use of a logged item is what its work does with a slot or an outbox: a copy from the host
/// reads its range, every other item but a launch writes it.
pub(super) proof fn lemma_item_use<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    t: Touches,
    u: (int, int),
    at: (DeviceId, int),
    e: EventRef,
)
    requires
        path_state(p, d),
        touches_are((p.lists.0, p.lists.1), t),
        item_is(p, u, at.0, e),
        entry_is(p, r, u, at.0, at.1),
        r.logs[at.0][at.1] is Op,
    ensures
        work_at(p, u) is Launch ==> t(e) is None,
        !(work_at(p, u) is Launch) ==> t(e) == Some(
            Touch { range: host_end(p, u).addrs(), writes: !from_host(work_at(p, u)) },
        ),
{
    lemma_after_fill(p, d, u);
    reveal(touches_are);
    assert(sent_item(p.lists.0, u.0, u.1, e));
    reveal(item_touch);
}

/// The words of a copy's one call: its two first bytes, and its length.
pub(crate) proof fn lemma_copy_words<B: Backend>(
    ls: Seq<Launch>,
    x: DeviceId,
    args: Args,
    from: DevRange,
    to: DevRange,
    m: Mem,
)
    requires
        copy_right::<B>(ls, x, args, from, to),
        ls.len() == 1,
    ensures
        received(ls[0], args, m).len() == 3,
        received(ls[0], args, m)[0] == SlotWord::Ptr(Some(from.addr())),
        received(ls[0], args, m)[1] == SlotWord::Ptr(Some(to.addr())),
        received(ls[0], args, m)[2] == SlotWord::Scalar(Some(from.len() as int), 8),
{
    let s = copy_sent(B::copy_code(), seq![(from, to)]);
    assert(packs(ls, x, args, m, seq![s]));
    lemma_launches_on_range(ls, x);
    reveal(packs);
    assert(seq![s][0] == s);
    assert(launches_on(ls, x)[0] == 0);
    reveal(copy_sent);
    let rs = seq![(from, to)];
    assert(rs[0] == (from, to));
    assert(0int % 3 == 0 && 1int % 3 == 1 && 2int % 3 == 2 && 0int / 3 == 0 && 1int / 3 == 0 && 2int
        / 3 == 0);
    assert(s.words[0] == ptr_word(from.addr()) && s.words[1] == ptr_word(to.addr()));
}

/// **A host unit writes its slot, in one buffer**, at every memory.
pub(super) proof fn lemma_fill_stores<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: (int, int),
    at: (DeviceId, int),
    e: EventRef,
    m: Mem,
)
    requires
        item_event(p, d, r, u, at.0, e),
        item_is(p, u, at.0, e),
        entry_is(p, r, u, at.0, at.1),
        r.logs[at.0][at.1] is Op,
        work_at(p, u) is Host,
    ensures
        stores_from(d, r, e, m) == work_at(p, u)->Host_dst.addrs(),
        forall|b: BufferId, b2: BufferId| #[trigger]
            event_writes_buffer(event_of(d, r, e), b) && #[trigger] event_writes_buffer(
                event_of(d, r, e),
                b2,
            ) ==> b == b2,
        !is_upload(d, r, e),
{
    let y = p.lists.0[u.0];
    lemma_item_parts(p.sides, y.k, y.ws[u.1]);
    reveal(built_item);
    reveal(entry_matches_event);
    if let Doing::Host { unit, from, dst, .. } = y.ws[u.1].work {
        p.host.0.lemma_sent(p.host.1[unit as int], frame_args(y.frame), from.range(), dst, m);
    }
}

/// **A copy from the host or to it is one copy**, of the form that the plan's copy check has
/// (`copy_form`): one event of one launch, which touches the move's two buffers and writes the
/// second.
pub(super) proof fn lemma_copy_event<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: (int, int),
    x: DeviceId,
    e: EventRef,
) -> (c: (ContractData, CopyMove))
    requires
        path_holds(p, d, r),
        plan_facts(p, d),
        item_is(p, u, x, e),
        item_event(p, d, r, u, x, e),
        from_host(work_at(p, u)) || to_host(work_at(p, u)),
    ensures
        copy_form(c.0),
        contract_of(d, r.invocations[e.step as int].plan, e.unit as int) == c.0.den(),
        c.0.den().events.len() == 1 && e.local == 0 && event_of(d, r, e) == c.0.den().events[0],
        event_of(d, r, e).launches.len() == 1 && event_of(d, r, e).launches[0].peer is Some,
        r.invocations[e.step as int].plan < p.opened.1.raw.plans@.len(),
        e.unit < p.opened.1.raw.plans@[r.invocations[e.step as int].plan as int].units@.len(),
        forall|b: BufferId| #[trigger]
            event_touches(event_of(d, r, e), b) ==> b == c.1.source || b == c.1.destination,
        forall|b: BufferId| #[trigger]
            event_writes_buffer(event_of(d, r, e), b) ==> b == c.1.destination,
{
    let raw = p.opened.1.raw;
    let (q, args) = (r.invocations[e.step as int].plan, r.invocations[e.step as int].args);
    lemma_item_copy(p, d, r, u, x, e);
    lemma_plan_data(raw, q as int, e.unit as int);
    let (kd, f, mv) = lemma_copy_planned(raw, q as int, e.unit as int, args, e.local as int);
    lemma_copy_touches(kd, mv);
    (kd, mv)
}

/// The plan data has a plan and a unit for each that the deployment has.
pub(super) proof fn lemma_plan_data(raw: DeploymentData, q: int, u: int)
    requires
        0 <= q < raw.den().plans.len(),
        0 <= u < raw.den().plans[q].units.len(),
    ensures
        q < raw.plans@.len() && u < raw.plans@[q].units@.len(),
{
    assert(raw.den().plans[q] == raw.plans@[q].den());
    lemma_plan_den(raw.plans@[q]);
}

/// **A copy to the host writes its outbox or its host cache slot, in one buffer**, at every memory.
pub(super) proof fn lemma_readback_stores<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: (int, int),
    x: DeviceId,
    e: EventRef,
    m: Mem,
)
    requires
        path_holds(p, d, r),
        plan_facts(p, d),
        item_is(p, u, x, e),
        item_event(p, d, r, u, x, e),
        to_host(work_at(p, u)),
    ensures
        stores_from(d, r, e, m) == host_end(p, u).addrs(),
        forall|b: BufferId, b2: BufferId| #[trigger]
            event_writes_buffer(event_of(d, r, e), b) && #[trigger] event_writes_buffer(
                event_of(d, r, e),
                b2,
            ) ==> b == b2,
        !is_upload(d, r, e),
{
    let (q, args) = (r.invocations[e.step as int].plan, r.invocations[e.step as int].args);
    let c = lemma_copy_event(p, d, r, u, x, e);
    lemma_path(p, d, r);
    lemma_item_parts(p.sides, p.lists.0[u.0].k, p.lists.0[u.0].ws[u.1]);
    let ls = event_of(d, r, e).launches;
    let (src, dst) = (card_end(work_at(p, u)), host_end(p, u));
    assert(copy_right::<B>(ls, x, args, src, dst) && !is_upload(d, r, e)) by {
        reveal(built_item);
    }
    lemma_copy_words::<B>(ls, x, args, src, dst, m);
    lemma_unit_writes_named(
        p.opened.1.raw,
        (q as int, e.unit as int),
        args,
        m,
        (dst.addr(), src.len() as int),
    );
}

} // verus!
