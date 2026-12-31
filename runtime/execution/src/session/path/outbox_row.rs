//! **On which host the first waiting outbox lies** ([`PathParts::prove_outbox_host`]): the one on
//! which the plan's one host read runs. A caller of `read_outbox` has to name that device, and the
//! outbox's tickets do not say it.
//!
//! The record has one readback, the one for which the plan's read waits (`lemma_read_item_paired`).
//! The destination of its call is a pointer into a buffer that the copy may reach: on its own GPU,
//! or on the one host that it names as its peer (`event_launches_ok`). The outbox is on a
//! host, so it is on the peer, and the plan pairs the two by that device (`read_case`).
use crate::session::path::PathParts;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::StepRule;
#[cfg(verus_keep_ghost)]
use {
    crate::session::control::built::{built, built_item, copy_right, exits_listed},
    crate::session::control::planned::{exits_of, lemma_some_run, record_planned, works_planned},
    crate::session::host_read::paired::{copies_home, lemma_read_item_paired},
    crate::session::opened_ok::{opened_ok, plan_ok, OpenCtx},
    crate::session::opened_plans::OpenedPlans,
    crate::session::path::calls::given::lemma_host_reads_kept,
    crate::session::path::calls::read_asks,
    crate::session::path::groups::*,
    crate::session::path::view::PathView,
    coral_runtime_runner::host_units::{
        host_units_ok, lemma_work_reads, on_host, HostWork, PlanRead,
    },
    coral_runtime_runner::runner::entries::lemma_launches_on_range,
    coral_runtime_runner::runner::plan_meet::{
        event_at, lemma_host_only_first, lemma_names_back, lemma_read_of,
    },
    coral_runtime_runner::runner::record::between::{
        landed_ok, lemma_finished_outbox_on_host, listed_events,
    },
    coral_runtime_runner::runner::record::edges_logged::read_case,
    coral_runtime_runner::runner::record::kept::LoggedHostRead,
    coral_runtime_runner::runner::record::lemma_item_parts,
    coral_runtime_runner::runner::record::reads_planned::{read_planned, unit_reads_copied_block},
    coral_runtime_runner::runner::record::listed::{listed, owners::lemma_listed_number, subs_fit},
    coral_runtime_runner::runner::record::{occurrence, owner_id},
    coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit},
    coral_plan_devices::copy::copies_ok,
    coral_plan_devices::copy::host::lemma_copy_slots,
    coral_plan_devices::copy::meets::plan::lemma_copy_planned,
    coral_plan_ir::data::{lemma_sync_forward, sync_den, DeploymentData, PlanData},
    coral_plan_devices::devices::{lemma_contract_den, lemma_plan_den, lemma_unit_contract},
    coral_plan_ir::facts::{lemma_event_den, lemma_launch_den},
    coral_runtime_plugin::plugin::backend::{copy_sent, packs, DevRange},
    coral_theorems::execution::plan_verifier::lemma_access_touches,
    coral_spec::execution::plan_verifier::{
        args_ok, buffer_device, contract_of, event_accesses, event_launches_ok, event_on_devices,
        is_host, events_touch_own_devices, plans_forward, plans_have_contracts, reaches,
        Deployment,
    },
    coral_spec::execution::kernel_contract::{ArgSlot, AtomicEvent},
    coral_spec::execution::memory::{Args, BufferId, DeviceId, Mem},
    coral_spec::execution::run::{launches_on, received, EventRef},
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::ptr_word;
use vstd::prelude::*;

verus! {

/// **Where a copy's one call writes its bytes**: the destination `to` is on the device of the
/// buffer of the launch's second pointer.
proof fn lemma_call_lands<B: Backend>(
    e: AtomicEvent,
    args: Args,
    dev: DeviceId,
    from: DevRange,
    to: DevRange,
    b: BufferId,
)
    requires
        copy_right::<B>(e.launches, dev, args, from, to),
        pointer_at(e, b),
    ensures
        args.base.contains_key(b) && args.base[b].device == to.device(),
{
    reveal(pointer_at);
    let m: Mem = arbitrary();
    let s = copy_sent(B::copy_code(), seq![(from, to)]);
    let on = launches_on(e.launches, dev);
    lemma_launches_on_range(e.launches, dev);
    assert(packs(e.launches, dev, args, m, seq![s]));
    assert(s.words == received(e.launches[0], args, m)) by {
        reveal(packs);
        assert(seq![s][0] == s);
        assert(0 <= on[0] < e.launches.len());
    }
    assert(s.words[1] == ptr_word(to.addr())) by {
        reveal(copy_sent);
    }
    reveal(received);
    assert(received(e.launches[0], args, m)[1] == ptr_word(to.addr()));
}

/// **A launch's pointer lies on a device that the launch reaches**: its own, or the peer that it
/// names.
proof fn lemma_pointer_reached(d: Deployment, q: int, at: (int, int), args: Args, b: BufferId)
    requires
        events_touch_own_devices(d),
        args_ok(d, q as nat, args),
        0 <= q < d.plans.len(),
        0 <= at.0 < d.plans[q].units.len(),
        0 <= at.1 < contract_of(d, q as nat, at.0).events.len(),
        pointer_at(contract_of(d, q as nat, at.0).events[at.1], b),
    ensures
        args.base.contains_key(b) && reaches(
            contract_of(d, q as nat, at.0).events[at.1].launches[0],
            args.base[b].device,
        ),
{
    let (k, f) = (contract_of(d, q as nat, at.0), d.plans[q].frame);
    let e = k.events[at.1];
    reveal(pointer_at);
    assert(event_launches_ok(d.devices, f, e));
    assert(event_accesses(e, b) && reaches(e.launches[0], buffer_device(f, b))) by {
        reveal(event_launches_ok);
        assert(e.launches[0].slots[1] is Ptr);
    }
    lemma_access_touches(e, b);
    assert(event_on_devices(f, e));
    assert(f.buffers.contains_key(b));
}

/// The second of the three arguments of a copy's launch is a pointer.
proof fn lemma_copy_pointer(raw: DeploymentData, q: int, at: (int, int), args: Args) -> (b:
    BufferId)
    requires
        copies_ok(raw) && input_bounds_ok(raw),
        0 <= q < raw.plans@.len(),
        0 <= at.0 < raw.plans@[q].units@.len(),
        0 <= at.1 < contract_of(raw.den(), q as nat, at.0).events.len(),
        args_ok(raw.den(), q as nat, args),
        ({
            let ls = contract_of(raw.den(), q as nat, at.0).events[at.1].launches;
            ls.len() == 1 && ls[0].peer is Some
        }),
    ensures
        pointer_at(contract_of(raw.den(), q as nat, at.0).events[at.1], b),
{
    let (kd, _f, _mv) = lemma_copy_planned(raw, q, at.0, args, at.1);
    lemma_copy_slots(kd);
    reveal(pointer_at);
    let b = kd.den().events[0].launches[0].slots[1]->Ptr_buffer;
    assert(at.1 == 0);
    b
}

/// Event `e` is one launch of three arguments, the second a pointer into buffer `b`.
#[verifier::opaque]
spec fn pointer_at(e: AtomicEvent, b: BufferId) -> bool {
    e.launches.len() == 1 && e.launches[0].slots.len() == 3 && (
    e.launches[0].slots[1] matches ArgSlot::Ptr { buffer, .. } && buffer == b)
}

/// **A copy from a GPU to a host writes its bytes on its peer**: `to` is the device of its one
/// call's destination, a host.
proof fn lemma_lands_on_peer(
    d: Deployment,
    q: int,
    at: (int, int),
    args: Args,
    b: BufferId,
    to: DeviceId,
)
    requires
        copies_home(d, q as nat, at),
        reaches(contract_of(d, q as nat, at.0).events[at.1].launches[0], args.base[b].device),
        args.base[b].device == to,
        is_host(d.devices, to),
    ensures
        contract_of(d, q as nat, at.0).events[at.1].launches[0].peer == Some(to),
{
    reveal(copies_home);
}

/// A copy to a host is one launch, and it names its peer.
proof fn lemma_home_has_peer(d: Deployment, q: int, at: (int, int))
    requires
        copies_home(d, q as nat, at),
    ensures
        ({
            let ls = contract_of(d, q as nat, at.0).events[at.1].launches;
            ls.len() == 1 && ls[0].peer is Some
        }),
{
    reveal(copies_home);
}

/// The peer that the plan data names is the peer in the deployment.
proof fn lemma_peer_of(
    raw: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    at: (int, int),
    u: int,
    h: u64,
)
    requires
        input_bounds_ok(raw),
        0 <= q < raw.plans@.len(),
        0 <= at.0 < raw.plans@[q].units@.len(),
        0 <= at.1 < contract_of(raw.den(), q as nat, at.0).events.len(),
        read_case(raw, q, xs, at, (u, 0), h),
    ensures
        contract_of(raw.den(), q as nat, at.0).events[at.1].launches[0].peer == Some(
            DeviceId(h as nat),
        ),
{
    let ea = event_at(raw, q, at.0, at.1);
    lemma_plan_den(raw.plans@[q]);
    lemma_bounds_unit(raw, q, at.0);
    lemma_unit_contract(raw, q, at.0);
    lemma_contract_den(raw.contracts@[raw.plans@[q].units@[at.0].contract.0 as int]);
    lemma_event_den(ea);
    lemma_launch_den(ea.launches@[0]);
    assert(contract_of(raw.den(), q as nat, at.0).events[at.1] == ea.den());
    assert(ea.den().launches[0] == ea.launches@[0].den());
}

/// **Plan `q`'s one read, as verified startup listed it**: the host's read of an exit fact, all of
/// it on the host `device_id` that verified startup listed for it.
proof fn lemma_read_listed<B: Backend, K: HostKernel<B>>(
    c: OpenCtx,
    o: OpenedPlans<K::Unit>,
    k: K,
    q: int,
) -> (device_id: DeviceId)
    requires
        opened_ok::<B, K>(o, c, k),
        0 <= q < o.spec_plans().len(),
        o.spec_plans()[q].spec_plan_host_reads().len() == 1,
    ensures
        o.spec_plans()[q].spec_read_hosts().len() == 1 && o.spec_plans()[q].spec_read_hosts()[0]
            < o.spec_hosts().len(),
        device_id == DeviceId(o.spec_hosts()[o.spec_plans()[q].spec_read_hosts()[0] as int] as nat),
        on_host(
            c.deployment,
            q as nat,
            o.spec_plans()[q].spec_plan_host_reads()[0].0 as int,
            device_id,
        ),
        unit_reads_copied_block(
            c.deployment,
            q as nat,
            o.spec_plans()[q].spec_plan_host_reads()[0].0 as int,
            device_id,
        ),
        exits_listed(c.deployment, q as nat, o.spec_plans()[q].spec_plan_host_reads()),
{
    let po = o.spec_plans()[q];
    let (x, n) = (po.spec_plan_host_reads()[0], po.spec_read_hosts()[0] as int);
    let r = DeviceId(o.spec_hosts()[n] as nat);
    assert(plan_ok::<B, K>(po, c, k, o.spec_hosts(), q)) by {
        reveal(opened_ok);
    }
    assert(on_host(c.deployment, q as nat, x.0 as int, r) && unit_reads_copied_block(
        c.deployment,
        q as nat,
        x.0 as int,
        r,
    )) by {
        reveal(plan_ok);
        reveal(host_units_ok);
        let _ = po.spec_plan_host_reads()[0];
        let hu = po.spec_host_units()[n];
        assert(hu.has(x.0 as int, HostWork::Read(x.1)));
        assert(host_units_ok::<B, K>(hu, k) && hu.deployment() == c.deployment && hu.plan()
            == q as nat && hu.host() == r);
        let _ = lemma_work_reads::<B, K>(k, c.deployment, q as nat, x.0 as int, r, x.1);
        reveal(unit_reads_copied_block);
    }
    assert(exits_listed(c.deployment, q as nat, po.spec_plan_host_reads())) by {
        reveal(exits_listed);
        reveal(on_host);
        reveal(unit_reads_copied_block);
    }
    assert(po.spec_read_hosts().len() == 1 && po.spec_read_hosts()[0] < o.spec_hosts().len()) by {
        reveal(plan_ok);
        let _ = po.spec_plan_host_reads()[0];
    }
    r
}

/// **Plan `q`'s one read runs on host `h`**, the one by which the plan pairs it with its
/// readback.
proof fn lemma_read_runs_on(
    raw: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    ua: (int, int),
    h: u64,
    device_id: DeviceId,
)
    requires
        input_bounds_ok(raw),
        0 <= q < raw.plans@.len(),
        xs.len() == 1,
        on_host(raw.den(), q as nat, xs[0].0 as int, device_id),
        read_case(raw, q, xs, ua, (xs[0].0 as int, 0), h),
    ensures
        device_id == DeviceId(h as nat),
{
    let u = xs[0].0 as int;
    let ec = event_at(raw, q, u, 0);
    reveal(on_host);
    lemma_plan_den(raw.plans@[q]);
    lemma_host_only_first(raw, ec, h);
    lemma_bounds_unit(raw, q, u);
    lemma_unit_contract(raw, q, u);
    lemma_contract_den(raw.contracts@[raw.plans@[q].units@[u].contract.0 as int]);
    lemma_event_den(ec);
    lemma_launch_den(ec.launches@[0]);
    assert(contract_of(raw.den(), q as nat, u).events[0] == ec.den());
    assert(ec.den().launches[0] == ec.launches@[0].den());
}

/// **What the first waiting outbox is**: its record's plan has one read, with one host for
/// it, and the outbox is the record's one readback.
proof fn lemma_first_outbox<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d),
        p.sides.live() && p.landed.len() > 0,
    ensures
        ({
            let ((k, i), x) = p.landed[0];
            let (q, ws) = (p.lists.2[k as int].plan as int, p.lists.0[k as int].ws);
            let po = p.opened.0.spec_plans()[q];
            &&& k < p.lists.0.len() && k < p.lists.2.len() && q < d.plans.len() && q
                < p.opened.0.spec_plans().len()
            &&& po.spec_plan_host_reads().len() == 1 && po.spec_read_hosts().len() == 1
                && po.spec_read_hosts()[0] < p.opened.0.spec_hosts().len()
            &&& listed_events(ws, true, ws.len() as int).len() == 1
            &&& 0 <= i < ws.len() && outbox_of(p.sides, p.lists.0, p.landed[0])
        }),
{
    let ((k, i), x) = p.landed[0];
    let (q, ws, o) = (p.lists.2[k as int].plan as int, p.lists.0[k as int].ws, p.opened.0);
    lemma_state(p, d);
    assert(outbox_of(p.sides, p.lists.0, p.landed[0]));
    assert(sent_whole(p.lists.0, k as int) && 0 <= i < ws.len()) by {
        reveal(outbox_of);
    }
    assert(p.lists.2.len() == p.lists.0.len()) by {
        reveal(listed);
        reveal(subs_fit);
    }
    assert(q < d.plans.len()) by {
        reveal(coral_spec::execution::run::written::plans_run);
        assert(p.lists.2[k as int].plan < d.plans.len());
    }
    assert(o.spec_plans().len() == p.opened.1.raw.plans@.len() && p.opened.1.raw.den() == d
        && plan_ok::<B, K>(o.spec_plans()[q], p.opened.1, p.host.0, o.spec_hosts(), q)) by {
        reveal(opened_ok);
        lemma_plan_den_len(p.opened.1.raw);
    }
    assert(o.spec_plans()[q].spec_plan_host_reads().len() <= 1
        && o.spec_plans()[q].spec_read_hosts().len()
        == o.spec_plans()[q].spec_plan_host_reads().len() && (
    o.spec_plans()[q].spec_plan_host_reads().len() == 1 ==> o.spec_plans()[q].spec_read_hosts()[0]
        < o.spec_hosts().len())) by {
        reveal(plan_ok);
        let _ = o.spec_plans()[q].spec_plan_host_reads()[0];
    }
    lemma_host_reads_kept(p, d);
    assert(listed_events(p.lists.0[k as int].ws, true, ws.len() as int).len()
        == o.spec_plans()[q].spec_plan_host_reads().len());
    // The outbox is one of the record's readbacks, so there is at least one.
    assert(listed_events(ws, true, ws.len() as int).len() >= 1) by {
        reveal(path_state);
        reveal(slots_right);
        reveal(landed_right);
        assert(landed_right(p.sides, p.lists, p.landed, first_waiting(p.in_flight, p.next)));
    }
}

/// The plan data and the deployment have the same number of plans.
proof fn lemma_plan_den_len(raw: DeploymentData)
    ensures
        raw.den().plans.len() == raw.plans@.len(),
{
}

/// Plan `q` has the same number of units in the plan data and in the deployment.
proof fn lemma_units_len(raw: DeploymentData, d: Deployment, q: int)
    requires
        raw.den() == d,
        0 <= q < d.plans.len(),
    ensures
        q < raw.plans@.len() && d.plans.len() == raw.plans@.len() && d.plans[q].units.len()
            == raw.plans@[q].units@.len(),
{
    lemma_plan_den_len(raw);
    lemma_plan_den(raw.plans@[q]);
}

/// **The call of a record's readback**: item `i` of record `k`, for the record's own arguments.
proof fn lemma_item_call<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    k: nat,
    i: int,
) -> (args: Args)
    requires
        path_state(p, d),
        k < p.lists.0.len() && k < p.lists.2.len(),
        0 <= i < p.lists.0[k as int].ws.len(),
        p.lists.0[k as int].ws[i].work is Read,
    ensures
        ({
            let (w, q) = (p.lists.0[k as int].ws[i], p.lists.2[k as int].plan);
            &&& args_ok(d, q, args) && w.unit < d.plans[q as int].units.len() && w.local
                < contract_of(d, q, w.unit as int).events.len()
            &&& copy_right::<B>(
                contract_of(d, q, w.unit as int).events[w.local as int].launches,
                owner_id(p.sides, w.owner),
                args,
                w.work->Read_src,
                w.work->Read_dst,
            )
        }),
{
    let (l, ws) = (p.lists, p.lists.0[k as int].ws);
    lemma_state(p, d);
    let r = lemma_some_run(k, l.2[k as int]);
    lemma_listed_number(p.host, p.sides, l, d);
    assert(record_planned(d, p.sides, p.host, p.opened.0, k, l.2[k as int], ws)) by {
        reveal(works_planned);
        let g = (l.0, l.2);
        assert(record_planned(
            d,
            p.sides,
            p.host,
            p.opened.0,
            g.0[k as int].k,
            g.1[k as int],
            g.0[k as int].ws,
        ));
    }
    assert(built::<B, K>(d, r, p.sides, p.host, k, ws)) by {
        reveal(record_planned);
    }
    let args = r.invocations[k as int].args;
    assert(built_item::<B, K>(d, r, p.sides, p.host, k, ws, i) && args_ok(
        d,
        l.2[k as int].plan,
        args,
    )) by {
        reveal(built);
    }
    lemma_item_parts(p.sides, k, ws[i]);
    reveal(built_item);
    args
}

/// **A readback writes its bytes on the host of the read with which it is paired.** `ft.1`
/// is the destination of its call, on a host.
proof fn lemma_paired_row<B: Backend>(
    raw: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    at: (int, int),
    call: (Args, DeviceId),
    ft: (DevRange, DevRange),
    device_id: DeviceId,
)
    requires
        events_touch_own_devices(raw.den()) && input_bounds_ok(raw) && copies_ok(raw),
        0 <= q < raw.den().plans.len(),
        0 <= at.0 < raw.den().plans[q].units.len() && 0 <= at.1 < contract_of(
            raw.den(),
            q as nat,
            at.0,
        ).events.len(),
        args_ok(raw.den(), q as nat, call.0),
        copies_home(raw.den(), q as nat, at),
        copy_right::<B>(
            contract_of(raw.den(), q as nat, at.0).events[at.1].launches,
            call.1,
            call.0,
            ft.0,
            ft.1,
        ),
        is_host(raw.den().devices, ft.1.device()),
        xs.len() == 1 && on_host(raw.den(), q as nat, xs[0].0 as int, device_id),
        exists|h: u64| #[trigger] read_case(raw, q, xs, at, (xs[0].0 as int, 0), h),
    ensures
        ft.1.device() == device_id,
{
    let (args, dev) = call;
    lemma_units_len(raw, raw.den(), q);
    lemma_home_has_peer(raw.den(), q, at);
    let b = lemma_copy_pointer(raw, q, at, args);
    lemma_call_lands::<B>(
        contract_of(raw.den(), q as nat, at.0).events[at.1],
        args,
        dev,
        ft.0,
        ft.1,
        b,
    );
    lemma_pointer_reached(raw.den(), q, at, args, b);
    lemma_lands_on_peer(raw.den(), q, at, args, b, ft.1.device());
    let h = choose|h: u64| #[trigger] read_case(raw, q, xs, at, (xs[0].0 as int, 0), h);
    lemma_peer_of(raw, q, xs, at, xs[0].0 as int, h);
    lemma_read_runs_on(raw, q, xs, at, h, device_id);
}

/// **The first waiting outbox's readback and the plan's one read are paired**, and the outbox lies
/// on a host.
proof fn lemma_waiting_paired<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d),
        p.sides.live() && p.landed.len() > 0,
        events_touch_own_devices(d) && input_bounds_ok(p.opened.1.raw) && copies_ok(p.opened.1.raw),
    ensures
        ({
            let ((k, i), x) = p.landed[0];
            let (q, w) = (p.lists.2[k as int].plan as int, p.lists.0[k as int].ws[i]);
            let xs = p.opened.0.spec_plans()[q].spec_plan_host_reads();
            &&& w.work is Read && w.work->Read_dst == B::slot(&x.slot).range
            &&& is_host(d.devices, B::slot(&x.slot).range.device())
            &&& copies_home(d, q as nat, (w.unit as int, w.local as int))
            &&& exists|h: u64| #[trigger]
                read_case(
                    p.opened.1.raw,
                    q,
                    xs,
                    (w.unit as int, w.local as int),
                    (xs[0].0 as int, 0),
                    h,
                )
        }),
{
    let ((k, i), x) = p.landed[0];
    let (l, o, c) = (p.lists, p.opened.0, p.opened.1);
    let (q, w, v) = (l.2[k as int].plan as int, l.0[k as int].ws[i], B::slot(&x.slot));
    lemma_first_outbox(p, d);
    lemma_state(p, d);
    assert(w.work is Read && w.work->Read_dst == v.range && landed_ok(
        p.sides,
        x,
        occurrence(k, w),
        v,
    )) by {
        reveal(outbox_of);
    }
    lemma_finished_outbox_on_host(p.sides, d, x, occurrence(k, w), v);
    let _ = lemma_read_listed::<B, K>(c, o, p.host.0, q);
    assert(exits_of(o)(q) == o.spec_plans()[q].spec_plan_host_reads());
    assert(o.spec_plans()[q].spec_plan_host_reads()[0].0 < d.plans[q].units.len()) by {
        reveal(on_host);
    }
    lemma_read_item_paired(c, p.sides, p.host, o, l, (k as int, i));
}

/// The plans were opened (`opened_ok`), and from this deployment.
proof fn lemma_opened_over<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d),
    ensures
        opened_ok::<B, K>(p.opened.0, p.opened.1, p.host.0) && p.opened.1.deployment == d
            && p.opened.1.raw.den() == d,
{
    lemma_state(p, d);
    reveal(opened_ok);
}

/// **The first waiting outbox lies on the host of its plan's one read.**
proof fn lemma_outbox_row<B: Backend, K: HostKernel<B>>(p: PathView<B, K>)
    requires
        path_state(p, p.opened.1.raw.den()),
        p.sides.live() && p.landed.len() > 0,
        events_touch_own_devices(p.opened.1.raw.den()) && input_bounds_ok(p.opened.1.raw)
            && copies_ok(p.opened.1.raw),
    ensures
        ({
            let ((k, i), x) = p.landed[0];
            let po = p.opened.0.spec_plans()[p.lists.2[k as int].plan as int];
            B::slot(&x.slot).range.device() == DeviceId(
                p.opened.0.spec_hosts()[po.spec_read_hosts()[0] as int] as nat,
            )
        }),
{
    let ((k, i), x) = p.landed[0];
    let (q, w) = (p.lists.2[k as int].plan as int, p.lists.0[k as int].ws[i]);
    lemma_first_outbox(p, p.opened.1.raw.den());
    lemma_waiting_paired(p, p.opened.1.raw.den());
    lemma_opened_over(p, p.opened.1.raw.den());
    let device_id = lemma_read_listed::<B, K>(p.opened.1, p.opened.0, p.host.0, q);
    let args = lemma_item_call(p, p.opened.1.raw.den(), k, i);
    lemma_paired_row::<B>(
        p.opened.1.raw,
        q,
        p.opened.0.spec_plans()[q].spec_plan_host_reads(),
        (w.unit as int, w.local as int),
        (args, owner_id(p.sides, w.owner)),
        (w.work->Read_src, w.work->Read_dst),
        device_id,
    );
}

// ---------------------------------------------------------------- What `read_outbox` asks
/// **The plan's one read comes after its readback**: it waits for that unit, and a unit waits only
/// for earlier ones.
proof fn lemma_back_before(
    raw: DeploymentData,
    d: Deployment,
    q: int,
    xs: Seq<PlanRead>,
    at: (int, int),
)
    requires
        raw.den() == d && plans_forward(d),
        0 <= q < d.plans.len(),
        xs.len() == 1 && xs[0].0 < d.plans[q].units.len(),
        exists|h: u64| #[trigger] read_case(raw, q, xs, at, (xs[0].0 as int, 0), h),
    ensures
        at.0 < xs[0].0,
{
    lemma_units_len(raw, d, q);
    let us = raw.plans@[q].units@;
    let h = choose|h: u64| #[trigger] read_case(raw, q, xs, at, (xs[0].0 as int, 0), h);
    assert(d.plans[q].sync == sync_den(us)) by {
        reveal(PlanData::den);
    }
    lemma_sync_forward(us);
    lemma_names_back(us, xs[0].0 as int, at.0);
}

/// **What `read_outbox` requires holds for the first waiting outbox**, if the caller names the
/// plan's one read, unit `u`, and the host `j` of that read (`host_row` returns it).
pub proof fn lemma_read_asks<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    j: usize,
    u: usize,
)
    requires
        path_state(p, d),
        p.sides.live() && p.landed.len() > 0,
        events_touch_own_devices(d) && input_bounds_ok(p.opened.1.raw) && copies_ok(p.opened.1.raw),
        plans_forward(d) && plans_have_contracts(d),
        ({
            let po = p.opened.0.spec_plans()[p.lists.2[p.landed[0].0.0 as int].plan as int];
            &&& u == po.spec_plan_host_reads()[0].0
            &&& j < p.sides.hosts().len() && p.sides.hosts()[j as int].host() == DeviceId(
                p.opened.0.spec_hosts()[po.spec_read_hosts()[0] as int] as nat,
            )
        }),
    ensures
        ({
            let k = p.landed[0].0.0;
            let code = contract_of(
                d,
                p.lists.2[k as int].plan,
                u as int,
            ).events[0].launches[0].digest;
            read_asks(p, d, j as int, (EventRef { step: k, unit: u as nat, local: 0 }, code))
        }),
{
    let ((k, i), x) = p.landed[0];
    let (q, w) = (p.lists.2[k as int].plan as int, p.lists.0[k as int].ws[i]);
    let xs = p.opened.0.spec_plans()[q].spec_plan_host_reads();
    let raw = p.opened.1.raw;
    lemma_first_outbox(p, d);
    lemma_waiting_paired(p, d);
    lemma_opened_over(p, d);
    lemma_outbox_row(p);
    let device_id = lemma_read_listed::<B, K>(p.opened.1, p.opened.0, p.host.0, q);
    assert(u < d.plans[q].units.len()) by {
        reveal(on_host);
    }
    lemma_back_before(raw, d, q, xs, (w.unit as int, w.local as int));
    lemma_item_parts(p.sides, k, w);
    lemma_read_of(xs, u as int, 0);
    assert(exits_of(p.opened.0)(q) == xs);
    let at = EventRef { step: k, unit: u as nat, local: 0 };
    let code = contract_of(d, q as nat, u as int).events[0].launches[0].digest;
    let y = LoggedHostRead { j, n: 0, at, code, rb: arbitrary(), src: arbitrary() };
    assert(read_planned(d, p.sides, p.lists.2, y)) by {
        assert(d.contracts.contains_key(d.plans[q].units[u as int].contract));
        reveal(read_planned);
    }
    reveal(read_asks);
}

impl<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> PathParts<'a, L, R, F, B, K> {
    /// **The first waiting outbox lies on the host of its plan's one read**, which verified
    /// startup listed (`read_rows`). This does nothing at run time: a caller of `read_outbox`
    /// looks up that device (`host_row`) and names the read by it.
    pub fn prove_outbox_host(&self)
        requires
            self.inv(),
            self.view().sides.live() && self.view().landed.len() > 0,
        ensures
            ({
                let (p, ((k, i), x)) = (self.view(), self.view().landed[0]);
                let q = p.lists.2[k as int].plan as int;
                let po = p.opened.0.spec_plans()[q];
                &&& k < p.lists.2.len() && q < p.opened.0.spec_plans().len()
                &&& po.spec_plan_host_reads().len() == 1 && po.spec_read_hosts().len() == 1
                    && po.spec_read_hosts()[0] < p.opened.0.spec_hosts().len()
                &&& B::slot(&x.slot).range.device() == DeviceId(
                    p.opened.0.spec_hosts()[po.spec_read_hosts()[0] as int] as nat,
                )
            }),
    {
        self.startup.facts();
        self.startup.deployment().rule_facts();
        proof {
            coral_plan_verifier::verify::lemma_plan_rule_facts::<L>(
                self.startup.served().raw(),
                self.startup.served().keys(),
            );
            let (p, d) = (self@, self.startup.served().d());
            self.lemma_view_opened();
            lemma_state(p, d);
            lemma_first_outbox(p, d);
            lemma_outbox_row(p);
        }
    }

    /// How many outboxes wait to be read.
    pub fn waiting(&self) -> (n: usize)
        ensures
            n == self.view().landed.len(),
    {
        proof {
            reveal(PathParts::view);
        }
        self.landed.len()
    }
}

} // verus!
