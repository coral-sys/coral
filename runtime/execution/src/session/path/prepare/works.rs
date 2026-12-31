//! The works of a record: that each item of the plan has its own, and that they are what a replay
//! makes.
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::host_units::{HostWork, host_units_ok, lemma_work_reads, on_host, work_ok};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::side_indices;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::event_work::{SessionInput, maps_owner, work_right};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::plan_events::{
    Doing as PlanDoing, PlanEvent, UploadFrom, event_data, lemma_copy_entry, lemma_event_parts,
    lemma_same_doings_copy, owner_device_id,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::plan_events::listed::{
    lemma_fill_fed, lemma_upload_filled, lemma_uploads_fed,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::plan_meet::readbacks::readback_count;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{
    Doing, EventWork, LogOwner, events_in_order, hosts_bind, works_fit,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::between::{lemma_listed_step, lemma_runs_on, listed_events};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::reads_planned::unit_reads_copied_block;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::runs_at::{
    ReplaySlices, lemma_runs_fit_from, runs_fit, slices_cover,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::run_order::plan_before;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::works_given::{
    item_is_made, item_made, lemma_hosts_bind_from, lemma_made_fits, lemma_made_in_order, list_made,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{DeploymentData, FrameData};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel, frame_args, is_device};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{Deployment, args_ok, contract_of, is_host, launched_on};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Args, BufferId, DeviceId, ParamId};
#[cfg(verus_keep_ghost)]
use crate::session::control::record_works;
#[cfg(verus_keep_ghost)]
use crate::session::control::built::{built_from, exits_listed, lemma_sides_listed, sides_listed};
#[cfg(verus_keep_ghost)]
use crate::session::control::planned::{
    kept_by_kind, lemma_record_planned, lemma_some_run, record_planned, runs_as,
};
#[cfg(verus_keep_ghost)]
use crate::session::control::record_works::{
    extra_right, given_at, item_right, part_of, slot_right, works_right,
};
#[cfg(verus_keep_ghost)]
use crate::session::homes::params_fit;
#[cfg(verus_keep_ghost)]
use crate::session::opened_ok::{lemma_kept_readbacks, lemma_opened_plan, plan_ok};
#[cfg(verus_keep_ghost)]
use crate::session::opened_plans::readback_count_matches_plan;
#[cfg(verus_keep_ghost)]
use crate::session::path::groups::*;
#[cfg(verus_keep_ghost)]
use crate::session::path::host_cache_slot_changes::no_host_cache_slot;
#[cfg(verus_keep_ghost)]
use crate::session::path::send::{frame_fits, sub_of};
#[cfg(verus_keep_ghost)]
use super::{
    WorksOf, fill_home, last_fill_first, lemma_backs_listed, lemma_grouped_ready,
    list_is_plans_grouped, lists_ready, slices_are_among, works_from,
};
use vstd::prelude::*;

verus! {

/// `works_from` holds for the plan's own list, and for the captured one if the plan has slices.
pub(super) proof fn lemma_works_from<B: Backend, K: HostKernel<B>>(c: WorksOf<B, K>, grouped: bool)
    requires
        path_state(c.p, c.d) && frame_fits(c.d, c.a.plan, c.frame),
        c.p.opened.1.raw == *c.x.deployment && 0 <= c.a.plan < c.x.deployment.plans@.len()
            && c.x.plan == c.a.plan && c.x.copies == (c.po().spec_plan_invocation_kind() is Copies),
        lists_ready(
            c.x.deployment.plans@[c.a.plan].frame,
            c.po(),
            c.p.sides.devices(),
            c.p.host.1,
            *c.x.read_sources,
            c.host,
        ),
        if grouped {
            c.p.replays[c.a.plan].slices@.len() > 0 && *c.x.events == c.p.replays[c.a.plan].events
                && c.x.launches@ == c.p.replays[c.a.plan].launches@
        } else {
            *c.x.events == c.po().spec_events() && c.x.launches@ == c.po().spec_launches()
        },
        forall|n: int|
            0 <= n < c.x.host_buffer_bytes@.len() ==> (#[trigger] c.x.host_buffer_bytes@[n]).1.sid()
                == c.p.sides.sid(),
    ensures
        works_from(c),
{
    let (raw, q) = (*c.x.deployment, c.a.plan);
    lemma_state(c.p, c.d);
    lemma_opened_plan::<B, K>(c.p.opened.0, c.p.opened.1, c.p.host.0, q);
    reveal(plan_ok);
    reveal(crate::session::opened_plans::readbacks_read_or_copied);
    reveal(crate::session::opened_plans::readbacks_match_reads);
    reveal(readback_count_matches_plan);
    reveal(lists_ready);
    if grouped {
        lemma_state_lists(c.p, c.d, q);
        assert(list_grouped(
            raw,
            q,
            c.po().spec_plan_host_reads(),
            c.po().spec_events().events@,
            c.x.events.events@,
        ));
        lemma_grouped_ready(
            raw,
            q,
            c.po().spec_plan_host_reads(),
            c.p.sides.devices(),
            c.po().spec_events().events@,
            c.x.events.events@,
            c.x.read_sources.of@,
        );
        reveal(list_grouped);
        if c.x.copies {
            lemma_same_doings_copy(c.po().spec_events().events@, c.x.events.events@);
        }
    }
    reveal(works_from);
}

/// Each unit that the opened plan names as a read of an exit fact reads it on its host, and
/// launches on no other.
pub(super) proof fn lemma_exits_listed<B: Backend, K: HostKernel<B>>(c: WorksOf<B, K>)
    requires
        works_from(c),
    ensures
        exits_listed(c.d, c.a.plan as nat, c.po().spec_plan_host_reads()),
{
    reveal(works_from);
    let (q, po) = (c.a.plan, c.po());
    lemma_state(c.p, c.d);
    lemma_opened_plan::<B, K>(c.p.opened.0, c.p.opened.1, c.p.host.0, q);
    reveal(plan_ok);
    reveal(exits_listed);
    let xs = po.spec_plan_host_reads();
    assert forall|n: int, j: int, dev: DeviceId|
        #![trigger xs[n], launched_on(contract_of(c.d, q as nat, xs[n].0 as int).events[j], dev)]
        0 <= n < xs.len() && 0 <= j < contract_of(c.d, q as nat, xs[n].0 as int).events.len()
            && launched_on(
            contract_of(c.d, q as nat, xs[n].0 as int).events[j],
            dev,
        ) implies is_host(c.d.devices, dev) && unit_reads_copied_block(
        c.d,
        q as nat,
        xs[n].0 as int,
        dev,
    ) by {
        let hu = po.spec_host_units()[po.spec_read_hosts()[n] as int];
        assert(po.spec_read_hosts()[n] < c.p.opened.0.spec_hosts().len());
        assert(hu.has(xs[n].0 as int, HostWork::Read(xs[n].1)));
        assert(host_units_ok::<B, K>(hu, c.p.host.0));
        reveal(host_units_ok);
        reveal(on_host);
        assert(on_host(c.d, q as nat, xs[n].0 as int, hu.host()));
        let e = contract_of(c.d, q as nat, xs[n].0 as int).events[j];
        let l = choose|l: int|
            0 <= l < e.launches.len() && (#[trigger] e.launches[l]).device == dev;
        assert(contract_of(c.d, q as nat, xs[n].0 as int).events[j].launches[l].device
            == hu.host());
        assert(work_ok::<B, K>(
            c.p.host.0,
            c.d,
            q as nat,
            xs[n].0 as int,
            hu.host(),
            HostWork::Read(xs[n].1),
        ));
        let _ = lemma_work_reads::<B, K>(c.p.host.0, c.d, q as nat, xs[n].0 as int, dev, xs[n].1);
        assert(is_host(c.d.devices, dev));
        assert(unit_reads_copied_block(c.d, q as nat, xs[n].0 as int, dev)) by {
            reveal(unit_reads_copied_block);
        }
    }
}

/// **The work list is its plan's** (`record_planned`).
pub(super) proof fn lemma_works_planned<B: Backend, K: HostKernel<B>>(
    c: WorksOf<B, K>,
    ws: Seq<EventWork>,
)
    requires
        works_from(c),
        works_right::<B, K>(
            c.p.host,
            c.po().spec_host_units()[c.host],
            c.x,
            (c.frame, c.p.side_indices),
            ws,
        ),
    ensures
        record_planned(c.d, c.p.sides, c.p.host, c.p.opened.0, c.p.next, sub_of(c.a, c.frame), ws),
{
    let x = sub_of(c.a, c.frame);
    let r = lemma_some_run(c.p.next, x);
    let y = c.from(r);
    lemma_exits_listed(c);
    reveal(works_from);
    lemma_state(c.p, c.d);
    lemma_state_lists(c.p, c.d, c.a.plan);
    lemma_opened_plan::<B, K>(c.p.opened.0, c.p.opened.1, c.p.host.0, c.a.plan);
    assert(runs_as(y.r, c.p.next, x));
    assert(sides_listed(c.d, c.p.sides)) by {
        lemma_runs_on(c.p.sides, c.d);
        lemma_sides_listed(c.d, c.p.sides);
    }
    assert(host_units_ok::<B, K>(y.plan_host_units, y.kern) && y.plan_host_units.deployment() == c.d
        && y.plan_host_units.plan() == c.a.plan as nat) by {
        reveal(plan_ok);
    }
    assert(built_from(y, ws)) by {
        reveal(built_from);
    }
    lemma_kept_readbacks::<B, K>(c.p.opened.0, c.p.opened.1, c.p.host.0, c.a.plan);
    reveal(frame_fits);
    assert forall|i: int| 0 <= i < ws.len() implies kept_by_kind(
        c.p.opened.0,
        c.x.plan as nat,
        #[trigger] ws[i],
    ) by {
        lemma_read_or_kept(c, ws, i);
        reveal(kept_by_kind);
    }
    lemma_record_planned::<B, K>(y, c.p.opened.0, c.host, x, ws);
}

/// The work list is as the runner reads it (`list_made`), and each host unit is bound at the frame.
pub(super) proof fn lemma_works_made<B: Backend, K: HostKernel<B>>(
    c: WorksOf<B, K>,
    ws: Seq<EventWork>,
)
    requires
        works_from(c),
        works_right::<B, K>(
            c.p.host,
            c.po().spec_host_units()[c.host],
            c.x,
            (c.frame, c.p.side_indices),
            ws,
        ),
    ensures
        list_made(c.made(), ws),
        hosts_bind::<B, K>(c.p.host.0, c.p.host.1, ws, frame_args(c.frame)),
{
    let (m, hu, at) = (c.made(), c.po().spec_host_units()[c.host], (c.frame, c.p.side_indices));
    assert forall|i: int|
        #![trigger item_is_made(m, ws, i)]
        #![trigger ws[i]]
        0 <= i < ws.len() implies item_is_made(m, ws, i) && (ws[i].work matches Doing::Host {
        unit,
        from,
        dst,
        ..
    } ==> c.p.host.0.binds(c.p.host.1[unit as int], frame_args(c.frame), from.range(), dst)) by {
        reveal(works_right);
        assert(item_right::<B, K>(c.p.host, hu, c.x, i, at, ws));
        reveal(item_right);
        let e = choose|e: SessionInput| #[trigger]
            work_right(
                *c.x.deployment,
                c.x.plan as int,
                c.x.events.events@,
                i,
                (at.0, at.1, e),
                ws[i],
            ) && extra_right::<B, K>(c.p.host, hu, c.x, i, at.0, e) && slot_right(c.x, i, ws, e);
        lemma_item_made(c, ws, i, e);
        assert(item_is_made(m, ws, i)) by {
            reveal(item_is_made);
        }
        reveal(extra_right);
        reveal(work_right);
    }
    assert(list_made(m, ws)) by {
        reveal(works_right);
        reveal(list_made);
    }
    lemma_hosts_bind_from::<B, K>(c.p.host.0, c.p.host.1, ws, frame_args(c.frame));
}

/// For one item: its slot or its source is what the runner requires.
pub(super) proof fn lemma_item_made<B: Backend, K: HostKernel<B>>(
    c: WorksOf<B, K>,
    ws: Seq<EventWork>,
    i: int,
    e: SessionInput,
)
    requires
        works_from(c),
        0 <= i < ws.len() == c.x.events.events@.len(),
        work_right(
            *c.x.deployment,
            c.x.plan as int,
            c.x.events.events@,
            i,
            (c.frame, c.p.side_indices, e),
            ws[i],
        ),
        extra_right::<B, K>(c.p.host, c.po().spec_host_units()[c.host], c.x, i, c.frame, e),
        slot_right(c.x, i, ws, e),
    ensures
        item_made(c.made(), ws, i, e),
{
    reveal(item_made);
    reveal(item_is_made);
    reveal(slot_right);
    if let SessionInput::Host { unit, from, .. } = e {
        reveal(works_from);
        assert(unit < c.p.host.1.len()) by {
            reveal(extra_right);
        }
        let (raw, q, pe) = (*c.x.deployment, c.a.plan, c.x.events.events@);
        assert(c.x.read_sources.of@[i] is Host) by {
            reveal(extra_right);
        }
        assert(fill_home(raw.plans@[q].frame, c.p.sides.devices(), pe, i, c.x.read_sources.of@[i]));
        assert(pe[i].doing is Host);
        let b = c.x.read_sources.of@[i]->buffer;
        assert(given_at(c.x.host_buffer_bytes@, b, c.frame, from.range(), from@) && from.sid()
            == c.p.sides.sid()) by {
            reveal(extra_right);
            reveal(record_works::of_given);
        }
        assert(from.range().device() == DeviceId(owner_device_id(pe[i].owner) as nat)) by {
            reveal(given_at);
            reveal(part_of);
            reveal(frame_fits);
            lemma_state(c.p, c.d);
            lemma_opened_plan::<B, K>(c.p.opened.0, c.p.opened.1, c.p.host.0, q);
            lemma_plan_frame(raw, q);
            lemma_buffer_row(c.d, q, raw.plans@[q].frame, frame_args(c.frame), b);
        }
    }
}

/// For arguments that fit the plan, buffer `b` is on the device of its allocation.
pub(super) proof fn lemma_buffer_row(d: Deployment, q: int, f: FrameData, args: Args, b: u64)
    requires
        0 <= q && args_ok(d, q as nat, args) && d.plans[q].frame == f.den(),
        b < f.buffers@.len() && f.buffers@[b as int].alloc < f.allocs@.len(),
    ensures
        args.base[BufferId(b as nat)].device == DeviceId(
            f.allocs@[f.buffers@[b as int].alloc as int].device as nat,
        ),
{
    let (g, x) = (f.den(), BufferId(b as nat));
    assert(g.buffers.contains_key(x) && g.allocs[g.buffers[x].alloc].device == DeviceId(
        f.allocs@[f.buffers@[b as int].alloc as int].device as nat,
    )) by {
        reveal(FrameData::den);
    }
}

/// The frame of plan `q` in the deployment is the one of the plan data.
pub(super) proof fn lemma_plan_frame(raw: DeploymentData, q: int)
    requires
        0 <= q < raw.plans@.len(),
    ensures
        raw.den().plans[q].frame == raw.plans@[q].frame.den(),
{
    reveal(coral_plan_ir::data::PlanData::den);
}

/// If arguments fit the plan and have integers only for its parameters, they have one for each
/// parameter, in its range.
pub(super) proof fn lemma_ints_fit(d: Deployment, q: int, f: FrameData, args: Args)
    requires
        0 <= q && args_ok(d, q as nat, args) && d.plans[q].frame == f.den(),
        forall|p: ParamId| #[trigger]
            args.ints.contains_key(p) ==> d.plans[q].frame.params.contains_key(p),
    ensures
        params_fit(f, args),
{
    let g = f.den();
    assert forall|i: int|
        #![trigger f.params@[i]]
        #![trigger args.ints.contains_key(ParamId(i as nat))]
        0 <= i < f.params@.len() implies args.ints.contains_key(ParamId(i as nat)) && f.params@[i].0
        <= args.ints[ParamId(i as nat)] <= f.params@[i].1 by {
        let p = ParamId(i as nat);
        assert(g.params.contains_key(p) && g.params[p].lo == f.params@[i].0 && g.params[p].hi
            == f.params@[i].1) by {
            reveal(FrameData::den);
        }
    }
    assert forall|p: ParamId| #[trigger] args.ints.contains_key(p) implies p.0
        < f.params@.len() by {
        reveal(FrameData::den);
    }
    reveal(params_fit);
}

/// A list without a readback has no outbox.
pub(super) proof fn lemma_no_backs(ws: Seq<EventWork>, n: int)
    requires
        0 <= n <= ws.len(),
        forall|i: int| 0 <= i < ws.len() ==> !((#[trigger] ws[i]).work is Read),
    ensures
        listed_events(ws, true, n).len() == 0,
    decreases n,
{
    if n > 0 {
        lemma_no_backs(ws, n - 1);
        lemma_listed_step(ws, n - 1);
    } else {
        lemma_listed_step(ws, 0);
    }
}

/// An item is a readback for the host's read exactly if the plan's event is a readback and the
/// record is not a copy. It copies to or from a host cache slot exactly if the record is a copy.
pub(super) proof fn lemma_read_or_kept<B: Backend, K: HostKernel<B>>(
    c: WorksOf<B, K>,
    ws: Seq<EventWork>,
    i: int,
)
    requires
        works_from(c),
        works_right::<B, K>(
            c.p.host,
            c.po().spec_host_units()[c.host],
            c.x,
            (c.frame, c.p.side_indices),
            ws,
        ),
        0 <= i < ws.len(),
    ensures
        ws[i].work is Read <==> c.x.events.events@[i].doing is Read && !c.x.copies,
        (ws[i].work is Keep || ws[i].work is RestoreCopy) == c.x.copies,
{
    let (hu, at) = (c.po().spec_host_units()[c.host], (c.frame, c.p.side_indices));
    reveal(works_right);
    assert(item_right::<B, K>(c.p.host, hu, c.x, i, at, ws));
    reveal(item_right);
    let e = choose|e: SessionInput| #[trigger]
        work_right(*c.x.deployment, c.x.plan as int, c.x.events.events@, i, (at.0, at.1, e), ws[i])
            && extra_right::<B, K>(c.p.host, hu, c.x, i, at.0, e) && slot_right(c.x, i, ws, e);
    reveal(works_from);
    assert(fill_home(
        c.x.deployment.plans@[c.a.plan].frame,
        c.p.sides.devices(),
        c.x.events.events@,
        i,
        c.x.read_sources.of@[i],
    ));
    reveal(extra_right);
    reveal(work_right);
    let pe = c.x.events.events@;
    if c.x.copies {
        assert forall|k: int| 0 <= k < pe.len() implies (#[trigger] pe[k]).doing is Upload
            || pe[k].doing is Read by {
            lemma_copy_entry(pe, k);
        }
        // A fill is host code, and the plan of a copy has none, so no fill feeds an upload of it.
        if pe[i].doing is Upload && pe[i].doing->Upload_from is Unit {
            lemma_upload_filled(pe, i);
        }
    }
}

/// The list of a record that is not a copy uses no host cache slot.
pub(super) proof fn lemma_no_host_cache_slot<B: Backend, K: HostKernel<B>>(
    c: WorksOf<B, K>,
    ws: Seq<EventWork>,
)
    requires
        works_from(c) && !c.x.copies,
        works_right::<B, K>(
            c.p.host,
            c.po().spec_host_units()[c.host],
            c.x,
            (c.frame, c.p.side_indices),
            ws,
        ),
    ensures
        no_host_cache_slot(ws),
{
    reveal(no_host_cache_slot);
    assert forall|i: int| 0 <= i < ws.len() implies !((#[trigger] ws[i]).work is Keep) && !(
    ws[i].work is RestoreCopy) by {
        lemma_read_or_kept(c, ws, i);
    }
}

/// **The runner may take the list**, and every host unit in it is followed by its upload.
pub(super) proof fn lemma_works_go<B: Backend, K: HostKernel<B>>(
    c: WorksOf<B, K>,
    ws: Seq<EventWork>,
)
    requires
        works_from(c),
        works_right::<B, K>(
            c.p.host,
            c.po().spec_host_units()[c.host],
            c.x,
            (c.frame, c.p.side_indices),
            ws,
        ),
    ensures
        events_in_order(c.p.next, ws) && works_fit(ws, c.p.host.1.len(), c.p.sides),
        hosts_bind::<B, K>(c.p.host.0, c.p.host.1, ws, frame_args(c.frame)),
        host_units_have_uploads(ws) && read_lands(c.p.opened.0, c.a.plan, ws),
{
    let m = c.made();
    lemma_works_made(c, ws);
    reveal(works_from);
    lemma_state(c.p, c.d);
    lemma_state_lists(c.p, c.d, c.a.plan);
    lemma_opened_plan::<B, K>(c.p.opened.0, c.p.opened.1, c.p.host.0, c.a.plan);
    lemma_runs_on(c.p.sides, c.d);
    lemma_made_in_order(m, ws, c.p.next);
    assert(works_fit(ws, m.n, m.s)) by {
        reveal(frame_fits);
        reveal(last_fill_first);
        assert forall|k: int, x: int|
            #![trigger m.pe[k], m.s.devices()[x]]
            0 <= k < m.pe.len() && 0 <= x < m.s.devices().len() && (
            m.pe[k].doing matches PlanDoing::Host { feeds, .. } && feeds < m.pe.len()
                && m.s.devices()[x].view().device == DeviceId(
                owner_device_id(m.pe[feeds as int].owner) as nat,
            )) implies m.s.devices()[x].view().host == DeviceId(
            owner_device_id(m.pe[k].owner) as nat,
        ) by {
            assert(fill_home(
                c.x.deployment.plans@[c.a.plan].frame,
                c.p.sides.devices(),
                m.pe,
                k,
                c.x.read_sources.of@[k],
            ));
        }
        lemma_made_fits(m, ws);
    }
    assert(host_units_have_uploads(ws)) by {
        reveal(host_units_have_uploads);
        reveal(list_made);
        assert forall|i: int| 0 <= i < ws.len() && (#[trigger] ws[i]).work is Host implies exists|
            j: int,
        |
            i < j < ws.len() && (#[trigger] ws[j]).work is Upload by {
            reveal(item_made);
            reveal(item_is_made);
            reveal(work_right);
            assert(item_is_made(m, ws, i));
            let e = choose|e: SessionInput| #[trigger] item_made(m, ws, i, e);
            lemma_fill_fed(m.pe, i);
            let j = m.pe[i].doing->Host_feeds as int;
            assert(item_is_made(m, ws, j));
            let g = choose|g: SessionInput| #[trigger] item_made(m, ws, j, g);
            assert(m.pe[j].doing matches PlanDoing::Upload { from: UploadFrom::Unit { .. }, .. })
                by {
                lemma_uploads_fed(m.pe, i, j);
            }
            assert(ws[j].work is Upload);
        }
    }
    assert(read_lands(c.p.opened.0, c.a.plan, ws)) by {
        assert forall|i: int| #![trigger ws[i]] #![trigger m.pe[i]] 0 <= i < ws.len() implies (
        ws[i].work is Read <==> m.pe[i].doing is Read && !c.x.copies) by {
            lemma_read_or_kept(c, ws, i);
        }
        assert(ws.len() == m.pe.len()) by {
            reveal(list_made);
        }
        reveal(readback_count_matches_plan);
        if c.x.copies {
            // An offload leaves its bytes in a host cache slot, so no item is a readback for the
            // host's read.
            lemma_no_backs(ws, ws.len() as int);
        } else {
            lemma_backs_listed(m.pe, ws, ws.len() as int);
        }
        assert(readback_count_matches_plan(c.po(), readback_count(m.pe, m.pe.len() as int)));
        reveal(read_lands);
    }
}

/// Item `i` is on the side of its event's device, and names what the plan puts before that event.
pub(super) proof fn lemma_item_row<B: Backend, K: HostKernel<B>>(
    c: WorksOf<B, K>,
    ws: Seq<EventWork>,
    i: int,
)
    requires
        works_from(c),
        list_made(c.made(), ws),
        0 <= i < ws.len(),
    ensures
        item_of(*c.x.deployment, c.a.plan, c.p.sides.devices(), c.x.events.events@[i], ws[i]),
{
    let (m, p, w) = (c.made(), c.x.events.events@[i], ws[i]);
    let ls = event_data(*c.x.deployment, c.a.plan, p.unit as int, p.local as int).launches@;
    assert(c.x.plan == c.a.plan) by {
        reveal(works_from);
    }
    assert(item_is_made(m, ws, i)) by {
        reveal(list_made);
    }
    assert(maps_owner(c.p.side_indices, p.owner, w.owner) && (p.doing is Launch
        <==> w.work is Launch) && (p.doing is Launch ==> w.work->Launch_0@ == ls) && w.unit as int
        == p.unit as int && w.local as int == p.local as int && w.after@ == plan_before(
        c.x.deployment.den(),
        c.x.plan as nat,
        p.unit as int,
        p.local as int,
    )) by {
        reveal(item_is_made);
        reveal(item_made);
        reveal(work_right);
    }
    assert(w.owner matches LogOwner::Device(t) ==> t < c.p.sides.devices().len()
        && c.p.sides.devices()[t as int].view().device == DeviceId(owner_device_id(p.owner) as nat))
        by {
        lemma_row_side(c, p, w.owner);
    }
    reveal(maps_owner);
    reveal(item_of);
}

/// If the map gives a GPU for a plan's row, it is the GPU of that row.
pub(super) proof fn lemma_row_side<B: Backend, K: HostKernel<B>>(
    c: WorksOf<B, K>,
    p: PlanEvent,
    owner: LogOwner,
)
    requires
        works_from(c),
        maps_owner(c.p.side_indices, p.owner, owner),
    ensures
        owner matches LogOwner::Device(t) ==> t < c.p.sides.devices().len()
            && c.p.sides.devices()[t as int].view().device == DeviceId(
            owner_device_id(p.owner) as nat,
        ),
{
    assert(path_state(c.p, c.d) && c.p.opened.1.raw == *c.x.deployment && 0 <= c.a.plan
        < c.x.deployment.plans@.len()) by {
        reveal(works_from);
    }
    lemma_event_parts(*c.x.deployment, c.a.plan, 0, 0, p.owner);
    if let LogOwner::Device(t) = owner {
        assert(side_indices::indices_right(c.p.side_indices, c.p.sides)) by {
            lemma_state_lists(c.p, c.d, c.a.plan);
        }
        assert(t < c.p.sides.devices().len() && c.p.sides.devices()[t as int].view().device.0 as u64
            == owner_device_id(p.owner)) by {
            reveal(maps_owner);
            reveal(side_indices::indices_right);
            reveal(side_indices::ids_mapped);
            assert(side_indices::device_ids(c.p.sides)[t as int] == owner_device_id(p.owner));
        }
        assert(is_device(c.d, c.p.sides.devices()[t as int].view().device) && c.x.deployment.den()
            == c.d) by {
            lemma_state(c.p, c.d);
            lemma_opened_plan::<B, K>(c.p.opened.0, c.p.opened.1, c.p.host.0, c.a.plan);
            lemma_runs_on(c.p.sides, c.d);
        }
        assert(c.d.devices.len() == c.x.deployment.devices@.len() && c.x.deployment.devices@.len()
            == c.x.deployment.devices.len()) by {
            reveal(DeploymentData::den);
        }
    }
}

/// **The captured list may be submitted with its slices**: in those pieces, and each slice fits,
/// whichever of them a call names.
pub(super) proof fn lemma_works_replay<B: Backend, K: HostKernel<B>>(
    c: WorksOf<B, K>,
    ws: Seq<EventWork>,
)
    requires
        works_from(c),
        list_made(c.made(), ws),
        c.p.replays[c.a.plan].slices@.len() > 0 && *c.x.events == c.p.replays[c.a.plan].events,
        places_kept(c.p.replays[c.a.plan].places@, c.frame.bases@),
    ensures
        list_is_plans_grouped(c.p, c.a.plan, ws),
        pieces_in(
            c.p.opened.1.raw,
            c.a.plan,
            c.p.replays[c.a.plan].events.events@,
            c.p.replays[c.a.plan].slices@,
        ),
        c.p.replays[c.a.plan].loose || slices_cover(ws, c.p.replays[c.a.plan].slices@),
        forall|runs: ReplaySlices<B>|
            slices_are_among(runs.at@, c.p.replays[c.a.plan].slices@) && *runs.graphs == c.p.graphs
                ==> #[trigger] runs_fit(c.p.sides, (c.p.next, c.frame, ws), runs),
{
    let (raw, q, devs, x, rec) = (
        *c.x.deployment,
        c.a.plan,
        c.p.sides.devices(),
        c.p.replays[c.a.plan],
        (c.p.next, c.frame, ws),
    );
    assert(raw == c.p.opened.1.raw && 0 <= q < raw.plans@.len() && path_state(c.p, c.d)) by {
        reveal(works_from);
    }
    assert(runs_grouped(raw, q, devs, x, rec)) by {
        assert forall|i: int| 0 <= i < ws.len() implies item_of(
            raw,
            q,
            devs,
            x.events.events@[i],
            #[trigger] ws[i],
        ) by {
            lemma_item_row(c, ws, i);
        }
        assert(params_fit(raw.plans@[q].frame, frame_args(c.frame))) by {
            reveal(works_from);
            reveal(frame_fits);
            lemma_state(c.p, c.d);
            lemma_opened_plan::<B, K>(c.p.opened.0, c.p.opened.1, c.p.host.0, q);
            lemma_plan_frame(raw, q);
            lemma_ints_fit(c.d, q, raw.plans@[q].frame, frame_args(c.frame));
        }
        reveal(list_made);
        reveal(runs_grouped);
    }
    lemma_state_lists(c.p, c.d, q);
    assert(list_is_plans_grouped(c.p, q, ws)) by {
        reveal(runs_grouped);
        reveal(list_is_plans_grouped);
    }
    reveal(plan_replays);
    assert forall|runs: ReplaySlices<B>|
        slices_are_among(runs.at@, x.slices@) && *runs.graphs
            == c.p.graphs implies #[trigger] runs_fit(c.p.sides, rec, runs) by {
        reveal(slices_are_among);
        assert forall|n: int| 0 <= n < runs.at@.len() implies slice_fits(
            devs,
            c.p.graphs,
            rec,
            #[trigger] runs.at@[n],
        ) by {
            assert(x.slices@.contains(runs.at@[n]));
            let m = choose|m: int|
                0 <= m < x.slices@.len() && #[trigger] x.slices@[m] == runs.at@[n];
            assert(slice_fits(devs, c.p.graphs, rec, x.slices@[m]));
        }
        reveal(slice_fits);
        lemma_runs_fit_from(c.p.sides, rec, runs);
    }
}

} // verus!
