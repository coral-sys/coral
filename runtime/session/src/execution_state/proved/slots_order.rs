//! **The order half of the slots' history**: which part used which slot or outbox (`touches_are`),
//! what each use waited for and knew (`range_waits`, `range_knew`), and that two parts of two
//! records which share host memory are joined by those waits (`host_parts_ordered`). `slots.rs` has
//! the other half, what the logs may store, and joins the two.
//!
//! | Lemma | Gives |
//! | --- | --- |
//! | `lemma_touches_known` | the touches of the path's lists, their waits, and that each range is a whole home on a host row |
//! | `lemma_slots_order` | `host_parts_ordered`, from those, the homes that the events use (`logged_ranges_used`) and the one log of each kind of use |
//!
//! `logged_ranges_used` says nothing of a host unit that only reads a buffer which its plan writes.
//! That buffer is an outbox, and the unit is the plan's read of an exit fact (`lemma_box_reader`).
//! A record brings back as many outboxes as its plan has such reads, which is one at most, and that
//! read has its host to itself.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::super::clauses::*;
#[cfg(verus_keep_ghost)]
use super::launches::from_host;
#[cfg(verus_keep_ghost)]
use super::slots::{logged_ranges_used, item_is, lemma_logged_from, moves_host, plan_facts, read_is};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::args_given::{home_at, range_from_open, ranges_from_open};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::built::{built, built_item, to_host};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::planned::{
    exits_of, lemma_exits_on_hosts, item_copies, lemma_planned_alone, lemma_planned_cover,
    lemma_planned_no_read, lemma_planned_single, lemma_some_run, record_planned, runs_as,
    works_planned,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::homes::opened::host_row;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::kept_args::memory_of;
use coral_runtime_execution::session::homes::AllocationRange;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::homes::{allocation_bytes, is_source, one_memory_apart};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_writes::placed::{
    lemma_kept_not_source, lemma_sources_placed,
};
use coral_runtime_execution::session::host_writes::SessionPlaces;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_writes::{
    buffer_written, range_is_no_source, host_buffer_made_at_open, records_placed,
    sources_unwritten, written_ranges_listed, lemma_writes_miss, src_outside,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::inbox_names::allocation_ranges_below;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::readout_facts;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::writes_miss_any;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_ok::{
    lemma_copy_off_hosts, lemma_kept_readbacks, lemma_opened_orders, opened_ok, plan_ok,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{lemma_host_reads_kept, lemma_slot_home};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_path, lemma_state, path_holds, path_state};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::homes::lemma_records_names_apart;
use coral_runtime_execution::session::path::view::{PathLists, PathView};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::rules::host_homes::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::rules::slots_kept::one_entry;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::lemma_records_are;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::buffers::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::host_live::host_parts_ordered;
use coral_runtime_runner::host_units::{HostWork, PlanRead};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::host_units::{host_units_ok, lemma_work_reads, work_ok};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::plan_meet::reads::{lemma_read_alone, reads_have_own_hosts};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::plan_meet::{
    event_at, events_in, lemma_host_only_all, lemma_read_of, lemma_runs_on_launch, read_of,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::between::{lemma_reads_listed, listed_events};
use coral_runtime_runner::runner::record::kept::{LoggedHostRead, InvocationSubmission};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::kept::{lemma_logged_entry, lemma_submission_logged};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::last_use::pairs::{
    item_touch, lemma_one_owner_id, lemma_slots_in_logs, lemma_uses_in_logs, sent_item, touches_are,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::last_use::uses;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::edges::items_no_read;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::one_owner::{
    item_single, lemma_same_item, one_owner, works_single,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::lemma_listed_number;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::{
    lemma_listed_entries, lemma_listed_logged, lemma_read_listed_terms, lemma_reads_named_at,
    listed,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::reads_planned::{
    lemma_read_planned_terms, lemma_reads_planned_at,
};
use coral_runtime_runner::runner::record::Doing;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{lemma_item_parts, occurrence, owner_id, owner_in};
use coral_runtime_runner::runner::sides::Sides;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::logged_all::{
    covers_parts, exit_reads_on_hosts, has_item_on_device, records_cover,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::owner_order::lemma_owner_log;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::meets::plan::lemma_copy_planned;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::meets::run::lemma_copy_touches;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::peer_writes::{
    lemma_peer_one_write, lemma_peer_pointers, lemma_upload_off_host,
};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::{copies_ok};
use coral_plan_ir::data::{DeploymentData, FrameData, ViewData};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::devices::{lemma_contract_den, lemma_plan_den, lemma_unit_contract};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::{lemma_event_den, lemma_launch_den};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::host_reads::{copies_block, host_read_unit, last_writer, plain_block};
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::AtomicEvent;
use coral_spec::execution::memory::{Addr, BufferId, DeviceId, View as ExitView};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::plans_run;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- 1. Which part used what
/// Record `q` is its plan's in some run: its arguments fit the plan, and each item is an event of
/// it.
proof fn lemma_record_built<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    q: int,
) -> (r: Run)
    requires
        path_state(p, d),
        0 <= q < p.lists.0.len(),
    ensures
        runs_as(r, p.lists.0[q].k, p.lists.2[q]),
        args_ok(d, p.lists.2[q].plan, p.lists.2[q].args),
        forall|i: int|
            0 <= i < p.lists.0[q].ws.len() ==> #[trigger] built_item::<B, K>(
                d,
                r,
                p.sides,
                p.host,
                p.lists.0[q].k,
                p.lists.0[q].ws,
                i,
            ),
{
    let (l, k, ws) = (p.lists, p.lists.0[q].k, p.lists.0[q].ws);
    lemma_state(p, d);
    let r = lemma_some_run(k, l.2[q]);
    assert(built::<B, K>(d, r, p.sides, p.host, k, ws)) by {
        reveal(works_planned);
        let of = (l.0, l.2);
        assert(record_planned(d, p.sides, p.host, p.opened.0, of.0[q].k, of.1[q], of.0[q].ws));
        reveal(record_planned);
        assert(runs_as(r, k, l.2[q]));
    }
    reveal(built);
    r
}

/// The event of an item launches on the item's device.
proof fn lemma_on_its_row<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    q: int,
    i: int,
)
    requires
        path_state(p, d),
        0 <= q < p.lists.0.len(),
        0 <= i < p.lists.0[q].ws.len(),
    ensures
        ({
            let w = p.lists.0[q].ws[i];
            launched_on(
                contract_of(d, p.lists.2[q].plan, w.unit as int).events[w.local as int],
                owner_id(p.sides, w.owner),
            )
        }),
{
    let (k, w) = (p.lists.0[q].k, p.lists.0[q].ws[i]);
    let r = lemma_record_built(p, d, q);
    assert(built_item::<B, K>(d, r, p.sides, p.host, p.lists.0[q].k, p.lists.0[q].ws, i));
    lemma_item_parts(p.sides, k, w);
    reveal(built_item);
    let at = occurrence(k, w);
    assert(parts(d, r, at).contains(owner_id(p.sides, w.owner)) == launched_on(
        event_of(d, r, at),
        owner_id(p.sides, w.owner),
    ));
}

/// **An item that is no launch is the only sent item of its occurrence**: it runs on one device,
/// and a device's log has an occurrence once.
proof fn lemma_one_item<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    u: (int, int),
    v: (int, int),
    e: EventRef,
)
    requires
        path_state(p, d),
        sent_item(p.lists.0, u.0, u.1, e) && sent_item(p.lists.0, v.0, v.1, e),
        !(p.lists.0[u.0].ws[u.1].work is Launch),
    ensures
        u == v,
{
    let (l, k) = (p.lists, e.step);
    lemma_state(p, d);
    lemma_listed_number(p.host, p.sides, l, d);
    lemma_listed_logged(p.host, p.sides, l, d);
    lemma_listed_entries(p.host, p.sides, l, d);
    lemma_item_parts(p.sides, l.0[u.0].k, l.0[u.0].ws[u.1]);
    lemma_item_parts(p.sides, l.0[v.0].k, l.0[v.0].ws[v.1]);
    assert(l.0[u.0].k == u.0 && l.0[v.0].k == v.0);
    let q = u.0;
    let (w, w2) = (l.0[q].ws[u.1], l.0[q].ws[v.1]);
    lemma_submission_logged(p.sides, l.0, q, u.1);
    lemma_submission_logged(p.sides, l.0, q, v.1);
    lemma_on_its_row(p, d, q, v.1);
    lemma_planned_single(d, p.sides, p.host, p.opened.0, (l.0, l.2));
    assert(one_owner(d, l.2[q].plan, w.unit as nat, w.local as nat, owner_id(p.sides, w.owner)))
        by {
        reveal(works_single);
        assert(item_single(
            d,
            l.2[q].plan,
            l.0[q].ws[u.1],
            owner_id(p.sides, l.0[q].ws[u.1].owner),
        ));
    }
    assert(owner_id(p.sides, w2.owner) == owner_id(p.sides, w.owner)) by {
        reveal(one_owner);
    }
    lemma_one_owner_id(p.sides, w.owner, w2.owner);
    lemma_same_item(l.0[q].k, l.0[q].ws, u.1, v.1);
}

/// **No item is of a unit that reads an exit fact**: the host makes that read after the record.
proof fn lemma_no_exit_item<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    q: int,
    i: int,
)
    requires
        path_state(p, d),
        0 <= q < p.lists.0.len(),
        0 <= i < p.lists.0[q].ws.len(),
    ensures
        !read_of(exits_of(p.opened.0)(p.lists.2[q].plan as int), p.lists.0[q].ws[i].unit as int),
{
    lemma_state(p, d);
    lemma_planned_no_read(d, p.sides, p.host, p.opened.0, (p.lists.0, p.lists.2));
    reveal(items_no_read);
}

/// The unit of a listed host read is one that verified startup listed as a read of its record's
/// plan.
proof fn lemma_read_unit<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment, x: int)
    requires
        path_state(p, d),
        0 <= x < p.lists.1.len(),
    ensures
        read_of(
            exits_of(p.opened.0)(p.lists.2[p.lists.1[x].at.step as int].plan as int),
            p.lists.1[x].at.unit as int,
        ),
{
    lemma_host_reads_kept(p, d);
    assert(p.lists.1[x] == p.lists.1[x]);
}

/// **No sent item is a listed host read.**
proof fn lemma_item_no_read<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    u: (int, int),
    x: int,
    e: EventRef,
)
    requires
        path_state(p, d),
        sent_item(p.lists.0, u.0, u.1, e),
        0 <= x < p.lists.1.len(),
    ensures
        p.lists.1[x].at != e,
{
    lemma_state(p, d);
    lemma_listed_number(p.host, p.sides, p.lists, d);
    lemma_no_exit_item(p, d, u.0, u.1);
    lemma_read_unit(p, d, x);
    lemma_item_parts(p.sides, p.lists.0[u.0].k, p.lists.0[u.0].ws[u.1]);
    assert(p.lists.0[u.0].k == u.0);
}

/// **A record brings back one outbox at most**: as many as its plan has reads of exit facts, which
/// is one at most. The plan of a record that brings one back has such a read.
proof fn lemma_one_box<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    q: int,
    i: int,
    i2: int,
)
    requires
        path_state(p, d),
        plan_facts(p, d),
        0 <= q < p.lists.0.len(),
        0 <= i < p.lists.0[q].ws.len() && p.lists.0[q].ws[i].work is Read,
        0 <= i2 < p.lists.0[q].ws.len() && p.lists.0[q].ws[i2].work is Read,
    ensures
        i == i2,
        p.opened.0.spec_plans()[p.lists.2[q].plan as int].spec_plan_host_reads().len() == 1,
{
    let (ws, pl) = (p.lists.0[q].ws, p.lists.2[q].plan as int);
    lemma_state(p, d);
    lemma_listed_number(p.host, p.sides, p.lists, d);
    lemma_plan_listed(p, d, q);
    lemma_host_reads_kept(p, d);
    lemma_opened_orders::<B, K>(p.opened.0, p.opened.1, p.host.0, exits_of(p.opened.0));
    let xs = exits_of(p.opened.0);
    let rs = listed_events(ws, true, ws.len() as int);
    assert(rs.len() == xs(pl).len() && xs(pl).len() <= 1) by {
        assert(p.lists.0[q].ws == ws);
    }
    lemma_reads_listed(ws, ws.len() as int);
    let (j, j2) = (
        choose|j: int| 0 <= j < rs.len() && rs[j] == i as nat,
        choose|j: int| 0 <= j < rs.len() && rs[j] == i2 as nat,
    );
    assert(rs.contains(i as nat) && rs.contains(i2 as nat));
    assert(j == 0 && j2 == 0);
}

/// The outbox of a listed host read is the one that its own record brought back: the sent item, a
/// readback.
proof fn lemma_read_box<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    x: int,
) -> (i: int)
    requires
        path_state(p, d),
        0 <= x < p.lists.1.len(),
    ensures
        ({
            let (l, y) = (p.lists, p.lists.1[x]);
            &&& y.at.step < l.0.len() && 0 <= i < l.0[y.at.step as int].placed.len() && i
                < l.0[y.at.step as int].ws.len()
            &&& l.0[y.at.step as int].ws[i].work matches Doing::Read { dst, .. } && dst == y.src
        }),
{
    lemma_state(p, d);
    lemma_listed_number(p.host, p.sides, p.lists, d);
    reveal(listed);
    lemma_reads_named_at(p.sides, p.lists.0, p.lists.1, x);
    let (q, i) = lemma_read_listed_terms(p.sides, p.lists.0, p.lists.1[x]);
    assert(p.lists.0[q].k == q);
    i
}

/// **`touch_of` is what the lists did with their slots and outboxes.**
proof fn lemma_touches<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d),
        plan_facts(p, d),
    ensures
        touches_are((p.lists.0, p.lists.1), touch_of(p.lists)),
{
    let (l, t) = (p.lists, touch_of(p.lists));
    reveal(touches_are);
    reveal(item_touch);
    assert forall|q: int, i: int, e: EventRef| #[trigger] sent_item(l.0, q, i, e) implies t(e)
        == item_touch(l.0[q], i) by {
        let (q2, i2) = choose|q: int, i: int| sent_item(l.0, q, i, e);
        assert(sent_item(l.0, q2, i2, e) && t(e) == item_touch(l.0[q2], i2));
        if !(l.0[q].ws[i].work is Launch) {
            lemma_one_item(p, d, (q, i), (q2, i2), e);
        } else if !(l.0[q2].ws[i2].work is Launch) {
            lemma_one_item(p, d, (q2, i2), (q, i), e);
        }
    }
    assert forall|x: int| 0 <= x < l.1.len() implies t((#[trigger] l.1[x]).at) == Some(
        Touch { range: l.1[x].src.addrs(), writes: false },
    ) by {
        let e = l.1[x].at;
        assert forall|q: int, i: int| !sent_item(l.0, q, i, e) by {
            if sent_item(l.0, q, i, e) {
                lemma_item_no_read(p, d, (q, i), x, e);
            }
        }
        let y = choose|y: int| 0 <= y < l.1.len() && (#[trigger] l.1[y]).at == e;
        let (i, j) = (lemma_read_box(p, d, x), lemma_read_box(p, d, y));
        lemma_one_box(p, d, e.step as int, i, j);
    }
    assert forall|e: EventRef| (#[trigger] t(e)) is Some implies (exists|q: int, i: int| #[trigger]
        sent_item(l.0, q, i, e)) || exists|x: int|
        0 <= x < l.1.len() && (#[trigger] l.1[x]).at == e by {
        if exists|q: int, i: int| sent_item(l.0, q, i, e) {
            let (q, i) = choose|q: int, i: int| sent_item(l.0, q, i, e);
            assert(sent_item(l.0, q, i, e));
        }
    }
}

/// A touched range is a slot that a sent item used.
proof fn lemma_touch_used<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    e: EventRef,
) -> (u: (int, int))
    requires
        path_state(p, d),
        touches_are((p.lists.0, p.lists.1), touch_of(p.lists)),
        touch_of(p.lists)(e) is Some,
    ensures
        0 <= u.0 < p.lists.0.len() && uses(p.lists.0, touch_of(p.lists)(e)->Some_0.range, u),
{
    let (l, t) = (p.lists, touch_of(p.lists));
    lemma_state(p, d);
    lemma_uses_in_logs(p.host, p.sides, l, d, t);
    choose|u: (int, int)| 0 <= u.0 < l.0.len() && #[trigger] uses(l.0, t(e)->Some_0.range, u)
}

/// **Which part used what, and what it waited for and knew.** It names no run.
pub(crate) proof fn lemma_touches_known<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
)
    requires
        path_state(p, d),
        plan_facts(p, d),
    ensures
        touches_are((p.lists.0, p.lists.1), touch_of(p.lists)),
        range_waits(p.sides.logs(), touch_of(p.lists)) && range_knew(
            p.sides.logs(),
            p.sides.sid(),
            touch_of(p.lists),
        ),
        range_one_queue(p.sides.logs(), touch_of(p.lists)),
        touches_listed(touch_of(p.lists), p.homes.at_open()),
        uses_on_host(d, touch_of(p.lists)),
{
    let (l, t, raw, made) = (p.lists, touch_of(p.lists), p.opened.1.raw, p.homes.at_open());
    lemma_state(p, d);
    lemma_touches(p, d);
    lemma_slots_in_logs(p.host, p.sides, l, d, t);
    assert(touches_listed(t, made)) by {
        reveal(touches_listed);
        assert forall|e: EventRef| (#[trigger] t(e)) is Some implies exists|n: int|
            0 <= n < made.len() && t(e)->Some_0.range == allocation_bytes(#[trigger] made[n]) by {
            let u = lemma_touch_used(p, d, e);
            let n = lemma_slot_home(raw, l.0, made, t(e)->Some_0.range, u);
            assert(t(e)->Some_0.range == allocation_bytes(made[n]));
        }
    }
    assert(uses_on_host(d, t)) by {
        reveal(uses_on_host);
        assert forall|e: EventRef, a: Addr|
            (#[trigger] t(e)) is Some && #[trigger] t(e)->Some_0.range.contains(a) implies is_host(
            d.devices,
            a.device,
        ) by {
            let u = lemma_touch_used(p, d, e);
            let n = lemma_slot_home(raw, l.0, made, t(e)->Some_0.range, u);
            lemma_host_row(p, d, made[n].device);
        }
    }
}

/// A host of the plan data is a host of the deployment.
proof fn lemma_host_row<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment, x: u64)
    requires
        plan_facts(p, d),
        host_row(p.opened.1.raw, x),
    ensures
        is_host(d.devices, DeviceId(x as nat)),
{
    let raw = p.opened.1.raw;
    assert(raw.den() == d);
    assert(d.devices[x as int] == raw.devices@[x as int].den()) by {
        reveal(DeploymentData::den);
    }
}

// ---------------------------------------------------------------- 2. A buffer that its plan
// writes, and who else names it
/// Event `(u, j)` of plan `q` names host buffer `b`, which lies in a slot, and does not write it.
spec fn only_reads(d: Deployment, q: nat, u: int, j: int, b: BufferId) -> bool {
    names_host_buffer(d, q, u, j, b) && !event_writes_buffer(contract_of(d, q, u).events[j], b)
        && slot_or_outbox(d, q, b)
}

/// The event touches no buffer but these two, and writes the second alone. Opaque, so that it
/// passes the path's facts as one fact.
#[verifier::opaque]
spec fn two_ends(e: AtomicEvent, two: (BufferId, BufferId)) -> bool {
    &&& forall|x: BufferId| #[trigger] event_touches(e, x) ==> x == two.0 || x == two.1
    &&& forall|x: BufferId| #[trigger] event_writes_buffer(e, x) ==> x == two.1
}

/// If `ends` are a buffer that the event touches and one that it writes, on two devices, then a
/// buffer `b` that it touches and does not write is the first of them.
proof fn lemma_end_read(
    e: AtomicEvent,
    f: ArgFrame,
    two: (BufferId, BufferId),
    ends: (BufferId, BufferId),
    b: BufferId,
)
    requires
        two_ends(e, two),
        event_touches(e, ends.0) && event_writes_buffer(e, ends.1) && buffer_device(f, ends.0)
            != buffer_device(f, ends.1),
        event_touches(e, b) && !event_writes_buffer(e, b),
    ensures
        ends.0 == b,
{
    reveal(two_ends);
}

/// **A driver copy that only reads a host buffer is an upload**: its other end is on its GPU, and
/// it writes that one.
proof fn lemma_copy_only_reads<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    e: EventRef,
    b: BufferId,
)
    requires
        path_holds(p, d, r),
        plan_facts(p, d),
        is_event(d, r, e),
        only_reads(d, r.invocations[e.step as int].plan, e.unit as int, e.local as int, b),
        driver_copy(d, event_of(d, r, e)),
    ensures
        is_upload(d, r, e),
{
    let (raw, k, q, u) = (
        p.opened.1.raw,
        e.step as int,
        r.invocations[e.step as int].plan as int,
        e.unit as int,
    );
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_records_are(p.lists.2, r);
    lemma_listed_number(p.host, p.sides, p.lists, d);
    assert(p.lists.2[k].plan == q);
    lemma_plan_listed(p, d, k);
    let ev = event_of(d, r, e);
    let two = lemma_copy_ends(p, d, k, (u, e.local as int));
    let (y, v) = lemma_copy_sides(raw, q, u);
    let f = d.plans[q].frame;
    // `b` is not the buffer written, so it is the one read, on the peer; the other is on the GPU.
    assert(event_touches(ev, b) && f.buffers.contains_key(b) && is_host(
        d.devices,
        buffer_device(f, b),
    )) by {
        reveal(names_host_buffer);
        reveal(host_buffers_have_one_use);
        assert(host_buffer_users(d, q as nat, b));
        reveal(host_buffer_users);
        assert(names_host_buffer(d, q as nat, u, e.local as int, b));
    }
    // The same event, by the name that the path's list gives it.
    let one = contract_of(d, p.lists.2[k].plan, u).events[e.local as int];
    assert(one == ev);
    assert(e.local == 0 && raw.den() == d && one == contract_of(raw.den(), q as nat, u).events[0]);
    // The launch's device is no host and its peer is one, so the two ends lie on two devices.
    assert(buffer_device(f, y) != buffer_device(f, v)) by {
        assert(!is_host(d.devices, one.launches[0].device) && is_host(
            d.devices,
            one.launches[0].peer->Some_0,
        ));
    }
    lemma_end_read(one, f, two, (y, v), b);
    reveal(is_upload);
    reveal(event_writes_buffer);
    let n = choose|n: int|
        0 <= n < ev.writes.len() && cells_in(#[trigger] ev.writes[n].write_units, v);
    assert(cells_in(ev.writes[n].write_units, v) && !is_host(d.devices, buffer_device(f, v)));
}

/// The two ends of a peer copy: the buffer that it reads and the one that it writes, one on its
/// launch's device and one on its peer.
proof fn lemma_copy_sides(raw: DeploymentData, q: int, u: int) -> (ends: (BufferId, BufferId))
    requires
        copies_ok(raw) && input_bounds_ok(raw),
        0 <= q < raw.plans@.len(),
        plan_event(raw.den(), q as nat, u, 0),
        ({
            let e = contract_of(raw.den(), q as nat, u).events[0];
            e.launches.len() == 1 && e.launches[0].peer is Some
        }),
    ensures
        ({
            let (f, e) = (raw.den().plans[q].frame, contract_of(raw.den(), q as nat, u).events[0]);
            let (x, y) = (buffer_device(f, ends.0), buffer_device(f, ends.1));
            &&& event_touches(e, ends.0) && event_writes_buffer(e, ends.1)
            &&& (x == e.launches[0].device && Some(y) == e.launches[0].peer) || (Some(x)
                == e.launches[0].peer && y == e.launches[0].device)
        }),
{
    lemma_event_data(raw, q, (u, 0));
    lemma_plan_den(raw.plans@[q]);
    assert(raw.den().plans[q] == raw.plans@[q].den()) by {
        reveal(DeploymentData::den);
    }
    lemma_bounds_unit(raw, q, u);
    let e = event_at(raw, q, u, 0);
    lemma_launch_den(e.launches@[0]);
    lemma_peer_one_write(raw, q, u);
    lemma_peer_pointers(raw, q, u);
    lemma_upload_off_host(raw, q, u);
    lemma_event_den(e);
    let (rb, wb) = (e.reads@[0].cells@[0].buffer, e.writes@[0].cells@[0].buffer);
    let (r, w) = (BufferId(rb.0 as nat), BufferId(wb.0 as nat));
    assert(event_touches(e.den(), r)) by {
        let v = e.reads@[0];
        reveal(ViewData::den);
        assert(e.den().reads[0] == v.den());
        assert(v.den().cells[0] == v.cells@[0].den());
        assert(cells_touch(v.den().cells, r));
        assert(view_touches(e.den().reads[0], r));
    }
    assert(event_writes_buffer(e.den(), w)) by {
        reveal(event_writes_buffer);
        assert(e.den().writes[0].write_units[0].buffer == w);
        assert(cells_in(e.den().writes[0].write_units, w));
    }
    reveal(FrameData::den);
    (r, w)
}

/// **An event that names a written host buffer and is no upload writes it, or host code runs the
/// event and a driver copy writes the buffer.**
proof fn lemma_reader_is_host<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    e: EventRef,
    b: BufferId,
)
    requires
        path_holds(p, d, r),
        plan_facts(p, d),
        is_event(d, r, e) && !is_upload(d, r, e),
        only_reads(d, r.invocations[e.step as int].plan, e.unit as int, e.local as int, b),
    ensures
        host_run(d, event_of(d, r, e)),
        host_buffer_written(d, r.invocations[e.step as int].plan, b, false),
{
    let (q, u, j) = (r.invocations[e.step as int].plan, e.unit as int, e.local as int);
    // An event that names a host cache slot which the plan sends back is a driver copy, so an
    // upload.
    assert(!kept_source(d, q, b)) by {
        if kept_source(d, q, b) {
            reveal(kept_source);
            reveal(copies_fit);
            reveal(copies_only);
            assert(names_host_buffer(d, q, u, j, b) && driver_copy(
                d,
                contract_of(d, q, u).events[j],
            ));
            lemma_copy_only_reads(p, d, r, e, b);
        }
    }
    let (w, v) = lemma_writer(d, q, b);
    assert(host_buffer_users(d, q, b) && host_buffer_one_use(d, q, b)) by {
        reveal(host_buffers_have_one_use);
    }
    let ev = contract_of(d, q, w).events[v];
    assert((host_run(d, event_of(d, r, e)) || driver_copy(d, event_of(d, r, e))) && (host_run(d, ev)
        || driver_copy(d, ev))) by {
        reveal(host_buffer_users);
        assert(names_host_buffer(d, q, u, j, b) && names_host_buffer(d, q, w, v, b));
    }
    if !host_run(d, event_of(d, r, e)) {
        lemma_copy_only_reads(p, d, r, e, b);
    }
    assert(!host_run(d, ev)) by {
        reveal(host_buffer_one_use);
        assert(names_host_buffer(d, q, u, j, b) && names_host_buffer(d, q, w, v, b));
    }
    reveal(host_buffer_written);
    assert(names_host_buffer(d, q, w, v, b));
}

/// Some event of the plan writes a slot or an outbox.
proof fn lemma_writer(d: Deployment, q: nat, b: BufferId) -> (at: (int, int))
    requires
        slot_or_outbox(d, q, b) && !kept_source(d, q, b),
    ensures
        names_host_buffer(d, q, at.0, at.1, b) && event_writes_buffer(
            contract_of(d, q, at.0).events[at.1],
            b,
        ),
{
    reveal(host_buffer_written);
    let h = host_buffer_written(d, q, b, true);
    let (u, j) = choose|u: int, j: int| #[trigger]
        names_host_buffer(d, q, u, j, b) && event_writes_buffer(contract_of(d, q, u).events[j], b)
            && (if h {
            host_run(d, contract_of(d, q, u).events[j])
        } else {
            driver_copy(d, contract_of(d, q, u).events[j])
        });
    (u, j)
}

/// The driver copy that writes an outbox.
proof fn lemma_box_writer(d: Deployment, q: nat, b: BufferId) -> (at: (int, int))
    requires
        host_buffer_written(d, q, b, false),
    ensures
        names_host_buffer(d, q, at.0, at.1, b) && event_writes_buffer(
            contract_of(d, q, at.0).events[at.1],
            b,
        ),
        driver_copy(d, contract_of(d, q, at.0).events[at.1]),
{
    reveal(host_buffer_written);
    let (u, j) = choose|u: int, j: int| #[trigger]
        names_host_buffer(d, q, u, j, b) && event_writes_buffer(contract_of(d, q, u).events[j], b)
            && driver_copy(d, contract_of(d, q, u).events[j]);
    (u, j)
}

/// **A peer copy of record `k`'s plan touches two buffers**, and writes the second alone; it is its
/// unit's one event.
proof fn lemma_copy_ends<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    k: int,
    at: (int, int),
) -> (two: (BufferId, BufferId))
    requires
        path_state(p, d),
        plan_facts(p, d),
        0 <= k < p.lists.0.len() && 0 <= k < p.lists.2.len(),
        plan_event(d, p.lists.2[k].plan, at.0, at.1),
        ({
            let e = contract_of(d, p.lists.2[k].plan, at.0).events[at.1];
            e.launches.len() > 0 && e.launches[0].peer is Some
        }),
    ensures
        ({
            let e = contract_of(d, p.lists.2[k].plan, at.0).events[at.1];
            &&& at.1 == 0
            &&& forall|b: BufferId| #[trigger] event_touches(e, b) ==> b == two.0 || b == two.1
            &&& forall|b: BufferId| #[trigger] event_writes_buffer(e, b) ==> b == two.1
            &&& two_ends(e, two)
        }),
{
    let (raw, q, args) = (p.opened.1.raw, p.lists.2[k].plan as int, p.lists.2[k].args);
    lemma_state(p, d);
    lemma_plan_listed(p, d, k);
    let r = lemma_record_built(p, d, k);
    assert(raw.plans@[q].units@.len() == d.plans[q].units.len()) by {
        lemma_plan_den(raw.plans@[q]);
    }
    let (kd, f, mv) = lemma_copy_planned(raw, q, at.0, args, at.1);
    lemma_copy_touches(kd, mv);
    assert(two_ends(
        contract_of(d, p.lists.2[k].plan, at.0).events[at.1],
        (mv.source, mv.destination),
    )) by {
        reveal(two_ends);
    }
    (mv.source, mv.destination)
}

/// Item `i` of record `q` is a copy from the host or to it when its event is a driver copy.
proof fn lemma_item_is_copy<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    q: int,
    i: int,
)
    requires
        path_state(p, d),
        0 <= q < p.lists.0.len(),
        0 <= i < p.lists.0[q].ws.len(),
        driver_copy(
            d,
            contract_of(
                d,
                p.lists.2[q].plan,
                p.lists.0[q].ws[i].unit as int,
            ).events[p.lists.0[q].ws[i].local as int],
        ),
    ensures
        from_host(p.lists.0[q].ws[i].work) || to_host(p.lists.0[q].ws[i].work),
{
    let of = (p.lists.0, p.lists.2);
    lemma_state(p, d);
    assert(item_copies(d, of.1[q].plan, of.0[q].ws[i])) by {
        reveal(works_planned);
        assert(record_planned(d, p.sides, p.host, p.opened.0, of.0[q].k, of.1[q], of.0[q].ws));
        reveal(record_planned);
    }
    reveal(item_copies);
}

/// An item that copies from the host has an event that writes a buffer off the hosts.
proof fn lemma_upload_item<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    q: int,
    i: int,
) -> (b: BufferId)
    requires
        path_state(p, d),
        0 <= q < p.lists.0.len(),
        0 <= i < p.lists.0[q].ws.len(),
        from_host(p.lists.0[q].ws[i].work),
    ensures
        ({
            let (pl, w) = (p.lists.2[q].plan, p.lists.0[q].ws[i]);
            &&& event_writes_buffer(contract_of(d, pl, w.unit as int).events[w.local as int], b)
            &&& !is_host(d.devices, buffer_device(d.plans[pl as int].frame, b))
        }),
{
    let k = p.lists.0[q].k;
    let r = lemma_record_built(p, d, q);
    assert(built_item::<B, K>(d, r, p.sides, p.host, p.lists.0[q].k, p.lists.0[q].ws, i));
    let e = occurrence(k, p.lists.0[q].ws[i]);
    lemma_item_parts(p.sides, k, p.lists.0[q].ws[i]);
    assert(is_upload(d, r, e)) by {
        reveal(built_item);
    }
    reveal(is_upload);
    let f = d.plans[r.invocations[e.step as int].plan as int].frame;
    let (w, b) = choose|w: int, b: BufferId|
        0 <= w < event_of(d, r, e).writes.len() && #[trigger] cells_in(
            event_of(d, r, e).writes[w].write_units,
            b,
        ) && !is_host(d.devices, buffer_device(f, b));
    assert(event_writes_buffer(event_of(d, r, e), b)) by {
        reveal(event_writes_buffer);
    }
    b
}

/// **A driver copy that writes host buffer `b` has a readback in every record of its plan**, if the
/// plan is not one that copies: only those fill host cache slots.
proof fn lemma_box_item<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    q: int,
    w: (int, int),
    b: BufferId,
) -> (i: int)
    requires
        path_state(p, d),
        plan_facts(p, d),
        0 <= q < p.lists.0.len(),
        !(p.opened.0.spec_plans()[p.lists.2[q].plan as int].spec_plan_invocation_kind() is Copies),
        names_host_buffer(d, p.lists.2[q].plan, w.0, w.1, b),
        event_writes_buffer(contract_of(d, p.lists.2[q].plan, w.0).events[w.1], b),
        driver_copy(d, contract_of(d, p.lists.2[q].plan, w.0).events[w.1]),
    ensures
        0 <= i < p.lists.0[q].ws.len() && p.lists.0[q].ws[i].work is Read,
        p.lists.0[q].ws[i].unit == w.0 && p.lists.0[q].ws[i].local == w.1,
{
    let (l, pl) = (p.lists, p.lists.2[q].plan);
    lemma_state(p, d);
    lemma_listed_number(p.host, p.sides, l, d);
    let e = contract_of(d, pl, w.0).events[w.1];
    let x = e.launches[0].device;
    assert(plan_event(d, pl, w.0, w.1)) by {
        reveal(names_host_buffer);
    }
    lemma_plan_listed(p, d, q);
    // The unit runs on a GPU, so it is no read of an exit fact, and the record has an item for it.
    assert(!read_of(exits_of(p.opened.0)(pl as int), w.0)) by {
        if read_of(exits_of(p.opened.0)(pl as int), w.0) {
            lemma_exits_on_hosts::<B, K>(p.opened.0, p.opened.1, p.host.0);
            reveal(exit_reads_on_hosts);
            assert(launched_on(e, x));
        }
    }
    assert(has_item_on_device(p.sides, l.0[q].ws, w.0, w.1, x)) by {
        lemma_planned_cover(d, p.sides, p.host, p.opened.0, (l.0, l.2));
        reveal(records_cover);
        let xs = exits_of(p.opened.0);
        assert(covers_parts(d, p.sides, l.2[q].plan, xs(l.2[q].plan as int), l.0[q].ws));
        reveal(covers_parts);
        assert(launched_on(e, x));
    }
    reveal(has_item_on_device);
    let i = choose|i: int|
        0 <= i < l.0[q].ws.len() && (#[trigger] l.0[q].ws[i]).unit == w.0 && l.0[q].ws[i].local
            == w.1 && owner_in(p.sides, l.0[q].ws[i].owner) && owner_id(p.sides, l.0[q].ws[i].owner)
            == x;
    lemma_item_is_copy(p, d, q, i);
    if l.0[q].ws[i].work is Keep {
        lemma_planned_alone(d, p.sides, p.host, p.opened.0, (l.0, l.2), q, i);
    }
    if from_host(l.0[q].ws[i].work) {
        // It writes one buffer, `b`, which is on a host.
        let b2 = lemma_upload_item(p, d, q, i);
        let two = lemma_copy_ends(p, d, q, w);
        assert(b2 == two.1 && b == two.1);
        reveal(names_host_buffer);
    }
    i
}

/// The unit that verified startup listed as plan `q`'s read is the host's read of a view, on the
/// host that it names.
proof fn lemma_exit_unit<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    q: int,
) -> (hv: (DeviceId, ExitView))
    requires
        path_state(p, d),
        0 <= q < p.opened.0.spec_plans().len(),
        p.opened.0.spec_plans()[q].spec_plan_host_reads().len() == 1,
    ensures
        host_read_unit(
            d,
            q as nat,
            p.opened.0.spec_plans()[q].spec_plan_host_reads()[0].0 as int,
            hv.0,
            hv.1,
        ),
{
    lemma_state(p, d);
    let (o, c) = (p.opened.0, p.opened.1);
    let (po, hosts) = (o.spec_plans()[q], o.spec_hosts());
    assert(plan_ok::<B, K>(po, c, p.host.0, hosts, q)) by {
        reveal(opened_ok);
    }
    reveal(plan_ok);
    assert(po.spec_plan_host_reads()[0] == po.spec_plan_host_reads()[0]);
    let hu = po.spec_host_units()[po.spec_read_hosts()[0] as int];
    let (u, x) = (po.spec_plan_host_reads()[0].0 as int, po.spec_plan_host_reads()[0].1);
    assert(hu.has(u, HostWork::Read(x)));
    reveal(host_units_ok);
    assert(work_ok::<B, K>(p.host.0, d, q as nat, u, hu.host(), HostWork::Read(x)));
    (hu.host(), lemma_work_reads::<B, K>(p.host.0, d, q as nat, u, hu.host(), x))
}

/// **The host's read of an outbox reads one host buffer.** A driver copy of its plan writes that
/// buffer whole and writes nothing else.
proof fn lemma_exit_block(d: Deployment, q: nat, u: int, hv: (DeviceId, ExitView)) -> (wb: (
    int,
    BufferId,
))
    requires
        events_touch_own_devices(d) && host_buffers_have_one_use(d),
        q < d.plans.len(),
        host_read_unit(d, q, u, hv.0, hv.1),
    ensures
        names_host_buffer(d, q, u, 0, wb.1) && host_run(d, contract_of(d, q, u).events[0]),
        contract_of(d, q, u).events[0].launches[0].device == hv.0,
        names_host_buffer(d, q, wb.0, 0, wb.1) && driver_copy(d, contract_of(d, q, wb.0).events[0]),
        event_writes_buffer(contract_of(d, q, wb.0).events[0], wb.1),
        forall|b: BufferId| #[trigger]
            event_writes_buffer(contract_of(d, q, wb.0).events[0], b) ==> b == wb.1,
{
    let e = contract_of(d, q, u).events[0];
    let f = d.plans[q as int].frame;
    reveal(host_read_unit);
    let rd = e.reads[0];
    let w = choose|w: int| #[trigger] copies_block(d, q, w, u, rd);
    reveal(plain_block);
    let b = rd.cells[0].buffer;
    assert(names_host_buffer(d, q, u, 0, b)) by {
        reveal(names_host_buffer);
        assert(cells_touch(rd.cells, b) && view_touches(e.reads[0], b));
        assert(event_touches(e, b));
        let qi = q as int;
        assert(contract_of(d, qi as nat, u).events[0] == e);
        assert(event_on_devices(d.plans[qi].frame, contract_of(d, qi as nat, u).events[0]));
        assert(may_touch(e, buffer_device(f, b)));
    }
    let c = contract_of(d, q, w).events[0];
    reveal(copies_block);
    assert(0 <= w < u) by {
        reveal(last_writer);
    }
    assert(event_writes_buffer(c, b)) by {
        reveal(event_writes_buffer);
        assert(rd.cells[0].buffer == b && cells_in(c.writes[0].write_units, b));
    }
    assert(names_host_buffer(d, q, w, 0, b)) by {
        reveal(names_host_buffer);
        assert(rd.cells[0].buffer == b && cells_touch(c.writes[0].write_units, b) && view_touches(
            c.writes[0],
            b,
        ));
        assert(event_touches(c, b));
    }
    assert(driver_copy(d, c)) by {
        reveal(host_buffers_have_one_use);
        assert(host_buffer_users(d, q, b));
        reveal(host_buffer_users);
        assert(names_host_buffer(d, q, w, 0, b));
    }
    assert forall|b2: BufferId| #[trigger] event_writes_buffer(c, b2) implies b2 == b by {
        reveal(event_writes_buffer);
    }
    (w, b)
}

/// The read of an exit fact has its host to itself: a unit of the plan with a launch there is that
/// read's.
proof fn lemma_alone_there(
    raw: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    u: int,
    at: (int, int),
    h: DeviceId,
)
    requires
        reads_have_own_hosts(raw, q, xs) && read_of(xs, u),
        input_bounds_ok(raw),
        0 <= q < raw.plans@.len(),
        0 <= u < raw.plans@[q].units@.len(),
        plan_event(raw.den(), q as nat, at.0, at.1),
        plan_event(raw.den(), q as nat, u, 0),
        contract_of(raw.den(), q as nat, u).events[0].launches.len() == 1,
        contract_of(raw.den(), q as nat, u).events[0].launches[0].device == h,
        contract_of(raw.den(), q as nat, at.0).events[at.1].launches.len() == 1,
        contract_of(raw.den(), q as nat, at.0).events[at.1].launches[0].device == h,
    ensures
        at.0 == u,
{
    let h2 = lemma_read_alone(raw, q, xs, u);
    let (x, y) = lemma_event_data(raw, q, (u, 0));
    let (x2, y2) = lemma_event_data(raw, q, at);
    lemma_host_only_all(raw, event_at(raw, q, u, 0), h2, 0);
    lemma_runs_on_launch(event_at(raw, q, at.0, at.1), 0);
}

/// Event `at` of the plan is an event of the plan data, with the data's launches.
proof fn lemma_event_data(raw: DeploymentData, q: int, at: (int, int)) -> (n: (int, int))
    requires
        input_bounds_ok(raw),
        0 <= q < raw.plans@.len(),
        plan_event(raw.den(), q as nat, at.0, at.1),
    ensures
        0 <= at.0 < raw.plans@[q].units@.len() && 0 <= at.1 < events_in(raw, q, at.0),
        contract_of(raw.den(), q as nat, at.0).events[at.1] == event_at(raw, q, at.0, at.1).den(),
        event_at(raw, q, at.0, at.1).launches@.len() == event_at(
            raw,
            q,
            at.0,
            at.1,
        ).den().launches.len(),
        forall|l: int|
            0 <= l < event_at(raw, q, at.0, at.1).launches@.len() ==> #[trigger] event_at(
                raw,
                q,
                at.0,
                at.1,
            ).den().launches[l] == event_at(raw, q, at.0, at.1).launches@[l].den(),
        forall|l: int|
            0 <= l < event_at(raw, q, at.0, at.1).launches@.len() ==> (#[trigger] event_at(
                raw,
                q,
                at.0,
                at.1,
            ).den().launches[l]).device == DeviceId(
                event_at(raw, q, at.0, at.1).launches@[l].device as nat,
            ),
{
    lemma_plan_den(raw.plans@[q]);
    assert(raw.den().plans[q] == raw.plans@[q].den()) by {
        reveal(DeploymentData::den);
    }
    lemma_bounds_unit(raw, q, at.0);
    lemma_unit_contract(raw, q, at.0);
    lemma_contract_den(raw.contracts@[raw.plans@[q].units@[at.0].contract.0 as int]);
    let e = event_at(raw, q, at.0, at.1);
    lemma_event_den(e);
    assert forall|l: int| 0 <= l < e.launches@.len() implies (#[trigger] e.den().launches[l]).device
        == DeviceId(e.launches@[l].device as nat) by {
        lemma_launch_den(e.launches@[l]);
    }
    at
}

/// A host buffer of a plan has one use, by itself: among many facts the solver does not find it.
proof fn lemma_one_use(d: Deployment, q: nat, b: BufferId)
    requires
        host_buffers_have_one_use(d),
        q < d.plans.len(),
    ensures
        host_buffer_one_use(d, q, b),
{
    reveal(host_buffers_have_one_use);
    assert(host_buffer_users(d, q, b));
}

/// **The one unit of host code that reads an outbox is the plan's read of an exit fact**: event
/// `e`, which only reads `b`, is of the unit that verified startup listed.
proof fn lemma_box_reader<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    e: EventRef,
    b: BufferId,
)
    requires
        path_holds(p, d, r),
        plan_facts(p, d),
        is_event(d, r, e),
        only_reads(d, r.invocations[e.step as int].plan, e.unit as int, e.local as int, b),
        host_run(d, event_of(d, r, e)),
        host_buffer_written(d, r.invocations[e.step as int].plan, b, false),
    ensures
        read_of(exits_of(p.opened.0)(r.invocations[e.step as int].plan as int), e.unit as int),
{
    let (raw, q) = (p.opened.1.raw, r.invocations[e.step as int].plan as int);
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_records_are(p.lists.2, r);
    lemma_listed_number(p.host, p.sides, p.lists, d);
    let k = e.step as int;
    assert(p.lists.2[k].plan == q);
    lemma_plan_listed(p, d, k);
    lemma_opened_orders::<B, K>(p.opened.0, p.opened.1, p.host.0, exits_of(p.opened.0));
    let xs = p.opened.0.spec_plans()[q].spec_plan_host_reads();
    let of = exits_of(p.opened.0);
    assert(of(q) == xs);
    assert(reads_have_own_hosts(raw, q, of(q)));
    assert(p.opened.0.spec_plans().len() == raw.plans@.len()) by {
        reveal(opened_ok);
    }
    // Host code runs in the plan, so the plan is not one that copies.
    assert(!(p.opened.0.spec_plans()[q].spec_plan_invocation_kind() is Copies)) by {
        if p.opened.0.spec_plans()[q].spec_plan_invocation_kind() is Copies {
            lemma_copy_off_hosts::<B, K>(
                p.opened.0,
                p.opened.1,
                p.host.0,
                q,
                (e.unit as int, e.local as int, 0),
            );
        }
    }
    let w = lemma_box_writer(d, q as nat, b);
    let i = lemma_box_item(p, d, k, w, b);
    lemma_one_box(p, d, k, i, i);
    let u = xs[0].0 as int;
    let hv = lemma_exit_unit(p, d, q);
    let (w2, b2) = lemma_exit_block(d, q as nat, u, hv);
    let i2 = lemma_box_item(p, d, k, (w2, 0), b2);
    lemma_one_box(p, d, k, i, i2);
    assert(w == (w2, 0int) && b == b2);
    lemma_read_of(xs, u, 0);
    assert(event_of(d, r, e).launches[0].device == hv.0) by {
        lemma_one_use(d, q as nat, b);
        reveal(host_buffer_one_use);
        assert(names_host_buffer(d, q as nat, u, 0, b) && names_host_buffer(
            d,
            q as nat,
            e.unit as int,
            e.local as int,
            b,
        ));
    }
    assert(plan_event(d, q as nat, u, 0)) by {
        reveal(names_host_buffer);
    }
    lemma_plan_den(raw.plans@[q]);
    assert(raw.plans@[q].units@.len() == d.plans[q].units.len());
    lemma_alone_there(raw, q, xs, u, (e.unit as int, e.local as int), hv.0);
}

/// A logged occurrence of a unit that reads an exit fact is a listed host read: no item is of such
/// a unit.
proof fn lemma_logged_read<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    e: EventRef,
) -> (x: int)
    requires
        path_holds(p, d, r),
        logged(r.logs, at.0, at.1, e),
        is_event(d, r, e),
        read_of(exits_of(p.opened.0)(r.invocations[e.step as int].plan as int), e.unit as int),
    ensures
        0 <= x < p.lists.1.len() && p.lists.1[x].at == e,
{
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_records_are(p.lists.2, r);
    lemma_listed_number(p.host, p.sides, p.lists, d);
    let o = lemma_logged_from(p, d, r, at.0, at.1, e);
    if let Some(v) = o {
        lemma_item_parts(p.sides, p.lists.0[v.0].k, p.lists.0[v.0].ws[v.1]);
        lemma_no_exit_item(p, d, v.0, v.1);
        assert(p.lists.2[v.0].plan == r.invocations[v.0].plan);
    }
    let x = choose|x: int| #[trigger] read_is(p, x, at.0, e);
    x
}

/// **An outbox's reader reads the range that its record's readback wrote**, which is the buffer's
/// home.
proof fn lemma_reader_home<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    x: int,
    b: BufferId,
)
    requires
        path_holds(p, d, r),
        plan_facts(p, d),
        logged_ranges_used(d, r, p.placed, touch_of(p.lists)),
        touches_are((p.lists.0, p.lists.1), touch_of(p.lists)),
        0 <= x < p.lists.1.len(),
        host_buffer_written(d, r.invocations[p.lists.1[x].at.step as int].plan, b, false),
    ensures
        p.lists.1[x].src.addrs() == allocation_bytes(
            buffer_allocation(r, p.placed, p.lists.1[x].at.step as int, b),
        ),
{
    let (l, t) = (p.lists, touch_of(p.lists));
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_records_are(l.2, r);
    lemma_listed_number(p.host, p.sides, l, d);
    lemma_listed_logged(p.host, p.sides, l, d);
    let k = l.1[x].at.step as int;
    let i = lemma_read_box(p, d, x);
    let q = r.invocations[k].plan;
    assert(l.2[k].plan == q && l.0[k].k == k);
    let w = lemma_box_writer(d, q, b);
    // The host reads after the record, so the record is not one that copies.
    lemma_one_box(p, d, k, i, i);
    lemma_plan_listed(p, d, k);
    assert(p.opened.0.spec_plans().len() == p.opened.1.raw.plans@.len()) by {
        reveal(opened_ok);
    }
    lemma_kept_readbacks::<B, K>(p.opened.0, p.opened.1, p.host.0, q as int);
    let i2 = lemma_box_item(p, d, k, w, b);
    lemma_one_box(p, d, k, i, i2);
    let e = occurrence(l.0[k].k, l.0[k].ws[i]);
    lemma_item_parts(p.sides, l.0[k].k, l.0[k].ws[i]);
    assert(event_of(d, r, e) == contract_of(d, q, w.0).events[w.1]);
    lemma_submission_logged(p.sides, l.0, k, i);
    let owner = l.0[k].ws[i].owner;
    lemma_owner_log(p.sides, owner, r.logs);
    assert(logged(r.logs, owner_id(p.sides, owner), l.0[k].placed[i].1 as int, e));
    assert(t(e) == Some(Touch { range: l.1[x].src.addrs(), writes: true })) by {
        reveal(touches_are);
        reveal(item_touch);
        assert(sent_item(l.0, k, i, e));
    }
    assert(t(e)->Some_0.range == allocation_bytes(buffer_allocation(r, p.placed, k, b))) by {
        reveal(names_host_buffer);
        assert(moves_host(d, r, e, b));
        reveal(logged_ranges_used);
    }
}

/// **The slot or outbox that an occurrence used holds the home that its record gives the buffer.**
proof fn lemma_touch_home<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment, r: Run)
    requires
        path_holds(p, d, r),
        plan_facts(p, d),
        logged_ranges_used(d, r, p.placed, touch_of(p.lists)),
        touches_are((p.lists.0, p.lists.1), touch_of(p.lists)),
        logs_name_events(d, r),
    ensures
        touch_is_record_range(d, r, p.placed, touch_of(p.lists)),
{
    let t = touch_of(p.lists);
    reveal(touch_is_record_range);
    assert forall|a: Part, b: BufferId| #[trigger]
        part_logged(r.logs, a) && #[trigger] event_touches(event_of(d, r, a.0), b)
            && r.invocations[a.0.step as int].args.base.contains_key(b) && slot_or_outbox(
            d,
            r.invocations[a.0.step as int].plan,
            b,
        ) implies t(a.0) is Some && allocation_bytes(
        buffer_allocation(r, p.placed, a.0.step as int, b),
    ).subset_of(t(a.0)->Some_0.range) by {
        let (e, q) = (a.0, r.invocations[a.0.step as int].plan);
        reveal(part_logged);
        let n = choose|n: int| #[trigger] logged(r.logs, a.1, n, e);
        assert(is_event(d, r, e)) by {
            reveal(logs_name_events);
        }
        lemma_names_written(d, q, e.unit as int, e.local as int, b);
        if event_writes_buffer(event_of(d, r, e), b) || is_upload(d, r, e) {
            reveal(names_host_buffer);
            assert(moves_host(d, r, e, b));
            reveal(logged_ranges_used);
        } else {
            lemma_reader_is_host(p, d, r, e, b);
            lemma_box_reader(p, d, r, e, b);
            let x = lemma_logged_read(p, d, r, (a.1, n), e);
            lemma_reader_home(p, d, r, x, b);
            reveal(touches_are);
            assert(p.lists.1[x].at == e);
        }
    }
}

/// An event that touches a buffer which its plan writes on a host, or a host cache slot, names a
/// host buffer.
proof fn lemma_names_written(d: Deployment, q: nat, u: int, j: int, b: BufferId)
    requires
        plan_event(d, q, u, j) && event_touches(contract_of(d, q, u).events[j], b),
        slot_or_outbox(d, q, b),
    ensures
        names_host_buffer(d, q, u, j, b),
{
    reveal(host_buffer_written);
    reveal(names_host_buffer);
    if kept_source(d, q, b) {
        reveal(kept_source);
        reveal(copies_fit);
        reveal(copies_only);
        let (u2, j2) = choose|u2: int, j2: int| #[trigger] names_host_buffer(d, q, u2, j2, b);
        assert(names_host_buffer(d, q, u2, j2, b));
    }
}

// ---------------------------------------------------------------- 3. Where the records' host
// memory is
/// The path's places, with the homes made at open as the memory that a written host buffer lies in.
/// No clause of the path reads `mem`.
pub(super) open spec fn places_of<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
) -> SessionPlaces {
    SessionPlaces { host_homes: p.homes.at_open(), ..p.placed }
}

/// The home that record `k` has in the place of home `i`, which is no source's, is one of the homes
/// made at open.
proof fn lemma_home_made(
    raw: DeploymentData,
    r: Run,
    p: SessionPlaces,
    made: Seq<AllocationRange>,
    k: int,
    i: int,
) -> (l: int)
    requires
        ranges_from_open(raw, r, p, made),
        0 <= k < r.invocations.len(),
        0 <= i < made.len() && !is_source(made[i]),
    ensures
        0 <= l < made.len() && (p.invocation_homes)(k)[i] == made[l],
{
    reveal(ranges_from_open);
    let h = (p.invocation_homes)(k)[i];
    assert(range_from_open(raw, made, made[i], h, p.start));
    reveal(range_from_open);
    if h == made[i] {
        i
    } else {
        choose|l: int| 0 <= l < made.len() && h == #[trigger] made[l]
    }
}

/// **A written host buffer lies in memory made at open, and so does a host cache slot that a plan
/// sends back**: its place is no source's, so no record gave it a name.
pub(super) proof fn lemma_written_homes<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
)
    requires
        path_holds(p, d, r),
        p.opened.1.raw.den() == d && readout_facts(p.opened.1.raw),
    ensures
        written_ranges_listed(d, r, places_of(p)),
{
    let (raw, made, p2, ats) = (
        p.opened.1.raw,
        p.homes.at_open(),
        places_of(p),
        p.homes.allocation_ranges_of_plans(),
    );
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_records_are(p.lists.2, r);
    reveal(written_ranges_listed);
    assert forall|k: int, b: int|
        0 <= k < r.invocations.len() && 0 <= b
            < p2.frames[r.invocations[k].plan as int].buffers@.len() && is_host(
            d.devices,
            buffer_device(d.plans[r.invocations[k].plan as int].frame, BufferId(b as nat)),
        ) && #[trigger] host_buffer_made_at_open(
            d,
            r.invocations[k].plan,
            BufferId(b as nat),
        ) implies exists|l: int|
        0 <= l < p2.host_homes.len() && allocation_bytes(
            (p2.invocation_homes)(k)[(p2.allocation_homes)(
                r.invocations[k].plan as int,
            )[p2.frames[r.invocations[k].plan as int].buffers@[b].alloc as int] as int],
        ).subset_of(allocation_bytes(#[trigger] p2.host_homes[l])) by {
        let q = r.invocations[k].plan as int;
        lemma_plan_listed(p, d, k);
        assert(p.lists.2[k].plan == q);
        assert(p.placed.frames[q] == raw.plans@[q].frame && (p.placed.allocation_homes)(q)
            == ats@[q]) by {
            reveal(memory_of);
        }
        let i = ats@[q][raw.plans@[q].frame.buffers@[b].alloc as int] as int;
        assert(range_is_no_source(raw.plans@[q].frame, ats@[q], made, b)) by {
            if buffer_written(raw.den(), q as nat, BufferId(b as nat)) {
                reveal(sources_unwritten);
            } else {
                lemma_kept_not_source(raw, ats, made, Some(p.opened.1.load_plan as usize), q, b);
            }
        }
        let l = lemma_home_made(raw, r, p.placed, made, k, i);
        assert(p2.host_homes[l] == made[l]);
    }
}

/// A listed record's plan is one of the plan data's.
proof fn lemma_plan_listed<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment, q: int)
    requires
        path_state(p, d),
        p.opened.1.raw.den() == d,
        0 <= q < p.lists.2.len(),
    ensures
        p.lists.2[q].plan < d.plans.len() && d.plans.len() == p.opened.1.raw.plans@.len(),
        d.plans[p.lists.2[q].plan as int] == p.opened.1.raw.plans@[p.lists.2[q].plan as int].den(),
{
    lemma_state(p, d);
    assert(p.lists.2[q].plan < d.plans.len()) by {
        reveal(plans_run);
    }
    reveal(DeploymentData::den);
}

/// The homes made at open share no address, and end below the first name.
proof fn lemma_made_apart<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment, r: Run)
    requires
        path_holds(p, d, r),
        plan_facts(p, d),
        r.invocations.len() > 0,
    ensures
        one_memory_apart(p.homes.at_open()),
        allocation_ranges_below(p.homes.at_open(), p.placed.start),
{
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_records_are(p.lists.2, r);
    lemma_plan_listed(p, d, 0);
    let raw = p.opened.1.raw;
    assert(p.lists.2[0].plan == r.invocations[0].plan);
    p.homes.lemma_fits(raw, r.invocations[0].plan as int);
}

/// **Where the session's host memory is**, with the homes made at open as the memory of the written
/// buffers.
proof fn lemma_homes<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment, r: Run)
    requires
        path_holds(p, d, r),
        plan_facts(p, d),
        r.invocations.len() > 0,
    ensures
        host_homes(d, r, places_of(p)),
        one_memory_apart(p.homes.at_open()),
{
    let (raw, made, p2) = (p.opened.1.raw, p.homes.at_open(), places_of(p));
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_made_apart(p, d, r);
    lemma_written_homes(p, d, r);
    lemma_records_names_apart(p, d, r);
    assert(records_placed(d, r, p2)) by {
        reveal(records_placed);
    }
    assert(names_of_one_record(r, p2)) by {
        reveal(names_of_one_record);
        assert forall|k: int, q: int, a: int| #[trigger]
            home_at(p2, k, q, a) == home_at(p.placed, k, q, a) by {}
    }
    lemma_sources_placed(
        raw,
        r,
        p.placed,
        p.homes.allocation_ranges_of_plans(),
        made,
        Some(p.opened.1.load_plan as usize),
    );
    assert(sources_placed(d, r, p2)) by {
        reveal(sources_placed);
        assert forall|k: int, b: BufferId| #[trigger]
            buffer_allocation(r, p2, k, b) == buffer_allocation(r, p.placed, k, b) by {}
    }
    reveal(host_homes);
}

/// The bytes of the hosts at or above `start`, where the names begin.
pub(super) open spec fn named_bytes(d: Deployment, start: int) -> ISet<Addr> {
    ISet::new(|a: Addr| is_host(d.devices, a.device) && start <= a.offset)
}

/// **No event of any record writes a named byte, at any memory**: a written host buffer lies in a
/// home made at open, below the names.
pub(super) proof fn lemma_names_unwritten<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
)
    requires
        path_holds(p, d, r),
        plan_facts(p, d),
        host_bytes_in_buffers(d),
        invocations_args_ok(d, r),
    ensures
        writes_miss_any(d, r, named_bytes(d, p.placed.start)),
{
    let (src, p2) = (named_bytes(d, p.placed.start), places_of(p));
    if r.invocations.len() == 0 {
        reveal(writes_miss_any);
        return;
    }
    lemma_path(p, d, r);
    lemma_made_apart(p, d, r);
    lemma_written_homes(p, d, r);
    assert(records_placed(d, r, p2)) by {
        reveal(records_placed);
    }
    assert(src_outside(d, src, p2)) by {
        reveal(src_outside);
    }
    lemma_writes_miss(d, r, src, p2);
}

// ---------------------------------------------------------------- 4. The order
/// **Two parts of two records that share host memory are joined by the waits of the logs.**
pub(crate) proof fn lemma_slots_order<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: SlotUses,
)
    requires
        path_holds(p, d, r),
        plan_facts(p, d),
        logged_ranges_used(d, r, p.placed, touch_of(p.lists)),
        one_entry(r.logs, touch_of(p.lists), u),
        forall|x: DeviceId, n: int, e: EventRef| #[trigger]
            logged(r.logs, x, n, e) ==> is_event(d, r, e),
    ensures
        host_parts_ordered(d, r),
{
    let (t, made) = (touch_of(p.lists), p.homes.at_open());
    lemma_path(p, d, r);
    lemma_state(p, d);
    assert(logs_name_events(d, r)) by {
        reveal(logs_name_events);
    }
    if r.invocations.len() == 0 {
        lemma_no_parts(d, r);
        return;
    }
    p.sides.lemma_logs_are_logs(r.logs);
    p.sides.lemma_logs_on_streams(r);
    lemma_touches_known(p, d);
    lemma_touch_home(p, d, r);
    lemma_homes(p, d, r);
    assert(touch_is_record_range(d, r, places_of(p), t)) by {
        reveal(touch_is_record_range);
        assert forall|k: int, b: BufferId| #[trigger]
            buffer_allocation(r, places_of(p), k, b) == buffer_allocation(r, p.placed, k, b) by {}
    }
    lemma_session_host_parts(d, r, (t, u), places_of(p), made);
}

/// Without a record nothing is logged that names an event, so there is nothing to order.
proof fn lemma_no_parts(d: Deployment, r: Run)
    requires
        logs_name_events(d, r),
        r.invocations.len() == 0,
    ensures
        host_parts_ordered(d, r),
{
    reveal(host_parts_ordered);
    reveal(logs_name_events);
    reveal(part_logged);
    assert forall|a: Part| !#[trigger] part_logged(r.logs, a) by {
        if part_logged(r.logs, a) {
            let n = choose|n: int| #[trigger] logged(r.logs, a.1, n, a.0);
            assert(is_event(d, r, a.0));
        }
    }
}

} // verus!
