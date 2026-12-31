//! **A record's work list covers its plan** (`lemma_built_covers`), the premise of
//! `invocations_logged` about each record. It follows from the only builder of work lists
//! (`works_right`), the list of the plan's events (`events_match`) and the map of the devices
//! (`indices_right`). Every launch of every event is listed, except those of the units that read an
//! exit fact, and every listed event has an item, on the device to which the map sends it. A device
//! without a handle needs no premise, since the builder refuses an event on a device that is not in
//! the map.
//!
//! `runner/record/logged_all.rs` combines this with the session's list
//! (`lemma_listed_records_logged`).
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::host_units::{HostUnits, PlanRead};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::event_work::{maps_owner, work_right, SessionInput, SideIndices};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::plan_events::listed::lemma_every_launch_listed;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::plan_events::{events_match, lemma_event_parts, owner_device_id};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::lemma_log_of_owners;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::plan_meet::{lemma_read_of, read_of};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::logged_all::{covers_parts, has_item_on_device};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{owner_id, owner_in, EventWork, LogOwner};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::side_indices::{device_ids, host_ids, ids_mapped, indices_right};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::sides::Sides;
#[cfg(verus_keep_ghost)]
use crate::session::control::record_works::{item_right, works_right, InvocationParts};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::devices::{lemma_contract_den, lemma_plan_den, lemma_unit_contract};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::{lemma_event_den, lemma_launch_den};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel, InvocationFrame};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{contract_of, launched_on, Deployment};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
use vstd::prelude::*;

verus! {

/// The devices and the hosts of the sides are in the device table.
// verus-lint: allow(no-new-open-spec): opaque: two bounds, which the sides' startup gives
#[verifier::opaque]
pub open spec fn rows_in_table<B: Backend>(d: Deployment, s: Sides<B>) -> bool {
    &&& forall|i: int|
        0 <= i < s.devices().len() ==> (#[trigger] s.devices()[i]).view().device.0 < d.devices.len()
    &&& forall|j: int|
        0 <= j < s.hosts().len() ==> (#[trigger] s.hosts()[j]).host().0 < d.devices.len()
}

/// The entry of the sides that the map gives for a listed event is that of the event's device.
proof fn lemma_row_of<B: Backend>(
    x: DeploymentData,
    s: Sides<B>,
    m: SideIndices,
    p: coral_runtime_runner::runner::plan_events::PlanOwner,
    owner: LogOwner,
)
    requires
        indices_right(m, s),
        rows_in_table(x.den(), s),
        maps_owner(m, p, owner),
    ensures
        owner_in(s, owner),
        owner_id(s, owner) == DeviceId(owner_device_id(p) as nat),
{
    reveal(indices_right);
    reveal(ids_mapped);
    reveal(rows_in_table);
    reveal(maps_owner);
    lemma_log_of_owners(s);
    lemma_event_parts(x, 0, 0, 0, p);
    let n = owner_device_id(p);
    assert(x.den().devices.len() == x.devices@.len() && x.devices@.len() == x.devices.len());
    match owner {
        LogOwner::Device(t) => {
            assert(m.devices@[n as int] == Some(t));
            assert(device_ids(s)[t as int] == n);
            assert(owner_in(s, LogOwner::Device(t)));
            assert(s.devices()[t as int].view().device.0 < x.den().devices.len());
        },
        LogOwner::Host(t) => {
            assert(m.hosts@[n as int] == Some(t));
            assert(host_ids(s)[t as int] == n);
            assert(owner_in(s, LogOwner::Host(t)));
            assert(s.hosts()[t as int].host().0 < x.den().devices.len());
        },
    }
}

/// A launch's device, as the core states it, is one of the numbers in the plan's data.
proof fn lemma_launch_dev(x: DeploymentData, q: int, uj: (int, int), dev: DeviceId) -> (n: u64)
    requires
        input_bounds_ok(x),
        0 <= q < x.plans@.len(),
        0 <= uj.0 < x.plans@[q].units@.len(),
        0 <= uj.1 < contract_of(x.den(), q as nat, uj.0).events.len(),
        launched_on(contract_of(x.den(), q as nat, uj.0).events[uj.1], dev),
    ensures
        dev == DeviceId(n as nat),
        x.plans@[q].units@[uj.0].contract.0 < x.contracts@.len(),
{
    let (u, j) = uj;
    lemma_bounds_unit(x, q, u);
    lemma_unit_contract(x, q, u);
    let c = x.contracts@[x.plans@[q].units@[u].contract.0 as int];
    lemma_contract_den(c);
    let e = c.events@[j];
    lemma_event_den(e);
    let l = choose|l: int|
        0 <= l < e.den().launches.len() && (#[trigger] e.den().launches[l]).device == dev;
    lemma_launch_den(e.launches@[l]);
    e.launches@[l].device
}

/// **The builder's list covers its plan**: every part of every event of plan `x.q` has an item on
/// its device, except those of the units `xs`.
pub proof fn lemma_built_covers<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    hu: HostUnits<K::Unit>,
    x: InvocationParts,
    at: (InvocationFrame, SideIndices),
    ws: Seq<EventWork<'a>>,
    s: Sides<B>,
    xs: Seq<PlanRead>,
)
    requires
        x.plan < x.deployment.plans@.len(),
        input_bounds_ok(*x.deployment),
        events_match(*x.deployment, x.plan as int, xs, x.events.events@),
        works_right::<B, K>(k, hu, x, at, ws),
        indices_right(at.1, s),
        rows_in_table(x.deployment.den(), s),
    ensures
        covers_parts(x.deployment.den(), s, x.plan as nat, xs, ws),
{
    let (d, q, pe) = (x.deployment.den(), x.plan as int, x.events.events@);
    reveal(covers_parts);
    assert(d.plans[q].units.len() == x.deployment.plans@[q].units@.len()) by {
        lemma_plan_den(x.deployment.plans@[q]);
    }
    assert forall|u: int, j: int, dev: DeviceId|
        0 <= u < d.plans[q].units.len() && 0 <= j < contract_of(d, x.plan as nat, u).events.len()
            && #[trigger] launched_on(contract_of(d, x.plan as nat, u).events[j], dev) && !read_of(
            xs,
            u,
        ) implies has_item_on_device(s, ws, u, j, dev) by {
        let n = lemma_launch_dev(*x.deployment, q, (u, j), dev);
        assert forall|t: int| 0 <= t < xs.len() implies (#[trigger] xs[t]).0 != u by {
            if xs[t].0 == u {
                lemma_read_of(xs, u, t);
            }
        }
        let i = lemma_every_launch_listed(*x.deployment, q, xs, pe, (u, j), n);
        reveal(works_right);
        assert(item_right::<B, K>(k, hu, x, i, at, ws));
        reveal(item_right);
        let e = choose|e: SessionInput| #[trigger]
            work_right(*x.deployment, q, pe, i, (at.0, at.1, e), ws[i]);
        assert(ws[i].unit == u && ws[i].local == j && maps_owner(at.1, pe[i].owner, ws[i].owner))
            by {
            reveal(work_right);
        }
        lemma_row_of(*x.deployment, s, at.1, pe[i].owner, ws[i].owner);
        reveal(has_item_on_device);
    }
}

} // verus!
