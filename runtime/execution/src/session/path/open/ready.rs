//! **What a new path keeps of every plan for its records**: the slots that they take
//! (`lemma_takes_ready`), with the homes that verified startup gave them and the handle of each
//! GPU.
use crate::session::homes::opened::SessionAllocations;
use crate::session::opened_plans::OpenedPlans;
use coral_runtime_runner::runner::event_work::SideIndices;
use coral_runtime_runner::runner::sides::Sides;
use coral_plan_ir::data::DeploymentData;
use coral_runtime_plugin::plugin::backend::Backend;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::checked::{leaves_found, leaves_right, host_requirements_checked, plans_checked},
    super::fresh::lemma_opened_views,
    super::homes::slots_have_ranges,
    super::memory::handles_gave_memory,
    crate::session::homes::opened::host_row,
    crate::session::homes::AllocationRange,
    crate::session::path::prepare::{lemma_lists_stay, lists_ready, plan_ready, plans_ready},
    crate::session::path::take::{
        take_asked, take_right, takes_asked, takes_right, PlanTakes, SlotTake,
    },
    coral_runtime_runner::runner::side_indices,
    coral_runtime_plugin::plugin::joined::opened_once,
    coral_runtime_plugin::plugin::open::{devices_opened, OpenedParts},
    coral_spec::execution::memory::DeviceId,
};

verus! {

/// Every GPU of the device table has a handle.
#[verifier::opaque]
pub(super) open spec fn gpus_there<B: Backend>(raw: DeploymentData, devs: Seq<B>) -> bool {
    forall|x: u64|
        x < raw.devices@.len() && !#[trigger] host_row(raw, x) ==> exists|e: int|
            0 <= e < devs.len() && (#[trigger] devs[e]).view().device == DeviceId(x as nat)
}

/// Verified startup opened a handle for each GPU.
pub(super) proof fn lemma_gpus_there<B: Backend>(
    raw: DeploymentData,
    p: OpenedParts<B>,
    devs: Seq<B>,
)
    requires
        p.right(raw.den()) && handles_gave_memory(p.devs@, devs),
    ensures
        gpus_there(raw, devs),
{
    let d = raw.den();
    reveal(OpenedParts::right);
    reveal(devices_opened);
    lemma_opened_views(d, p, devs);
    reveal(opened_once);
    reveal(DeploymentData::den);
    reveal(gpus_there);
    assert forall|x: u64| x < raw.devices@.len() && !#[trigger] host_row(raw, x) implies exists|
        e: int,
    |
        0 <= e < devs.len() && (#[trigger] devs[e]).view().device == DeviceId(x as nat) by {
        assert(d.devices[x as int] == raw.devices@[x as int].den());
        let i = choose|i: int| 0 <= i < p.device_ids@.len() && #[trigger] p.device_ids@[i] == x;
        assert(devs[i].view().device == DeviceId(p.device_ids@[i] as nat));
    }
}

/// This stays true while the handles keep their devices.
pub(super) proof fn lemma_gpus_stay<B: Backend>(raw: DeploymentData, a: Seq<B>, b: Seq<B>)
    requires
        gpus_there(raw, a) && a.len() == b.len(),
        forall|e: int|
            #![trigger a[e]]
            #![trigger b[e]]
            0 <= e < a.len() ==> b[e].view().device == a[e].view().device,
    ensures
        gpus_there(raw, b),
{
    reveal(gpus_there);
    assert forall|x: u64| x < raw.devices@.len() && !#[trigger] host_row(raw, x) implies exists|
        e: int,
    |
        0 <= e < b.len() && (#[trigger] b[e]).view().device == DeviceId(x as nat) by {
        let e = choose|e: int|
            0 <= e < a.len() && (#[trigger] a[e]).view().device == DeviceId(x as nat);
        assert(b[e].view().device == DeviceId(x as nat));
    }
}

/// **The slots of plan `of.1` are those that each of its records takes** (`takes_right`). This
/// follows from the plan's own facts, the homes that its slots got, and a handle for the GPU of
/// each.
pub(super) proof fn lemma_takes_ready<B: Backend>(
    of: (DeploymentData, int),
    made: Seq<AllocationRange>,
    at: Seq<usize>,
    s: (Sides<B>, SideIndices),
    ts: Seq<SlotTake>,
)
    requires
        takes_asked(of, ts) && slots_have_ranges(of, made, at, ts),
        side_indices::indices_right(s.1, s.0) && gpus_there(of.0, s.0.devices())
            && s.1.devices@.len() == of.0.devices@.len(),
    ensures
        takes_right(of, made, at, s.1, ts),
{
    reveal(takes_asked);
    reveal(slots_have_ranges);
    reveal(takes_right);
    assert forall|i: int| 0 <= i < ts.len() implies take_right(
        of,
        made,
        at,
        s.1,
        #[trigger] ts[i],
    ) by {
        let t = ts[i];
        assert(take_asked(of, t));
        reveal(take_asked);
        reveal(gpus_there);
        assert(!host_row(of.0, t.gpu));
        let e = choose|e: int|
            0 <= e < s.0.devices().len() && (#[trigger] s.0.devices()[e]).view().device == DeviceId(
                t.gpu as nat,
            );
        assert(s.1.devices@[t.gpu as int] is Some) by {
            reveal(side_indices::indices_right);
            reveal(side_indices::ids_mapped);
            assert(side_indices::device_ids(s.0)[e] == t.gpu);
        }
        reveal(take_right);
    }
}

/// What `lemma_plans_ready` reads of a new path.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost, read only by proofs"))]
pub(super) ghost struct ReadyAtOpen<B: Backend, U> {
    /// The plans' data, the load plan's number, and how many hosts were opened.
    pub(super) plans_and_host_count: (DeploymentData, int, nat),
    /// The plans, with their units in the session's list, and that list.
    pub(super) opened: (OpenedPlans<U>, Seq<U>),
    /// The handles as they were opened, the sides after startup, and their map of rows.
    pub(super) handles_and_sides: (Seq<B>, Sides<B>, SideIndices),
    /// The homes.
    pub(super) homes: SessionAllocations,
}

/// **`plans_ready` for a new path**: each plan's slots got homes, its list was checked against the
/// same devices, and its leaf places are those of its facts.
pub(super) proof fn lemma_plans_ready<B: Backend, U>(x: ReadyAtOpen<B, U>, takes: Seq<PlanTakes>)
    requires
        plans_checked(
            x.plans_and_host_count.0,
            x.plans_and_host_count.1,
            x.plans_and_host_count.2,
            takes,
        ) && leaves_found(x.plans_and_host_count.0, x.opened.0.spec_plans(), takes) && x.homes.fits(
            x.plans_and_host_count.0,
        ),
        forall|q: int|
            0 <= q < takes.len() ==> slots_have_ranges(
                (x.plans_and_host_count.0, q),
                x.homes.at_open(),
                x.homes.of_plan(q),
                #[trigger] takes[q].takes@,
            ),
        forall|q: int|
            0 <= q < takes.len() ==> lists_ready(
                x.plans_and_host_count.0.plans@[q].frame,
                x.opened.0.spec_plans()[q],
                x.handles_and_sides.0,
                x.opened.1,
                (#[trigger] takes[q]).read_sources,
                takes[q].host as int,
            ),
        x.handles_and_sides.1.devices().len() == x.handles_and_sides.0.len() && forall|e: int|
            0 <= e < x.handles_and_sides.0.len() ==> (
            #[trigger] x.handles_and_sides.1.devices()[e]).view().device
                == x.handles_and_sides.0[e].view().device
                && x.handles_and_sides.1.devices()[e].view().host
                == x.handles_and_sides.0[e].view().host,
        side_indices::indices_right(x.handles_and_sides.2, x.handles_and_sides.1) && gpus_there(
            x.plans_and_host_count.0,
            x.handles_and_sides.1.devices(),
        ) && x.handles_and_sides.2.devices@.len() == x.plans_and_host_count.0.devices@.len(),
    ensures
        plans_ready(
            x.plans_and_host_count.0,
            x.opened.0,
            (x.handles_and_sides.1.devices(), x.opened.1, x.handles_and_sides.2),
            x.homes,
            takes,
        ),
{
    let (raw, devs) = (x.plans_and_host_count.0, x.handles_and_sides.1.devices());
    reveal(plans_checked);
    reveal(leaves_found);
    reveal(plans_ready);
    assert forall|q: int| 0 <= q < takes.len() implies plan_ready(
        raw,
        x.opened.0,
        (devs, x.opened.1, x.handles_and_sides.2),
        x.homes,
        q,
        #[trigger] takes[q],
    ) by {
        let t = takes[q];
        assert(host_requirements_checked(
            raw,
            x.plans_and_host_count.1,
            x.plans_and_host_count.2,
            q,
            t,
        ) && leaves_right(raw, x.opened.0.spec_plans()[q], q, t));
        assert(takes_asked((raw, q), t.takes@)) by {
            reveal(host_requirements_checked);
        }
        x.homes.lemma_fits(raw, q);
        assert(slots_have_ranges((raw, q), x.homes.at_open(), x.homes.of_plan(q), takes[q].takes@));
        lemma_takes_ready(
            (raw, q),
            x.homes.at_open(),
            x.homes.allocation_ranges_of_plans()@[q],
            (x.handles_and_sides.1, x.handles_and_sides.2),
            t.takes@,
        );
        lemma_lists_stay(
            raw.plans@[q].frame,
            x.opened.0.spec_plans()[q],
            (x.handles_and_sides.0, devs),
            x.opened.1,
            t.read_sources,
            t.host as int,
        );
        reveal(leaves_right);
        reveal(plan_ready);
    }
}

} // verus!
