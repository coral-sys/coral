//! **A host unit requires nothing of the memory from which it starts** (`host_units_free`).
//!
//! The plan checks of who writes a buffer (`only_upload_writes`), and of the bytes that an event
//! may touch, cover only events whose integer preconditions hold. A host unit that writes a staging
//! slot under a precondition that never holds would pass them all, yet the runner calls a host unit
//! whatever its precondition says. So verified startup refuses a plan with such a unit
//! (`OpenRefusal::HostPre`), whether or not its contract states a write. This excludes no useful
//! plan: a fill or a read copies, and requires nothing.
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::host_units::on_host;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::plan_meet::{event_at, events_in, device_is_host};
use coral_plan_ir::data::{DeploymentData, DeviceKindData, EventData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::{
    bounds::input_bounds_ok,
    data::{ContractData, LaunchData, PlanData},
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::contract_of;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
use vstd::prelude::*;

verus! {

/// Some launch of event `e` is on a host.
#[verifier::opaque]
pub open spec fn on_a_host(d: DeploymentData, e: EventData) -> bool {
    exists|l: int|
        0 <= l < e.launches@.len() && device_is_host(d, (#[trigger] e.launches@[l]).device)
}

/// **No event of plan `p` with a launch on a host has an integer precondition.**
#[verifier::opaque]
pub open spec fn host_units_free(d: DeploymentData, p: int) -> bool {
    forall|u: int, j: int|
        0 <= u < d.plans@[p].units@.len() && 0 <= j < events_in(d, p, u) && on_a_host(
            d,
            #[trigger] event_at(d, p, u, j),
        ) ==> event_at(d, p, u, j).int_pre@.len() == 0
}

/// **An event of a unit on a host has no integer precondition**, in the terms of the
/// deployment.
pub proof fn lemma_host_event_free(d: DeploymentData, p: int, u: int, j: int, h: DeviceId)
    requires
        host_units_free(d, p),
        input_bounds_ok(d),
        0 <= p < d.plans@.len(),
        on_host(d.den(), p as nat, u, h),
        0 <= j < contract_of(d.den(), p as nat, u).events.len(),
    ensures
        contract_of(d.den(), p as nat, u).events[j].int_pre.len() == 0,
{
    reveal(DeploymentData::den);
    reveal(PlanData::den);
    reveal(ContractData::den);
    reveal(EventData::den);
    reveal(LaunchData::den);
    reveal(on_host);
    coral_plan_ir::bounds::lemma_bounds_unit(d, p, u);
    let e = event_at(d, p, u, j);
    assert(contract_of(d.den(), p as nat, u).events[j] == e.den());
    assert(contract_of(d.den(), p as nat, u).events[j].launches[0] == e.launches@[0].den());
    assert(d.den().devices[h.0 as int] == d.devices@[h.0 as int].den());
    assert(device_is_host(d, e.launches@[0].device));
    assert(on_a_host(d, e)) by {
        reveal(on_a_host);
    }
    reveal(host_units_free);
}

/// Whether some launch of `e` is on a host.
fn check_on_a_host(d: &DeploymentData, e: &EventData) -> (r: bool)
    ensures
        r == on_a_host(*d, *e),
{
    proof {
        reveal(on_a_host);
    }
    let mut l: usize = 0;
    while l < e.launches.len()
        invariant
            l <= e.launches@.len(),
            forall|l2: int|
                0 <= l2 < l ==> !device_is_host(*d, (#[trigger] e.launches@[l2]).device),
        decreases e.launches@.len() - l,
    {
        let h = e.launches[l].device;
        if h < d.devices.len() as u64
            && matches!(d.devices[h as usize].kind, DeviceKindData::Host) {
            assert(device_is_host(*d, e.launches@[l as int].device));
            proof {
                reveal(on_a_host);
            }
            return true;
        }
        l += 1;
    }
    false
}

/// Checks `host_units_free`. `Err` names the first unit of plan `p` that violates it, or whose
/// contract is not listed.
pub fn check_host_free(d: &DeploymentData, p: usize) -> (r: Result<(), usize>)
    requires
        p < d.plans@.len(),
    ensures
        r is Ok ==> host_units_free(*d, p as int),
{
    let us = &d.plans[p].units;
    let mut u: usize = 0;
    while u < us.len()
        invariant
            p < d.plans@.len(),
            *us == d.plans@[p as int].units,
            u <= us@.len(),
            forall|w: int, j: int|
                0 <= w < u && 0 <= j < events_in(*d, p as int, w) && on_a_host(
                    *d,
                    #[trigger] event_at(*d, p as int, w, j),
                ) ==> event_at(*d, p as int, w, j).int_pre@.len() == 0,
        decreases us@.len() - u,
    {
        let c = us[u].contract.0;
        if c >= d.contracts.len() as u64 {
            return Err(u);
        }
        let es = &d.contracts[c as usize].events;
        let mut j: usize = 0;
        while j < es.len()
            invariant
                p < d.plans@.len(),
                u < d.plans@[p as int].units@.len(),
                c == d.plans@[p as int].units@[u as int].contract.0 && c < d.contracts@.len(),
                *es == d.contracts@[c as int].events,
                j <= es@.len(),
                forall|i: int|
                    0 <= i < j && on_a_host(*d, #[trigger] event_at(*d, p as int, u as int, i))
                        ==> event_at(*d, p as int, u as int, i).int_pre@.len() == 0,
            decreases es@.len() - j,
        {
            let free = es[j].int_pre.is_empty();
            if !free && check_on_a_host(d, &es[j]) {
                return Err(u);
            }
            assert(event_at(*d, p as int, u as int, j as int) == es@[j as int]);
            j += 1;
        }
        u += 1;
    }
    proof {
        reveal(host_units_free);
    }
    Ok(())
}

} // verus!
