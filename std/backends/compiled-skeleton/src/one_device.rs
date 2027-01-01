//! **A deployment with one device beside the hosts runs all its plans on it**
//! (`coral_backend_compiled_model::history::plans_on_one_device`): each launch of a sealed plan is
//! on a device of the table.
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::history::plans_on_one_device;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
use vstd::prelude::*;

verus! {

/// Each launch of each plan is on a device of the deployment's table.
#[verifier::opaque]
pub open spec fn launches_in_table(d: Deployment) -> bool {
    forall|q: int, u: int, j: int, l: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= j < contract_of(
            d,
            q as nat,
            u,
        ).events.len() && 0 <= l < contract_of(d, q as nat, u).events[j].launches.len() ==> (
        #[trigger] contract_of(d, q as nat, u).events[j].launches[l]).device.0 < d.devices.len()
}

/// The table has one device that is no host.
#[verifier::opaque]
pub open spec fn one_device_table(d: Deployment, dev: DeviceId) -> bool {
    &&& dev.0 < d.devices.len() && !is_host(d.devices, dev)
    &&& forall|x: DeviceId| x.0 < d.devices.len() && !#[trigger] is_host(d.devices, x) ==> x == dev
}

/// So every launch is on that device or on a host.
pub proof fn lemma_plans_on_one_device(d: Deployment, dev: DeviceId)
    requires
        launches_in_table(d),
        one_device_table(d, dev),
    ensures
        plans_on_one_device(d, dev),
{
    reveal(launches_in_table);
    reveal(one_device_table);
    reveal(plans_on_one_device);
}

} // verus!
