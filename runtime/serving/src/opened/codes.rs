//! Verified startup's last check: each device holds the code of the launches that run on it.
use coral_runtime_plugin::plugin::backend::Device;
use super::unloaded;
#[cfg(verus_keep_ghost)]
use super::{codes_loaded, device_loaded};
use coral_plan_ir::data::DeploymentData;
use coral_plan_schema::open::OpenRefusedWire;
use coral_runtime_plugin::plugin::target::ServedTarget;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
use vstd::prelude::*;

verus! {

/// Checks that every device holds the code of the launches that run on it. Refused with the first
/// launch whose code a device lacks. Each device is asked for its own launches only.
pub fn check_codes<T: ServedTarget>(devs: &[T::B], d: &DeploymentData) -> (r: Result<
    (),
    OpenRefusedWire,
>)
    requires
        forall|i: int| 0 <= i < devs@.len() ==> (#[trigger] devs@[i]).wf(),
    ensures
        r is Ok ==> codes_loaded::<T>(*d, devs@),
{
    let mut i: usize = 0;
    while i < devs.len()
        invariant
            i <= devs@.len(),
            forall|k: int| 0 <= k < devs@.len() ==> (#[trigger] devs@[k]).wf(),
            forall|k: int, row: u64|
                0 <= k < i && (#[trigger] devs@[k]).view().device == DeviceId(row as nat)
                    ==> #[trigger] device_loaded::<T>(*d, devs@[k], row),
        decreases devs@.len() - i,
    {
        let row = devs[i].device_id();
        if let Some((contract, event, launch)) = unloaded::<T>(&devs[i], d, row) {
            return Err(
                OpenRefusedWire::NoCode {
                    contract: contract as u64,
                    event: event as u64,
                    launch: launch as u64,
                },
            );
        }
        i += 1;
    }
    proof {
        reveal(codes_loaded);
    }
    Ok(())
}

} // verus!
