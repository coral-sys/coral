//! The kernel declarations that this crate gives a serving root are for this device: their backend
//! string is the one that a plan for the device names.
use coral_device_h100::{constants, H100Kernels};
use coral_plan_ir::plugin::kernels::KernelDeclarations;

#[test]
fn the_kernels_are_of_this_device() {
    assert_eq!(H100Kernels::target(), constants().backend);
}
