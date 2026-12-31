//! The kernel declarations that this crate gives a serving root are for this device: their backend
//! string is the one that a plan for the device names.
use coral_device_mi210::{constants, Mi210Kernels};
use coral_plan_ir::plugin::kernels::KernelDeclarations;

#[test]
fn the_kernels_are_of_this_device() {
    assert_eq!(Mi210Kernels::target(), constants().backend);
}
