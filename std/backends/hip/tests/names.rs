//! The target names of HIP GPUs, as a deployment's device table spells them.
use coral_backend_hip::LiveHipFfi;
use coral_driver_ffi::gpu::VendorRuntime;

#[test]
fn target_names_match_the_device_table_spelling() {
    assert_eq!(LiveHipFfi::target_name([9, 0, 10]), "hip:gfx90a");
    assert_eq!(LiveHipFfi::target_name([11, 0, 0]), "hip:gfx1100");
    assert_eq!(LiveHipFfi::target_name([9, 4, 2]), "hip:gfx942");
}
