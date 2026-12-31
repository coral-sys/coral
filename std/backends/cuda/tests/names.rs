//! The target names of CUDA GPUs, as a deployment's device table spells them.
use coral_backend_cuda::LiveCudaFfi;
use coral_driver_ffi::gpu::VendorRuntime;

#[test]
fn target_names_match_the_device_table_spelling() {
    assert_eq!(LiveCudaFfi::target_name([9, 0, 0]), "cuda:sm_90");
    assert_eq!(LiveCudaFfi::target_name([8, 0, 0]), "cuda:sm_80");
    assert_ne!(LiveCudaFfi::target_name([9, 0, 10]), "hip:gfx90a");
}
