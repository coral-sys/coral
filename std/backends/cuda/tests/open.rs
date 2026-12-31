//! **Opening a CUDA GPU checks the lease before any vendor library loads.** This is a test program
//! of its own, so the variables that it sets race with no other test. Without a lease of this job,
//! the open is refused as `NoLease` or `OtherJob`. With one, it goes on to the driver, which
//! refuses these planted files as `Ffi` and does not panic: a CUDA GPU opens only from the CUDA
//! runtime's files and a listed driver build.
use coral_backend_cuda::vendor::open_device;
use coral_backend_gpu::device::{DeviceOpenRefusal, JOB_ENV, LEASE_ENV};
use coral_runtime_plugin::plugin::pinned::PinnedFile;

#[test]
fn the_open_checks_the_lease_then_the_libraries() {
    let planted: Vec<PinnedFile> = vec![(
        "cuda/libcudart.so.13".into(),
        b"not a library".to_vec(),
        [0; 32],
    )];
    let open = || open_device(0, &planted, &[], 1).err();
    std::env::remove_var(LEASE_ENV);
    std::env::set_var(JOB_ENV, "625803");
    let r = open();
    assert!(
        matches!(r, Some(DeviceOpenRefusal::NoLease)),
        "no lease: {r:?}"
    );
    std::env::set_var(LEASE_ENV, "625804");
    let r = open();
    assert!(
        matches!(r, Some(DeviceOpenRefusal::OtherJob { .. })),
        "other job: {r:?}"
    );
    std::env::set_var(LEASE_ENV, "625803");
    let r = open();
    assert!(
        matches!(r, Some(DeviceOpenRefusal::Ffi(_))),
        "past the lease, the driver refuses: {r:?}"
    );
}
