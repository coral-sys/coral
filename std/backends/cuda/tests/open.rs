//! **Opening a CUDA GPU checks the lease before any vendor library loads.** This is a test program
//! of its own, so the variables that it sets race with no other test. In a job without a lease of
//! this job, the open is refused as `NoLease` or `OtherJob`. With one, and where neither a job nor
//! a lease is named, it goes on to the driver, which refuses these planted files as `Ffi` and does
//! not panic: a CUDA GPU opens only from the CUDA runtime's files and a listed driver build.
use coral_backend_cuda::vendor::open_device;
use coral_backend_gpu::device::{DeviceOpenRefusal, JOB_ENV, LEASE_ENV, REQUIRE_LEASE_ENV};
use coral_runtime_plugin::plugin::pinned::PinnedFile;

/// Where neither a job nor a lease is named, the driver refuses with the very words that it has
/// inside a job's lease (`leased`). The lease's look refuses there when a lease is required, and a
/// lease without a job or a variable that is set to nothing always.
fn on_own_hardware(
    open: &dyn Fn() -> Option<DeviceOpenRefusal>,
    leased: &Option<DeviceOpenRefusal>,
) {
    std::env::remove_var(JOB_ENV);
    let r = open();
    assert!(
        matches!(r, Some(DeviceOpenRefusal::OtherJob { job: None, .. })),
        "a lease and no job: {r:?}"
    );
    std::env::remove_var(LEASE_ENV);
    let r = open();
    assert!(
        matches!(r, Some(DeviceOpenRefusal::Ffi(_))) && format!("{r:?}") == format!("{leased:?}"),
        "on own hardware the driver answers: {r:?}, and in a lease {leased:?}"
    );
    std::env::set_var(REQUIRE_LEASE_ENV, "1");
    let r = open();
    assert!(
        matches!(r, Some(DeviceOpenRefusal::LeaseRequired)),
        "a lease is required: {r:?}"
    );
    std::env::remove_var(REQUIRE_LEASE_ENV);
    for name in [LEASE_ENV, JOB_ENV, REQUIRE_LEASE_ENV] {
        std::env::set_var(name, "");
        let r = open();
        assert!(
            matches!(r, Some(DeviceOpenRefusal::LeaseMalformed { name: n, .. }) if n == name),
            "{name} set to nothing: {r:?}"
        );
        std::env::remove_var(name);
    }
}

#[test]
fn the_open_checks_the_lease_then_the_libraries() {
    std::env::remove_var(REQUIRE_LEASE_ENV);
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
        matches!(r, Some(DeviceOpenRefusal::NoLease { .. })),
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
    on_own_hardware(&open, &r);
}
