//! **Opening a HIP GPU checks the lease before any vendor library loads**, and a group of GPUs is
//! prepared only for a tuned size and with the reviewed plugin. This is a test program of its own,
//! so the variables that the first test sets race with no test of another file.
use coral_backend_hip::vendor::open_device;
use coral_backend_hip::rccl::{look_first, BandTable, CommRefused, PreparedGroup};
use coral_backend_gpu::device::{DeviceOpenRefusal, JOB_ENV, LEASE_ENV, REQUIRE_LEASE_ENV};
use coral_runtime_plugin::plugin::pinned::PinnedFile;
use coral_driver_ffi::FfiErr;

/// Where neither a job nor a lease is named, the driver refuses as it does inside a job's lease
/// (`leased`): for the process's threads, whose number may have changed since. The lease's look
/// refuses there when a lease is required, and a lease without a job or a variable that is set to
/// nothing always.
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
        matches!(r, Some(DeviceOpenRefusal::Ffi(FfiErr::EnvThreads(_)))),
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

/// In a job without a lease of this job, the open is refused as `NoLease` or `OtherJob`. With one,
/// and where neither a job nor a lease is named, it goes on to the driver, which refuses as `Ffi`
/// and does not panic: a HIP GPU opens only from the pinned ROCm closure.
#[test]
fn the_open_checks_the_lease_then_the_libraries() {
    std::env::remove_var(REQUIRE_LEASE_ENV);
    let planted: Vec<PinnedFile> = vec![(
        "rocm/lib/libamdhip64.so.7".into(),
        b"not a library".to_vec(),
        [0; 32],
    )];
    let open = || open_device(0, &planted, 1).err();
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
    // The closure refuses a process with a second thread before it checks a pin.
    // (`std/drivers/hip/tests/env_refused.rs` opens with one thread, and there the pin is refused.)
    // The test starts that thread itself: a runner that runs the tests one after another may have
    // no other thread.
    let (end, wait) = std::sync::mpsc::channel::<()>();
    let second = std::thread::spawn(move || wait.recv().is_err());
    let r = open();
    let threads = matches!(&r, Some(DeviceOpenRefusal::Ffi(FfiErr::EnvThreads(_))));
    assert!(
        threads,
        "a process with more than one thread opens no closure: {r:?}"
    );
    on_own_hardware(&open, &r);
    drop(end);
    assert!(
        second.join().unwrap(),
        "the second thread stood until the opens had answered"
    );
}

/// Two tables for two ranks that no card has, as the list that a device's pins hand in.
const BANDS: &str = "world=2;ar:0:max:ring:ll";
const BANDS_TREE: &str = "world=2;ar:0:4096:tree:ll;ar:4097:max:tree:simple";
const REVIEWED: [BandTable<u32>; 2] = [
    BandTable {
        bands: BANDS,
        with: 7,
    },
    BandTable {
        bands: BANDS_TREE,
        with: 7,
    },
];

/// **A group is prepared only for a tuned size and with the reviewed plugin.** Refused: a size that
/// is not on the given list, and one that is on it but that the band table does not name.
#[test]
fn a_group_needs_a_tuned_world_and_the_reviewed_plugin() {
    let try_for = |world, tuned: &[u32]| {
        PreparedGroup::for_world(world, tuned, &REVIEWED, BANDS, b"not the tuner").map(drop)
    };
    for (world, tuned) in [
        (3, &[2][..]),
        (2, &[]),
        (2, &[4]),
        (3, &[2, 3]),
        (8, &[2, 8]),
    ] {
        let r = try_for(world, tuned);
        assert!(
            matches!(r, Err(CommRefused::NoTuning { world: w }) if w == world),
            "{world} ranks of {tuned:?}: {r:?}"
        );
    }
    // Planted: a table that is not among the reviewed ones is refused by its own text, both by the
    // check before anything opens and when the group is prepared. With a reviewed table, the
    // plugin's bytes are checked next.
    let planted = BANDS_TREE.replace("4096", "4097");
    for r in [
        PreparedGroup::for_world(2, &[2], &REVIEWED, &planted, b"not the tuner").map(drop),
        look_first(2, &[2], &REVIEWED, &planted),
    ] {
        assert!(
            matches!(&r, Err(CommRefused::NoTable { bands }) if *bands == planted),
            "{r:?}"
        );
    }
    for bands in [BANDS, BANDS_TREE] {
        let r = PreparedGroup::for_world(2, &[2], &REVIEWED, bands, b"not the tuner").map(drop);
        assert!(
            matches!(r, Err(CommRefused::Ffi(FfiErr::PinMismatch { .. }))),
            "{bands}: {r:?}"
        );
    }
    // Planted: sizes 2 and 3, though the band table is for 2 only. The loop above shows that 3 is
    // refused; here 2 still gets as far as the plugin's bytes.
    assert!(matches!(
        try_for(2, &[2, 3]),
        Err(CommRefused::Ffi(FfiErr::PinMismatch { .. }))
    ));
    assert!(matches!(
        try_for(2, &[2]),
        Err(CommRefused::Ffi(FfiErr::PinMismatch { .. }))
    ));
}

/// Set in a child: it looks first, with exactly the variables that it was given.
const LOOKS: &str = "CORAL_TEST_LOOKS_FIRST";

/// **The early look refuses a variable of RCCL's that is set otherwise than its list has it, by its
/// name**, before the start has done any work. Each case is a process of its own. Control: with
/// none set, it passes.
#[test]
fn the_early_look_refuses_a_variable_off_the_list() {
    if std::env::var_os(LOOKS).is_some() {
        let said = match look_first(2, &[2], &REVIEWED, BANDS) {
            Ok(()) => "passed".into(),
            Err(CommRefused::Ffi(FfiErr::EnvRefused(name))) => name,
            Err(other) => format!("{other:?}"),
        };
        println!("\nthe look: {said}");
        return;
    }
    let look = |set: Option<(&str, &str)>| {
        let mut child = std::process::Command::new(std::env::current_exe().expect("this test"));
        child
            .args(["--exact", "the_early_look_refuses_a_variable_off_the_list"])
            .arg("--nocapture")
            .env_clear()
            .env(LOOKS, "1")
            .envs(set);
        let out = child.output().expect("the child runs");
        let said = String::from_utf8_lossy(&out.stdout).into_owned();
        let line = said.lines().find_map(|l| l.split_once("the look: "));
        line.unwrap_or_else(|| panic!("the child did not look: {said}"))
            .1
            .to_string()
    };
    assert_eq!(look(None), "passed");
    // The list sets the first of these to another value, and has the second not at all.
    for (name, value) in [("NCCL_ALGO", "tree"), ("NCCL_NET_PLUGIN", "x")] {
        let said = look(Some((name, value)));
        assert!(said.contains(name), "{name}: {said}");
    }
}
