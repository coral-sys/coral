//! **What the startups of `tests/open_two_gpus.rs` and `tests/open_two_gpus_failed.rs` share**: the
//! right config of the small two-GPU Llama, the fake MI210s, and one startup that differs from the
//! right one in one thing.
#![allow(dead_code, reason = "each test file uses part of it")]
use coral_fake_driver::stand_in::copy_of;
use crate::two_gpus::open_config;
use coral_backend_hip::{HipBackend, HipGpu, HipOpener, HipPendingGroupJoin};
use coral_backend_gpu::backend::vendor::GpuOpenRefusal;
use coral_backend_gpu::backend::SimtComm;
use coral_backend_gpu::files::KernelFile;
use coral_backend_gpu_init::Pins;
use coral_fake_driver::startup::{open_as_root, pinned_collectives, FakeCollectives};
use coral_fake_driver::{
    all_without_loader_variables, fake_device, fake_device_edited, register_kernels_on,
};
use coral_ffi_fakes::faults;
use coral_ffi_fakes::rccl::{release_joins, set_joins, Comm};
use coral_ffi_fakes::recorder::{take_calls, Call};
use coral_backend_gpu_init::target::on_fake::FakeTarget;
use coral_backend_gpu_init::target::CheckedDeviceFiles;
use coral_device_mi210::{Mi210Vendor, Mi210Target};
use coral_plan_ir::data::{DeploymentData, LaunchData};
use coral_plan_schema::open::{NamedFile, OpenConfig, OpenRefusedWire};
use coral_runtime_plugin::plugin::backend::{Fault, FaultKind};
use coral_runtime_plugin::plugin::open::HeldWhy;
use coral_runtime_plugin::plugin::pinned::PinnedFile;
use coral_runtime_plugin::plugin::target::{NamedDigest, NamedGroup, ServedTarget, TargetRefused};
use coral_runtime_requests::FaultWire;
use std::cell::RefCell;
use std::sync::{LazyLock, Mutex, PoisonError};
use std::time::Duration;

pub const LIBRARY: &str = "collective library";

pub static RIGHT: LazyLock<Result<(OpenConfig, Pins), String>> = LazyLock::new(|| open_config(2));

/// The fake's records, its faults and its GPUs are the process's, so the tests take turns.
pub static TURN: Mutex<()> = Mutex::new(());

/// Runs `body`, the body of the test `name`, alone and without the loader's variables.
pub fn alone(name: &str, body: impl FnOnce()) {
    if all_without_loader_variables(name).unwrap_or_else(|e| panic!("{e}")) {
        let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
        faults::clear();
        set_joins(&[]);
        body();
        release_joins();
        assert_eq!(faults::left(), [], "a planted fault that no call met");
    }
}

/// The right config and its pins.
pub fn right() -> (OpenConfig, Pins) {
    let (c, p) = RIGHT
        .as_ref()
        .unwrap_or_else(|e| panic!("the small model: {e}"));
    (c.clone(), copy_of(p))
}

/// What one startup differs in from the right one.
pub struct Case {
    pub config: fn(&mut OpenConfig, &mut Pins),
    /// The GPU that does not open.
    pub lost: Option<i32>,
    /// The driver's code with which the lost GPU, open by then, did not come to rest. `None`: it
    /// was not open, or was closed.
    pub held: Option<i32>,
    /// GPU 0's work never ends, and a wait for it gives up after this long.
    pub stuck: Option<Duration>,
    pub collectives: FakeCollectives,
    /// What is changed in the openers that the target gives.
    pub openers: fn(&mut [HipOpener]),
}

pub const GOOD: Case = Case {
    config: |_, _| (),
    lost: None,
    held: None,
    stuck: None,
    collectives: pinned_collectives,
    openers: |_| (),
};

pub type Device<'a> =
    Box<dyn Fn(i32, &[KernelFile], &[PinnedFile]) -> Result<HipGpu, GpuOpenRefusal> + 'a>;

/// The MI210 on the fake GPUs, whose openers a test changes on their way to startup.
pub struct Changed<'a> {
    of: FakeTarget<Mi210Vendor, Device<'a>, FakeCollectives>,
    openers: fn(&mut [HipOpener]),
}

impl ServedTarget for Changed<'_> {
    type B = HipBackend;
    type Comm = SimtComm;
    type Opener = HipOpener;
    type Join = HipPendingGroupJoin;
    type Files = CheckedDeviceFiles;

    fn check(
        &self,
        given: Vec<NamedGroup>,
        at: &[u32],
    ) -> Result<(CheckedDeviceFiles, Vec<NamedDigest>), TargetRefused> {
        self.of.check(given, at)
    }

    fn openers(
        &self,
        f: CheckedDeviceFiles,
        d: &DeploymentData,
        at: &[u32],
        secs: u32,
    ) -> Result<Vec<HipOpener>, TargetRefused> {
        let mut openers = self.of.openers(f, d, at, secs)?;
        (self.openers)(&mut openers);
        Ok(openers)
    }

    fn has_code(b: &HipBackend, l: &LaunchData) -> bool {
        Mi210Target::has_code(b, l)
    }
}

/// An event that does not come (`hipErrorNotReady`).
pub extern "C" fn not_ready(_: *mut std::ffi::c_void) -> std::ffi::c_int {
    600
}

/// The fake MI210s: `gpus` notes each that opens, `lost` does not, and GPU 0 is as `stuck` says
/// ([`Case`]).
pub fn target(
    gpus: &RefCell<Vec<i32>>,
    by: Pins,
    (lost, held, stuck): (Option<i32>, Option<i32>, Option<Duration>),
    collectives: FakeCollectives,
) -> FakeTarget<Mi210Vendor, Device<'_>, FakeCollectives> {
    let device: Device<'_> = Box::new(move |ordinal, kernels, matrix| {
        if lost == Some(ordinal) {
            return Err(GpuOpenRefusal {
                why: "it is lost".into(),
                held: held
                    .map(|code| HeldWhy::Failed(Some(Fault::driver(FaultKind::Device, code)))),
            });
        }
        gpus.borrow_mut().push(ordinal);
        register_kernels_on(ordinal, kernels);
        let mut dev = match stuck.filter(|_| ordinal == 0) {
            None => fake_device(ordinal, matrix)?,
            Some(limit) => {
                let mut dev = fake_device_edited(ordinal, matrix, |s| s.event_query = not_ready)?;
                dev.set_drain_limit(limit);
                dev
            }
        };
        // Memory of its own, so that the end of a GPU that was opened has something to free.
        dev.alloc(64).map_err(|e| format!("{e:?}"))?;
        Ok(dev)
    });
    FakeTarget {
        target: Mi210Target::pinned(by),
        device,
        collectives,
    }
}

/// Opens the right config as `case` changes it, and closes it: why it was refused, and the GPUs
/// that opened, in order.
pub fn open(case: Case) -> (Option<OpenRefusedWire>, Vec<i32>) {
    let (refused, gpus) = open_with_refusal(case);
    (refused.map(|(why, _)| why), gpus)
}

/// Why a startup was refused, and whether every GPU that was open came to rest.
pub type Refused = (OpenRefusedWire, Result<(), FaultWire>);

/// [`open`], with what the refusal says of the GPUs.
pub fn open_with_refusal(case: Case) -> (Option<Refused>, Vec<i32>) {
    let (mut c, mut by) = right();
    (case.config)(&mut c, &mut by);
    let gpus = RefCell::new(vec![]);
    // Closed or refused, the target that borrows `gpus` is gone at the end of this match.
    let why = {
        let target = Changed {
            of: target(
                &gpus,
                by,
                (case.lost, case.held, case.stuck),
                case.collectives,
            ),
            openers: case.openers,
        };
        match open_as_root(c, target).map(|s| s.close()) {
            Ok(Ok(_closed)) => None,
            Ok(Err(why)) => panic!("the close: {why:?}"),
            Err(n) => Some(n.into_parts()),
        }
    };
    (why, gpus.into_inner())
}

/// The right config opens: whatever was refused before it left no GPU claimed.
pub fn opens_again() {
    let (why, gpus) = open(GOOD);
    assert_eq!((why, gpus), (None, vec![0, 1]));
}

pub fn library(c: &mut OpenConfig) -> &mut Vec<NamedFile> {
    &mut c
        .files
        .iter_mut()
        .find(|g| g.name == LIBRARY)
        .expect("the library's group")
        .files
}

/// The communicators joined since the last look.
pub fn joined() -> Vec<Comm> {
    let mut all: Vec<Comm> = take_calls()
        .iter()
        .filter_map(|c| {
            if let Call::CommInit(x) = c {
                Some(*x)
            } else {
                None
            }
        })
        .collect();
    all.sort_by_key(|c| c.rank);
    all
}
