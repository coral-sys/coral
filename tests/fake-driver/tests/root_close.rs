//! **A device that fails as it closes gives the fault back** (compiled only with
//! `--cfg coral_fake_driver`), through coral-runtime-serving's `ServingSession::close` and through
//! the close of the root coral-shared-mi210. After the session opened, every wait of the vendor for
//! work on the GPU fails by a planted code. The close then gives `FaultWire::Device` with that code
//! and gives the GPU up: nothing is freed, and the process does not open that GPU again. Controls:
//! the same session closes well without the fault, and the GPU opens after it.
//!
//! **A refusal once the GPU is open closes it**: no contract of startup says so, so this test does.
//! A close waits for the GPU and then the drop waits for it again, so a close asks for more waits
//! than a drop alone: the test counts the waits to see that a refused startup closed the GPU.
//!
//! **The root here is its own source file**, `engines/shared/mi210/src/lib.rs`, compiled into this
//! test. A root names its target and takes no other, so in this file the name `coral_device_mi210`
//! is this test's stand-in: the MI210's own checks of its files, with the stand-in files' pins and
//! a fake device ([`Mi210Target`]). Everything else the root names is the real thing.
#![cfg(coral_fake_driver)]

extern crate coral_device_mi210 as real_mi210;
extern crate self as coral_device_mi210;

use coral_fake_driver::stand_in::copy_of;
use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};

use coral_backend_hip::{HipBackend, HipGpu, HipOpener, HipPendingGroupJoin};
use coral_backend_gpu::backend::SimtComm;
use coral_backend_gpu::files::KernelFile;
use coral_fake_driver::startup::{open_on_fake, pinned_collectives, FakeCollectives, FakeSession};
use coral_backend_gpu_init::Pins;
use coral_fake_driver::{fake_device_edited, register_kernels, small, without_loader_variables};
use coral_driver_ffi::CoreSyms;
use coral_plan_ir::data::{DeploymentData, LaunchData};
use coral_plan_schema::open::{OpenConfig, OpenRefusedWire};
use coral_runtime_plugin::plugin::pinned::PinnedFile;
use coral_runtime_plugin::plugin::target::{NamedDigest, NamedGroup, ServedTarget, TargetRefused};
use coral_runtime_plugin::plugin::backend::DRIVER_FAILED;
use coral_runtime_requests::{DeviceFaultWire, FaultOriginWire, FaultWire};
use real_mi210::Mi210Vendor;
use coral_backend_gpu_init::target::on_fake::FakeTarget;
use coral_backend_gpu_init::target::CheckedDeviceFiles;

pub use real_mi210::{a_step_is_late, constants, look_first, pins};
/// The kernels that the root names: made up from its plans, whose stand-ins no card declares.
pub use coral_test_plans::made_up::Kernels as Mi210Kernels;

#[path = "support/root_mi210_lm.rs"]
#[allow(dead_code, reason = "a root's calls that this test does not make")]
mod lm;

/// The planted code: hipErrorLaunchFailure.
const LOST: c_int = 719;

/// What every later wait for work on the fake GPU gives; 0: it ends well.
static WAITS: AtomicI32 = AtomicI32::new(0);

/// The waits asked for.
static ASKED: AtomicUsize = AtomicUsize::new(0);

extern "C" fn wait(_: *mut c_void) -> c_int {
    ASKED.fetch_add(1, Ordering::SeqCst);
    WAITS.load(Ordering::SeqCst)
}

fn edit(s: &mut CoreSyms) {
    (s.stream_synchronize, s.event_synchronize, s.event_query) = (wait, wait, wait);
}

fn device(ordinal: i32, kernels: &[KernelFile], matrix: &[PinnedFile]) -> Result<HipGpu, String> {
    register_kernels(kernels);
    fake_device_edited(ordinal, matrix, edit)
}

/// The config that opens, and its pins.
static RIGHT: LazyLock<Result<(OpenConfig, Pins), String>> = LazyLock::new(small::right);

fn right() -> Result<(OpenConfig, Pins), String> {
    let (c, p) = RIGHT.as_ref().map_err(Clone::clone)?;
    Ok((c.clone(), copy_of(p)))
}

/// **The MI210 as the root names it, on the fake GPU.** It is given the real pins, which no
/// stand-in file matches, and checks the files against the stand-ins' own.
pub struct Mi210Target {
    _real: coral_backend_gpu_init::Pins,
}

/// What makes the device.
type Make = fn(i32, &[KernelFile], &[PinnedFile]) -> Result<HipGpu, String>;

type Fake = FakeTarget<Mi210Vendor, Make, FakeCollectives>;

impl Mi210Target {
    /// As `coral_device_mi210::Mi210Target::pinned`.
    pub const fn pinned(pins: Pins) -> Self {
        Mi210Target { _real: pins }
    }

    fn fake() -> Result<Fake, TargetRefused> {
        let (_, by) = right().map_err(|why| TargetRefused::Device { why, held: None })?;
        Ok(FakeTarget {
            target: real_mi210::Mi210Target::pinned(by),
            device,
            collectives: pinned_collectives,
        })
    }
}

impl ServedTarget for Mi210Target {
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
        Self::fake()?.check(given, at)
    }

    fn openers(
        &self,
        f: CheckedDeviceFiles,
        d: &DeploymentData,
        at: &[u32],
        secs: u32,
    ) -> Result<Vec<HipOpener>, TargetRefused> {
        Self::fake()?.openers(f, d, at, secs)
    }

    fn has_code(b: &HipBackend, l: &LaunchData) -> bool {
        Fake::has_code(b, l) && !NO_CODE.load(Ordering::SeqCst)
    }
}

/// Set: the open GPU says that it has the code of no launch. The files are asked for it before
/// that, so no config comes this far without the code of a kernel.
static NO_CODE: AtomicBool = AtomicBool::new(false);

/// One session claims the fake GPU at a time, and the planted code is the process's.
static GPU: Mutex<()> = Mutex::new(());

fn gpu() -> MutexGuard<'static, ()> {
    GPU.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Opens with `open` and closes with `close`; then opens again and fails every wait of that close.
/// The GPU is then not opened again.
fn closes<S>(
    open: impl Fn(OpenConfig) -> Result<S, OpenRefusedWire>,
    close: impl Fn(S) -> Result<(), FaultWire>,
) -> Result<(), String> {
    let _held = gpu();
    WAITS.store(0, Ordering::SeqCst);
    let opened = || open(right()?.0).map_err(|why| format!("{why:?}"));
    let got = close(opened()?);
    assert!(got.is_ok(), "control: no wait fails: {got:?}");
    let s = opened()?;
    WAITS.store(LOST, Ordering::SeqCst);
    let got = close(s);
    WAITS.store(0, Ordering::SeqCst);
    let told = |c: &DeviceFaultWire| {
        (c.origin, c.code, c.reason) == (FaultOriginWire::Driver, Some(LOST), DRIVER_FAILED)
    };
    assert!(
        matches!(&got, Err(FaultWire::Device { cause: Some(c) }) if told(c)),
        "{got:?}"
    );
    let again = open(right()?.0).err();
    assert!(
        matches!(again, Some(OpenRefusedWire::Device { .. })),
        "the GPU was given up, and is still held: {again:?}"
    );
    Ok(())
}

#[test]
fn a_failed_wait_comes_out_of_the_serving_sessions_close() -> Result<(), String> {
    if !without_loader_variables("a_failed_wait_comes_out_of_the_serving_sessions_close")? {
        return Ok(());
    }
    let (_, by) = right()?;
    let open = |c| open_on_fake(c, copy_of(&by), device).map_err(|n| n.into_parts().0);
    closes(open, |s| s.close().map(|_closed| ()))
}

#[test]
fn a_failed_wait_comes_out_of_the_language_models_root() -> Result<(), String> {
    if !without_loader_variables("a_failed_wait_comes_out_of_the_language_models_root")? {
        return Ok(());
    }
    closes(
        |c| lm::open(c).map_err(|n| n.into_parts().0),
        |s| s.close().map(|_closed| ()),
    )
}

/// A launch without its code object is found once the GPU is open. Control: a session that is
/// closed asks for more waits than one that is dropped.
#[test]
fn a_refusal_once_the_gpu_is_open_closes_it() -> Result<(), String> {
    if !without_loader_variables("a_refusal_once_the_gpu_is_open_closes_it")? {
        return Ok(());
    }
    let _held = gpu();
    WAITS.store(0, Ordering::SeqCst);
    // The waits of a startup of `c` and of what `end` does with the session.
    let waits = |c: OpenConfig,
                 end: fn(FakeSession<Make>)|
     -> Result<(usize, Option<OpenRefusedWire>), String> {
        ASKED.store(0, Ordering::SeqCst);
        let refused = open_on_fake(c, right()?.1, device as Make)
            .map(end)
            .err()
            .map(|n| n.into_parts().0);
        Ok((ASKED.load(Ordering::SeqCst), refused))
    };
    let (dropped, why) = waits(right()?.0, drop)?;
    assert!(why.is_none(), "{why:?}");
    let (closed, why) = waits(right()?.0, |s| assert!(s.close().is_ok(), "a clean close"))?;
    assert!(why.is_none(), "{why:?}");
    assert!(
        closed > dropped,
        "control: {closed} waits of a close, {dropped} of a drop"
    );

    ASKED.store(0, Ordering::SeqCst);
    NO_CODE.store(true, Ordering::SeqCst);
    let why = lm::open(right()?.0).err().map(|n| n.into_parts());
    NO_CODE.store(false, Ordering::SeqCst);
    let refused = ASKED.load(Ordering::SeqCst);
    assert!(
        matches!(why, Some((OpenRefusedWire::NoCode { .. }, Ok(())))),
        "the GPU was closed: {why:?}"
    );
    assert!(
        refused > dropped,
        "{refused} waits of a refusal, {dropped} of a drop, {closed} of a close"
    );

    // The same with a close that fails: the refusal keeps its own reason, and says that the GPU did
    // not come to rest.
    NO_CODE.store(true, Ordering::SeqCst);
    WAITS.store(LOST, Ordering::SeqCst);
    let why = lm::open(right()?.0).err().map(|n| n.into_parts());
    WAITS.store(0, Ordering::SeqCst);
    NO_CODE.store(false, Ordering::SeqCst);
    let Some((OpenRefusedWire::NoCode { .. }, Err(FaultWire::Device { cause: Some(c) }))) = &why
    else {
        return Err(format!("{why:?}"));
    };
    assert_eq!(
        (c.origin, c.code, c.reason),
        (FaultOriginWire::Driver, Some(LOST), DRIVER_FAILED)
    );
    Ok(())
}
