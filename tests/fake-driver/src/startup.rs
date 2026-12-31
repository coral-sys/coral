//! **The MI210's startup on the fake GPU** ([`open_on_fake`]): coral-runtime-serving's own startup
//! and session, with the plugins of the root coral-shared-mi210 and the MI210's own checks of its
//! files. Four things differ from what the root opens: the caller's pins, kernels that the test
//! declares ([`made_up::Kernels`]), the caller's devices in the GPUs' place, and a fake RCCL.
use crate::fake_collectives_for;
use coral_backend_gpu_init::Pins;
use coral_backend_cuda::CudaCollectives;
use coral_backend_hip::{HipCollectives, HipGpu};
use coral_backend_gpu::backend::{SimtComm, SimtCore, SimtOpener, PendingGroupJoin, VendorDriver};
use coral_backend_gpu::files::KernelFile;
use coral_format_tensor::safetensors::Safetensors;
use coral_test_plans::libraries::{host_kernel, LmHost, LmLibrary, LmRule};
use coral_device_mi210::pins::RCCL;
use coral_backend_gpu_init::target::on_fake::FakeTarget;
use coral_device_mi210::{Mi210Vendor, Mi210Target};
use coral_plan_schema::open::OpenConfig;
use coral_runtime_serving::{ServingSession, TargetNotOpened};
use coral_runtime_plugin::plugin::pinned::PinnedFile;
use coral_runtime_plugin::plugin::target::ServedTarget;
use coral_plan_ir::plugin::kernels::KernelDeclarations;
use coral_test_plans::made_up;

/// The session of the root coral-shared-mi210, on target `T`.
pub type SessionOn<T, K = made_up::Kernels> =
    ServingSession<LmLibrary<K>, LmRule, Safetensors, T, LmHost>;

/// The session of the root on devices that `D` makes, several of them with [`pinned_collectives`].
pub type FakeSession<D> = SessionOn<FakeTarget<Mi210Vendor, D, FakeCollectives>>;

/// How the collective library is made, for as many ranks as it is told, under the band table of the
/// target's pins.
pub type FakeCollectives = fn(u32, Option<&'static str>) -> Result<HipCollectives, String>;

/// **The fake RCCL under the pinned one's digest**, so it has the collectives that the plans
/// launch: for two ranks, as the real one, and for four, which the real one refuses since nobody
/// measured its tuning there.
///
/// # Errors
/// Another number of ranks, pins without a band table, or as [`fake_collectives_for`].
pub fn pinned_collectives(
    ranks: u32,
    bands: Option<&'static str>,
) -> Result<HipCollectives, String> {
    match ranks {
        2 | 4 => fake_collectives_for(ranks, bands.ok_or("the pins name no band table")?, RCCL),
        n => Err(format!("a fake RCCL for {n} ranks")),
    }
}

/// **Opens the MI210 for `c` on fake GPUs**, its files checked against `by`. `device` gets the
/// ordinal, the kernels about to be loaded and the hipBLASLt files.
///
/// # Errors
/// As the root's own `open`.
pub fn open_on_fake<D>(
    c: OpenConfig,
    by: Pins,
    device: D,
) -> Result<FakeSession<D>, TargetNotOpened>
where
    D: Fn(i32, &[KernelFile], &[PinnedFile]) -> Result<HipGpu, String>,
{
    let target = Mi210Target::pinned(by);
    open_as_root(
        c,
        FakeTarget {
            target,
            device,
            collectives: pinned_collectives,
        },
    )
}

/// How the collective library of an H100 is made, for as many ranks as it is told. One H100 has
/// none.
pub type NoCollectives = fn(u32, Option<&'static str>) -> Result<CudaCollectives, String>;

/// **Opens `target` for `c` as the root opens the MI210**: the same startup with the same plugins,
/// over any vendor's driver `D`.
///
/// # Errors
/// As the root's own `open`.
pub fn open_as_root<T, D>(c: OpenConfig, target: T) -> Result<SessionOn<T>, TargetNotOpened>
where
    D: VendorDriver,
    T: ServedTarget<
        B = SimtCore<D>,
        Comm = SimtComm,
        Opener = SimtOpener<D>,
        Join = PendingGroupJoin<D>,
    >,
{
    open_as(c, target)
}

/// [`open_as_root`] with the kernels `K` in the made-up ones' place: a target's own, for a plan at
/// the widths that it has.
///
/// # Errors
/// As the root's own `open`.
pub fn open_as<K, T, D>(c: OpenConfig, target: T) -> Result<SessionOn<T, K>, TargetNotOpened>
where
    K: KernelDeclarations + 'static,
    D: VendorDriver,
    T: ServedTarget<
        B = SimtCore<D>,
        Comm = SimtComm,
        Opener = SimtOpener<D>,
        Join = PendingGroupJoin<D>,
    >,
{
    ServingSession::open::<_, _>(c, target, host_kernel())
}
