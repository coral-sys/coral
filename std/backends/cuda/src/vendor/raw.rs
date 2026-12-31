//! **The trusted calls that open what a session runs on, on NVIDIA's GPUs** (trust assumption
//! `cuda-open`). Each private `raw_*` function makes exactly the call that its doc names, once,
//! with the arguments that it is given, and states nothing. The lint rule `simt-device-makers`
//! lists the files that may call the makers.
use crate::nccl::{open_nccl, BandTable, NcclGroup, NcclRefused, TunerFile};
use crate::{CudaCollectives, CudaGpu};
use coral_driver_cuda::{unlisted_version, CudaClosure, DriverBuild, LiveCudaFfi};
use crate::vendor::DriverFiles;
use coral_backend_gpu::backend::vendor::GpuOpenRefusal;
use coral_backend_gpu::device::libs::refs;
use coral_backend_gpu::device::{DeviceOpenRefusal, MatrixLibraryFiles};
use coral_runtime_plugin::plugin::pinned::PinnedFile;
use vstd::prelude::*;

/// **Opens CUDA GPU `ordinal`** where the GPU lease allows it (`Gpu::open_leased`). It opens the
/// CUDA runtime's pinned files `runtime`, each checked against its pin, and a driver whose build
/// and libraries are a line of `drivers`; then it opens the GPU's runtime from them. At most
/// `most_copies` copies stand before one event.
pub fn open_device(
    ordinal: i32,
    runtime: &[PinnedFile],
    drivers: &[DriverBuild],
    most_copies: usize,
) -> Result<CudaGpu, DeviceOpenRefusal> {
    CudaGpu::open_leased(ordinal, most_copies, || {
        let set = CudaClosure::require_pinned(&refs(runtime), drivers)?;
        Ok((LiveCudaFfi::open_on_device(ordinal)?, set))
    })
}

/// **[`open_device`] on a driver build that may be on no line of `drivers`**
/// (`CudaClosure::require_with_untested_driver`): the first number of its version is not below
/// `least`. Nothing is claimed of a GPU on such a build.
pub fn open_device_with_untested_driver(
    ordinal: i32,
    runtime: &[PinnedFile],
    drivers: &[DriverBuild],
    least: u32,
    most_copies: usize,
) -> Result<CudaGpu, DeviceOpenRefusal> {
    CudaGpu::open_leased(ordinal, most_copies, || {
        let set = CudaClosure::require_with_untested_driver(&refs(runtime), drivers, least)?;
        Ok((LiveCudaFfi::open_on_device(ordinal)?, set))
    })
}

/// **Opens the files that CUDA GPUs open from, and no GPU.** Opening them sets environment
/// variables, which C code reads, so it requires a process with one thread. A program that opens
/// GPUs from several threads calls this first: [`open_device`] with the same files and list then
/// finds them open and sets nothing.
pub fn open_cuda_files(
    runtime: &[PinnedFile],
    drivers: &[DriverBuild],
) -> Result<(), DeviceOpenRefusal> {
    CudaClosure::require_pinned(&refs(runtime), drivers)
        .map(drop)
        .map_err(DeviceOpenRefusal::Ffi)
}

verus! {

/// CUDA's driver, opaque to the proofs.
#[verifier::external_type_specification]
// Trust assumption `cuda-open`.
#[verifier::external_body]
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a type specification, read by Verus only"))]
pub struct ExLiveCudaFfi(LiveCudaFfi);

/// What a group needs before its GPUs open, opaque to the proofs.
#[verifier::external_type_specification]
// Trust assumption `cuda-open`.
#[verifier::external_body]
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a type specification, read by Verus only"))]
pub struct ExNcclGroup(NcclGroup);

/// [`open_device`] of GPU `ordinal`, on the CUDA runtime's pinned files `runtime` and the driver
/// builds `drivers`.
// Trust assumption `cuda-open`.
#[verifier::external_body]
pub(super) fn raw_open_cuda(
    ordinal: i32,
    runtime: &[PinnedFile],
    drivers: &[DriverBuild],
    most_copies: usize,
) -> (r: Result<CudaGpu, GpuOpenRefusal>) {
    open_device(ordinal, runtime, drivers, most_copies).map_err(GpuOpenRefusal::from)
}

/// [`open_device_with_untested_driver`] of GPU `ordinal`, on the CUDA runtime's pinned files
/// `runtime`, for the driver builds `drivers` and those of another version from `least` on.
// Trust assumption `cuda-open`.
#[verifier::external_body]
pub(super) fn raw_open_cuda_with_untested_driver(
    ordinal: i32,
    runtime: &[PinnedFile],
    drivers: &[DriverBuild],
    least: u32,
    most_copies: usize,
) -> (r: Result<CudaGpu, GpuOpenRefusal>) {
    open_device_with_untested_driver(ordinal, runtime, drivers, least, most_copies).map_err(
        GpuOpenRefusal::from,
    )
}

/// `unlisted_version` of the driver crate, for the driver builds `drivers` and the least first
/// number `least`.
// Trust assumption `cuda-open`.
#[verifier::external_body]
pub(super) fn raw_unlisted_version(drivers: &[DriverBuild], least: u32) -> (r: Result<
    Option<String>,
    String,
>) {
    unlisted_version(drivers, least).map_err(|e| e.to_string())
}

/// `CudaClosure::untested_driver` of the process's open closure: the version, the files and the
/// unchecked names of that build. `None` also while no closure is open.
// Trust assumption `cuda-open`.
#[verifier::external_body]
pub(super) fn raw_untested_driver() -> (r: Option<(String, DriverFiles, Vec<String>)>) {
    let open = CudaClosure::current().ok().flatten()?;
    let d = open.untested_driver()?;
    Some((d.version().to_owned(), d.files().to_vec(), d.unchecked().to_vec()))
}

/// `CudaGpu::open_blaslt` of the pinned cuBLASLt `file` on the first device, then
/// `CudaGpu::open_blaslt_like` of that device on each other one.
// Trust assumption `cuda-open`.
#[verifier::external_body]
pub(super) fn raw_open_cublaslt(devs: &mut [CudaGpu], file: &PinnedFile) -> (r: Result<
    (),
    String,
>) {
    let Some((first, rest)) = devs.split_first_mut() else { return Ok(()) };
    first.open_blaslt(MatrixLibraryFiles::Bytes { code: &file.1, sha256: file.2 }).map_err(
        |e| e.to_string(),
    )?;
    rest.iter_mut().try_for_each(|dev| dev.open_blaslt_like(first)).map_err(|e| e.to_string())
}

/// `NcclGroup::for_world`: what the group of `world` ranks, one of `tuned`, needs before a GPU
/// opens under the band table `bands`, one of `reviewed`.
// Trust assumption `cuda-open`.
#[verifier::external_body]
pub(super) fn raw_prepare_group(
    world: u32,
    tuned: &[u32],
    reviewed: &[BandTable<TunerFile>],
    bands: &str,
    tuner: &[u8],
) -> (r: Result<NcclGroup, String>) {
    NcclGroup::for_world(world, tuned, reviewed, bands, tuner).map_err(words)
}

/// `nccl::open_nccl` for the group that `prepared` is for, from the open device `dev`.
// Trust assumption `cuda-open`.
#[verifier::external_body]
pub(super) fn raw_open_collectives(
    dev: &CudaGpu,
    prepared: NcclGroup,
    nccl: &[u8],
    nccl_sha256: &[u8; 32],
) -> (r: Result<CudaCollectives, String>) {
    open_nccl(dev, prepared, nccl, nccl_sha256).map_err(words)
}

} // verus!
/// The driver's own words where it refused, else the refusal's name and numbers.
fn words(e: NcclRefused) -> String {
    match e {
        NcclRefused::Ffi(why) => why.to_string(),
        why => format!("{why:?}"),
    }
}
