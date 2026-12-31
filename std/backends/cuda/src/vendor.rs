//! **What opens a session's GPUs, on NVIDIA's**: a GPU, cuBLASLt on it, and the process's
//! collective library. Verus checks all of this file; it hands each call on to `raw`, a private
//! module, whose functions make the calls and state nothing (trust assumption `cuda-open`). The
//! lint rule `simt-device-makers` lists the files that may call these.
use crate::nccl::{BandTable, NcclGroup, TunerFile};
use crate::{CudaCollectives, CudaGpu};
pub use coral_driver_cuda::DriverBuild;
use coral_backend_gpu::backend::vendor::GpuOpenRefusal;
use coral_runtime_plugin::plugin::pinned::PinnedFile;
use vstd::prelude::*;

mod raw;

pub use raw::{open_cuda_files, open_device, open_device_with_untested_driver};
use raw::{
    raw_open_collectives, raw_open_cublaslt, raw_open_cuda, raw_open_cuda_with_untested_driver,
    raw_prepare_group, raw_unlisted_version, raw_untested_driver,
};

verus! {

/// One line of the list of driver builds that a CUDA GPU may open on: the build and the SHA-256 of
/// each of its libraries.
#[verifier::external_type_specification]
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a type specification, read by Verus only"))]
pub struct ExDriverBuild(DriverBuild);

/// **Opens CUDA GPU `ordinal`** on the CUDA runtime's files `runtime` (`pinned_files` of
/// `coral-runtime-plugin` checked them, and this checks each file again) and a driver whose build
/// and libraries are a line of `drivers`; at most `most_copies` copies stand before one event. A
/// refusal has the device's own words.
pub fn open_cuda(
    ordinal: i32,
    runtime: &[PinnedFile],
    drivers: &[DriverBuild],
    most_copies: usize,
) -> (r: Result<CudaGpu, GpuOpenRefusal>) {
    raw_open_cuda(ordinal, runtime, drivers, most_copies)
}

/// **[`open_cuda`] for an operator who allows a driver build that is on no line of `drivers`**,
/// from the version `least` on. A version of the list is held to its line. No claim is made for a
/// GPU on another build.
pub fn open_cuda_with_untested_driver(
    ordinal: i32,
    runtime: &[PinnedFile],
    drivers: &[DriverBuild],
    least: u32,
    most_copies: usize,
) -> (r: Result<CudaGpu, GpuOpenRefusal>) {
    raw_open_cuda_with_untested_driver(ordinal, runtime, drivers, least, most_copies)
}

/// The path and the SHA-256 of each file of a driver.
pub type DriverFiles = Vec<(String, [u8; 32])>;

/// **The version of the machine's driver if it is on no line of `drivers`**, for a start to tell
/// before it opens or reads anything. Refused: it cannot be read, or its first number is below
/// `least`. Nothing is promised of the answer: the open looks again.
pub fn unlisted_driver(drivers: &[DriverBuild], least: u32) -> (r: Result<Option<String>, String>) {
    raw_unlisted_version(drivers, least)
}

/// **The driver that this process opened, if it is on no line of the list**: its version, its
/// files, and the names of libraries that it could load and that nobody checks. For the operator to
/// read: nothing is promised of it.
pub fn untested_driver() -> (r: Option<(String, DriverFiles, Vec<String>)>) {
    raw_untested_driver()
}

/// **Opens cuBLASLt on every GPU of the process, `devs`**, from its one pinned file. It comes
/// before a device's opener loads a pick. Each GPU has its own handle on the one loaded library.
pub fn open_cublaslt(devs: &mut [CudaGpu], file: &PinnedFile) -> (r: Result<(), String>) {
    raw_open_cublaslt(devs, file)
}

/// **What a group of `world` ranks needs before its GPUs open**: the tuner plug-in loaded, and the
/// variables that NCCL reads set, while the process has one thread. Refused for a `world` that is
/// not in `tuned`, the sizes for which band tables were measured, and for a band table `bands` that
/// is none of `reviewed`, the tables that the device's pins hold, or names another size.
pub fn prepare_group(
    world: u32,
    tuned: &[u32],
    reviewed: &[BandTable<TunerFile>],
    bands: &str,
    tuner: &[u8],
) -> (r: Result<NcclGroup, String>) {
    raw_prepare_group(world, tuned, reviewed, bands, tuner)
}

/// **The process's collective library**, for the group that `prepared` is for, from the open device
/// `dev`.
pub fn open_collectives(
    dev: &CudaGpu,
    prepared: NcclGroup,
    nccl: &[u8],
    nccl_sha256: &[u8; 32],
) -> (r: Result<CudaCollectives, String>) {
    raw_open_collectives(dev, prepared, nccl, nccl_sha256)
}

} // verus!
