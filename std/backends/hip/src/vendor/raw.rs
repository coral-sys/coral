//! **The trusted calls that open what a session runs on, on AMD's GPUs** (trust assumption
//! `hip-open`). Each private `raw_*` function makes the call that its doc names, once, with the
//! arguments that it is given, and states nothing; `raw_open_hipblaslt` alone makes one call for
//! each GPU. The lint rule `simt-device-makers` lists the files that may call the makers.
use crate::rccl::{look_first, open_rccl, BandTable, CommRefused, PreparedGroup};
use crate::{HipCollectives, HipGpu};
use coral_driver_hip::{LiveHipFfi, RocmClosure};
use coral_backend_gpu::backend::vendor::GpuOpenRefusal;
use coral_backend_gpu::device::libs::refs;
use coral_backend_gpu::device::{DeviceOpenRefusal, MatrixLibraryFiles};
use coral_runtime_plugin::plugin::pinned::PinnedFile;
use vstd::prelude::*;

/// **HIP GPU `ordinal`, opened** where the GPU lease allows it (`Gpu::open_leased`) from the files
/// `closure` of the pinned ROCm closure: each file is checked against its pin and loaded from its
/// sealed copy, and then the runtime opens from them. At most `most_copies` copies go to the driver
/// by one call.
pub fn open_device(
    ordinal: i32,
    closure: &[PinnedFile],
    most_copies: usize,
) -> Result<HipGpu, DeviceOpenRefusal> {
    HipGpu::open_leased(ordinal, most_copies, || {
        let set = RocmClosure::require_pinned(&refs(closure))?;
        Ok((LiveHipFfi::open_on_device(ordinal)?, set))
    })
}

/// **Opens the pinned files that HIP GPUs open from, and no GPU.** The first open of these files
/// needs a process with one thread, since it sets variables that C code reads. So a program that
/// opens GPUs from several threads, or beside a thread that watches its time, calls this first;
/// [`open_device`] with the same files then finds them open and sets nothing.
pub fn open_rocm_files(closure: &[PinnedFile]) -> Result<(), DeviceOpenRefusal> {
    RocmClosure::require_pinned(&refs(closure))
        .map(drop)
        .map_err(DeviceOpenRefusal::Ffi)
}

verus! {

/// What a group needs before its GPUs open, opaque to the proofs.
#[verifier::external_type_specification]
// Trust assumption `hip-open`.
#[verifier::external_body]
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a type specification, read by Verus only"))]
pub struct ExPreparedGroup(PreparedGroup);

/// HIP's driver, opaque to the proofs.
#[verifier::external_type_specification]
// Trust assumption `hip-open`.
#[verifier::external_body]
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a type specification, read by Verus only"))]
pub struct ExLiveHipFfi(LiveHipFfi);

/// [`open_device`] of HIP GPU `ordinal`, on the pinned ROCm closure `closure`.
// Trust assumption `hip-open`.
#[verifier::external_body]
pub(super) fn raw_open_hip(ordinal: i32, closure: &[PinnedFile], most_copies: usize) -> (r: Result<
    HipGpu,
    GpuOpenRefusal,
>) {
    open_device(ordinal, closure, most_copies).map_err(GpuOpenRefusal::from)
}

/// `HipGpu::open_blaslt` of the pinned hipBLASLt tree `files`, whose shared object is at path `so`,
/// on the first device, then `HipGpu::open_blaslt_like` of that device on each other one.
// Trust assumption `hip-open`.
#[verifier::external_body]
pub(super) fn raw_open_hipblaslt(devs: &mut [HipGpu], files: &[PinnedFile], so: &str) -> (r: Result<
    (),
    String,
>) {
    let Some((first, rest)) = devs.split_first_mut() else { return Ok(()) };
    first.open_blaslt(MatrixLibraryFiles::Tree { files: &refs(files), so }).map_err(
        |e| e.to_string(),
    )?;
    rest.iter_mut().try_for_each(|dev| dev.open_blaslt_like(first)).map_err(|e| e.to_string())
}

/// `rccl::look_first` for a group of `world` ranks, one of `tuned`, under the band table `bands`,
/// one of `reviewed`.
// Trust assumption `hip-open`.
#[verifier::external_body]
pub(super) fn raw_look_first(
    world: u32,
    tuned: &[u32],
    reviewed: &[BandTable<u32>],
    bands: &str,
) -> (r: Result<(), String>) {
    look_first(world, tuned, reviewed, bands).map_err(words)
}

/// `PreparedGroup::for_world`: what the group of `world` ranks, one of `tuned`, needs before a GPU
/// opens under the band table `bands`, one of `reviewed`.
// Trust assumption `hip-open`.
#[verifier::external_body]
pub(super) fn raw_prepare_group(
    world: u32,
    tuned: &[u32],
    reviewed: &[BandTable<u32>],
    bands: &str,
    tuner: &[u8],
) -> (r: Result<PreparedGroup, String>) {
    PreparedGroup::for_world(world, tuned, reviewed, bands, tuner).map_err(words)
}

/// `rccl::open_rccl` for the group that `prepared` is for, from the open device `dev`.
// Trust assumption `hip-open`.
#[verifier::external_body]
pub(super) fn raw_open_collectives(
    dev: &HipGpu,
    prepared: PreparedGroup,
    rccl: &[u8],
    rccl_sha256: &[u8; 32],
) -> (r: Result<HipCollectives, String>) {
    open_rccl(dev, prepared, rccl, rccl_sha256).map_err(words)
}

} // verus!
/// The driver's own words where it refused, else the refusal's name and numbers.
fn words(e: CommRefused) -> String {
    match e {
        CommRefused::Ffi(why) => why.to_string(),
        why => format!("{why:?}"),
    }
}
