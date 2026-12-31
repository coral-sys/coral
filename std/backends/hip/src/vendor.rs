//! **What opens a session's GPUs, on AMD's**: a GPU, hipBLASLt on each, and the process's
//! collective library. Verus checks all of this file; it hands each call on to `raw`, a private
//! module, whose functions make the calls and state nothing (trust assumption `hip-open`). The lint
//! rule `simt-device-makers` lists the files that may call these.
use crate::rccl::{BandTable, PreparedGroup};
use crate::{HipCollectives, HipGpu};
use coral_backend_gpu::backend::vendor::GpuOpenRefusal;
use coral_runtime_plugin::plugin::pinned::PinnedFile;
use vstd::prelude::*;

mod raw;

pub use raw::{open_device, open_rocm_files};
use raw::{raw_look_first, raw_open_collectives, raw_open_hip, raw_open_hipblaslt, raw_prepare_group};

verus! {

/// **HIP GPU `ordinal`, opened** on the ROCm closure `closure` (`files::pinned_files` checked it,
/// and the open checks each file again); at most `most_copies` copies go to the driver by one call.
/// Refused in the device's own words.
pub fn open_hip(ordinal: i32, closure: &[PinnedFile], most_copies: usize) -> (r: Result<
    HipGpu,
    GpuOpenRefusal,
>) {
    raw_open_hip(ordinal, closure, most_copies)
}

/// **Opens hipBLASLt on every GPU of the process, `devs`**, from its pinned tree `files`, whose
/// shared object is at path `so`. This comes before a device's opener loads a pick. A process loads
/// the tree once, for the first GPU; each other GPU gets a handle of its own on it.
pub fn open_hipblaslt(devs: &mut [HipGpu], files: &[PinnedFile], so: &str) -> (r: Result<
    (),
    String,
>) {
    raw_open_hipblaslt(devs, files, so)
}

/// **Whether this process may be a group of `world` ranks, asked before anything is opened or
/// read**: no variable that RCCL reads is set to another value than the group's, whose band table
/// is `bands`, one of `reviewed`, and `world` is one of `tuned`. It states nothing:
/// [`prepare_group`] checks again.
pub fn look_before_all(world: u32, tuned: &[u32], reviewed: &[BandTable<u32>], bands: &str) -> (r:
    Result<(), String>) {
    raw_look_first(world, tuned, reviewed, bands)
}

/// **What a group of `world` ranks needs before its GPUs open**: the tuner plugin loaded, and the
/// variables that RCCL reads set, while the process has one thread. Refused for a `world` that is
/// not in `tuned`, the sizes that the plugin was measured for, and for a band table `bands` that is
/// none of `reviewed`, the tables that the device's pins hold.
pub fn prepare_group(
    world: u32,
    tuned: &[u32],
    reviewed: &[BandTable<u32>],
    bands: &str,
    tuner: &[u8],
) -> (r: Result<PreparedGroup, String>) {
    raw_prepare_group(world, tuned, reviewed, bands, tuner)
}

/// **The process's collective library**, for the group that `prepared` is for, from the open device
/// `dev`.
pub fn open_collectives(
    dev: &HipGpu,
    prepared: PreparedGroup,
    rccl: &[u8],
    rccl_sha256: &[u8; 32],
) -> (r: Result<HipCollectives, String>) {
    raw_open_collectives(dev, prepared, rccl, rccl_sha256)
}

} // verus!
