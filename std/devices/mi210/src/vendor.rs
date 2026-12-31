//! **The MI210's vendor** ([`Mi210Vendor`]): the names of its groups of files, and the calls that
//! open its GPUs, its matrix library and its collective library.
use crate::pins::{MOST_COPIES, TABLES, TUNED_WORLDS};
use coral_backend_hip::rccl::{PreparedGroup, LIBRARY_SET};
use coral_backend_hip::vendor::{
    look_before_all, open_collectives, open_hip, open_hipblaslt, prepare_group,
};
use coral_backend_hip::{HipCollectives, HipGpu, LiveHipFfi};
use coral_backend_gpu::backend::vendor::GpuOpenRefusal;
use coral_backend_gpu::files::ObjectKind;
use coral_backend_gpu_init::card::KernelCard;
use coral_backend_gpu_init::{collective_files, VendorOpener};
use coral_runtime_plugin::plugin::pinned::PinnedFile;
use vstd::prelude::*;

verus! {

/// **Whether this process may open `gpus` MI210s, judged by its environment variables**, before
/// anything is opened or read. A wrong variable is refused by its name at once, not after the
/// checks of every file. `bands` is the band table of the pins that will open the GPUs. One GPU
/// runs no collective, so nothing is checked for it. Device initialization checks again.
pub fn look_first(gpus: u32, bands: Option<&'static str>) -> (r: Result<(), String>) {
    if gpus > 1 {
        look_before_all(gpus, TUNED_WORLDS.as_slice(), TABLES.as_slice(), named(bands)?)
    } else {
        Ok(())
    }
}

/// The band table that the pins name. Pins that name none are refused, since RCCL would then choose
/// its algorithms by itself.
fn named(bands: Option<&'static str>) -> (r: Result<&'static str, String>) {
    match bands {
        Some(bands) => Ok(bands),
        None => Err("the pins name no band table for RCCL".to_owned()),
    }
}

/// The MI210: HIP on the pinned ROCm closure, hipBLASLt, and RCCL with its tuner.
pub struct Mi210Vendor;

impl VendorOpener for Mi210Vendor {
    type Driver = LiveHipFfi;

    type Prepared = PreparedGroup;

    open spec fn runtime_group() -> Seq<char> {
        "ROCm closure"@
    }

    open spec fn matrix_library_group() -> Seq<char> {
        "hipBLASLt"@
    }

    proof fn lemma_names_apart() {
        reveal_strlit("ROCm closure");
        reveal_strlit("hipBLASLt");
        reveal_strlit("kernel manifests");
        reveal_strlit("pick manifests");
        reveal_strlit("collective library");
        reveal_strlit("code objects");
        reveal_strlit("struct tables");
        assert("ROCm closure"@.len() == 12 && "hipBLASLt"@.len() == 9);
        assert("kernel manifests"@.len() == 16 && "pick manifests"@.len() == 14
            && "collective library"@.len() == 18);
        assert("struct tables"@.len() == 13);
        assert("ROCm closure"@[0] == 'R' && "code objects"@[0] == 'c' && "code objects"@.len()
            == 12);
    }

    closed spec fn the_card() -> Option<KernelCard> {
        Some(coral_kernel_mi210_declarations::the_card())
    }

    fn card() -> (r: Option<KernelCard>) {
        Some(coral_kernel_mi210_declarations::card())
    }

    fn runtime_name() -> (r: &'static str) {
        "ROCm closure"
    }

    fn matrix_library_name() -> (r: &'static str) {
        "hipBLASLt"
    }

    fn device_name() -> &'static str {
        "MI210"
    }

    /// The shared memory (LDS) of one work group of gfx90a: 64 KiB.
    open spec fn block_shared() -> u32 {
        65_536
    }

    fn most_shared() -> (r: u32) {
        65_536
    }

    /// HIP has no clusters of work groups.
    open spec fn blocks_together() -> u32 {
        1
    }

    fn most_together() -> (r: u32) {
        1
    }

    fn object_kind() -> ObjectKind {
        ObjectKind::Hsaco
    }

    fn gpu(ordinal: i32, runtime: &[PinnedFile]) -> Result<HipGpu, GpuOpenRefusal> {
        open_hip(ordinal, runtime, MOST_COPIES)
    }

    fn matrix_library(devs: &mut Vec<HipGpu>, files: &[PinnedFile]) -> Result<(), String> {
        open_hipblaslt(devs.as_mut_slice(), files, "libhipblaslt.so.1")
    }

    /// Of the library's two files, a group needs only the tuner before a GPU opens.
    fn prepare(world: u32, bands: Option<&'static str>, files: &[PinnedFile]) -> Result<
        PreparedGroup,
        String,
    > {
        let files = collective_files(LIBRARY_SET.as_slice(), files)?;
        prepare_group(
            world,
            TUNED_WORLDS.as_slice(),
            TABLES.as_slice(),
            named(bands)?,
            files[1].1.as_slice(),
        )
    }

    fn collectives(dev: &HipGpu, prepared: PreparedGroup, files: &[PinnedFile]) -> Result<
        HipCollectives,
        String,
    > {
        let files = collective_files(LIBRARY_SET.as_slice(), files)?;
        open_collectives(dev, prepared, files[0].1.as_slice(), &files[0].2)
    }
}

} // verus!
