//! **The H100's vendor** ([`H100Vendor`]): the names of its groups of files, and the calls that
//! open its GPU, its matrix library and its collective library.
use crate::pins::{DRIVERS, LEAST_DRIVER, MOST_COPIES, TABLES, TUNED_WORLDS};
use coral_backend_cuda::nccl::{NcclGroup, LIBRARY_SET};
use coral_backend_cuda::vendor::{
    open_collectives, open_cublaslt, open_cuda, open_cuda_with_untested_driver, prepare_group,
};
use coral_backend_cuda::{CudaCollectives, CudaGpu, LiveCudaFfi};
use coral_backend_gpu::backend::vendor::GpuOpenRefusal;
use coral_backend_gpu::files::ObjectKind;
use coral_backend_gpu_init::card::KernelCard;
use coral_backend_gpu_init::{collective_files, VendorOpener};
use coral_runtime_plugin::plugin::pinned::PinnedFile;
use vstd::prelude::*;

verus! {

/// The band table that the pins name. Pins that name none are refused, since NCCL would then choose
/// its algorithms by itself.
fn named(bands: Option<&'static str>) -> (r: Result<&'static str, String>) {
    match bands {
        Some(bands) => Ok(bands),
        None => Err("the pins name no band table for NCCL".to_owned()),
    }
}

/// The H100: CUDA on the pinned runtime and a listed driver, cuBLASLt, and NCCL with its tuner.
pub struct H100Vendor;

impl VendorOpener for H100Vendor {
    type Driver = LiveCudaFfi;

    type Prepared = NcclGroup;

    open spec fn runtime_group() -> Seq<char> {
        "CUDA runtime"@
    }

    open spec fn matrix_library_group() -> Seq<char> {
        "cuBLASLt"@
    }

    proof fn lemma_names_apart() {
        reveal_strlit("CUDA runtime");
        reveal_strlit("cuBLASLt");
        reveal_strlit("kernel manifests");
        reveal_strlit("pick manifests");
        reveal_strlit("collective library");
        reveal_strlit("code objects");
        reveal_strlit("struct tables");
        assert("CUDA runtime"@.len() == 12 && "cuBLASLt"@.len() == 8);
        assert("kernel manifests"@.len() == 16 && "pick manifests"@.len() == 14
            && "collective library"@.len() == 18);
        assert("struct tables"@.len() == 13);
        assert("CUDA runtime"@[0] == 'C' && "code objects"@[0] == 'c' && "code objects"@.len()
            == 12);
    }

    closed spec fn the_card() -> Option<KernelCard> {
        Some(coral_kernel_h100_declarations::the_card())
    }

    fn card() -> (r: Option<KernelCard>) {
        Some(coral_kernel_h100_declarations::card())
    }

    fn runtime_name() -> (r: &'static str) {
        "CUDA runtime"
    }

    fn matrix_library_name() -> (r: &'static str) {
        "cuBLASLt"
    }

    fn device_name() -> &'static str {
        "H100"
    }

    /// The most shared memory that a kernel may ask for in one block of an H100 (CUDA's "opt-in"
    /// limit): 227 KiB.
    open spec fn block_shared() -> u32 {
        232_448
    }

    fn most_shared() -> (r: u32) {
        232_448
    }

    /// CUDA's limit for a cluster of thread blocks on the Hopper architecture: 8.
    open spec fn blocks_together() -> u32 {
        8
    }

    fn most_together() -> (r: u32) {
        8
    }

    fn object_kind() -> ObjectKind {
        ObjectKind::Cubin
    }

    fn gpu(ordinal: i32, runtime: &[PinnedFile]) -> Result<CudaGpu, GpuOpenRefusal> {
        open_cuda(ordinal, runtime, DRIVERS.as_slice(), MOST_COPIES)
    }

    fn gpu_with_untested_driver(ordinal: i32, runtime: &[PinnedFile]) -> Result<
        CudaGpu,
        GpuOpenRefusal,
    > {
        open_cuda_with_untested_driver(
            ordinal,
            runtime,
            DRIVERS.as_slice(),
            LEAST_DRIVER,
            MOST_COPIES,
        )
    }

    fn matrix_library(devs: &mut Vec<CudaGpu>, files: &[PinnedFile]) -> Result<(), String> {
        if files.len() != 1 {
            return Err("cuBLASLt is one file".to_owned());
        }
        open_cublaslt(devs.as_mut_slice(), &files[0])
    }

    /// Of the library's two files, a group needs only the tuner before a GPU opens.
    fn prepare(world: u32, bands: Option<&'static str>, files: &[PinnedFile]) -> Result<
        NcclGroup,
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

    fn collectives(dev: &CudaGpu, prepared: NcclGroup, files: &[PinnedFile]) -> Result<
        CudaCollectives,
        String,
    > {
        let files = collective_files(LIBRARY_SET.as_slice(), files)?;
        open_collectives(dev, prepared, files[0].1.as_slice(), &files[0].2)
    }
}

} // verus!
