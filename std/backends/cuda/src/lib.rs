//! **The CUDA backend** (see `README.md`): the shared SIMT backend over CUDA's driver, and the
//! calls that open its GPUs and its libraries.
#![forbid(unsafe_code)]

pub mod nccl;
pub mod vendor;

/// The driver: CUDA on the pinned runtime and a listed driver build. It has no alias here: a second
/// name would hide the calls that open it from the lint rule `facade-open-callsite`.
pub use coral_driver_cuda::LiveCudaFfi;
/// The verified handle of one GPU. Its proofs are those of the shared backend.
pub type CudaBackend = coral_backend_gpu::backend::SimtCore<LiveCudaFfi>;
/// One GPU, ready to be opened as a [`CudaBackend`].
pub type CudaOpener = coral_backend_gpu::backend::SimtOpener<LiveCudaFfi>;
/// The open GPU that a [`CudaBackend`] drives.
pub type CudaGpu = coral_backend_gpu::device::Gpu<LiveCudaFfi>;
/// What an open GPU still needs to join its group.
pub type CudaPendingGroupJoin = coral_backend_gpu::backend::PendingGroupJoin<LiveCudaFfi>;
/// The process's collective library.
pub type CudaCollectives = coral_backend_gpu::device::comm::Collectives<LiveCudaFfi>;
/// One communicator of [`CudaCollectives`].
pub type CudaComm = coral_backend_gpu::device::comm::Comm<LiveCudaFfi>;
