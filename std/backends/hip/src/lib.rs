//! **The HIP backend** (see `README.md`): the shared SIMT backend over HIP's driver, and the calls
//! that open its GPUs and its libraries.
#![forbid(unsafe_code)]

pub mod rccl;
pub mod vendor;

/// The driver: HIP on the pinned ROCm closure. It has no alias here: a second name would hide the
/// calls that open it from the lint rule `facade-open-callsite`.
pub use coral_driver_hip::LiveHipFfi;
/// The verified handle of one GPU. Its proofs are those of the shared backend.
pub type HipBackend = coral_backend_gpu::backend::SimtCore<LiveHipFfi>;
/// One GPU, ready to be opened as a [`HipBackend`].
pub type HipOpener = coral_backend_gpu::backend::SimtOpener<LiveHipFfi>;
/// The open GPU that a [`HipBackend`] drives.
pub type HipGpu = coral_backend_gpu::device::Gpu<LiveHipFfi>;
/// What an opener needs to make its GPU a rank of a group.
pub type HipGroupJoinRequest = coral_backend_gpu::backend::GroupJoinRequest<LiveHipFfi>;
/// What an open GPU still needs to join its group.
pub type HipPendingGroupJoin = coral_backend_gpu::backend::PendingGroupJoin<LiveHipFfi>;
/// The process's collective library.
pub type HipCollectives = coral_backend_gpu::device::comm::Collectives<LiveHipFfi>;
/// One communicator of [`HipCollectives`].
pub type HipComm = coral_backend_gpu::device::comm::Comm<LiveHipFfi>;
