# coral-backend-cuda

## Role
NVIDIA's GPUs as a device: the shared SIMT backend (`std/backends/gpu`) over CUDA's driver, under names of its own, the calls that open a
GPU, cuBLASLt and NCCL on it, and the settings that NCCL runs under. The proofs of a session on it are the shared backend's; this crate adds none.

## Entry points
- `vendor::{open_cuda, open_cublaslt, prepare_group, open_collectives}`: the startup of a target (`std/devices/h100`) calls them and
  nobody else may (`config/lint-rules/simt-device-makers.toml`);
- `nccl::{TunerFile, first_calls, nccl_env, settings, NcclGroup, open_nccl}`: the tuner plug-in that a group opens with its band table (the type is the shared backend's, `backend::comms::bands::BandTable`; the reviewed tables are `std/devices/h100`'s), the calls to make on a new communicator before a
  capture, the variables, and their place in a launch digest;
- `CudaBackend`, `CudaOpener`, `CudaGpu`, `CudaCollectives`.

## Trust
Device initialization calls are trusted and state nothing (assumption `cuda-open`). The driver's libraries come with the machine, so the caller gives
the list of builds that may be opened (`vendor::DriverBuild`; assumption `std/drivers/cuda`). The H100's device initialization
(`std/devices/h100`) prepares NCCL's group and opens NCCL for two or four GPUs. What was run on four H100s: [DeepSeek-V4-Flash](../../../docs/guarantee/05k-target-h100-deepseek4-drafts.md).
