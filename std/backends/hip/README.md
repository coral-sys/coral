# coral-backend-hip

## Role
AMD's GPUs as a device: the shared SIMT backend (`std/backends/gpu`) over HIP's driver, under names of its own, and the four
calls that open what a session runs on: a GPU, hipBLASLt on it, and RCCL, the process's collective library, whose group is prepared before any GPU opens. The proofs of a session on it are the shared
backend's; this crate adds none.

## Entry points
`vendor::{open_hip, open_hipblaslt, look_before_all, prepare_group, open_collectives}`; `HipBackend`, `HipOpener`, `HipGpu`, `HipCollectives`. `rccl`: RCCL's settings, one list that is
set for the process, checked by the binding and named by every launch digest of a collective (`rccl_env`, `settings`). The type of a band table is the shared backend's (`backend::comms::bands::BandTable`), here with its number of channels. The reviewed ones are those of `std/devices/mi210`, which the device's pins hand on, and
the two steps of a group (`PreparedGroup`, `open_rccl`). The startup of a
target (`std/devices/mi210`) calls them, and nobody else may
(`config/lint-rules/simt-device-makers.toml`). `look_before_all` opens and sets nothing: a server asks it first, so a wrong variable is refused at once.

## Trust
The five calls are trusted and state nothing (assumption `hip-open`). Every file they load comes with its pin, from the caller: the ROCm
closure, hipBLASLt's tree and RCCL; the tuner's pin is a constant of the binding (assumption `std/drivers/hip`).
