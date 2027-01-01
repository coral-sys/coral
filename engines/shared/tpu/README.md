# coral-shared-tpu

## Role
The serving root of a host with TPU v5e chips for language models: it picks the device's start (`std/devices/tpu`), what opens the chips (`TpuVendor` of `std/devices/tpu-vendor`), the operators, the laws of the cut, the number formats, the stores and the prefix cache. It has no logic of its own, names no model and has no type parameter.

It is the root of v5e chips, `MeshV5e` with `open_v5e`. That of v6e chips is `engines/shared/tpu-v6e`: plain Rust may hand a root no type, and `tools/api_safety.py` takes one kind a crate. What both have in common, such as the pin of the driver library, stands here. Where to start: `src/lib.rs`, `open_v5e`. The mesh is one device to the session.

## Trust
Verified with Verus, with no trusted item. How to count it: [verification.md](../../../docs/verification.md). What the open mesh runs is said by three theorems in `tests/witness/tpu-root`: each program fits the plan's launches as far as checked code asks it, and runs the file that the pins name for its text. Both stand on the start, the vendor and the backend below.

It refuses a plan whose programs cut a value over the chips inside themselves, or copy floats.

The pin of the driver library is a constant. The pin of the programs is an argument of an opening, since each model has its own.
`server/devices/tpu/tests/root.rs`: another device than 0 alone is refused, files of another digest than the pinned one, and programs that were compiled for the other kind of chip.

## Entry points
`open_v5e`, the session types of `coral-runtime-root-session`, `constants_v5e`, `runtime`, `look_first`, `a_step_is_late`, `sha256`, `file_digest`, `built_for_avx2`, `operator_descriptions`.
