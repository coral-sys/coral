# coral-shared-tpu-v6e

## Role
The serving root of a host with TPU v6e chips for language models. It picks what `engines/shared/tpu` picks for v5e chips, for the other kind of chip: `MeshV6e` with `open_v6e`. It has no logic of its own, names no model and has no type parameter.

Where to start: `src/lib.rs`, `open_v6e`. The pin of the driver library, the sums and what a start asks of the host are the same for both kinds and stand in `engines/shared/tpu` alone.

## Trust
Verified with Verus, with no trusted item. What the open mesh runs is said by theorems in `tests/witness/tpu-root`. Programs of another digest than the given pin are refused, and programs that were compiled for the other kind of chip: `server/devices/tpu/tests/root.rs` asks both.

## Entry points
`open_v6e`, `constants_v6e`.
