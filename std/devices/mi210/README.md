# coral-device-mi210

## Role
What is the MI210's own in its startup: its vendor calls, its reviewed constants and the pins of its files. The startup itself is `coral-backend-gpu-init`,
which every SIMT GPU shares. This crate names no model, operator or decode rule, and lies below the roots (`engines/shared` or `engines/<model>/<card>-session`), which pick it.

- `Mi210Vendor`, a `VendorOpener` of that crate: the names of the groups "ROCm closure" and "hipBLASLt", and the calls `open_hip`, `open_hipblaslt` and
  `open_collectives`. RCCL's tuning is measured for two GPUs, so another number is refused as the library opens.
- `Mi210Target`, the shared startup with this vendor (`GpuTarget<Mi210Vendor>`). The root gives the pins, so a root with kernels of its own gives its own.
- `constants()`: what a plan for this target names: the device kind and backend id, the first GPU's row, the most requests
  a step holds, the device memory limit, and the digests of the copy and host code, read from the crates that own them. The pages of the
  KV pool, how many and of how many rows, are said by the target, for its model.
- `pins`: one digest for each set of files an MI210 opens (ROCm closure, hipBLASLt tree, RCCL, the collective library, the kernels' and the picks'
  manifests), and the band table that RCCL runs each sum by. They are never taken from a config.

## Trust
Verified with Verus; no trusted code of its own (`#![forbid(unsafe_code)]`). It calls trusted functions of others: the vendor
calls of assumption `hip-open`. The values are reviewed, not proved. `tests/pins.rs`
compares each pin with the committed kernel tree and prints the new value when they differ.

## Entry points
`Mi210Target`, `constants`, `pins`.

## Controls
`config/lint-rules/simt-device-makers.toml`: another crate that calls one of the three opens is refused.
`tests/fake-driver/tests/open_mi210_refused.rs`: each wrong group of files, refused by name before a GPU opens. The other tests of the startup are
in the README of `coral-backend-gpu-init`.

## Changing it
A new or changed kernel or pick manifest changes `pins::KERNEL_MANIFESTS` or `pins::PICK_MANIFESTS`: put in the value that
the failed test prints.
