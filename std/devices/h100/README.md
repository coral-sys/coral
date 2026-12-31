# coral-device-h100

## Role
What is the H100's own in its startup: its vendor calls, its reviewed constants and the pins of its files. The startup itself is `coral-backend-gpu-init`,
which every SIMT GPU shares. This crate names no model, operator or decode rule, and lies below the roots (`engines/shared` or `engines/<model>/<card>-session`), which pick it.

- `H100Vendor`, a `VendorOpener` of that crate: the names of the groups "CUDA runtime" and "cuBLASLt", the calls `open_cuda` and `open_cublaslt`, and for
  several GPUs `prepare_group` and `open_collectives`: NCCL 2.30.7 and its reviewed tuner, for a group of two or four (`pins::TUNED_WORLDS`).
- `H100Target`, the shared startup with this vendor (`GpuTarget<H100Vendor>`). The root gives the pins: `pins::H100` for a dense model.
- `constants()`: what a plan for this target names, with the device memory limit, whose measured parts its comment gives. A server that needs more beside its plans has a
  lower one in its application.
- `pins`: one digest for each set of files, and `KERNELS`, `PICKS` and `STRUCTS`, the lists by which a server reads the manifests and the tables of
  the kernels' struct fields, since they lie in many folders of `std/kernels/h100`. A kernel with a struct whose table is not among them is launched
  by no plan. A model
with lists of its own has them and their pins in a crate of its own (`engines/<model>/<card>-pins`), which takes the pins of the vendor's files from here. `DRIVERS` lists the driver builds: the driver comes with the machine, so its files are compared with a list.

## What it opens with
Plans each of whose contracts is one that the card's own kernels declare (`H100Kernels`), and no others: nothing in a config lets another in (`tests/fake-driver/tests/open_h100_refused.rs`). Its checks open a fake GPU
(`tests/fake-driver/tests/struct_tables.rs`, `fake_serve_h100.rs`).

Several GPUs: NCCL loads the driver's `libnvidia-ml.so.1` at a join, so the startup loads that file first, held to its digest. What was run on four H100s: [DeepSeek-V4-Flash](../../../docs/guarantee/05k-target-h100-deepseek4-drafts.md).

Not asked by any startup: how much shared memory a code object has inside it, beside what its manifest names. A kernel whose manifest names more than
the 232,448 bytes of a block is refused. The memory limit is only told
by `constants()`; the program that starts a server refuses a plan above it, not this crate. How many pages the pool has is said by the target, for its model.

## Trust
Verified with Verus; no trusted code of its own (`#![forbid(unsafe_code)]`). What a table asks of a pointer is believed (assumption `kernel-contracts`). It calls trusted functions of others: the vendor
calls of assumption `cuda-open`, and through them the CUDA runtime of assumption `std/drivers/cuda`. The values are reviewed, not proved.

## Entry points
`H100Target`, `constants`, `pins`, and `a_step_is_late`, which is `coral-backend-gpu-init`'s.

## Controls
`tests/refused.rs`: each wrong group of files, several GPUs without a pinned collective library, and a runtime that is none, each refused by name with
no GPU. `tests/group.rs`: a group whose files are not NCCL and its tuner, and a size that the tuner was not measured for.
`tests/pins.rs`: each pin of the vendor's files against the tree. `tests/plans/tests/h100_pins.rs`: each server's lists and pins against it, and that each listed kernel with a struct has its table. `tests/fake-driver/tests/struct_tables.rs`: a plan with
FlashAttention-3 opens, and is refused with one field's line less or an argument off its field's multiple. `config/lint-rules/simt-device-makers.toml`: another crate that calls one of these opens is refused.

## Changing it
`kernels.txt`, `picks.txt` and `structs.txt` are written by `contract-scaffold sync`, and so are the three lists of a model's crate that has an `opened.txt`, the names of the builds that its server opens. A changed list changes `pins::KERNEL_MANIFESTS`, `pins::PICK_MANIFESTS`
or `pins::STRUCT_TABLES`: put in the value that `h100_pins` prints when it fails. A driver build is added with the digests of all its files, read on a machine that runs it.
