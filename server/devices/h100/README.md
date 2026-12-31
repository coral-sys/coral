# coral-server-device-h100

## Role

What every application on the H100 takes of the card, as the one value `CARD` that the shared startup reads
(`server/startup`). An application adds its model, its plans, its settings and what was measured. Here are:
- **GPU:** it reads the NVIDIA driver's list, `/proc/driver/nvidia/gpus`, which needs no library of the vendor
  (`src/gpus.rs`). A machine without an H100 is refused before a file is read. It looks for the word `H100` in the model
  name of any GPU there. So it does not tell the forms of the H100 apart, nor whether the GPU that was named is the H100
  of a mixed machine. The startup checks only that GPU's instruction set, `sm_90`.
- **Driver:** NVIDIA's build 580.196.07 and no other, but for
  [`--allow-untested-driver`](UNTESTED-DRIVER.md). The startup checks the SHA-256 of the driver's files.
- **Files:** `--kernels` names `std/kernels/h100` of a checkout, `--objects` the code objects (`<entry>.cubin`),
  `--cuda` the root of the CUDA runtime's files, `--lt-root` that of cuBLASLt. The manifests and the tables of struct
  fields are those that the root's lists name.
- **Several H100s:** `NCCL` is what they need in addition: the collective library (`--nccl`) and its tuner (`--tuner`),
  with the number of plan invocations that the root allows in flight. `NCCL_OF_FOUR` is the same for four of them, where
  our own kernels compute the sums: it counts their places and memory. With `NCCL` a start whose plans have such a sum is
  refused. `CARD` alone serves on one GPU.
- **Replays:** `release/replays/h100/` is the evidence that this card runs a long captured graph as its launches one at a
  time. No server reads it, and other plans, such as those of another `--pages`, need no line there. Its `programs.txt`
  says which code and which CUDA files the comparison ran with (`release/replays/mi210/README.md` says what each file of
  the folder is for).
- **Session:** the serving root's verified startup (`coral_shared_h100::open`) and its session, as the shared startup takes
  them (`src/session.rs`).

An application over a root of its own, such as one for 8-bit weights, takes `CUDA_RUNTIME` and `CUBLASLT` from here and
gives that root's lists and startup itself. This crate links no such root. It names no model and holds no list of
applications.

## Trust

Plain Rust, no proof. The verified startup checks the bytes and the plan that it is given. This crate holds no pin, no certified plan and no device. It may use the H100's kernel table and the serving roots of
16-bit weights, and no model, application or other card (`config/layers/497-server-devices-h100.toml`, and the rule `own-vendor` of `tools/hygiene.py`).

## Entry points

`CARD`, `CUDA_RUNTIME`, `CUBLASLT`, `NCCL`, `NCCL_OF_FOUR`, `untested`
