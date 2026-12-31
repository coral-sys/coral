# coral-server-device-mi210

## Role

What every application on the MI210 takes of the card, as the one value `CARD` that the shared startup reads
(`server/startup`). An application adds its model, its plans, its settings and what was measured. Here are:
- `src/gpus.rs`: reads the kernel driver's list, and each GPU's memory from it. The list has an entry for each half of an
  MI250X, and each counts as an MI210;
- the kernel table: its manifests (all of them, as one digest pins the list) and its launch digests, which say what code
  objects a plan needs;
- the groups of files: the manifests of the hipBLASLt products, the ROCm closure (`--rocm`) and the hipBLASLt files
  (`--lt-root`) in their lists' order, and for several GPUs the collective library (`--rccl`, `--tuner`), with the number
  of plan invocations that the root allows in flight there;
- `src/session.rs`: the serving root's verified startup (`coral_shared_mi210::open`) and its session, as the shared startup
  takes them.

It names no model and holds no list of applications. What the MI210 fixes comes from `coral_shared_mi210::constants`. It
opens a GPU only through the root, after the GPU lease check (`CORAL_GPU_LEASE` must equal `SLURM_JOB_ID` inside a Slurm job or when `CORAL_REQUIRE_GPU_LEASE=1`; with neither lease variable set and strict mode off, it opens directly). A
machine with ROCm installed by its packages may need one step before the server starts: `ROCM-INSTALLED.md`.

`release/replays/mi210/` is the evidence that this card runs a long captured graph as its launches one at a time, with a
list for each number of GPUs. No server reads it, and a change of the plans needs no new line. Its `programs.txt` says
which code and which ROCm files each comparison ran with. `tools/replay_sources.py` refuses a tree that captures or
launches otherwise, unless its `judged/` says that a reader judged the change or that a card still has to (its
`README.md` says how).

## Trust

Plain Rust, no proof. The verified startup checks the bytes and the plan it is given. This crate holds no pin, no certified plan and no device. It may use the MI210's kernel table and the serving roots, and no
model, application or other card (`config/layers/497-server-devices-mi210.toml`, and the rule `own-vendor` of `tools/hygiene.py`).

## Entry points

`CARD`
