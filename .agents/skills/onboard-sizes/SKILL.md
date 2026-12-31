---
name: onboard-sizes
description: "Adds kernel size rows and catalog rows for a model whose operators already exist at other widths, step sizes, or GPU counts, using a short recorded run of the reference engine with empty weights. Use when startup or plan building refuses a model or deployment because no kernel covers its sizes. Not for vendoring a new kernel (use onboard-kernel) or adding a new model or operator (use add-plugin)."
---

# Onboard sizes for existing operators

When a model is written and every operator already has a kernel at other sizes, what is missing is rows: which build runs at which width and from which row count. Read those choices from a recorded run of the reference engine; never guess them.

## Procedure

### 1. List what is missing (CPU, no GPU)

Build the plans for the model and GPU count without a device. Follow a sibling plan test such as `tests/plans/tests/qwen36_h100/main.rs`. Each builder refusal names an operator, its sizes, and its row counts. Write down the full list: it is your worklist, and clearing it is the finish line.

### 2. Record the reference engine (requires target GPU)

Run this step on your own target GPU(s), matching the deployment's GPU count:

1. Start the reference engine (e.g. vLLM at the comparison version) with empty weights (`--load-format dummy`) and the exact start flags used for benchmarking.
2. Record every kernel launch with its name, grid, and arguments. Send one request alone, then several concurrently, then prompts long enough to fill the largest step. Ten minutes is enough because kernel selection does not depend on weight values.
3. Compare recordings offline with `tools/trace/launch_diff.py` (folder layout in [tools/trace/README.md](../../../tools/trace/README.md)).

### 3. Read off kernel choices and thresholds

For each operator, record the kernel name with its template parameters and the row counts where the selected kernel changes. If a switch occurs between two tested sizes, run an intermediate size to locate the exact threshold.

### 4. Record vendor library choices (H100 cuBLASLt)

For each new H100 matrix-product shape, add a line `dense <name> <n> <k> <out> <max rows>` to `std/kernels/h100/kernels/cublaslt/products.txt`, then run `tools/kbuild/lt_rec.py` on an H100 to record cuBLASLt picks at both ends of each row class. Use `python3 tools/kbuild/lt_rec.py --dry MANIFESTS` (requires `numpy`) to rehearse without a GPU.

### 5. Write the rows (CPU)

Copy a sibling model's rows and update the sizes from the model's `config.json`, checking each against the build's constants:

- **Build list (H100)**: one line per build in `std/kernels/h100/builds.txt`.
- **Size rows**: add `{ binary: .., K: .., N0: .., on: .. }` in the contract under `std/kernels/mi210/src/contracts/` or `std/kernels/h100-<name>/src/contracts/`. Update KV pool layouts in `std/kernels/mi210/src/pools.rs` or `std/kernels/h100-builds/src/pools.rs` if needed.
- **Catalog**: add a line in `std/kernels/<gpu>/src/catalog.rs` (or `src/catalog/`), and add a row class in `std/kernels/<gpu>/src/places.rs` if needed.
- If a kernel compiles the width into its binary, build that object with the reference compiler following [onboard-kernel](../onboard-kernel/SKILL.md).

### 6. Sync and recheck plans (CPU)

Run `cargo run -p coral-contract-scaffold -- sync` to regenerate build tables, launch digests, and server open lists. Re-run step 1; the missing-size list must be empty.

### 7. Verify new sizes on the device (requires target GPU)

Run `tools/hardware/check_kernel.sh` (see [onboard-kernel](../onboard-kernel/SKILL.md)) one kernel at a time at both ends of each row class. State every limit from the kernel source in `requires!` first: passing at two sizes proves nothing about sizes in between.

## When to stop and switch skills

- **Operator has no kernel at any size**: use [onboard-kernel](../onboard-kernel/SKILL.md).
- **Operator does not exist in the model yet**: use [add-plugin](../add-plugin/SKILL.md).
- **Shape whose tolerance depends on a measurement**: measure on real weights; empty weights say nothing about numerics.
- **Multi-GPU split with no rewrite law**: name the operator and stop; a catalog row cannot substitute for a proof.

## Common mistakes

- **Silent fallback to a larger build**: a width without its own build runs the next larger one and can lose 7 to 16 ms per step. Print the chosen class for every step size and compare it with the recording.
- **Different flags during recording**: a profiler or different sequence/memory limits (for example, vLLM with 32 sequences capping captured graphs at 64 tokens) can change kernel selection or eager launches. Use the benchmark start line and keep the startup log beside the recording.
- **Unrecorded provenance**: write the reference engine version and start line into the build's provenance.
