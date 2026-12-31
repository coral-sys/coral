# Coral

**The first end-to-end verified framework for LLM serving.**

Coral is written in Rust and formally verified with [Verus](https://github.com/verus-lang/verus). It proves functional correctness and cross-request isolation for the executable host serving stack on unmodified production GPU libraries (CUDA/NCCL, cuBLASLt, FlashAttention-3, ROCm/HIP, RCCL), with GPU output throughput ranging from 0.98x to 1.64x that of [tuned vLLM](docs/performance.md) across six deployments on AMD MI210 and NVIDIA H100 GPUs.

[Blog Post](https://syfi.cs.washington.edu/blog/2026-12-30-coral/) · [Formal Specification](docs/guarantee/README.md#what-is-claimed) · [Architecture](docs/architecture.md) · [Trusted Computing Base](trust/README.md)

## What Coral Proves

Coral’s top-level client specification defines serving correctness purely in terms of client-visible token streams and the model’s reference computation graph, without mentioning batching, KV paging, prefix sharing, speculative decoding, or GPU graphs:

- **Reference faithfulness:** Every emitted token is valid under the request’s prompt, prior outputs, decoding rule, and the pinned reference model.
- **Cross-request isolation:** The host stack gives each request only the prompt, KV cache and recurrent state valid for that request.
- **Protocol integrity:** Every admitted request obeys a clean streaming lifecycle (`Recv · Tok* · [End]`) with no dropped, duplicated, or reordered tokens.

**Trust boundary:** Correct kernel results and the isolation of requests within a batch are assumed, not proved; a numerical fault can escape detection, and rounding can vary with batching. External kernel verifiers can plug into this boundary. See [docs/guarantee/README.md](docs/guarantee/README.md#what-is-claimed) and [trust/README.md](trust/README.md) for the exact assumptions.

## Verified Targets & Performance

Across six verified targets spanning five model families and two GPU architectures, Coral reaches **1.03x to 1.31x** GPU output throughput on H100 (0.98x to 1.19x on DeepSeek-V2-Lite) and **1.07x to 1.64x** on MI210 compared to tuned vLLM 0.34.0, with per-user speed up to **2.16x**.

| Target | Hardware | Key features | Workload | Throughput vs. vLLM |
| --- | --- | --- | --- | --- |
| **Llama 3.1 8B** | 2x MI210 | BF16 dense, 128K ctx, TP2, prompt-lookup draft | Coding agents | 1.55x - 1.64x |
| **Gemma 3 27B (Text)** | 2x MI210 | BF16, full + 1K sliding-window KV, prefix reuse | Coding agents | 1.15x - 1.35x |
| **Gemma 3 27B (Images)** | 2x MI210 | BF16, SigLIP vision encoder, image-patch steps | SQuAD + images | 1.07x - 1.32x |
| **Qwen 3.6 35B-A3B** | 1x H100 | FP8, 30 DeltaNet + 10 attn, 256-expert MoE, 3-tok MTP | Coding agents | 1.20x - 1.31x |
| **DeepSeek-V2-Lite** | 1x H100 | BF16, 160K ctx, MLA KV cache, MoE, FA-3 | Coding agents | 0.98x - 1.19x |
| **DeepSeek-V4-Flash** | 4x H100 | FP8/FP4, 512K ctx, TP/EP4, top-512 sparse KV | Coding agents | 1.03x - 1.09x |

![Coral vs. vLLM Pareto frontier across H100 and MI210 targets](docs/assets/pareto.svg)

*Per-user output speed (log scale, higher is better) vs. GPU output throughput (higher is better) across 1 to 32 concurrent users. See the [blog post](https://syfi.cs.washington.edu/blog/2026-12-30-coral/) for interactive plots and latency details.*

## Quickstart

### Install & Serve

Run this from the folder of this README, in a git checkout on Linux with `rustup`, a C++ compiler, and Python 3.12. The example is DeepSeek-V2-Lite-Chat on one H100:

```bash
# Build the server, its kernels, and the libraries it opens (no GPU needed)
tests/hardware/bench/repro/lib/build_coral.sh h100-deepseek-v2-lite ~/coral-build
. ~/coral-build/coral.env
# Coral opens a GPU only in its Slurm job; without Slurm, on GPUs that are yours, set both names to `local`
export CORAL_GPU_LEASE=$SLURM_JOB_ID
# Start an OpenAI-compatible server
"$CORAL" pin h100-deepseek-v2 <model-dir>
"$CORAL" serve h100-deepseek-v2 <model-dir> 127.0.0.1:8000 \
  --kernels "$CORAL_KERNELS" --objects "$CORAL_OBJECTS" --cuda "$CUDA" --lt-root "$CUBLASLT"
```

The three H100 servers of the table above were last started on a GPU at commit `985e0e1b`, on 30 December 2026; how a server loads its weights has changed since, and no H100 has run that yet.

Available targets include `mi210`, `mi210-gemma3`, `mi210-gemma3-pictures`, `h100`, `h100-qwen36-fp8-mtp`, `h100-deepseek-v2`, and `h100-deepseek4-drafts`. The [comparison scripts](tests/hardware/bench/repro/README.md#what-a-real-run-needs) list the build name, options, and requirements of each but `h100`.

### Verify with Verus

Verification runs on CPU-only machines (no GPU required) using the pinned Verus toolchain below. This command checks the top theorem, `theorem_served`, and the verified code of every server that `coral serve` starts:

```bash
cargo verus build \
  -p coral-shared-mi210 -p coral-gemma3-mi210-session \
  -p coral-shared-h100 -p coral-qwen36-h100-fp8-session -p coral-deepseek4-h100-session
```

After the downloads, the first run takes about 26 minutes with 6 processors; each crate prints `0 errors`. Besides the crates under `tests/`, it leaves out three verified crates that no server links: `coral-executor-compiled`, `coral-memory-chunk-arena`, and `coral-tester-facts`.

For a preconfigured Linux amd64 Docker or VS Code setup with pinned Rust, Verus, and lint tools, see [docs/development-container.md](docs/development-container.md).

### Extend Coral

Coral exposes open plugin interfaces for models, operators, algebraic rewrites, kernels, hardware backends, and scheduling policies. Without modifying Coral’s core, use [`coral-sdk`](sdk/README.md) to build a model, kernel, device, or session of your own, and [`coral-std`](std/README.md) for the reference models, operators, rewrite laws, and GPU drivers.

## Design Principles

Coral bridges a model’s reference graph and a running GPU server in four stages (`Reference model -> Optimized graph -> Execution plan -> Serving runtime`) guided by three principles:

1. **Decouple structure from numerics:** Each GPU kernel sits behind a narrow byte-frame and row-isolation contract, keeping host proofs independent of kernel internals.
2. **No ceiling on performance or expressiveness:** Any compiler pass, heuristic, or coding agent can propose a lowered execution plan, and Coral’s single startup validator checks it against the reference graph.
3. **Verification cost proportional to scope of change:** Serving a new model, scheduler, or kernel layout needs no new proof; adding an operator, rewrite rule, or backend requires only one isolated local proof without touching the verified core.

See [docs/README.md](docs/README.md) for the full reading guide.

## Related Open-Source Tools

We built and open-sourced three verification tools alongside Coral:

- [verus-mutants](https://github.com/uw-syfi/verus-mutants): mutation testing and planted negative controls for Verus
- [cargo-strata](https://github.com/uw-syfi/cargo-strata): crate- and module-level dependency layering enforcement
- [verus-lint](https://github.com/uw-syfi/verus-lint): SQL- and Rust-rule linter over Verus IR

<!-- toolchain-pins: generated by coral/tools/publish.py --pins from the pin files; do not edit -->
## Toolchain

Built and verified with exactly these versions. The linked pin files are the single source of truth.

| Tool | Version | Pinned in |
| --- | --- | --- |
| Verus | release `0.2026.12.27.fb52791` | [Cargo.toml](https://github.com/coral-sys/coral/blob/main/Cargo.toml) (`[workspace.metadata.verus] release`) |
| Rust | `1.100.1` | [rust-toolchain.toml](https://github.com/coral-sys/coral/blob/main/rust-toolchain.toml) (`channel`) |
| vstd | `=0.0.0-2026-12-27-0304`, from crates.io | [Cargo.toml](https://github.com/coral-sys/coral/blob/main/Cargo.toml) (`vstd`) |
| cargo-strata | `0.16.0`, commit `1218361282d4a1f2cdd45cc665d936c66922ceb4` | [tools/lint-tools.env](https://github.com/coral-sys/coral/blob/main/tools/lint-tools.env) (`CARGO_STRATA_REV`) |
| verus-lint-ast | `0.8.119`, commit `1c38fa77a26b8a23e09db17682ca8f22cd963322` | [tools/lint-tools.env](https://github.com/coral-sys/coral/blob/main/tools/lint-tools.env) (`VERUS_LINT_REV`) |
| cargo-verus-mutants | `0.20.10`, commit `879a7fc276873798407b85db65b89fa5b8cba463` | [tools/lint-tools.env](https://github.com/coral-sys/coral/blob/main/tools/lint-tools.env) (`VERUS_MUTANTS_REV`) |

To prove a crate of your own on this one, set `VERUS_Z3_PATH` to the full path of the `z3` that the Verus release has beside its `verus` program. `cargo verus` works without it, but then builds `vstd` and every crate above it again at each call.

The gates (crate layering, source rules, planted controls) run these tools at these commits. Install one with `cargo install --locked --git <repository> --rev <commit> <tool>`; each repository is the `_GIT` line beside its `_REV` in lint-tools.env.
<!-- /toolchain-pins -->

## License

MIT ([LICENSE](LICENSE); third-party notices in [LICENSES](LICENSES) and [THIRD_PARTY.md](THIRD_PARTY.md)).

| Crate | Path | Layer | Description |
| --- | --- | --- | --- |
| `coral-cli` | `cli` | cli | The `coral` binary: `serve` and `pin` over the list of targets this tree serves. |
| `coral-spec` | `core/spec` | core/spec | Coral core: the words of the release claim: the reference graph, values, memory, kernel contracts, sealed deployments and runs. Its proofs are in coral-theorems. |
| `coral-theorems` | `core/theorems` | core/theorems | Coral core: the proofs over the definitions of coral-spec, and the definitions that only they name. |
| `coral-deepseek2-h100` | `engines/deepseek2/h100` | engines/deepseek2/h100 | DeepSeek-V2-Lite on one H100, as the one value that the shared boot takes. |
| `coral-deepseek4-h100` | `engines/deepseek4/h100` | engines/deepseek4/h100 | Coral's target of four H100s with DeepSeek-V4-Flash, as the one value that the shared boot takes. It is not served: its stand-in rows say so. |
| `coral-deepseek4-h100-kernels` | `engines/deepseek4/h100-kernels` | engines/deepseek4/h100-kernels | Which kernels of the H100 DeepSeek-V4-Flash has for its four GPUs beside one GPU's: the mixing of its copies and the joins, and at which steps each. |
| `coral-deepseek4-h100-pins` | `engines/deepseek4/h100-pins` | engines/deepseek4/h100-pins | The files that a server of DeepSeek-V4 opens, pinned: its lists, and a digest for each. |
| `coral-deepseek4-h100-policy` | `engines/deepseek4/h100-policy` | engines/deepseek4/h100-policy | What DeepSeek-V4-Flash decides of each step on four H100s: who is read next, and which steps the answers sit out. |
| `coral-deepseek4-h100-session` | `engines/deepseek4/h100-session` | engines/deepseek4/h100-session | Four H100s serving DeepSeek-V4, as plain Rust may call it. Nothing is served by it yet. |
| `coral-gemma3-mi210` | `engines/gemma3/mi210` | engines/gemma3/mi210 | Gemma 3 on two MI210s, text alone and with pictures: what `coral serve mi210-gemma3` and `coral serve mi210-gemma3-pictures` run, each as the one value that the shared boot takes. |
| `coral-gemma3-mi210-policy` | `engines/gemma3/mi210-policy` | engines/gemma3/mi210-policy | What Gemma 3 decides of each step on two MI210s, with text alone and with pictures: who is read next, and how many tokens a step takes. |
| `coral-gemma3-mi210-session` | `engines/gemma3/mi210-session` | engines/gemma3/mi210-session | Two MI210s serving Gemma 3 with pictures, as plain Rust may call it. |
| `coral-llama31-h100` | `engines/llama31/h100` | engines/llama31/h100 | Llama 3.1 on the H100: what `coral serve h100` runs on one H100, as the one value that the shared boot takes, and its form on two, which is not served. |
| `coral-llama31-mi210` | `engines/llama31/mi210` | engines/llama31/mi210 | Llama 3.1 on the MI210: what `coral serve mi210` runs, as the one value that the shared boot takes. |
| `coral-qwen36-defaults` | `engines/qwen36/defaults` | engines/qwen36/defaults | What the servers of Qwen3.6-35B-A3B on one H100 have in common, whatever format their weights have: the numbers that each start runs with. |
| `coral-qwen36-h100` | `engines/qwen36/h100` | engines/qwen36/h100 | Qwen3.6-35B-A3B, text, on 16-bit weights on one H100, as the one value that the shared boot takes. |
| `coral-qwen36-h100-fp8` | `engines/qwen36/h100-fp8` | engines/qwen36/h100-fp8 | Coral's targets of one H100 with a model on FP8 weights, plain and with speculative decoding, each as the one value that the shared boot takes. Both are served. |
| `coral-qwen36-h100-fp8-pins` | `engines/qwen36/h100-fp8-pins` | engines/qwen36/h100-fp8-pins | The files that a server of Qwen3.6 on FP8 weights opens, pinned: its lists, and a digest for each. |
| `coral-qwen36-h100-fp8-session` | `engines/qwen36/h100-fp8-session` | engines/qwen36/h100-fp8-session | One H100 serving a language model with 8-bit weights, as plain Rust may call it. |
| `coral-qwen36-h100-kernels` | `engines/qwen36/h100-kernels` | engines/qwen36/h100-kernels | Which kernels of the H100 the servers of Qwen3.6-35B-A3B have: the contracts of each server, in the order of the model's graph. |
| `coral-shared-h100` | `engines/shared/h100` | engines/shared/h100 | One H100 serving a dense language model, as plain Rust may call it. |
| `coral-shared-mi210` | `engines/shared/mi210` | engines/shared/mi210 | The MI210 serving a dense language model, as plain Rust may call it. |
| `coral-graph-ir` | `graph/ir` | graph/ir | Coral graph IR: a model graph, the certificate of its rewrites and the interfaces of operators and laws, with their meaning in the core's types and no plan. |
| `coral-graph-rewrites` | `graph/rewrites` | graph/rewrites | Coral graph rewrites: the optimized graph computed from the reference graph and a rewrite certificate, proved to be the graph that the core derives. |
| `coral-graph-verifier` | `graph/verifier` | graph/verifier | Coral graph verifier: a reference graph is well formed and a rewrite certificate may be applied to it, checked with proofs and without a plan. |
| `coral-plan-analysis` | `plan/analysis` | plan/analysis | Coral plan verifier, part forms: the geometry, order and integer passes that the plan checks share. |
| `coral-plan-contract-builders` | `plan/contract-builders` | plan/contract-builders | The words a kernel's contract is written with: proved functions that make the contract's data. |
| `coral-plan-dataflow` | `plan/dataflow` | plan/dataflow | Coral plan verifier, part values: the checks that every value a unit reads was written, and lasts until the read. |
| `coral-plan-devices` | `plan/devices` | plan/devices | Coral plan verifier, part devices: the checks of devices, launches, copies, host buffers and the kernels' declarations. |
| `coral-plan-input-tables` | `plan/input-tables` | plan/input-tables | Coral plan, part input tables: a step's block as a list of columns, kept from step to step and written in place. |
| `coral-plan-ir` | `plan/ir` | plan/ir | Coral plan verifier, part data: the plan data types a builder writes, their meaning in the core's types, the traits of number formats and decode rules, and refusals. |
| `coral-plan-kernel-declarations` | `plan/kernel-declarations` | plan/kernel-declarations | What a card's texts declare of a kernel, turned into what the verified startup takes. For every card; it names none. |
| `coral-plan-schema` | `plan/schema` | plan/schema | Coral's plan, reference model and kernel catalog as plain data: the types the plan builders write, with no dependency and nothing proved. |
| `coral-plan-units` | `plan/units` | plan/units | Coral plan verifier, part units: the checks of one unit against the graph it computes. |
| `coral-plan-verifier` | `plan/verifier` | plan/verifier | Coral plan verifier: the plan data types, the static checks with their proofs, verify_plan and verify_deployment. |
| `coral-runtime-execution` | `runtime/execution` | runtime/execution | Coral engine: the blocks from which a serving session is made, and the end-to-end theorem over them. The session that runs is coral-runtime-session, one crate above. |
| `coral-runtime-executor` | `runtime/executor` | runtime/executor | What a server asks of an engine, and what an engine asks of the one that decides what runs next: traits and plain data. |
| `coral-runtime-output-streams` | `runtime/output-streams` | runtime/output-streams | Coral engine, part delivery: the stream of each request: what is pushed to it, in which order, and its end. |
| `coral-runtime-plugin` | `runtime/plugin` | runtime/plugin | Coral startup: the plugin traits every plugin implements, the engine's own form of a request and its output. |
| `coral-runtime-requests` | `runtime/requests` | runtime/requests | Coral wire: the plain data that passes between the server's plain crates and the checked engine. |
| `coral-runtime-root-session` | `runtime/root-session` | runtime/root-session | The session of every served root of a language model, as plain Rust may call it: closed types over what the root picks. |
| `coral-runtime-runner` | `runtime/runner` | runtime/runner | Coral engine, part runner: the runner that submits a plan's events and proves their order, and the loader of checkpoint files. |
| `coral-runtime-serving` | `runtime/serving` | runtime/serving | Coral serving: startup and the session of any target and any plugin library, for a checked root crate to make concrete. |
| `coral-runtime-session` | `runtime/session` | runtime/session | Coral's checked execution: the one owner of everything between the clients and the GPUs, and the end-to-end theorem of itself. |
| `coral-runtime-session-tables` | `runtime/session-tables` | runtime/session-tables | Coral engine, part state: the tables a session keeps: which record wrote each cell, the step graph of each request, the rows it took in and the names of its inbox blocks. |
| `coral-runtime-submission` | `runtime/submission` | runtime/submission | The submission records: the functions that make a device log entry, a ticket's tokens, completion evidence or a captured graph's read-back (trust assumptions record-op, record-replay, record-saw, observe-done, record-capture, record-grant, record-in-flight, run-host). |
| `coral-runtime-table-checks` | `runtime/table-checks` | runtime/table-checks | Coral engine, part facts: a record's batch and names, and the check that its staged tables meet the facts its plan states. |
| `coral-sdk` | `sdk` | sdk | Build a model for Coral, plan it, and run it in a verified session. |
| `coral-server-command` | `server/command` | server/command | What every `coral serve` target shares: the boot order, the refusal and banner of an unverified build, the pins file, and the serve and pin command line. |
| `coral-server-device-h100` | `server/devices/h100` | server/devices/h100 | What every application on the H100 takes of the card: its driver's list, its kernel table, its groups of files and its serving root, as the one value that the shared boot takes. It names no model. |
| `coral-server-device-mi210` | `server/devices/mi210` | server/devices/mi210 | What every application on the MI210 takes of the card: its driver's list, its kernel table, its groups of files and its serving root, as the one value that the shared boot takes. It names no model. |
| `coral-frontend-openai` | `server/frontends/openai` | server/frontends | Coral OpenAI-compatible HTTP frontend: parse, admit, text, stop strings, render, transport. |
| `coral-frontend-traits` | `server/frontends/traits` | server/frontends/traits | Coral frontend API: the plain traits between a frontend and what serves its requests. |
| `coral-server-scheduling-policy` | `server/scheduling-policy` | server/scheduling-policy | Coral batching decisions: which requests go in the next record, which bucket, when to evict; pure plain Rust. |
| `coral-server-startup` | `server/startup` | server/startup | The boot that every GPU target of `coral serve` shares: a target gives one value, and this crate builds the plans, reads the files, opens and serves. |
| `coral-server-worker` | `server/worker` | server/worker | The serving loop: one thread that runs a coral-runtime-serving session under a batching controller, and the engine a frontend asks. |
| `coral-std` | `std` | std | Coral's standard library in one package: reference models, operators, rewrite laws and GPU drivers, each behind a feature. |
| `coral-backend-cuda` | `std/backends/cuda` | std/backends | Coral's CUDA backend: the shared SIMT backend over the CUDA driver, and the calls that open its GPUs and libraries. |
| `coral-backend-gpu` | `std/backends/gpu` | std/backends/gpu | Coral's SIMT device backend (CUDA and HIP GPUs): the Backend trait over the vendors' bindings (std/drivers). Today: argument packing and the device calls (open with the GPU lease check, alloc, load, launch, copy, events). |
| `coral-backend-gpu-init` | `std/backends/gpu-init` | std/backends/gpu-init | The initialization of a SIMT GPU by checked code, for every vendor: files against their pins, GPUs ready to open. |
| `coral-backend-hip` | `std/backends/hip` | std/backends | Coral's HIP backend: the shared SIMT backend over the HIP driver, and the calls that open its GPUs and libraries. |
| `coral-decode-rules` | `std/decode/rules` | std/decode | Coral's decode rules: the token rules (SampleOne) and block refinement (BlockRefine), how their requests advance and what their clients were promised. |
| `coral-device-h100` | `std/devices/h100` | std/devices/h100 | Coral's H100, opened by checked code: the target's reviewed constants and the pins of the files it opens. |
| `coral-device-mi210` | `std/devices/mi210` | std/devices/mi210 | Coral's MI210, opened by checked code: the target's reviewed constants and the pins of the files it opens. |
| `coral-drafter-eagle1` | `std/drafters/eagle1` | std/drafters | EAGLE's first form of a trained draft head for Coral: its graphs as data. |
| `coral-driver-cuda` | `std/drivers/cuda` | std/drivers | Plugin: live FFI runtime bindings for the CUDA backend. Loads libcudart.so and libcuda.so at run time (dlopen/dlsym) and wraps the vendor functions a stream backend's `StreamFfi` calls; thin leaf, no vendor headers, no vendor link-time dependency, so CPU-only CI builds cleanly. |
| `coral-driver-ffi` | `std/drivers/ffi` | std/drivers/ffi | Trusted FFI core shared by the CUDA and HIP runtime bindings: dlopen/dlsym loading, the stream/kernel/event/graph runtime both vendors expose with the same C signatures, device buffers and kernel argument lists. |
| `coral-driver-hip` | `std/drivers/hip` | std/drivers | Plugin: live FFI runtime bindings for the HIP backend. Loads libamdhip64.so at run time (dlopen/dlsym) and wraps the vendor functions a stream backend's `StreamFfi` calls; thin leaf, no vendor headers, no vendor link-time dependency, so CPU-only CI builds cleanly. |
| `coral-executor-compiled` | `std/executors/compiled` | std/executors | An experiment: how an accelerator that runs one precompiled program for a whole step fits Coral's Executor. A skeleton with no device behind it, outside the release claim. |
| `coral-format-fp4-tiles` | `std/formats/fp4-tiles` | std/formats/fp4-tiles | Coral tensor format plugin: the form in which a card's kernel reads the FP4 weights of experts, codes in tiles and scales in blocks, as data for a plan builder. |
| `coral-format-fp8-copies` | `std/formats/fp8-copies` | std/formats/fp8-copies | Coral tensor format plugin: writes a matrix of a checkpoint once more in FP8, with a scale for each block, for a network that only proposes tokens. |
| `coral-format-tensor` | `std/formats/tensor` | std/formats | Coral tensor format plugin: the plain number formats, and the safetensors checkpoint header, read with proved code. |
| `coral-kernel-contract-forms` | `std/kernels/contract-forms` | std/kernels/contract-forms | The contract attributes as a rewriting of syntax alone: each form of a contract's text becomes one call of a proved builder. |
| `coral-kernel-contract-parts` | `std/kernels/contract-parts` | std/kernels/contract-parts | Coral kernel contract parts: what a kernel computes, written once for every device. |
| `coral-kernel-h100` | `std/kernels/h100` | std/kernels/h100 | Coral H100 (sm_90) kernel plugin: each kernel's contract, written beside its sources. |
| `coral-kernel-h100-attention` | `std/kernels/h100-attention` | std/kernels/h100-attention | Contracts of the H100's kernels: attention over pages of keys and values and over latents, and what is written there. |
| `coral-kernel-h100-builds` | `std/kernels/h100-builds` | std/kernels/h100-builds | The builds of the H100's kernels, the lists of its library products and the sizes of its pools: what its contracts name. |
| `coral-kernel-h100-declarations` | `std/kernels/h100-declarations` | std/kernels/h100-declarations | The H100's kernels as the verified startup asks for them: one trusted function over the card's own declarations. |
| `coral-kernel-h100-entries` | `std/kernels/h100-entries` | std/kernels/h100-entries | Contracts of the H100's kernels: DeepSeek-V4's attention over a window and over entries, and its drafter. |
| `coral-kernel-h100-experts` | `std/kernels/h100-experts` | std/kernels/h100-experts | Contracts of the H100's kernels: the experts on 16-bit weights and their router. |
| `coral-kernel-h100-experts-fp8` | `std/kernels/h100-experts-fp8` | std/kernels/h100-experts-fp8 | Contracts of the H100's kernels: the experts on 8-bit and 4-bit weights. |
| `coral-kernel-h100-products` | `std/kernels/h100-products` | std/kernels/h100-products | Contracts of the H100's kernels: the matrix products. |
| `coral-kernel-h100-recurrent` | `std/kernels/h100-recurrent` | std/kernels/h100-recurrent | Contracts of the H100's kernels: Qwen3.6's recurrent layers. |
| `coral-kernel-h100-rows` | `std/kernels/h100-rows` | std/kernels/h100-rows | Contracts of the H100's kernels: what works on each row of a step by itself, and the joins of several GPUs. |
| `coral-kernel-host` | `std/kernels/host` | std/kernels | Coral host kernels: units whose device is the host, proved to meet their contracts, so they need no receipt. |
| `coral-kernel-manifest` | `std/kernels/manifest` | std/kernels/manifest | Coral verified parser for coral-code-object 1 kernel manifests. |
| `coral-kernel-mi210` | `std/kernels/mi210` | std/kernels/mi210 | Coral MI210 (gfx90a) kernel plugin: the kernel catalog value, each kernel's contract written beside its sources. |
| `coral-kernel-mi210-declarations` | `std/kernels/mi210-declarations` | std/kernels/mi210-declarations | The MI210's kernels as the verified startup asks for them: one trusted function over the card's own declarations. |
| `coral-memory-chunk-arena` | `std/memory/chunk-arena` | std/memory/chunk-arena | Device memory in chunks that move between kinds of state while the server runs: the arena, its leases and the store of one kind. |
| `coral-memory-pools` | `std/memory/pools` | std/memory/pools | Verified pools for KV cache pages and recurrent state, with request slots and GPU page tables. |
| `coral-model-deepseek2` | `std/models/deepseek2` | std/models | Coral DeepSeek-V2: the configuration and the reference graph of one token step, built in memory. |
| `coral-model-deepseek4` | `std/models/deepseek4` | std/models | Coral DeepSeek-V4: the configuration and the reference graph of one token step, built in memory. |
| `coral-model-diffusion` | `std/models/diffusion` | std/models | Coral discrete block diffusion: the model graph, as data. |
| `coral-model-gemma3` | `std/models/gemma3` | std/models | Coral's Gemma 3: the reference graphs of one token step and of the picture part, read from a checkpoint's configuration. |
| `coral-model-llama31` | `std/models/llama31` | std/models | Llama 3.1 for Coral: its reference graph as data, and what a serving target asks of the model. |
| `coral-model-qwen36` | `std/models/qwen36` | std/models | Coral Qwen3.6: the reference graph of one token step, read from the checkpoint's configuration. |
| `coral-op-dense` | `std/ops/dense` | std/ops | Coral dense operators: the exact meaning and the accepted results of lookup, matrix multiply, add, slice, concatenation, normalization, gated activation, rotary position embedding and attention. |
| `coral-op-hyper-connections` | `std/ops/hyper-connections` | std/ops/hyper-connections | The operators of hyper-connections: a layer works on a weighted sum of several copies of the hidden row, and its result goes back into every copy. |
| `coral-op-quant` | `std/ops/quant` | std/ops/quant | Coral quantization operators: the exact meaning of FP8's activation quantizer (E4M3, one scale a group). |
| `coral-op-shaped` | `std/ops/shaped` | std/ops/shaped | What Coral asks of an operator that computes, proved once for all that say the length of each input and one number of the result, and two such operators that no family owns. |
| `coral-op-sparse-attention` | `std/ops/sparse-attention` | std/ops/sparse-attention | The operators of attention over the last tokens and over entries, where an entry stands for a block of tokens. |
| `coral-planner-block-diffusion` | `std/planners/block-diffusion` | std/planners | Coral's planner of block-diffusion models: the plans of a model that fills one block of places over a few rounds, built in memory against a kernel catalog value. |
| `coral-planner-lm` | `std/planners/lm` | std/planners | Coral's planner of language models: the plans of any model with one token a step, built in memory against a kernel catalog value. |
| `coral-policy-prefix-cache` | `std/policies/prefix-cache` | std/policies | Coral radix policy: a verified tree of read pages that reuses computed steps across requests. |
| `coral-rewrite-deepseek4` | `std/rewrites/deepseek4` | std/rewrites/deepseek4 | Coral split law for DeepSeek-V4: attention by heads, the output by groups, the shared expert by columns. |
| `coral-rewrite-dense` | `std/rewrites/dense` | std/rewrites | Coral rewrite laws: checked rewrites of a graph node, each proved to compute exactly what the node computes. |
| `coral-rewrite-experts` | `std/rewrites/experts` | std/rewrites/experts | Coral split law for a mixture of experts: GPUs that hold whole experts, some each, add up to the product with all of them. |
| `coral-rewrite-quant` | `std/rewrites/quant` | std/rewrites/quant | Coral split law for quantized operators: rows of whole blocks, rounded on several GPUs, are the row rounded whole. |
| `coral-tuning-h100` | `std/tuning/h100` | std/tuning/h100 | What NCCL runs under in a group of H100s, as measured: the group sizes and the reviewed band tables. |
| `coral-tuning-mi210` | `std/tuning/mi210` | std/tuning/mi210 | What RCCL runs under in a group of MI210s, as measured: the group sizes and the reviewed band tables. |
| `coral-collections` | `support/collections` | support/collections | Coral verified flat containers: Grid, Ragged and NestedLists, the replacements for nested Vec\<Vec\<T>>. |
| `coral-math` | `support/math` | support/math | Coral math base: exact sums, flat-matrix linear algebra, index facts and partitions, as Verus definitions and proofs. |
| `coral-real-axioms` | `support/real-axioms` | support/real-axioms | Coral's trusted real functions: the exponential, sine, cosine and pi that operator meanings name, uninterpreted, with the three facts assumed of them. |
| `coral-tcb` | `support/sha256` | support/sha256 | Coral's one SHA-256: its definition (FIPS 180-4), which is trusted, and its code, which Verus proves against it. |
| `coral-block-diffusion-plugins` | `tests/block-diffusion-plugins` | tests/block-diffusion-plugins | The plugins a block-diffusion model links. |
| `coral-test-contract-answers` | `tests/contract-answers` | tests/contract-answers | Coral test crate: holds what the kernel contracts of one tree say against what those of another say. Outside the claim. |
| `coral-test-contract-malformed` | `tests/contract-malformed` | tests/contract-malformed | Coral test crate: small malformed kernel contracts, each beside an honest twin. Outside the claim. |
| `coral-control-evidence` | `tests/control-evidence` | tests/control-evidence | Test-only: control(site, variant, baseline, planted), the negative-control helper that records executed evidence for a refusal site. A dev-dependency only, of any crate whose tests hold refusal controls, the trusted crates included; never in a serving build. |
| `coral-cpu-kernels` | `tests/cpu-kernels` | tests/cpu-kernels | Coral CPU kernels for tests: f32 kernels in plain Rust for the simulated CPU device, their contracts and their catalog. Outside the claim. |
| `coral-fake-driver` | `tests/fake-driver` | tests/fake-driver | The SIMT backend on the recording fake vendor (tests/ffi-fakes): the fake device for CPU dry runs of test binaries, and tests of the backend on it; compiled only under --cfg coral_fake_driver. Never in a serving build: no crate reaches it through a normal edge (strata.toml deny_reach); test binaries name it as a dev-dependency under that cfg. |
| `coral-ffi-fakes` | `tests/ffi-fakes` | tests/ffi-fakes | Test fakes for the FFI crates' unit tests: a fake vendor runtime and a stub vendor library. Used by the tests of cuda-ffi and hip-ffi and by coral-fake-driver, outside the trusted base; never in a serving build. |
| `coral-h100-starts` | `tests/h100-starts` | tests/h100-starts | Coral test crate: starts of an H100's servers on a host without a GPU, and what a model needs of the card. Outside the claim. |
| `coral-graph-readback` | `tests/hardware/graph-readback` | tests/hardware | Hardware probe: capture the first graph of the Llama 3.1 8B two-GPU plan with the served code objects and hipBLASLt picks through main's HIP FFI, read its nodes and edges back and compare them with the launch list (controls: a node and an edge removed must be reported), replay it bit for bit against the eager run, and time capture and memory per graph; a second mode runs it on two GPUs with the served all-reduce inside the graph, in place. |
| `coral-simt-capture` | `tests/hardware/simt-capture` | tests/hardware | Hardware probes of coral-backend-gpu on one MI210. simt_capture: four RMS-norm launches (the fourth reads the first's output), optionally with a hipBLASLt pick between them, run eagerly through the Backend trait, then captured with Backend::capture and replayed; every replay's outputs are compared bit for bit with the eager run. event_probe: how HIP's events, stream waits, event queries, copies and event-slot reuse behave through SimtDevice's calls (the record rows record-op, record-saw and observe-done), each statement with a planted control. Alone, on one GPU of either vendor: what the GPU stored into a host slot is what a later upload from it reads, and copies on one stream beside a step on the other. word_probe: whether a step ever reads an input word that is not the one the host wrote for it, over the server's own calls, on either vendor. order_probe: the device orders the engine's proofs trust, on one MI210 or two, each with a control that breaks the order. abort_probe: two MI210s in one process, half of an all-reduce or an all-gather queued, then the abort and teardown the backend makes after a fault. driver_probe: whether the driver keeps what it is trusted with, every byte of every copy compared, on either vendor. replay_cost: what the launch of a captured graph costs the host and the GPU on two MI210s, with and without its collectives, alone and with a step queued ahead. |
| `coral-host-model` | `tests/host-model` | tests/host-model | A model of the host's step, walked through in every order: request slots, pages, kept states, records in stream order. Outside the claim. |
| `coral-made-up` | `tests/made-up` | tests/made-up | Coral test crate: kernels that a test puts in while it runs, as checked startup asks for them. Outside the claim. |
| `coral-openai-goldens` | `tests/openai-goldens` | tests/openai-goldens | The OpenAI frontend against files of the models' authors: tokenizers, chat templates and pictures, with what vLLM and the authors' code make of them. Tests alone. |
| `coral-test-plans` | `tests/plans` | tests/plans | Coral plan tests: models paired with laws, operators, kernel libraries and decode rules, which no plugin may see together. Outside the claim. |
| `coral-test-planted-texts` | `tests/planted-texts` | tests/planted-texts | Coral test crate: faults planted into the texts of the kernel contracts, each of which has to be refused for its own reason. Outside the claim. |
| `coral-premise-checker` | `tests/premise-checker` | tests/premise-checker | Coral's runtime premise checker: records every call a run makes to a Backend, rebuilds the run from them, and evaluates plain-Rust copies of the core's premises on it. Test code: it finds false premises, it proves nothing. |
| `coral-simulated-backend` | `tests/simulated-backend` | tests/simulated-backend | Coral CPU device backend: a simulated device over host memory, for tests and planted controls. |
| `coral-simulated-driver` | `tests/simulated-driver` | tests/simulated-driver | Coral's simulated CPU device: verified memory, the kernel table and one kernel run. |
| `coral-skeleton` | `tests/skeleton` | tests/skeleton | Coral skeleton test plugin: stand-in plugin rules with concrete bodies, the control that the end-to-end premises can hold together. |
| `coral-witness-assumed` | `tests/witness/assumed` | tests/witness/assumed | The ten assumptions that the claim makes of a run and the conditions that they ask first, written once for the witness crates. |
| `coral-witness-block` | `tests/witness/block` | tests/witness/block | A tiny block diffusion deployment on one GPU and a real session of it, with proofs that what the release claim assumes can hold together. |
| `coral-witness-chunk-arena` | `tests/witness/chunk-arena` | tests/witness/chunk-arena | Users of the chunk arena, checked by Verus as a model's author would write them: a paged cache, states, windows and pictures in one stock of GPU memory, with tests on a pretend card that holds bytes. |
| `coral-witness-miniature` | `tests/witness/miniature` | tests/witness/miniature | Coral test crate: a miniature two-GPU deployment and its serial runs as data, with proofs that the core theorems' premises hold of them. |
| `coral-witness-offload` | `tests/witness/offload` | tests/witness/offload | A run by hand in which a page goes to host memory and comes back, with proofs that what the claim assumes of a run holds of it together. |
| `coral-witness-one-gpu` | `tests/witness/one-gpu` | tests/witness/one-gpu | A one-GPU token deployment as plan data that the real checks accept, and a run of it, on which every premise of the theorem is asked together. |
| `coral-witness-one-layer` | `tests/witness/one-layer` | tests/witness/one-layer | Coral test crate: results that somebody writes down for the kernels of a plan with a layer, with a proof that they meet the contracts. |
| `coral-witness-picture` | `tests/witness/picture` | tests/witness/picture | Coral test crate: one small run whose prompt has a picture, written out as data, with a proof that all that the claim assumes holds of it together. |
| `coral-witness-root-caller` | `tests/witness/root-caller` | tests/witness/root-caller | Coral test crate: a checked caller of each serving root of a language model, which draws from the root's contracts alone what coral-runtime-serving proves, and one of coral-runtime-serving, which draws the release claim of the words it was given. |
| `coral-witness-two-gpus` | `tests/witness/two-gpus` | tests/witness/two-gpus | A two-GPU deployment and run, written out, with proofs that the core theorems' premises hold of it together. |
| `cargo-coral` | `tools/cli` | tools/cli | The `cargo coral` subcommand: a Coral workspace's layering and source gates, planted negative controls and per-function Verus cost. |
| `coral-contract-scaffold` | `tools/contract-scaffold` | tools/contract-scaffold | The contract scaffold: writes the generated files of the kernel crates from their manifests and contracts, checks a contract without a GPU, and holds the table of launch digests. Never used by serving. |
| `coral-oracle` | `tools/coral-oracle` | tools/coral-oracle | Coral's oracle: the exact value of each operator in 64-bit numbers, one table of tolerances, and the plain mistakes that a kernel's inputs have to show. Used by the tools that test kernels, never by serving. |
| `coral-offline-kernel-tree` | `tools/offline/kernel-tree` | tools/offline | Reads a committed kernel tree (std/kernels/\<device>/kernels) by path: every manifest's entry, path and text, and the hipBLASLt record files; the one reader the offline tools and hardware tests share. |
| `coral-offline-litmus-isa` | `tools/offline/litmus-isa` | tools/offline/litmus-isa | ISA listings of pinned code objects for the litmus evidence: the SASS listing of a CUDA entry (special-function operations, subroutine calls, the logf fingerprint, the PDL control-flow walk and its coral-sass-pdl evidence binary) and the cross-GPU synchronization listing of an MI210 program image. |
| `coral-token-compare` | `tools/offline/token-compare` | tools/offline/token-compare | Two servers' tokens for the same prompts, judged place by place against a float32 reference: the judge that the text and crowd comparisons of tests/hardware/bench call. |
| `coral-operator-values` | `tools/operator-values` | tools/operator-values | What an operator's formula gives in 64-bit floats, one function an operator: for the walk of a model's graph that is held to its authors' code, for the simulated CPU's kernels, and for the oracle that judges a card's. Never used by serving. |
| `coral-plan-cli` | `tools/plan-cli` | tools/plan-cli | Coral plan verifier's command line: the `coral-plan` binary, and its arguments, printing and exit code as a library over verify_plan and verify_deployment. No check logic. |
| `coral-tester-facts` | `tools/tester-facts` | tools/tester-facts | Coral's tester facts: a plan's integer facts decided on real memory (the guarded walk over a fact's box), and how many items a contract runs over, with their proofs. Used by `qualify`, the oracle and the plan tests, never by serving. |
