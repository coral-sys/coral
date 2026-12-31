# Coral

**The first end-to-end verified framework for LLM serving.**

Coral is written in Rust and formally verified with [Verus](https://github.com/verus-lang/verus). It proves functional correctness and cross-request isolation for the executable host serving stack on unmodified production GPU libraries (CUDA/NCCL, cuBLASLt, FlashAttention-3, ROCm/HIP, RCCL), with GPU output throughput ranging from 0.98x to 1.64x that of [tuned vLLM](docs/performance.md) across six deployments on AMD MI210 and NVIDIA H100 GPUs.

[Blog Post](https://syfi.cs.washington.edu/blog/2026-12-30-coral/) · [Formal Specification](docs/guarantee/README.md#what-is-claimed) · [Architecture](docs/architecture.md) · [Trusted Computing Base](trust/README.md)

## Coral’s Design Approach

Coral’s top-level client specification defines serving correctness purely in terms of client-visible token streams and the model’s reference computation graph, without mentioning batching, KV paging, prefix sharing, speculative decoding, or GPU graphs:

- **Reference faithfulness:** Every emitted token is valid under the request’s prompt, prior outputs, decoding rule, and the pinned reference model.
- **Cross-request isolation:** The host stack gives each request only the prompt, KV cache and recurrent state valid for that request.
- **Protocol integrity:** Every admitted request obeys a clean streaming lifecycle (`Recv · Tok* · [End]`) with no dropped, duplicated, or reordered tokens.

**Trust boundary:** Correct kernel results and the isolation of requests within a batch are assumed, not proved; a numerical fault can escape detection, and rounding can vary with batching. External kernel verifiers can plug into this boundary. See [docs/guarantee/README.md](docs/guarantee/README.md#what-is-claimed) and [trust/README.md](trust/README.md) for the exact assumptions.

Coral bridges a model’s reference graph and a running GPU server in four stages (`Reference model -> Optimized graph -> Execution plan -> Serving runtime`) guided by three principles:

1. **Decouple structure from numerics:** Each GPU kernel sits behind a narrow byte-frame and row-isolation contract, keeping host proofs independent of kernel internals.
2. **No ceiling on performance or expressiveness:** Any compiler pass, heuristic, or coding agent can propose a lowered execution plan, and Coral’s single startup validator checks it against the reference graph.
3. **Verification cost proportional to scope of change:** Serving a new model, scheduler, or kernel layout needs no new proof; adding an operator, rewrite rule, or backend requires only one isolated local proof without touching the verified core.

See [docs/README.md](docs/README.md) for the full reading guide.

## Quickstart

### Serve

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

Available targets include `mi210`, `mi210-gemma3`, `mi210-gemma3-pictures`, `h100`, `h100-qwen36-fp8-mtp`, `h100-deepseek-v2`, and `h100-deepseek4-drafts`. The [comparison scripts](tests/hardware/bench/repro/README.md#what-a-real-run-needs) list the build name, options, and requirements of each but `h100`.

### Verify with Verus

Verification runs on CPU-only machines (no GPU required) with the pinned toolchain below ("Toolchain"). The first command proves the top theorem, `theorem_served`, and the verified code of every server that `coral serve` starts. The second checks the crates that plain Rust calls under strict flags: no public function may ask anything of its caller, and nothing in them may be assumed:

```bash
cargo verus build \
  -p coral-shared-mi210 -p coral-gemma3-mi210-session \
  -p coral-shared-h100 -p coral-qwen36-h100-fp8-session -p coral-deepseek4-h100-session
cargo verus focus -p coral-shared-mi210 -p coral-gemma3-mi210-session -p coral-shared-h100 \
  -p coral-qwen36-h100-fp8-session -p coral-deepseek4-h100-session -p coral-runtime-executor \
  -p coral-runtime-root-session -- --no-external-by-default -V check-api-safety --no-cheating
```

After the downloads, the first takes about 26 minutes with 6 processors and the second about 8 with 8; each crate that they check prints `0 errors`. Besides the crates under `tests/`, they leave out three verified crates that no server links: `coral-executor-compiled`, `coral-memory-chunk-arena`, and `coral-tester-facts`.

### Extend Coral

Coral exposes open plugin interfaces for models, operators, algebraic rewrites, kernels, hardware backends, and scheduling policies. Without modifying Coral’s core, use [`coral-sdk`](sdk/README.md) to build a model, kernel, device, or session of your own, and [`coral-std`](std/README.md) for the reference models, operators, rewrite laws, and GPU drivers.

### Toolchain

Rust is pinned in [rust-toolchain.toml](rust-toolchain.toml), Verus in [Cargo.toml](Cargo.toml); [docs/development-container.md](docs/development-container.md) is a preconfigured Linux amd64 Docker or VS Code setup with both and the lint tools.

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

The three H100 servers of this table were last started on a GPU at commit `985e0e1b`, on 30 December 2026; how a server loads its weights has changed since, and no H100 has run that yet.

## License

MIT ([LICENSE](LICENSE); third-party notices in [LICENSES](LICENSES) and [THIRD_PARTY.md](THIRD_PARTY.md)).
