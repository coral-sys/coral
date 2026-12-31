<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/coral-logo-dark.svg">
  <img alt="Coral" src="docs/assets/coral-logo-light.svg" width="440">
</picture>
</p>

<p align="center">
  <a href="https://crates.io/crates/coral-spec"><img alt="coral-spec on crates.io" src="https://img.shields.io/crates/v/coral-spec.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg"></a>
</p>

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

## Getting Started

From a Linux git checkout, build and start an OpenAI-compatible server for DeepSeek-V2-Lite-Chat on one H100 (see [docs/getting-started.md](docs/getting-started.md) for requirements, other targets, and options):

```bash
./coral serve h100-deepseek-v2 /path/to/model
```

Build a model, kernel, device, or session of your own with [`coral-sdk`](sdk/README.md), and take reference models, operators, rewrite laws, and GPU drivers from [`coral-std`](std/README.md):

```bash
cargo add coral-sdk
cargo add coral-std --features model-llama31
```

To check the Verus proofs yourself on a CPU-only machine, see [docs/verification.md](docs/verification.md).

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
