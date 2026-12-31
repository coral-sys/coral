<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/coral-logo-dark.svg">
  <img alt="Coral" src="docs/assets/coral-logo-light.svg" width="440">
</picture>
</p>

<p align="center">
  <a href="https://crates.io/crates/coral-sdk"><img alt="coral-sdk on crates.io" src="https://img.shields.io/crates/v/coral-sdk.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg"></a>
  <a href="https://syfi.cs.washington.edu/blog/2026-12-30-coral/"><img alt="Blog Post" src="https://img.shields.io/badge/blog-SyFI%20Lab-087755.svg"></a>
</p>

<p align="center">
  <strong>The first end-to-end verified framework for LLM serving.</strong>
</p>

<p align="center">
  <a href="https://syfi.cs.washington.edu/blog/2026-12-30-coral/">Blog Post</a> ·
  <a href="#getting-started">Getting Started</a> ·
  <a href="docs/guarantee/README.md#what-is-claimed">Formal Guarantee</a> ·
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="trust/README.md">TCB</a>
</p>

As LLM serving engines continuously evolve for new models, accelerators, and cross-layer optimizations, **checking correctness becomes the primary bottleneck**: GPU testing is expensive and can still miss silent accuracy degradation, corrupted outputs, and cross-request data leaks.

**Coral is an open, extensible framework for building end-to-end verified LLM serving engines**, written in Rust and verified with [Verus](https://github.com/verus-lang/verus). Rather than a fixed serving engine, Coral provides a small, model- and hardware-agnostic verification core with plugin interfaces for models, operators, rewrites, kernels, backends, and schedulers that you can use and extend directly. We used Coral to build high-performance verified engines on unmodified production GPU libraries, reaching 0.98x to 1.69x the GPU output throughput of tuned vLLM across NVIDIA H100 and AMD MI210 GPUs.

## Why Coral

- **End-to-end verified correctness.** Given correct kernel results, every emitted token is valid under the prompt, prior outputs, decoding rule, and the pinned reference model. The host stack hands the kernels, as each request's inputs, the prompt, KV cache, and recurrent state valid for that request, never another request's in their place.
- **Open framework with proportional verification.** Extend Coral with your own models, kernels, backends, or schedulers without modifying the core. Verification effort scales with the scope of change: serving a new model (from existing ops), tuning a scheduler, or lowering a new execution plan needs no new proofs and is checked at startup, while adding a new operator, rewrite rule, or GPU backend requires only one isolated local proof.
- **Production speed, zero ceiling.** Engines built with Coral run unmodified CUDA, cuBLASLt, FlashAttention-3, ROCm, and RCCL libraries, reaching 0.98x to 1.69x the GPU output throughput of [tuned vLLM](#performance) across dense, MoE, hybrid-attention, and multimodal models.

<p align="center">
  <img alt="What Coral verifies across the host LLM serving layer above the kernel contract boundary" src="docs/assets/coral-architecture.svg" width="700">
</p>

**Trust boundary:** Coral verifies the host serving stack above a narrow kernel contract boundary. Individual GPU kernel numerics and intra-batch row isolation inside a kernel binary are assumed rather than proved; a numerical fault can escape detection, and rounding can vary with batching. This allows unmodified production libraries today and pluggable external kernel verifiers over time. See [docs/guarantee/README.md](docs/guarantee/README.md#what-is-claimed) and [trust/README.md](trust/README.md) for the exact specification and assumptions.

## How Coral Works

<p align="center">
  <img alt="Coral four-stage verification pipeline from reference graph to optimized graph, execution plan, and serving runtime" src="docs/assets/coral-pipeline.svg" width="700">
</p>

Coral separates verifying a serving engine into two layers:

- **Computation graph refinement:** Starting from a model's single-request reference graph, Coral verifies that parallelism, operator fusion, and lowering to GPU kernels and buffers all refine the reference computation.
- **Runtime control plane:** Everything that happens dynamically as requests arrive (continuous batching, KV paging, prefix caching, offloading, speculative decoding) runs on a verified runtime proved to hand each request its own inputs and outputs across every dynamic interleaving.

Under the kernel contracts, the runtime control plane proves the end-to-end client specification (up to kernel floating-point rounding) from the verified properties of each lowered execution plan, keeping verification effort proportional to the scope of a change:

| Task | Proof work | Verification time |
| --- | --- | --- |
| **Serve a model (existing ops), scheduler, or plan** | None (checked at startup) | Zero to seconds |
| **Add a GPU kernel, fusion, or quantization format** | None, if the engine already checks its table and state layout (Rust kernel contract) | Milliseconds |
| **Add a model op, rewrite rule, or GPU backend** | One local plugin proof | Seconds to 1 min |
| **Build a custom serving runtime** | Prove against client spec | Depends on runtime |

See [docs/architecture.md](docs/architecture.md) and [docs/README.md](docs/README.md) for the full architecture and reading guide.

## Getting Started

**Build and extend with the SDK** using [`coral-sdk`](sdk/README.md) and the built-in models, operators, rewrite rules, and GPU drivers in [`coral-std`](std/README.md):

```bash
cargo add coral-sdk
cargo add coral-std --features model-llama31
```

**Run a built-in engine** on a dedicated H100 (Linux; see [docs/getting-started.md](docs/getting-started.md)):

```bash
./coral serve h100-deepseek-v2 /path/to/model
```

**Verify the proofs yourself** on a CPU-only machine (no GPU required): see [docs/verification.md](docs/verification.md) or the preconfigured [development container](docs/development.md#development-container).

## Performance

We used Coral to build verified serving engines across diverse model architectures (dense, MoE, hybrid linear/full-attention, sparse-KV, and multimodal) on NVIDIA H100 and AMD MI210 GPUs and evaluated them against tuned vLLM 0.34.0:

![Coral vs. vLLM Pareto frontier across H100 and MI210 targets](docs/assets/pareto.svg)

*Per-user output speed (log scale, higher is better) vs. GPU output throughput (higher is better) across 1 to 32 concurrent users who never pause. See the [blog post](https://syfi.cs.washington.edu/blog/2026-12-30-coral/) for methodology and interactive plots, [the reproduction guide](tests/hardware/bench/repro/README.md) to run the comparison, and [docs/release-evidence.md](docs/release-evidence.md) for known gaps.*

## Citation

```bibtex
@misc{li2026coral,
  title        = {Coral: The First End-to-End Verified Framework for LLM Serving},
  author       = {Shihang Li and Keisuke Kamahori and Katie Hu and Thomas Anderson and Baris Kasikci and Simon Peter and Stephanie Wang},
  year         = {2026},
  month        = dec,
  howpublished = {\url{https://syfi.cs.washington.edu/blog/2026-12-30-coral/}}
}
```

## License

MIT ([LICENSE](LICENSE); third-party notices in [LICENSES](LICENSES) and [THIRD_PARTY.md](THIRD_PARTY.md)).
