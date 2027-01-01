# Verification Guide

How to check Coral's formal proofs on your own machine. For what the proofs claim and what they assume, see [docs/guarantee/README.md](guarantee/README.md#what-is-claimed) and [trust/README.md](../trust/README.md).

## Verify with Verus

Verification runs on CPU-only machines (no GPU required) with the pinned toolchain below ("Toolchain"). Run both commands from the folder that holds Coral's `Cargo.toml`. The first command proves the top theorem, `theorem_served`, and the verified code of every server that `coral serve` starts, with the root of one that no command starts yet (`coral-deepseek4-tpu-session`, DeepSeek-V4 on TPU chips). The second checks the crates that plain Rust calls under strict flags: no public function may ask anything of its caller, and nothing in them may be assumed:

```bash
cargo verus build \
  -p coral-shared-mi210 -p coral-gemma3-mi210-session \
  -p coral-shared-h100 -p coral-qwen36-h100-fp8-session -p coral-deepseek4-h100-session \
  -p coral-shared-tpu -p coral-shared-tpu-v6e -p coral-deepseek4-tpu-session
cargo verus focus -p coral-shared-mi210 -p coral-gemma3-mi210-session -p coral-shared-h100 \
  -p coral-qwen36-h100-fp8-session -p coral-deepseek4-h100-session -p coral-shared-tpu -p coral-shared-tpu-v6e \
  -p coral-deepseek4-tpu-session -p coral-runtime-executor -p coral-runtime-root-session -- --no-external-by-default -V check-api-safety --no-cheating
```

After the downloads, the first takes about 18 minutes with 5 processors and the second about 11 with 6; each crate that they check prints `0 errors`. Besides the crates under `tests/`, they leave out five verified crates that no server links: `coral-lowering-stablehlo` (the emitter of the TPU's programs, with the proved check of their texts), `coral-backend-compiled-texts`, `coral-backend-compiled-skeleton`, `coral-memory-chunk-arena` and `coral-tester-facts`. The theorems about a session on a TPU that the targets' pages name stand in `coral-witness-tpu-root`, which is under `tests/`.

## Toolchain

Rust is pinned in [rust-toolchain.toml](../rust-toolchain.toml), and Verus is pinned in [Cargo.toml](../Cargo.toml).

## Development Container

[docs/development.md](development.md#development-container) describes a preconfigured Linux amd64 Docker or VS Code setup with pinned Rust, Verus, and the lint tools for CPU-only builds and proofs. It has no GPU, CUDA, or ROCm.
