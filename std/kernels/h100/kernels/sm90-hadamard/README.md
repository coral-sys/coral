# Walsh-Hadamard kernel for H100 (sm_90)

vLLM's hadacore kernel (`csrc/quantization/hadamard/hadacore/hadamard_transform_cuda.cu`, the kernel vLLM's
`hadacore_transform` op launches), adopted verbatim. It computes, per contiguous block of `2^K` bf16 entries, the orthonormal
Walsh-Hadamard transform: the block times the `2^K` by `2^K` matrix of signs, times `2^(-K/2)`.

No server launches it: no contract names its entries.

The scale is irrational for odd `K`. The kernel builds its 16x16 Hadamard tiles from bf16 constants (`1/sqrt(2)` as
`0x3F35`, then 1/2, `1/(2 sqrt 2)` and 1/4), accumulates the tensor-core products in f32 and rounds to bf16 after each
tile pass.

So the output is near the exact transform, not equal to it. The bound is norm-wise, per row:

`||err||_2 <= (s u + u_c + 2^-16) ||x||_2`

- `s = ceil(K / 4)`: the bf16 rounding stages, one per tile pass (`hadamard_transform_cuda.cu:527-531`; each pass ends in
  `cvt.rn.bf16x2.f32`, lines 84-85), 3 for both entries. The last one is the output's. A pass keeps the norm, so each stage adds
  at most `u ||x||`;
- `u = 2^-8`: more than rounding to bf16 (8 significant bits) moves a value, which is at most `2^-8 / (1 + 2^-8) = 1/257` of it;
- `2^-16`: the f32 sums of 16 products in each pass (at most `2^-18 ||x||` a pass) and the products of all these terms. In full the
  passes give `(1 + 1/257)^3 (1 + u_c) (1 + 2^-18)^3 - 1`, which is `3 u + u_c` plus `0.75 * 2^-16` for `K = 12` and `0.83 * 2^-16` for `K = 11`;
- where a pass leaves values below 2^-126 the rounding is absolute: add `s 2^(K/2) 2^-134`. The litmus has no such inputs;
- `u_c`: the relative error of the bf16 `1/sqrt(2)` constant, `1.07e-4` for odd `K` and 0 for even `K`.

The litmus checks the device against this bound. The worst observed is 0.28 of it at 4096 rows. The ratio stays flat
as rows grow (0.25 at 1 row), because the bound is a norm and not a per-entry tail. The litmus also reports an
empirical per-entry ratio, `rms(x)/64 + |y|/128`, which is not a contract. Its headroom shrinks with row count, from
2.19x at 1 row to 1.19x at 4096 rows.

The norm-wise bound cannot detect a single wrong entry on input without outliers. Over uniform inputs, one negated
Hadamard entry moves one output by `2 |x_r| / sqrt(n)`, which is below the bound (the fine control measures 0.25 to
0.30 of it). The per-entry empirical check is the detector for that case.

- `src/hadacore/hadamard_transform_cuda.cu`: the source, byte-identical to vLLM `5f121cffb499` (`src/UPSTREAM.toml`;
  BSD-3-Clause, Copyright 2024 Meta, in its header).
- `include/`: this project's build shims. They declare the torch stable-ABI names the file's host wrapper uses, so nvcc's
  device pass parses the file unedited. Only the device kernel reaches the cubin.
- `specs/<entry>.json`: one per entry. Each records vLLM's own launch configuration for that size from `run_fht`
  (chunks per warp, warps per block, blocks per SM, no masking), the block (`32 x warps`) and the dynamic shared memory
  (`chunks x warps x 512` bytes).
- `manifests/<entry>.manifest`: symbol, the pinned `code-sha256`, block, shared memory, arguments
  (`a`, `out`, `total_num_chunks`; grid `rows` for a whole-row block) and provenance.
- `toolchains.json`: nvcc 13.1 in the `nvidia/cuda` devel image pinned by digest. The builder reproduces each
  manifest's digest.
- `litmus/hadacore_litmus.cu`: the hardware litmus (CUDA driver API, this project's own). Its arms are:
  - agreement with an independent host evaluation of the exact transform in double, under the norm-wise bound above;
  - the read-only input, guard bytes past the output's extent, and two different poisons giving bitwise-equal
    results;
  - a coarse mutated-oracle control, and a fine one (the single entry `(1, argmax |x_r|)` negated), each of which
    must break the bound.

  Inputs are uniform in `[-4, 4)`, with or without every 977th entry scaled by 64. Without those outliers the fine
  control stays below the bound, so there it is reported as information. `litmus/h100-2026-12-24.log` holds the run:
  every arm passes at 1, 3, 64, 1024 and 4096 (`K = 11`) or 1, 3, 64, 512 and 2048 (`K = 12`) rows, with and without outliers. With
  outliers the fine control is at least 1.51 times the bound.

Entries (2). Both build to the same code object, `<entry>.cubin` with digest
`2af46e7f48f81f58c223b8ae6d28ffb868315a3fc85891c145fca0acd2d0b462`, which holds every hadacore instantiation of the
file:

- `hadacore_bf16_n2048`: `K = 11`, block 128, shared 4096 bytes (DeepSeek-V2-Lite and Qwen3.6's 2048 width);
- `hadacore_bf16_n4096`: `K = 12`, block 256, shared 8192 bytes (Llama 3 8B and Qwen3 8B's 4096 width).

Build through the kernel object builder (`tools/kbuild`, which runs nvcc in the pinned image with a fixed module
id and refuses any digest mismatch):

```
python3 -I tools/kbuild/cuda_rebuild.py OUT --kernels std/kernels/h100/kernels/sm90-hadamard
```
