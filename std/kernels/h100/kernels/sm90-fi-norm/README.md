# FlashInfer norm kernels for H100 (sm_90a)

The two RMS-norm kernels vLLM 0.34 runs for every Qwen3.6 norm, adopted from FlashInfer 0.7.3 (the version vLLM
v0.34.0 pins). They serve both Qwen3.6 deployments, BF16 and FP8.

On CUDA, vLLM loads Qwen3.5/3.6 from `vllm/models/qwen3_5/nvidia/model.py`. Its `Qwen3_5RMSNorm` calls FlashInfer's
`gemma_rmsnorm` (no residual) and `gemma_fused_add_rmsnorm` (residual add, then norm, in place). The norm scales by
`1 + w`, the Gemma form, in f32. vLLM's own C++ `rms_norm` does not serve this model: it needs the weight in the
activation's dtype, and the Gemma form passes an f32 `1 + w`. For a block-FP8 checkpoint vLLM fuses no quantization
into the norm; the linear's `per_token_group_quant` runs after it.

| Entry | Kernel | Block | Shared bytes |
| --- | --- | --- | --- |
| `fi_rmsnorm_bf16_v8` | `flashinfer::norm::RMSNormKernel<8, bf16>` | 32 x 8 | 32 |
| `fi_fused_add_rmsnorm_bf16_v8` | `flashinfer::norm::FusedAddRMSNormKernel<8, bf16>` | 32 x 8 | 8224 |
| `fi_fused_add_rmsnorm_bf16_v8_d4096` | the same object at width 4096 | 32 x 8 | 16416 |

- `weight_bias` is a launch word: 1.0 gives the Gemma form, 0.0 the plain form (`rmsnorm`, `fused_add_rmsnorm`).
- Launch them as FlashInfer's launchers do: grid = rows, block = (32, min(1024, d / 8) / 32), and
  (fused form) dynamic shared memory of (ceil(warps / 4) * 4 + d) * 4 bytes.
  Both kernels take any 1 to 32 warps and loop until the row is done, so the manifests' block of 32 x 8 is right at every width (the
  launchers take 32 x 16 at width 4096, which is no faster from 2,048 rows on). **The shared memory goes with the launch:**
  - plain form: `warps * 4` bytes. The manifest's 32 serve 32 x 8 at every width; 32 x 16 with 32 bytes would write past them;
  - fused form: the whole row stands there too, so there is one entry a width: 8,224 bytes hold **width 2048 only**, 16,416 hold
    4096. With 8,224 at width 4096 it writes 8 KiB past them. The row is stored 8 values at a time, so the formula is exact only at a width
    that is a multiple of 8; both widths are.
  All measurements below ran with 32 x 8 and the bytes of these formulas.
  **A run need not show a mistake here.** On an H100 the fused form at width 4096 with 8,224 bytes stopped with an illegal address (3 of 3
  runs). The plain form at 32 x 16 with 32 bytes, half of what it needs, gave right values and no error (3 of 3).
- Contract sentences and preconditions: the catalog contracts (below). H100 litmus: kernel-litmus case `fi_norm`.

What vLLM actually runs on H100: with nvidia-cutlass-dsl installed (vLLM's image has it), FlashInfer 0.7.3 on sm90
dispatches both calls to its CuTe DSL norms (`norm/__init__.py`, `_use_cuda_norm`), and vLLM's nsys trace shows
them. The two `fi_cute_*` entries are those kernels, built verbatim from the same wheel by `tools/kbuild`'s CuTe-DSL
path: the build runs FlashInfer's own wrapper with the arguments vLLM's call passes, on CPU stand-in tensors, and keeps
the cubin the DSL compiles. The `fi_*_v8` CUDA entries are FlashInfer's documented fallback for the same ops; they stay
until their bindings move to the CuTe entries.

| Entry | Kernel | Grid | Block | Dynamic shared bytes |
| --- | --- | --- | --- | --- |
| `fi_cute_fused_add_rmsnorm_wb1_bf16_h2048` | `FusedAddRMSNormKernel` (bf16, H 2048, `weight_bias` 1.0) | ceil(rows / 4) | 128 | 32784 |
| `fi_cute_rmsnorm_wb1_bf16_h2048` | `RMSNormKernel` (bf16, H 2048, `weight_bias` 1.0) | ceil(rows / 4) | 128 | 16400 |

- Parameters: each tensor is a by-value CuTe tensor struct (a pointer, then the dynamic row count) of which the
  object reads only the pointer; `structs/<entry>.fields` (generated) names that field, and the row count as a `pad`, 8 bytes that the kernel never reads;
  `structs/<entry>.roles` gives the pointer's role. Then the row count `M` (i64) and `eps` (f32). The weight is the raw bf16 checkpoint weight: the kernel adds
  `weight_bias` 1.0, compiled in.
- The fused entry is in place: `residual := bf16(x + residual)`, `x := norm(x + residual)`. The plain entry writes a
  separate output.
- Compiled for dense rows of exactly 2048 elements. The kernels open with `griddepcontrol.wait`, since vLLM starts them as dependent
  launches. We do not: assumption `pdl-wait-first` (`coral/trust/assumptions/pdl-wait-first.md`) says what is believed of the wait then.

**Small values (`fi_*_v8`).** FlashInfer builds its norms with `-use_fast_math`, and f32 arithmetic then counts a value below 2^-126 as
0, read or stored. The two `fi_*_v8` entries are built without that flag, a second deviation:

- Values below 2^-126 are read, computed and stored like any other. A clause of these entries needs no exception for them.
- **`eps` must be at least 2^-126.** The source takes the root with `rsqrt.approx.ftz.f32` by hand (`math.cuh:239`), flag or no flag:
  where a row's mean square plus `eps` is below 2^-126, every result of the row is infinite and the error word stays 0. The served
  `eps` is 1e-6. A plan of ours cannot go below: it states `eps` as a quotient of two u64 numbers of at least 1, so 2^-64 or more.

Measured on an H100 on 24 December 2026, on this object (checks, not receipts):

| Check | This object | The object with the flag |
| --- | --- | --- |
| Inputs, weights or sums below 2^-126 | right, plain and fused, worst 0.31 of the bound | 0 where the exact result is not |
| `eps` 0 or 2^-130, mean square 2^-132 | infinite | infinite |
| `eps` 2^-126, 2^-120 or 1e-5, same row | right | right |
| GPU time, widths 2,048 and 4,096, 1 to 8,192 rows | 0.3 % less to 0.75 % more | differs from itself by up to 1.8 % |

The bound there is one bf16 unit in the last place plus 2^-8 of the row's largest result. A norm with one value in 256 2 % too large was
refused in 6 of 6 runs, one that writes a value past each row in 6 of 6. The `fi_cute_*` objects do not flush either, and
they need the same `eps`: with a mean square plus `eps` below 2^-126 they gave infinities in 2,048 of 2,048 results, plain and fused.

Files:

- `src/flashinfer/`: the vendored files, never edited. They are the include closure of
  `include/flashinfer/norm.cuh`, plus the license, and under `flashinfer/` the Python modules the CuTe entries
  compile (`norm/kernels/rmsnorm.py`, `norm/kernels/fused_add_rmsnorm.py`, `norm/utils.py`, `cute_dsl/utils.py`,
  `cute_dsl/availability.py`). Each file is pinned in `src/UPSTREAM.toml`.
- `shim/flashinfer/`: this project's empty package inits, so those modules import without FlashInfer's own package
  inits (which load every other kernel family).
- `src/fi_norm_nf.cu`: this project's own copies of FlashInfer's `RMSNormKernel` and `FusedAddRMSNormKernel` (as
  `RMSNormKernelNf` and `FusedAddRMSNormKernelNf`, the helpers from the verbatim header) and their two explicit
  instantiations, at the arguments FlashInfer's launcher picks for bf16 at a width divisible by 8.

The two `fi_*_v8` entries are own copies: each takes the step's sticky error word after its last tensor and ORs
`ERR_NONFINITE_NORM` (`coral_runtime::kernels::errflag`, 16) into it for a row whose f32 sum of squares is not finite
(a NaN or infinity in the row, or an f32 overflow), a named deviation from FlashInfer's kernels, which turn an
infinite element into a finite row (`x * rsqrt(inf) = 0`). Every other line is FlashInfer's. The `fi_cute_*` entries
are still FlashInfer's verbatim kernels.
- `specs/<entry>.json`: the build recipes. The `fi_*_v8` recipes are FlashInfer's JIT flags for its norm module (`-std=c++17
  -O3 -DNDEBUG`, the `FLASHINFER_ENABLE_*` and `ENABLE_*` defines) without its `-use_fast_math` (above), and target sm_90a, as its
  JIT builds for SM 9.x.
- `manifests/<entry>.manifest`: written by `tools/kbuild/cuda_rebuild.py`.
- `structs/<entry>.fields`, `.roles`: the CuTe entries' tensor structs (generated) and pointer roles (hand-written).
- `toolchains.json`: nvcc 13.1.80 in the pinned `nvidia/cuda` image, the same pin as sm90-qwen; the CuTe DSL 4.8.0
  wheels vLLM v0.34.0 installs.

Declared by Rust contracts in `archive/pre-v11-cutover:coral/std/kernels/sm90/src/kernels/norm.rs`: `fi_fused_add_rmsnorm_bf16_v8`,
`fi_rmsnorm_bf16_v8`, `fi_cute_fused_add_rmsnorm_wb1_bf16_h2048` and `fi_cute_rmsnorm_wb1_bf16_h2048`.
