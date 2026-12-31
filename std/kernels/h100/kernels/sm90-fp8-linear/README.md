# Block-FP8 linear kernels for H100 (sm_90a)

These are the kernels vLLM v0.34.0 runs on H100 for the dense linear layers of a block-FP8 checkpoint. A block-FP8
checkpoint stores E4M3 weights with one scale per 128 x 128 block: in bf16 in Qwen3.6-35B-A3B-FP8, in f32 in DeepSeek-V3 and V3.1. The
GEMMs read f32, so a loader widens bf16 scales first, which is exact. The kernels are adopted verbatim. The MoE experts are not here: Qwen3.6's run on vLLM's Triton `fused_moe`, DeepSeek-V4-Flash's on Humming (`sm90-humming`).

**Which kernel vLLM picks.** With default flags and the official image, vLLM picks
`FlashInferFp8DeepGEMMDynamicBlockScaledKernel`. It is the first entry of `_POSSIBLE_FP8_BLOCK_KERNELS[CUDA]` in
`vllm/model_executor/kernels/linear/__init__.py`. The image ships nvcc, flashinfer-python 0.7.3 and a vendored
DeepGEMM, and `VLLM_USE_DEEP_GEMM` and `VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER` both default to 1. The kernel switches on
the token count M (`input.shape[0] < 32` in `scaled_mm/flashinfer.py`,
`_dynamic_flashinfer_deepgemm_blockscale_gemm_impl`):

- M < 32: FlashInfer's `fp8_blockscale_gemm_sm90`. With a bf16 input it quantizes the activations
  (`scale_1x128_kernel`) and calls TensorRT-LLM's runner, whose `gemm_dispatch` runs TensorRT-LLM's DeepGEMM fork
  `fp8_gemm_kernel_swapAB` for `shape_m < 32`, JIT-compiled with nvcc (the `dgswab_*` entries).
- M >= 32: the activation quantizer below, then DeepGEMM's `fp8_gemm_nt`, which runs `sm90_fp8_gemm_1d2d_impl`.

## Contracts

**Activation quantizer** (`act8_mn_*`). This is vLLM's `per_token_group_quant_8bit_register_kernel` from
`csrc/quantization/w8a8/fp8/per_token_group_quant.cu`, the register path vLLM takes for a contiguous bf16 input with
group 128. For each token `t` and each group `g` of 128 consecutive elements:

- the scale is `s = max(1e-10, max |x|) / 448` in f32;
- in the `_ue8m0` entry, `s` is then rounded up to a power of two (UE8M0: bump the exponent when the mantissa is
  non-zero, then clear the mantissa);
- each code is `q = e4m3_rne(clamp(x * (1 / s), -448, 448))`;
- the codes are stored row-major, `[M, K]`;
- the scale goes to `scales[g * tma_m + t]` with `tma_m = round_up(M, 4)`. This is the MN-major, TMA-aligned layout
  DeepGEMM reads (TMA is Hopper's bulk tensor-copy unit; it needs 16-byte-aligned rows). The launch passes it as
  `scale_num_rows = K / 128` and `scale_stride = tma_m`.

The `act8_rm_*` entries store the scale row-major instead, at `scales[t * K / 128 + g]`; they are the same kernel with `IS_COLUMN_MAJOR` false, in the same object. The width K is a launch scalar (`num_groups = M * K / 128`, `scale_num_rows = K / 128`), so one entry serves every width.

Every step is an exact f32 operation or an exactly specified rounding, so the contract is exact: a function, not a
tolerance.

**GEMM** (`dg1d2d_*`). This is DeepGEMM's `sm90_fp8_gemm_1d2d_impl`. It computes
`D[t][n] = bf16(sum over K blocks kb of SFA[kb][t] * SFB[n / 128][kb] * sum_{k in kb} A[t][k] * B[n][k])`, where:

- `A` is `[M, K]` E4M3 and `B` is `[N, K]` E4M3, both row-major (K-major);
- `SFA` is the quantizer's MN-major scale layout and `SFB` is `[N / 128][K / 128]` f32;
- `D` is `[M, N]` bf16.

The grade is a relation (`rel`) with a derived bound,
`|D - ref| <= 2^-8 |ref| + 2^-6 S + 2^-133`, where `S = sum over kb of |SFA SFB| * sum |A B|`:

- `2^-8 |ref|` is the bf16 store rounding: half a unit in the last place of 8 significant bits, and `2^-133` below 2^-126, where bf16's
  steps stay that wide;
- `2^-6 S` covers tensor-core accumulation inside each 128-wide block: 127 additions, each losing at most 2^-13 of
  that block's term. That is a worst case under the roughly 14-bit FP8 WGMMA accumulation DeepSeek-V3 measured, which
  is why DeepGEMM moves the sum to f32 after every 128-wide block.

**swapAB GEMM** (`dgswab_*`). TensorRT-LLM's DeepGEMM fork `fp8_gemm_kernel_swapAB`, as FlashInfer 0.7.3 builds it:
the same term, grade and bound as the GEMM above. The weight is the kernel's A (tiles of 128 rows of N) and the
activations its B (tiles of `block_n` tokens), so a decode step's few tokens fill one tile. The weight scales are a
plain pointer, `[N / 128][K / 128]` f32; the activation scales are read through TMA in the quantizer's layout. Every
entry has 384 threads and a cluster attribute of 1. Its config comes from `deep_gemm::jit::get_best_gemm_config`
(swap_ab) over M = 1..31: `(12288, 2048)` and `(9216, 2048)` take block_n 16, 24 and 32 (M up to 16, 24 and 31), the
other shapes block_n 16.

M is a run-time argument. N, K, the tile shape and the SM count (132) are compiled in. The kernel is persistent: its
grid is 132 blocks. Entries with a `c2a` or `c2b` suffix need a launch with a cluster of 2 blocks (TMA multicast of the
A or B tile). A, B, D and SFA are read and written through four 128-byte TMA descriptors passed by value; the host
encodes them per launch, as `fp8_gemm_nt` does (`make_tma_a_desc`, `make_tma_b_desc`, `make_tma_cd_desc`,
`make_tma_sf_desc`). `SFB` is a plain pointer.

## Entries

The GEMM entries are generated: `tools/kbuild/deepgemm_sm90.py` reads `deepgemm.json`, the shapes and the M buckets.
For each shape and each power-of-two bucket from M = 32 to 8192, it runs DeepGEMM's sm90 config heuristic
(`csrc/jit_kernels/heuristics/sm90.hpp`, ported for this one GEMM type). Each distinct config becomes one entry. Its
spec lists the buckets the config serves.

Any instantiation is correct for any M. A caller rounds M up to a bucket and takes that bucket's config; this only
matters for speed between buckets. `litmus/vllm_parity.py`, run with `DG_PRINT_CONFIGS=1`, prints the config that
DeepGEMM itself picks, to compare with the port.

| Entry | Kernel | Block |
| --- | --- | --- |
| `act8_mn_bf16_e4m3_g128` | quantizer, scale as computed (what Coral runs for Qwen3.6: the checkpoint authors' dynamic quantization) | 256 |
| `act8_mn_bf16_e4m3_g128_ue8m0` | quantizer, UE8M0 scales (vLLM's default on H100, `VLLM_USE_DEEP_GEMM_E8M0=1`) | 256 |
| `act8_rm_bf16_e4m3_g128`, `.._ue8m0` | the same quantizer with row-major scales, `scales[t * K / 128 + g]` (`IS_COLUMN_MAJOR` false): the layout vLLM's fused-MoE quantizer writes for the Triton `fused_moe_kernel`; the same object | 256 |
| `dg1d2d_n12288_k2048_*` (6) | GEMM, Qwen3.6 TP1 gated delta net `in_proj_qkv` + `in_proj_z` | 256 or 384 |
| `dg1d2d_n9216_k2048_*` (7) | GEMM, Qwen3.6 TP1 attention `q_proj` (query and gate) + `k_proj` + `v_proj`; the MTP layer's | 256 or 384 |
| `dg1d2d_n2048_k4096_*` (8) | GEMM, Qwen3.6 TP1 gated delta net `out_proj` and attention `o_proj` | 256 or 384 |
| `dg1d2d_n1024_k2048_*` (8) | GEMM, Qwen3.6 shared expert `gate_proj` + `up_proj` | 256 or 384 |
| `dg1d2d_n2048_k512_*` (8) | GEMM, Qwen3.6 shared expert `down_proj` | 256 or 384 |

| `dg1d2d_n6144_k2048_*` (7) | GEMM, Qwen3.6 TP2 (per rank) gated delta net `in_proj_qkv` + `in_proj_z` | 256 or 384 |
| `dg1d2d_n4608_k2048_*` (8) | GEMM, Qwen3.6 TP2 (per rank) attention `q_proj` + `k_proj` + `v_proj` | 256 or 384 |
| `dg1d2d_n2048_k2048_*` (8) | GEMM, Qwen3.6 TP2 (per rank) gated delta net `out_proj` and attention `o_proj` | 256 or 384 |

| `dgswab_*` (14) | swapAB GEMM, M < 32, the 10 shapes above | 384 |

| `dg1d2d_n512_k2048_*` (7) | GEMM, Qwen3.6 EP2 (per rank) shared expert `gate_proj` + `up_proj` (each rank's half of the width) | 256 or 384 |
| `dg1d2d_n2048_k256_*` (8) | GEMM, Qwen3.6 EP2 (per rank) shared expert `down_proj` | 256 or 384 |

Under expert parallelism each rank holds half of the shared expert's width (vLLM's tensor-parallel shared expert), so
its gate/up and down products are the `n512_k2048` and `n2048_k256` shapes.

## Files

- `src/deepgemm/`, `src/cutlass/`, `src/vllm/`, `src/torch/`: verbatim copies of exactly the files the builds read
  (nvcc `-M`), each with its project's license. `src/UPSTREAM.toml` lists each file with its commit and SHA-256. They
  come from four projects:
  - DeepGEMM `82ca617e`, the commit vLLM v0.34.0 pins in `cmake/external_projects/deepgemm.cmake` (MIT);
  - CUTLASS v4.2.1 `f3fde583`, DeepGEMM's submodule, which vLLM installs next to DeepGEMM's headers (BSD-3-Clause);
  - vLLM v0.34.0, for the quantizer (Apache-2.0);
  - PyTorch v2.14.0's header-only types: `c10::BFloat16`, `c10::Float8_e4m3fn` and their dependencies, the types
    vLLM's dispatch instantiates the quantizer with (BSD-3-Clause).
- `src/flashinfer/nv_internal/`: FlashInfer v0.7.3's copy of TensorRT-LLM's DeepGEMM fork, the include tree the swapAB
  units are built with (Apache-2.0, with FlashInfer's `LICENSE` and `NOTICE`). The tree is not whole: `compiler.cuh`, `cudaDriverWrapper.h` and
  `fp8_blockscale_gemm_kernel.cuh` include headers it does not hold. No unit reads these three; they stay because the
  `dgswab_*` manifests record the tree's digest.
- `src/inst/`: one generated translation unit per GEMM shape and kind (the swapAB units in the text of
  `deep_gemm::jit::generateKernel`). It instantiates the shape's configs with the text of
  DeepGEMM's JIT template (`SM90FP8Gemm1D2DRuntime::compile_and_launch`).
- `include/`: this project's build shims for the quantizer's torch-facing host wrappers. They declare names only:
  `torch::stable::Tensor`, `DeviceGuard` and `get_current_cuda_stream`. They also hold PyTorch's generated
  `cmake_macros.h`, with the Linux wheel's values. `dispatch_utils.h` reduces vLLM's dispatch to its bf16 and OCP-E4M3
  case, so nvcc instantiates the kernels vLLM's dispatch reaches for that input. No shim reaches device code.
- `specs/<entry>.json`, `manifests/<entry>.manifest`: the build recipe, and the pinned `code-sha256` with the binary's
  `abi` lines. The GEMM specs use DeepGEMM's JIT nvcc flags: `-O3`, `--ptxas-options=--register-usage-level=10`,
  C++20, no fast math. The quantizer specs use vLLM's `_C_stable_libtorch` flags: C++20, `--expt-relaxed-constexpr`,
  `--expt-extended-lambda`, `-DENABLE_FP8`, `-DUSE_CUDA`, `TORCH_TARGET_VERSION` 2.11, `-DNDEBUG`, no fast math.
- `litmus/fp8_linear_litmus.cu`: the hardware litmus, a plain CUDA driver program with host oracles written from the
  contracts above. Its arms are:
  - oracle agreement: bitwise for the quantizer, under the bound for the GEMM;
  - inputs unchanged;
  - guard bytes past every extent unchanged;
  - two launches over different poison patterns, each agreeing with the oracle and equal bitwise to each other;
  - the quantizer's scale padding rows untouched;
  - NaN in SFA's padding rows never reaching D.

  Its controls must each be refused: groups of 64 or row-major scales (quantizer), and SFB read with 64-row blocks or
  SFA read row-major (GEMM).
- `litmus/vllm_parity.py`: compares the outputs that the litmus wrote down with vLLM 0.34.0's own launch of the same product, bit for bit.
- `toolchains.json`: nvcc 13.1.80 in the `nvidia/cuda` 22.04 devel image, pinned by digest (the FA3 set's).

There are no `sass/` listings. In the FA3 set they are evidence for the approximate instructions that fast math
compiles to. Neither build here uses fast math.

## Differences from vLLM's call

- **Scales.** By default, vLLM on H100 requantizes every block-FP8 weight at load to power-of-two block scales
  (`requant_weight_ue8m0_inplace`), and rounds each activation scale up to a power of two. For Qwen3.6 Coral runs the same GEMM
  kernel on the checkpoint's own scales, with the quantizer entry that keeps scales as computed. Requantizing the
  weights would change the model's weights. The `_ue8m0` quantizer entries are those that the server of DeepSeek-V4-Flash opens.
- **Scale layout.** Coral's quantizer writes TMA-aligned scales directly. vLLM's `per_token_group_quant_fp8` writes
  them column-major unaligned, so DeepGEMM's `get_mn_major_tma_aligned_tensor` adds a transpose copy whenever
  `M % 4 != 0`. The quantizer kernel is the same: the stride is a run-time argument.
- **Config choice.** M is rounded up to a power-of-two bucket. vLLM's JIT compiles the config for each exact M. For Qwen3.6, steps of 16 and
  of 24 rows run the build for 32, where vLLM still runs FlashInfer's kernel (`std/kernels/h100/src/places.rs`); the two were not compared there.
- **Compilation.** All configs of a shape are instantiated in one translation unit. DeepGEMM's JIT compiles one per
  object, with the image's own nvcc; here it is nvcc 13.1.80. The machine code can differ.
- **M < 32 quantizer.** FlashInfer quantizes the activations with TensorRT-LLM's `scale_1x128_kernel`. That kernel is not here: for a
  nonzero largest magnitude at or below about 1.3e-36 it gives a scale of 0 and NaN codes from finite inputs. Coral takes vLLM's own
  quantizer (`act8_mn_*`) at every M, whose floor of 1e-10 rules that out.
- **PDL.** vLLM launches both kernels with programmatic dependent launch, which lets a kernel start while the previous
  one finishes. That is a launch attribute, not a different kernel.

## Contracts in the tree and picks

- The contracts that call these entries are in `std/kernels/h100-products/src/contracts/products/`: `fp8_matmul.rs` (`dgswab_*`), `fp8_many_rows.rs`
  (`dg1d2d_*`), and in `std/kernels/h100-rows/src/contracts/rows/`:
  `quantize.rs` and `quantize_mx.rs` (`act8_mn_*`). `act8_rm_*` are launches of the experts' contracts (`std/kernels/h100-experts-fp8`).
  `std/kernels/h100/builds.txt` names the entries that have one. The server of Qwen3.6 on FP8 weights opens those of the shapes 12288 x 2048, 9216 x 2048 and
  2048 x 4096 that its catalog takes, and the two quantizers with the scale as computed (`engines/qwen36/h100-fp8-pins/kernels.txt`); that of
  DeepSeek-V4-Flash opens the two `_ue8m0` quantizers.
- The specs of the swapAB entries (`dgswab_*`) have a family block like the 1D2D ones: their words as runGemmSwapAB passes them,
  the four descriptors' maps as `make_2d_tma_*_desc_swapAB` encodes them, and `problem_input` (the by-value
  `NormalSchedulerInputSwapAB`), a struct of 16 bytes whose fields are `structs/<entry>.fields`, written by the layout
  probe (`probe/`, generated by `deepgemm_sm90.py`, built and run by `cuda_rebuild.py --write`); what the pointer in it is
  to (`int`, never read) is `structs/<entry>.elements`, from the second source there. The token count
  M is carried by `problem_input.shape_n`.
- `picks.txt` (generated): each entry with the token rows the heuristic picks it for, `<entry> <rows_lo> <rows_hi>`.
  The catalog of the FP8 checkpoint takes its builds by this rule; `std/kernels/h100/tests/by_vocab.rs` holds the catalog against the file.

## Measured

`litmus/fp8_linear_litmus.cu` ran on an H100 on 24 December 2026, on 93 of the 94
entries of that day, 113 runs.

- GEMMs, both kinds: 284 launches, none over the bound, worst 0.200 of it. The guards and the inputs were unchanged and a second launch gave
  the same bits.
- Quantizers: 168 launches, every code and scale equal to the reference, bit for bit.
- Controls: the reference that reads the weight scales in 64-row blocks was refused in all 284 GEMM launches. The one that
  reads the activation scales row by row was refused in all 274 launches of more than one row; in 21 of them, all under 32 rows, that
  reading says NaN at every output judged (the scales' padding), and the output was finite.

## Build

`tools/kbuild` runs nvcc in the pinned image with a fixed module id and refuses any digest mismatch:

```
python3 -I tools/kbuild/deepgemm_sm90.py std/kernels/h100/kernels/sm90-fp8-linear --check
python3 -I tools/kbuild/cuda_rebuild.py OUT --kernels std/kernels/h100/kernels/sm90-fp8-linear
```
