# vLLM 0.34 MoE chain kernels for H100 (sm_90)

These are the CUDA kernels vLLM v0.34.0 runs around its Triton `fused_moe_kernel` for an unquantized MoE, here
Qwen3.6-35B-A3B BF16 and DeepSeek-V2-Lite. In order:
0. the router, `topk_softmax` (fused_topk; for DeepSeek-V2-Lite too, because its single expert group is degenerate);
1. `moe_align_block_size`: align, then sort (or one small-batch kernel when E <= 64 and P < 1024);
2. the up GEMM;
3. `silu_and_mul`;
4. the down GEMM;
5. `moe_sum`.

The GEMMs are the sm90 set's `q36_bf16_*` images.

| Entry | Kernel (vLLM v0.34.0) | Block | Shared |
| --- | --- | --- | --- |
| `vllm034_moe_align_i32` | `vllm::moe::moe_align_block_size_kernel<int32_t>` | 1024 (grid 2) | ceil(E / 32) * 128 B (1024 at E 256) |
| `vllm034_moe_align_i32_e288` | the same object with shared memory for up to 288 experts: Qwen3.6's 256 routed ones and the shared one | 1024 (grid 2) | 1152 |
| `vllm034_moe_sort_i32` | `vllm::moe::count_and_sort_expert_tokens_kernel<int32_t>` | 256 | 0 |
| `vllm034_moe_sum_bf16_k8` | `vllm::moe::moe_sum_vec_kernel<bf16, int32_t, 8, false>` | 256 | 0 |
| `vllm034_moe_sum_bf16_k9` | the same for 9 picks, vLLM's own `case 9`: Qwen3.6's 8 routed experts and the shared one | 256 | 0 |
| `vllm034_moe_sum_bf16_k8_pad` | the same with `PAD_AWARE` true (expert parallel) | 256 | 0 |
| `vllm034_silu_and_mul_bf16_v8` | `vllm::act_and_mul_kernel<bf16, bf16x2, silu, packed_silu, true, true, false, false>`, a dense MLP's activation (`mlp.act`: a dense MLP or the shared expert, one row a token) | 64 (d 512) | 0 |
| `vllm034_silu_and_mul_bf16_v8_b64` | the same object as the routed experts' activation stage (`moe.experts` stage `silu_mul`, one row per token and pick) at Qwen3.6's d 512 | 64 | 0 |
| `vllm034_silu_and_mul_clamp_bf16_v8_b64` | the same source with `HAS_CLAMP` true: the gate cut at a limit from above, the value on both sides (DeepSeek-V4-Flash's shared expert, a quarter of its width) | 64 | 0 |
| `vllm034_silu_and_mul_bf16_v8_b32` | the same object at d 256, half of an expert of Qwen3.6 on each of two GPUs | 32 | 0 |
| `vllm034_silu_and_mul_bf16_v8_b176` | the same object as the routed experts' activation stage at DeepSeek-V2-Lite's d 1408 | 176 | 0 |
| `vllm034_silu_and_mul_bf16_v8_b352` | the same object for DeepSeek-V2-Lite's shared experts, d 2816 | 352 | 0 |
| `vllm034_silu_and_mul_bf16_v8_b1024` | the same object for DeepSeek-V2-Lite's dense layer, d 10944: 8 values a thread, so a second pass takes the rest | 1024 | 0 |
| `vllm034_topk_softmax_bf16_e256` | `vllm::moe::topkGating<8, 256, 4, 16, 32, int32_t, bf16, SOFTMAX>` (Qwen3.6 router) | 32 x 4 | 0 |
| `vllm034_topk_softmax_bf16_e64` | `vllm::moe::topkGating<8, 64, 4, 16, 32, int32_t, bf16, SOFTMAX>` (DeepSeek-V2-Lite router on bf16 logits, as vLLM runs it) | 32 x 4 | 0 |
| `vllm034_topk_softmax_f32_e64` | `vllm::moe::topkGating<4, 64, 4, 16, 32, int32_t, float, SOFTMAX>` (DeepSeek-V2-Lite router on f32 logits, as its authors compute them; the same object) | 32 x 4 | 0 |
| `vllm034_moe_align_small_i32` | `vllm::moe::moe_align_block_size_small_batch_expert_kernel<int32_t, 256>` (E <= 64, P < 1024) | 320 at E 64 | 16900 at E 64 |
| `vllm034_moe_sum_bf16_k6`, `_k6_pad` | `moe_sum_vec_kernel<bf16, int32_t, 6, false/true>` (DeepSeek's top-6) | 256 | 0 |

Expert parallelism follows vLLM under `--enable-expert-parallel` with DP 1:
- The align and sort take `expert_map` and `has_expert_map` true. A pick routed to another rank maps to -1 and is
  dropped at alignment.
- The pad-aware sum skips those slots, and the ranks' outputs are combined by the TP all-reduce.
- One object serves both modes: the map is a launch operand.

The `vllm034_topk_softmax_*` kernels wait for a launch before them (`cudaGridDependencySynchronize`). We start none as a dependent launch:
assumption `pdl-wait-first` (`coral/trust/assumptions/pdl-wait-first.md`) says what is believed of the wait then.

These are borrowed vLLM kernels, so they have no error word. Padded rows past `total_tokens_post_pad` are never
touched past the routing table's size, so they never fault.

Files:
- `src/vllm/`: vLLM v0.34.0's `csrc/moe/moe_align_sum_kernels.cu`, `csrc/moe/topk_softmax_kernels.cu`,
  `csrc/activation_kernels.cu` and their include closure, plus vLLM's LICENSE.
- `src/torch/include/`: torch 2.14.0's own headers (the version vLLM v0.34.0 pins), the include closure of those
  files, plus PyTorch's LICENSE. They come from the PyPI wheel.
- `src/UPSTREAM.toml`: every vendored file, pinned. Nothing is shimmed: the sources compile against the real headers.
- `specs/<entry>.json`: the build recipes. They use vLLM's CUDA flags for its stable-ABI extensions (`-std=c++20 -O3
  -DNDEBUG --expt-relaxed-constexpr -DENABLE_FP8 -DTORCH_TARGET_VERSION=0x020B000000000000ULL -DUSE_CUDA`, plus the
  target's `TORCH_EXTENSION_NAME`) and target sm_90. There is no fast math, so no SASS listing is required.
- `manifests/<entry>.manifest`: written by `tools/kbuild/cuda_rebuild.py`.
- `decl/contracts.txt`: the set's catalog entries (boot reads each contract from the catalog).
- `vllm034_moe.family`: the topk_softmax builds' parameters for the clean kernel reader: each pointer's role, which
  pointers are null or optional, `renormalize` as a `bool` and `routed_scaling_factor` as an `f64` (the build lists it
  only as 8 bytes, which the reader would refuse as a by-value struct).

These replace the sm90-qwen `vllm_moe_align_e257_i32` / `vllm_moe_sort_e257_i32` pins (vLLM 0.33rc1 source) for
the Qwen3.6 BF16 program. The old entries go once no program pins them.

## Block-FP8 fused MoE (`q36_fp8_*`)

The 19 `q36_fp8_*` entries are vLLM 0.34's Triton `fused_moe_kernel` for Qwen3.6-35B-A3B FP8. They use block-FP8
W8A8 with 128 x 128 scales, and are built as vLLM 0.34 launches them on the H100:
- **Tiles:** `get_default_config` for block FP8, since no tuned H100 file exists for this shape. m16 n64 runs at
  stages 4 up to 4 tokens and stages 3 up to 8, m16 n128 at `GROUP_SIZE_M` 1 up to 16 and 32 up to 64, and m64 above
  that.
- **SWAP_AB** wherever vLLM sets it (`BLOCK_SIZE_M` < 64 and `BLOCK_SIZE_N` >= 64).
- **Weights through TMA** (`USE_TMA_B`): a host `TensorDescriptor` over `B`, with block `[1, BN, 128]`.
- **Block scales of the weights** (`b_scale_ptr`): all but the four aligned m16 n64 builds read f32, as vLLM launches them: a checkpoint's
  bf16 scales are widened when they are loaded, which is exact. Those four, which only a split of the experts over two GPUs would run, read bf16,
  as the checkpoint stores them. `q36_fp8_dn_m16_n64_k128_g1_w4_s3_swap_tma_sf32` is one of them with f32 scales, for one GPU. The type is a
  choice of the build's signature (`*fp32` or `*bf16` in the spec), no edit of the source: the kernel multiplies the f32 dot by the
  loaded scale, so both give the same bits (the H100 litmus checks this). The activation scales (`a_scale_ptr`) are f32 in all, as
  act8 writes them.
- **Routing:** the `_naive_` builds use vLLM's naive block assignment (one program per pick; the router's top-k ids
  are the expert ids), which vLLM runs when `M * top_k * 4 <= E` with no expert map. The others read the
  expert-sorted, block-padded table (`moe_align_block_size`).
- **Nine picks a row** (`_k9_`, gate and up): vLLM's own source with `top_k` 9 and no line changed, for a launch in which the shared
  expert is number 256 after the routed ones. That form is this project's: vLLM runs the shared expert's own products on a second stream
  (`runner/shared_experts.py`). The down product has no `top_k` of its own, so its builds serve both. From 8 rows on, nine picks a row go in the order by expert:
  three more `_k9_` builds, for up to 8, for 17 to 64 and for more than 64 rows, by the same tiles.

`tiles/q36_fp8_tp1.tiles` is vLLM's choice per row count on one GPU (256 experts). `tiles/q36_fp8_ep2.tiles` is the
two-GPU expert-parallel table (128 local experts): there an expert map disables the naive assignment, so the four
aligned m16 n64 builds serve 1 to 8 rows.

A manifest has a `param` line for each argument and a `family` block. Its problem dims are `P` (the picks, `num_valid_tokens`: tokens x top_k for gate/up,
one per pick for down), `EM` (the routing table's slots) and `E` (the experts). The `family tmap b_desc` line is the weights' tensor map, and
`family carry E in b_desc_shape_0 0` names the argument that holds its third size. `tools/kbuild` writes the manifest from the spec, and expands the descriptor parameter
(`tensordesc<...>`) into the `tmap` word plus 3 shape (i32) and 3 stride (i64) words. It renders the `tmap` line from
the spec's `tmaps` entry, checked against the compile's own `tensordesc_meta`. Each rebuild is bit-exact. `sass/`
holds the SASS listings: the builds use fast math (`ftz`), so the listing is required. The sources are sm90's
`src/vllm034_tree` (vLLM v0.34.0's `fused_moe.py`).

Declared by Rust contracts (listed in the set's `decl/contracts.txt`): the top-k routers and `vllm034_silu_and_mul_bf16_v8` in
`archive/pre-v11-cutover:coral/std/kernels/sm90/src/kernels/moe.rs`, the GEMM tiles by `archive/pre-v11-cutover:coral/std/kernels/sm90/src/fused_moe.rs`'s tile factory, the rest
in `archive/pre-v11-cutover:coral/std/kernels/sm90/src/moe_pipeline.rs`.
