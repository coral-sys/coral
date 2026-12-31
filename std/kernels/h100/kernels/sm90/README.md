# vLLM 0.33.0 and 0.34.0 Triton kernels for H100 (sm_90)

Triton kernels adopted verbatim from vLLM 0.33.0 and, for the `q36_bf16_*` and `dsv2_bf16_*` entries among others, from 0.34.0, and built
for sm_90. The contracts that call entries of this set are in `std/kernels/h100-experts/src/contracts/rows/`; `std/kernels/h100/builds.txt` names
the entries that have one, `q36_bf16_*` and `fmoe_ep_*` ones, and `std/devices/h100/kernels.txt` those that a server opens. The LoRA and Mamba-2
entries have no contract, and no server opens them.

- `src/vllm_tree/` (0.33.0) and `src/vllm034_tree/` (0.34.0): the vendored vLLM files, never edited, each pinned in `UPSTREAM.toml` (release, upstream path,
  SHA-256), plus this project's import shim (`_coral_shim.py` and one-line modules) that lets the Triton compiler
  import a verbatim module without torch or vLLM's host code.
- `specs/<entry>.json`: the build recipe of each entry: module, kernel, source SHA-256, warps, stages, Triton
  version (`toolchains.json`) and every parameter's constant or specialization (`*bf16:16`: a 16-byte aligned
  pointer; `i32:16`: an integer divisible by 16; `one`: the value 1; a literal: a compile-time constant).
- `manifests/<entry>.manifest`: written by the build (symbol, `code-sha256`, block, shared memory, arguments).
- `litmus/`: the LoRA entries' host oracle (`lora_oracle.py`) and H100 litmus (`lora_litmus.py`); the Mamba-2
  captures of vLLM's own JIT builds (`mamba2_capture.py`, `h100-capture-2026-12-12.log` decode,
  `h100-capture-prefill-2026-12-12.log` prefill).

## Entries

- 16 `fmoe_ep_*`, 2 `dsv2_bf16_*`, 4 `q36_fp8_*` and 19 `triton_fp8_block_fused_moe_*`: vLLM's `fused_moe_kernel`
  (DeepSeek-V2-Lite bf16 MoE: the `fmoe_ep_*` tiles, ten of them DeepSeek's prefill ladder, and the two decode tiles
  `dsv2_bf16_*`; Qwen3.6 FP8 block-quantized MoE: the `q36_fp8_*` decode pair (m16, SWAP_AB) and prefill pair (m64)
  and the older `triton_fp8_block_fused_moe_*`
  tiles), built, with manifests.
- 60 `q36_bf16_*`: vLLM 0.34's `fused_moe_kernel` for Qwen3.6-35B-A3B BF16 (FUSED_MOE_BF16: no SWAP_AB, TMA or tensor
  descriptors, as vLLM runs BF16), one up and one dn image per tile of vLLM's tuned H100 configs
  `configs/E=256,N=512` (one GPU) and `E=128,N=512` (two GPUs, 128 local experts each), vendored in
  `src/vllm034_tree`. The same image serves both deployments where their tiles agree (N, K and the strides are the
  same; E is only a stride). `tiles/q36_bf16_{tp1,ep2}.tiles` are the two tile tables, for a reader (no program reads them): vLLM's pick,
  the key nearest the token count, ties to the smaller key. The 6 `q36_bf16_*_naive_*` images are the tiles vLLM runs
  with the naive block assignment (no `moe_align_block_size`) at up to 8 tokens on one GPU.
  The 3 `q36_bf16_up_naive_k9_*` are the up images with 9 picks a row in place of 8, for Qwen3.6's shared expert as number
  256, the 257th of one product: a pick's row is its number over `top_k`, so that is compiled in, and the experts are an argument.
  The 7 `q36_bf16_up_k9_*` are the same for vLLM's order by expert, at its tiles for 7 to 12, 13 to 20, 29 to 40, 57 to 80, 385 to 768, 1,793 to 2,560 and 3,585 to 8,192 rows.
  `fused_moe_bf16.family` says what each parameter of the BF16 entries means; `tools/contract-scaffold` reads it.
- 12 `lora_*`: vLLM's punica multi-LoRA kernels (`vllm/lora/ops/triton_ops`), built, with manifests (below).
- 16 `mamba2_*`: vLLM's Mamba-2 decode (5), gated norm (1) and prefill (10) kernels
  (`vllm/model_executor/layers/mamba/ops`), built, with manifests (below).

## The Mamba-2 decode entries

vLLM's Mamba2 mixer decodes one token per request with `causal_conv1d_update` (the causal convolution over the xBC
slice of the input projection, bias and SiLU, updating the request's window) and `selective_state_update` (the SSD
recurrence `S = exp(dt A) S + dt x B^T`, `y = S C + D x`, updating the request's state), then the gated RMS norm and
the output projection. The entries are those two kernels at every specialization vLLM's own JIT built while serving
mamba2-130m (bf16, one H100, CUDA graphs on; `litmus/mamba2_capture.py`):

| Entry | Kernel | Selected when |
| --- | --- | --- |
| `mamba2_ssu_bf16_hd64_ds128_m{4,8,16}_w{1,2,4}` (4 entries) | `_selective_scan_update_kernel` | vLLM's config for the batch size (BLOCK_SIZE_M, warps) |
| `mamba2_conv1d_update_bf16_c1792_k4` | `_causal_conv1d_update_kernel` | every batch size |
| `mamba2_gated_rmsnorm_bf16_g1536_b2048_w8` | `_layer_norm_fwd_1pass_kernel` (`rms_norm_gated`) | every batch size |

Every spec compiles to the same cubin bytes as vLLM's JIT when compiled at vLLM's own source path with line info
(the capture's digests). The pinned objects are built with line info off by `tools/kbuild/cuda_rebuild.py` and rebuild
to the same bytes on two hosts. The conv kernel declares the channel count, state length and every stride
`tl.constexpr`, so its object bakes mamba2-130m's projection row (3352) and vLLM's packed cache line (3 x 1792 window
elements, then the 24 x 64 x 128 SSD state). The gated norm entry adopts vLLM's eager-path Triton kernel: vLLM's default path runs
the norm through Inductor, and the two measure within 0.6% end to end in vLLM (`litmus/h100-norm-bench-2026-12-12.log`);
its spec is vLLM's JIT build of the eager call (`litmus/mamba2_norm_capture.py`, `h100-capture-norm-2026-12-12.log`).

Prefill is `mamba_chunk_scan_combined_varlen` (five launches through four f32 intermediates: chunk_cumsum, bmm_chunk,
chunk_state, state_passing, chunk_scan) plus `causal_conv1d_fn`. The 10 prefill entries are the configs vLLM's
autotuner picked in the capture run (`litmus/h100-capture-prefill-2026-12-12.log`, TUNED lines: one per kernel and
key, so state_passing has four, by initial and final states, and chunk_scan two, by initial states), each compiling
to vLLM's JIT cubin.

Litmus: on 12 December 2026 the decode and gated norm entries ran on one H100 against a CPU oracle, by a program that is not in this tree:
at 1, 8 and 64 requests, and with an empty slot, every output held and each planted control was refused
(`litmus/h100-mamba2-decode-2026-12-12.log`). The prefill entries were not run so.

## The punica LoRA entries

vLLM serves a projection with LoRA adapters in three launches: the base GEMM `y = x W^T`, then the shrink
(`_lora_shrink_kernel`: `buffer[s, t] += scaling * x[t] A_i^T`, f32) and the expand (`_lora_expand_kernel`:
`y[t, slice s] += bf16(buffer[s, t] B_i^T)`), where `i` is token `t`'s adapter slot and `-1` means the base model.
Together they compute the adapted projection. The entries cover the launches
vLLM makes for bf16 Llama-3.1-8B and Llama-3.2-1B with adapter rank 16 or 64 and 4 to 8 resident adapters:

| Entry | Projection | Selected when |
| --- | --- | --- |
| `lora_shrink_bf16_s{1,2,3}_m32_n16_k256_sk64_g8_w4_s2` | 1 slice (o, down), 2 (gate_up), 3 (qkv) | tokens < 128 |
| `lora_shrink_bf16_s{1,2,3}_m32_n16_k32_sk8_g8_w4_s2` | same | tokens >= 128 |
| `lora_expand_bf16_s1_m64_n128_k32_w4_s1_{oddk,evenk}` | o, down | rank 16 (odd K), rank 64 (even K) |
| `lora_expand_bf16_s2_m64_n64_k32_w4_s1_{oddk,evenk}` | gate_up (equal slice widths) | same |
| `lora_expand_bf16_s3v_m64_n64_k32_w4_s1_{oddk,evenk}` | qkv (unequal widths: stride tables) | same |

Each spec's constants are vLLM's default kernel config at those shapes (`get_lora_op_configs`, no tuned config
folder). The litmus checks that each spec compiles to the same specialization and the same cubin bytes as vLLM's own
JIT at the same launch values. Model widths, rank and token count are runtime arguments, so one entry serves both
models and both ranks; each spec's specializations state the divisibility its entry was compiled for.

Deviation from the reference, by design: vLLM's JIT also compiles a variant for 1 token and one for token counts
divisible by 16 (Triton specializes integer arguments equal to 1 or divisible by 16). Each entry here is the general
variant, which serves every token count; the token count only enters the grid index arithmetic.

In the runs of 12 December 2026 every arm of the litmus passed for all 12 entries (`litmus/h100-2026-12-12*.log`). `litmus/lora_litmus.py` holds
an entry's numbers to the precision bound of its contract; these entries have none, so its oracle-agreement arms fail today.

Objects: `tools/kbuild/cuda_rebuild.py OUT --kernels std/kernels/h100/kernels/sm90 --triton 3.8.0=<venv python>`
rebuilds all 12 bit for bit. Shrink entries for 2 and 3 slices compile to the same bytes (the slice count only
selects the single-slice branch). With `--objects OUT` and `TRITON_DISABLE_LINE_INFO=1` the litmus checks that each
entry's launches ran exactly the pinned object's bytes.

Run the litmus on an H100, inside the vLLM 0.33.0 image, on one GPU:

```
docker run --rm --gpus "device=<GPU>" \
  -e TRITON_DISABLE_LINE_INFO=1 -v <this dir>:/w -v <OUT>:/objects -w /w/litmus <vllm-0.33.0 image> \
  python3 lora_litmus.py --specs ../specs --objects /objects
```
