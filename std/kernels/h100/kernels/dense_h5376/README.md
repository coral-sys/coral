# Dense layers of hidden 5376 on H100 (sm_90)

The sm_90 code objects for dense transformer layers of hidden size 5376 (Gemma 3 27B on one H100). No contract of the
H100 calls them and no server opens them: Gemma 3 is served on MI210s alone. The `.family` files say what each parameter
of each entry means; `tools/contract-scaffold` reads them (`src/declared.rs`), as it does those of every set.

- `specs/<entry>.json`: the build recipe of each adopted entry. Sources are named by path relative to this folder
  and pinned by SHA-256; the source stays where it is vendored (`../../../mi210/kernels/gfx90a/src/vllm_tree`), never
  copied.
- `manifests/<entry>.manifest`: written by the build (`tools/kbuild/cuda_rebuild.py`), pinning each code object's
  `code-sha256`, block, dynamic shared memory, arguments, constants and provenance.
- `toolchains.json`: the Triton 3.8.0 wheel the Triton specs here build with (its NVIDIA backend bundles ptxas) and
  the nvcc image the CUDA specs build in.
- `*.family`: each entry's parameter meanings and launch geometry (`inductor_g3.family`, `norm_g3.family`,
  `attention.family`, `kv_cache.family`).

Adopted entries:

- `uattn_bf16_qh32_kvh16_d128_p16` (global layers) and `uattn_bf16_qh32_kvh16_d128_p16_w1024` (local layers, window
  1024): vLLM's Triton unified attention (`kernel_unified_attention`, verbatim) at 32 query heads over 16 KV heads,
  head size 128, page size 16, i32 page tables, the score scale as the runtime argument (`1 / sqrt(168)` here), on
  vLLM's 2D launch (BLOCK_M 16, BLOCK_Q 8, TILE_SIZE 32, 4 warps, 3 stages). vLLM runs this launch for prefill and
  for decode above the split-KV threshold (8 requests at 16 KV heads). The window-1024 entry's window is a property
  of the binary, so no launch argument can change it.
- The Inductor kernels vLLM v0.34.0's compiled graph launches for Gemma 3 27B on one H100 (the capture of the
  w4-vllm-ref ref8 run on the H100 host, 2026-12-14; each spec names its provenance), sources verbatim in `src/inductor/
  k_<sha8>.py` with the gfx90a Inductor import stub (`src/inductor/torch`, a link): `ind_3102b469` (layer 0's input
  norm), `ind_c619c090` (after attention: post-attention norm, residual add, pre-MLP norm), `ind_ba0b8127` and
  `ind_4e17ba2a` (after the MLP: post-MLP norm, residual add, next input norm; the last layer's with the final norm),
  `ind_fc97d1ab` (GELU-tanh and mul), and the q and k RMS norm with RoPE per layer kind: `ind_e3adb12a` and
  `ind_54c8f5c4` (local layers), `ind_79983842` and `ind_e9db3c99` (global layers) (`inductor_g3.family`).
- `ind_b7dc15ae_sm90`: the embedding scale with layer 0's input norm, the gfx90a Inductor kernel `ind_b7dc15ae` built
  for sm_90 (`norm_g3.family`). vLLM 0.34 on H100 scales the embedding by `bf16(sqrt(5376))` in eager code outside
  the compiled graph, so no kernel of the H100 capture applies it; this one does.
- `kv_write_flash_bf16_kvh16_d128_p16`: vLLM v0.34.0's `reshape_and_cache_flash` at 16 KV heads of 128, pages of 16
  (the bytes of sm90-vllm-cache's `vllm_kv_write_flash_bf16_b512`, under this deployment's geometry,
  `kv_cache.family`).
- `vua_decode_bf16_qh32_g2_d128_p16_s16`, `vua_reduce_bf16_qh32_g2_d128_s16` and `pfx_fwd_bf16_qh32_kvh16_d128_p16`
  (each with a `_w1024` window entry): vLLM 0.35's split-KV decode, its segment reduction and ROCM_ATTN's prefill
  kernel at 32 query heads over 16 KV heads (`attention.family`). vLLM on H100 runs Gemma 3's attention on
  FlashAttention-3 and not on these.
