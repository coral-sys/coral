# vLLM cache kernels for H100 (sm_90)

vLLM's KV-cache writes, the MLA context gather and the attention-state merge, adopted unedited:

- `reshape_and_cache_flash_kernel`, the kernel vLLM's `reshape_and_cache_flash` op launches. On H100, vLLM's
  `FlashAttentionImpl` calls it in every attention layer before FlashAttention-3 (sm90-fa3). It writes each new token's
  key and value rows into the paged KV cache.
- `concat_and_cache_mla_kernel`, the kernel vLLM's `concat_and_cache_mla` op launches. vLLM's `MLAAttention` calls it
  (`do_kv_cache_update`) in every DeepSeek-V2-Lite attention layer before the attention (FlashMLA for decode runs,
  sm90-flashmla; FlashAttention-3 for prefill). It writes each new token's latent cache entry.
- `gather_and_maybe_dequant_cache_page`, the kernel vLLM's `gather_and_maybe_dequant_cache` op launches, and
  `merge_attn_states_kernel` (`merge_attn_states`). vLLM's MLA prefill (`MLACommonImpl`, DeepSeek-V2-Lite) runs the
  new tokens' attention and the cached context's attention apart: the gather copies each prefill request's context
  latents out of the paged latent cache into one contiguous workspace, and the merge combines the two attention
  results by their log-sum-exps. No contract calls these two and no server opens them.

The KV writes:

- One thread block per token row: the grid is the length of `slot_mapping`, the padded token count. Row `t` reads
  `s = slot_mapping[t]` (int64). A negative `s` is a padded token and the block returns at once
  (`csrc/cache_kernels.cu`, `if (slot_idx < 0)`). Otherwise the block copies key row `t` (`num_heads * head_size`
  bf16 elements, row stride `key_stride`) into the K pool at page `s / block_size`, row `s % block_size`
  (`block_stride` and `page_stride` elements), and value row `t` into the V pool the same way.
- The MLA write is the same shape: one block per token row, a negative slot returns at once, and slot `s` names page
  `s / block_size`, entry `s % block_size` (`block_stride` and `entry_stride` elements). The block copies the row's
  `kv_lora_rank` latent values (`kv_c`, row stride `kv_c_stride`) to offset 0 of the entry and its `pe_dim` rotary key
  values (`k_pe`, row stride `k_pe_stride`) to offset `kv_lora_rank`. DeepSeek-V2-Lite: 512 plus 64 bf16 values per
  entry, pages of 64 entries. `scale` is read by no instruction (`kAuto`).
- Layout: vLLM's NHD pools `[pages, block_size, num_heads, head_size]` (`head_stride == head_size`), bf16 in and out,
  no scales (`kAuto`: `k_scale` and `v_scale` are read by no instruction on this path).
- Source: vLLM v0.34.0 (`62d4bc3c7e33`), `csrc/cache_kernels.cu` and exactly the files it includes (`nvcc -M` with
  vLLM's flags: 16 vLLM files and 51 PyTorch 2.14.0 headers), each in `src/UPSTREAM.toml` with its SHA-256. vLLM
  v0.34.0 builds against torch 2.14.0. The PyTorch headers are copied from the published wheel, because four of them
  are generated at torch's build. Apache-2.0 (vLLM) and BSD-3-Clause (PyTorch), each project's license copied.
- Build: as vLLM builds its `_C` extension. That is `sm_90`, C++20, `-O3`, torch's nvcc flags
  (`--expt-relaxed-constexpr`; CUDA 12 and later drops torch's `-D__CUDA_NO_HALF*` defines), `-DENABLE_FP8`, and
  `-DUSE_CUDA`, the define torch's CMake package gives a CUDA consumer. No fast math. The host functions compile
  against the vendored headers; only device code reaches the cubin. The object holds all 18 instantiations vLLM's
  dtype dispatch makes of the two flash kernels.

The MLA context gather and merge:

- Gather: request `r`'s context positions `t < cu_seq_lens[r + 1] - cu_seq_lens[r]` go to workspace row
  `cu_seq_lens[r] + t`, read from page `block_table[r][t / 64]`, row `t % 64`; 576 bf16 elements per entry
  (`kv_lora_rank` 512 + `qk_rope_head_dim` 64). One block per page task: the grid is vLLM's
  `ceil(num_tokens / 64) + 2 * num_reqs`, 256 threads. `kAuto`: a copy, no scale read (`scale` null); one chunk
  (`seq_starts` null). vLLM's `token_to_seq` argument is ignored by its host function and never reaches the kernel.
- Merge: per token and head, `(P e^(p - m) + S e^(s - m)) / (e^(p - m) + e^(s - m))` over the prefix (context) and
  suffix (new tokens) states and their lses `p`, `s`, `m = max(p, s)`; an empty prefix (lse -inf) gives the suffix.
  bf16 states, f32 lses `[heads][tokens]`, 128 threads per block, one thread per 8 elements. No merged lse and no FP8
  output (`output_lse`, `output_scale` null), as vLLM's final merge.
- Source: `csrc/cache_kernels.cu` (above) and `csrc/attention/merge_attn_states.cu` with the two more vLLM headers it
  includes (`quantization/w8a8/fp8/common.cuh`, `quantization/utils.cuh`; `nvcc -M`). vLLM builds both in its
  `_C_stable_libtorch` extension, also with `-DTORCH_TARGET_VERSION=0x020B000000000000ULL`; that define selects only
  host headers, and builds with and without it give byte-identical cubins, so these entries use the KV write's flags.

Entries (5), two code objects:

| Entry | Kernel | Block | Fits |
| --- | --- | --- | --- |
| `vllm_kv_write_flash_bf16_b512` | `reshape_and_cache_flash_kernel<bf16, bf16, kAuto>` | 512 | Llama 3.1 8B on one GPU (8 KV heads of 128) and on each of two (4), Qwen3.6 on one GPU (2 of 256), Gemma 3 27B on one GPU (16 of 128; no contract) |
| `vllm_kv_write_flash_bf16_b256` | the same symbol | 256 | Qwen3.6 on each of two GPUs (1 KV head of 256) |
| `vllm_kv_write_mla_bf16_b512` | `concat_and_cache_mla_kernel<bf16, bf16, kAuto, false>` | 512 | DeepSeek-V2-Lite on one GPU (latent 512, rotary 64; no contract) |
| `vllm_kv_gather_mla_bf16_e576` | `gather_and_maybe_dequant_cache_page<bf16, bf16, kAuto, 576>` | 256 | DeepSeek-V2-Lite prefill with context |
| `vllm_attn_merge_bf16_t128` | `merge_attn_states_kernel<bf16, bf16, 128, false>` | 128 | DeepSeek-V2-Lite prefill with context (16 heads of 128) |

The flash write's block is vLLM's `min(num_heads * head_size, 512)`, so it depends on the deployment's head shape; its
two entries name one symbol of one object. The MLA write's block is vLLM's `min(kv_lora_rank, 512)`, and
`skip_scale` is false because vLLM sets it only for an fp8 cache. `sass/vllm_kv_write_mla_bf16_b512.sass` counts the
entry's special-function operations and calls (the 64-bit division subroutine), made by `coral-sass-listing`
as `sm90-fa3/README.md` describes. The flash and MLA writes and the gather name symbols of one object
(`cache_kernels.cu`); the merge is its own object.

The contract that calls the flash KV writes is `kv_write.rs` in `std/kernels/h100-attention/src/contracts/paged/`. The servers of
Llama 3.1 8B and Qwen3.6 on an H100 open `vllm_kv_write_flash_bf16_b512`. That of DeepSeek-V2-Lite stores by a launch of this project (`sm90-ds-mla`, `latent_in.cu`).

Build through the kernel object builder (`tools/kbuild`):

```
python3 -I tools/kbuild/cuda_rebuild.py OUT --kernels std/kernels/h100/kernels/sm90-vllm-cache
```
