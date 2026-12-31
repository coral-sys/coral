# FlashMLA dense decode kernels for H100 (sm_90a)

vLLM's FlashMLA, adopted unedited: the decode attention vLLM runs on H100 for DeepSeek-V2-Lite's MLA (multi-head latent
attention) with a bf16 cache. vLLM's `FlashMLAImpl.forward_mqa` calls `flash_mla_with_kvcache` on the decode runs of a
step. Each decode query is absorbed: 16 heads of 576 values (512 latent plus 64 rotary), attending over one shared
latent cache head of 576 values per position. The cache is paged at 64 positions per page, addressed by the block table
and `cache_seqlens` (the run's context plus new tokens). The output is 16 heads of 512 latent values, which vLLM then
up-projects. Prefill runs go to FlashAttention-3 instead (`sm90-fa3`).

Coral's DeepSeek-V2-Lite does not launch this attention: it takes FlashAttention-3 for decode steps too. `flashmla_sched_meta` and
`flashmla_decode_bf16_d576` have no contract. `flashmla_combine_bf16_s160` is served: it joins the parts of DeepSeek-V4-Flash's sparse attention
(`../sm90-v4-flashmla`; contracts in `h100-entries`, `window_attention.rs`, `chosen_attention.rs` and `drafter.rs`).

Source: vllm-project/FlashMLA at the commit vLLM v0.34.0 pins (`847ef308bb7a`, the `GIT_TAG` in vLLM's
`cmake/external_projects/flashmla.cmake`), which vLLM builds into `_flashmla_C`. The compiled files are, under
`csrc/cuda_kernels/legacy/`:

- `sm90/decode/dense/instantiations/bf16.cu`: the decode kernel (`splitkv_mla.cuh`);
- `smxx/decode/get_decoding_sched_meta/get_decoding_sched_meta.cu`: the tile scheduler that runs first;
- `smxx/decode/combine/combine.cu`: the split-KV combine that runs last.

Files:

- `src/flashmla/`, `src/cutlass/`: verbatim copies of exactly the files those three sources include (`nvcc -M` with
  vLLM's flags: 26 FlashMLA files, 13 of them FlashMLA's own `kerutils` headers, and 135 CUTLASS 4.3.5 headers from
  FlashMLA's `csrc/3rdparty/cutlass` submodule), plus each project's license (MIT and BSD-3-Clause).
  `src/UPSTREAM.toml` lists each file with its commit and SHA-256.
- `specs/<entry>.json`: one per entry, built as vLLM builds `_flashmla_C`: `sm_90a`, C++20, `-O3`, torch's nvcc flags
  (`--expt-relaxed-constexpr`), `-DENABLE_FP8`, `-DFLASH_MLA_IS_BUILD_ON_CUDA` (FlashMLA's CUDA branch of `params.h`)
  and `-DUSE_CUDA`. No fast math: vLLM passes `--use_fast_math` only to `_flashmla_extension_C`, the fp8 path. The
  `TORCH_*` defines vLLM also passes are read only by torch headers, which these sources do not include.
- `manifests/<entry>.manifest`: symbol, the pinned `code-sha256`, block, dynamic shared memory, arguments, provenance
  and the binary's own parameter sizes (`abi` lines).
- `sass/<entry>.sass`: each entry's special-function-unit operations and calls, counted from `cuobjdump -sass` of the
  pinned object by `coral-sass-listing` (generated, never edited; the process is the one
  [the FA3 set's README](../sm90-fa3/README.md) describes). No entry is built with fast math, so no special-function
  operation needs a citation.
- `toolchains.json`: nvcc 13.1.80 in the Ubuntu 22.04 `nvidia/cuda` devel image, pinned by digest (the image `sm90-fa3`
  uses).

Entries (3), from three code objects, in launch order:

| Entry | Kernel | Grid | Block | Dynamic shared bytes | By-value parameters |
| --- | --- | --- | --- | --- | --- |
| `flashmla_sched_meta` | `get_mla_metadata_kernel` | 1 | 32 | 4 x (5b + 1), declared 20484 (b <= 1024) | `GetDecodeSchedMetaParams` (80 B) |
| `flashmla_decode_bf16_d576` | `flash_fwd_splitkv_mla_kernel<Traits<bf16, 576>, TmaParams<...>>` | (ceil(16 s_q / 64), 1, P) | 256 | 230816 | `DenseAttnDecodeParams` (240 B), `TmaParams` (1152 B, 128-byte aligned) |
| `flashmla_combine_bf16_s160` | `flash_fwd_mla_combine_kernel<bf16, 512, 8, 160, 256>` | (b s_q, 1, 2) | 256 | 0 (static only) | `CombineParams` (136 B) |

`b` is the number of decode runs, `s_q` the query tokens per run (1 here) and `P` the number of SM partitions,
`num_sm_parts = max(SMs / h_k / ceil(16 s_q / 64), 1)`: 132 on the 132-SM H100. The combine's `MAX_SPLITS` is
FlashMLA's switch of `P` (`MLA_NUM_SPLITS_SWITCH`: 129 to 160 partitions take 160), so this entry serves exactly the
132-SM part; a 114-SM H100 PCIe would need the 128 entry. The decode and combine kernels are launched with
programmatic dependent launch (each waits on its predecessor with `cudaGridDependencySynchronize` before reading global
memory).

## How a step runs

1. The scheduler splits the step's work, `sum(ceil(seqlen_k / 64) + 5)` blocks of 64 positions, evenly over the `P`
   partitions. It writes `tile_scheduler_metadata` `[P][8]` i32 (per partition: first and last run, first and end
   block, first split index, whether the first and last runs are split) and `num_splits` `[b + 1]` i32, the cumulative
   split counts. It reads only `seqlens_k`. vLLM runs it once per step, in the first MLA layer, and the other layers
   reuse its output.
2. The decode kernel: CTA `(m, 0, p)` runs partition `p`. A run that the partition holds whole is written to the
   output `o` `[b][16 s_q][512]` bf16 and `lse` `[b][16 s_q]` f32 directly; a run split across partitions writes its
   part to `o_accum` `[b + P][16 s_q][512]` f32 and `lse_accum` `[b + P][16 s_q]` f32, at split row
   `num_splits[run] + split`. It reads q, the cache pages the block table names for positions below `seqlens_k`, the
   block table and the metadata.
3. The combine kernel: CTA `(run, 0, head block)` merges a split run's partial results into `o` and `lse`; a run with
   one split returns at once.

Work buffers (vLLM allocates them per call): the metadata
`[P][8]` and `[b + 1]` i32, `lse` `[b][16]` f32, `lse_accum` `[b + P][16]` f32 and `o_accum` `[b + P][16][512]` f32
(32 KiB per row).

## By-value parameter layouts

The three structs are FlashMLA's (`csrc/params.h`), the offsets as the pinned compiler lays them out (a host probe of
the same headers; the build checks each total size against the object's `abi` lines). `stream` is the host's
`cudaStream_t`: no device instruction reads it, so a launch may pass 0. Padding is read by nothing.

`DenseAttnDecodeParams` (240 bytes; strides are i64 element counts):

| Offset | Field | Kind | vLLM's value (DeepSeek-V2-Lite TP1 decode) |
| --- | --- | --- | --- |
| 0 | `b` | i32 | decode runs |
| 4 | `s_q` | i32 | 1 |
| 8 | `q_seq_per_hk` | i32 | 16 s_q |
| 12 | `d`, 16 `d_v` | i32 | 576, 512 |
| 20 | `h_q`, 24 `h_k` | i32 | 16, 1 |
| 28 | `num_blocks` | i32 | cache pages |
| 32 | `q_head_per_hk` | i32 | 16 |
| 36 | `is_causal` | bool | false (FlashMLA sets it false when `s_q` is 1) |
| 40 | `scale_softmax`, 44 `scale_softmax_log2` | f32 | the softmax scale, and it times log2(e) |
| 48 | `q_ptr` | ptr, read | q, `[b][16 s_q][576]` bf16 |
| 56 | `k_ptr` | ptr, read | the latent cache, `[pages][64][576]` bf16 |
| 64 | `o_ptr` | ptr, written | o, `[b][16 s_q][512]` bf16 |
| 72 | `softmax_lse_ptr` | ptr, written | lse, `[b][16 s_q]` f32 |
| 80 to 144 | `{q,k,o}_batch_stride`, `{q,k,o}_row_stride`, `{q,k,o}_head_stride` | i64 | q 9216, 576, 9216; k 36864, 576, 576; o 8192, 512, 8192 |
| 152 | `block_table` | ptr, read | `[b][max_pages]` i32 |
| 160 | `block_table_batch_stride` | i64 | `max_pages` |
| 168 | `page_block_size` | i32 | 64 |
| 176 | `seqlens_k_ptr` | ptr, read | `[b]` i32, context plus new tokens |
| 184 | `tile_scheduler_metadata_ptr` | ptr, read | `[P][8]` i32 |
| 192 | `num_sm_parts` | i32 | P |
| 200 | `num_splits_ptr` | ptr, read | `[b + 1]` i32 |
| 208 | `total_num_splits` | i32 | b + P |
| 216 | `softmax_lseaccum_ptr` | ptr, written | `[b + P][16 s_q]` f32 |
| 224 | `oaccum_ptr` | ptr, written | `[b + P][16 s_q][512]` f32 |
| 232 | `stream` | host handle | unread |

`TmaParams` (1152 bytes, 128-byte aligned). The object places it at parameter offset 240 (its `abi` line), right
after `DenseAttnDecodeParams`: the parameter block starts at constant-bank offset 0x210, so 0x210 + 240 = 768 is
128-byte aligned. A launch must place it at that offset, not at 256.


| Offset | Field | Kind | Content |
| --- | --- | --- | --- |
| 0 | `shape_Q` | 4 x i32 | (16 s_q, 576, 1, b) |
| 128 | `tma_Q` descriptor | `CUtensorMap`, load | q |
| 384 | `shape_K` (its two runtime modes) | 2 x i32 | (1, pages) |
| 512 | `tma_K` descriptor | `CUtensorMap`, load | the latent cache |
| 768 | `shape_O` | 4 x i32 | (16 s_q, 512, 1, b) |
| 896 | `tma_O` descriptor | `CUtensorMap`, store | o |

Each descriptor is what `cute::make_tma_copy` encodes on the host (`cuTensorMapEncodeTiled`, recorded by the probe for
these shapes): bf16, rank 4, no interleave, 128-byte swizzle, L2 promotion 128 bytes, no out-of-bounds fill, element
strides 1.

| Descriptor | Dims (innermost first) | Byte strides | Box | Bytes it can reach from its base |
| --- | --- | --- | --- | --- |
| Q | 576, 16 s_q, 1, b | 1152, 18432, 18432 | 64, 64, 1, 1 | 18432 s_q b (all of q) |
| K | 576, 64, 1, pages | 1152, 1152, 73728 | 64, 64, 1, 1 | 73728 pages (all of the cache) |
| O | 512, 16 s_q, 1, b | 1024, 16384, 16384 | 64, 64, 1, 1 | 16384 s_q b (all of o) |

The Q and O boxes are 64 rows tall over 16 rows: the hardware fills the rows past the tensor with zeros on a load and
drops them on a store. CUTLASS 4.3.5 then edits the encoded bytes: when the driver reports version 13.1 or older and
the tensor is under 128 KiB, it clears bit 21 of the descriptor's second 64-bit word. An encoder that builds these
descriptors must apply the same rule.

`GetDecodeSchedMetaParams` (80 bytes): `b` 0, `s_q` 4, `block_size_topk` 8 (64), `fixed_overhead_num_blocks` 12 (5),
`num_sm_parts` 16, `topk` 20 (-1, dense), `extra_topk` 24 (-1), `topk_length` 32 and `extra_topk_length` 40 (null),
`seqlens_k_ptr` 48 (read), `tile_scheduler_metadata_ptr` 56 and `num_splits_ptr` 64 (written), `stream` 72.

`CombineParams` (136 bytes; strides are i32 element counts): `b` 0, `s_q` 4, `h_q` 8 (16), `d_v` 12 (512), `lse` 16
and `out` 24 (written), `stride_lse_b` 32, `stride_lse_s_q` 36, `stride_o_b` 40, `stride_o_s_q` 44, `stride_o_h_q` 48,
`lse_accum` 56 and `o_accum` 64 (read), `stride_lse_accum_split` 72, `stride_lse_accum_s_q` 76,
`stride_o_accum_split` 80, `stride_o_accum_s_q` 84, `stride_o_accum_h_q` 88, `tile_scheduler_metadata_ptr` 96 and
`num_splits_ptr` 104 (read), `num_sm_parts` 112, `attn_sink` 120 (null), `stream` 128.

## Differences from vLLM's call

- Decode runs only with one query token (`s_q` 1). vLLM's FlashMLA builder uses `reorder_batch_threshold` 128 with
  uniform query lengths, so a step whose leading runs all have the same query length k (up to 128) runs FlashMLA with
  `s_q` k. Those launches are not declared here.
- nvcc 13.1.80 here; vLLM v0.34.0's wheel is built with its own CUDA release, so the machine code can differ.

- `structs/<entry>.fields`: each entry's by-value struct fields (offset, kind, source path), generated by
  `cuda_rebuild.py --write` from the layout probe `probe/layout_probe.cu` (`probe/probe.json`): one line per field, the
  decode's three TMA descriptors included. `structs/<entry>.roles` (hand-written) gives each pointer and descriptor
  field its role and, for some reads, its extent; no tool reads it for these entries.
- Programmatic dependent launch: FlashMLA's host launches decode and combine programmatically. The specs' `pdl`
  field makes the manifest line: decode `pdl wait-first trigger-after-wait` (no global access before its dependency
  wait, its early trigger after it), combine `pdl wait-first-after params.num_splits_ptr` (it reads the split counts
  before its wait, which the scheduler kernel wrote two launches earlier). The GPU backend reads that second form as: no
  launch of this kernel may start early (`std/backends/gpu/src/files/facts.rs`). sched_meta has none. `pdl/<entry>.pdl` is each line's receipt, generated by `coral-sass-pdl --receipt` (a walk
  of every path through the pinned object's SASS; listed in `tools/pdl_wait_first_evidence.toml`).

Build through the kernel object builder (`tools/kbuild`, which runs nvcc in the pinned image with a fixed module id and
refuses any digest mismatch):

```
python3 -I tools/kbuild/cuda_rebuild.py OUT --kernels std/kernels/h100/kernels/sm90-flashmla
```
