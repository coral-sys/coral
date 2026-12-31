# FlashAttention-3 kernels for H100 (sm_90a)

vLLM's FlashAttention-3 (FA3) varlen forward, adopted unedited for four uses.

- DeepSeek-V2-Lite's MLA prefill: the attention vLLM runs on H100 in
  `FlashAttnPrefillBackend.run_prefill_new_tokens` (its non-absorbed path). Per sequence and head it computes
  `softmax(q k^T * scale) v`, with q and k of head dim 192 (128 no-position plus 64 rotary), v of head dim 128, 16
  heads and no grouped-query sharing. vLLM passes v as a strided view (row stride 4096, head stride 256): the v half of
  the `kv_b_proj` output.
- Qwen3.6's full-attention layers in one mixed ragged step: head dim 256, bf16, causal, a paged KV cache of 16-position
  pages, decode and prefill runs in one launch. This is the call vLLM's `FlashAttentionImpl.forward` makes on H100:
  `q` packed `[total_tokens, Hq, 256]`, the K and V pools `[pages, 16, Hkv, 256]`, `cu_seqlens_q` (vLLM's
  `query_start_loc`), `seqused_k` (`seq_lens`, context plus new tokens), `block_table` i32 `[runs, max_pages]`,
  `max_seqlen_q`, `max_seqlen_k`, the softmax scale and the scheduler metadata. Qwen3.6-35B-A3B has 16 query and 2 KV
  heads (8 and 1 per rank at TP2); FA3 reads the head counts at launch, so one kernel serves both.
- DeepSeek-V2-Lite's MLA decode: the attention vLLM runs on H100 with its `FLASH_ATTN_MLA` backend
  (`FlashAttnMLAImpl.forward_mqa`, `vllm/v1/attention/backends/mla/flashattn_mla.py`). It is the absorbed form: one
  KV head shared by the 16 query heads, `q = q_pe` `[T, 16, 64]` (the rotary query columns), `q_v = q_nope W_UK`
  `[T, 16, 512]` (the absorbed query), `k = k_pe` and `v = kv_c` as two views of one latent cache `[pages, 16, 576]`
  (columns 512..576 and 0..512), so the score is `q_pe . k_pe + q_v . kv_c` and the output is the latent
  `[T, 16, 512]`. The absorption (`q_nope W_UK`) and the value up-projection (`o W_UV`) run outside FA3 as `torch.bmm`.
  FA3's dispatch for head dim 64 and value dim 512 (`hopper/flash_api.cpp`, `run_mha_fwd`) takes the
  `hdim64_512` instantiation; a decode step has 16 packed query rows per KV head, at most `kBlockM` 64, so FA3 reads
  the pages without TMA (`get_pagedkv_tma`), and vLLM passes `num_splits = 32` under full CUDA graphs, so the split
  kernel runs with PackGQA on. The split-KV combine is the same `fa3_combine_bf16_k128_s32` (512 is a multiple of 128).
  With up to 32 rows, a token of each request, our contract takes vLLM's kernel for such a step, the one that is not causal, told 32 splits and joined
  by the combine (`latent_split`); with 256 rows and more a request may have several rows or none, so it takes the causal one, told as many splits
  as one gigabyte holds: 32 up to 1,024 rows, 16 at 2,048, 8 at 4,096 (`latent_rows_long`).
- Llama 3.1 8B's attention: head dim 128, 32 query and 8 KV heads, bf16, causal, the same paged call as Qwen3.6's. FA3 keeps causal on in a
  decode step too: at this head dim it does so whenever the KV is paged (`hopper/flash_api.cpp`). The steps of one row and of 8 and 32 runs with a row each take the split
  `_m64` build and the combine (`fa3_split`), as vLLM's captured steps do; larger ones take `causal_m64` (`fa3`).

Source: vllm-project/flash-attention at the commit vLLM v0.34.0 pins (the `GIT_TAG` in vLLM's
`cmake/external_projects/vllm_flash_attn.cmake`), which vLLM builds into `_vllm_fa3_C`. The compiled files are
`hopper/instantiations/flash_fwd_hdim192_128_bf16_sm90.cu`, `flash_fwd_hdim256_bf16_paged_split_sm90.cu`,
`flash_fwd_hdim256_bf16_paged_sm90.cu`, `flash_fwd_hdim128_bf16_paged_split_sm90.cu`, `flash_fwd_hdim128_bf16_paged_sm90.cu` and
`flash_fwd_hdim64_512_bf16_paged_split_sm90.cu` (attention kernels), `hopper/flash_fwd_combine.cu` (the split-KV combine) and
`hopper/flash_prepare_scheduler.cu` (the scheduler-metadata kernel that runs first).

- `src/flash-attention/`, `src/cutlass/`: verbatim copies of exactly the files those eight sources include (`nvcc -M`
  with vLLM's flags: 32 FA3 files, 183 CUTLASS v3.9 headers from FA3's `csrc/cutlass` submodule), plus each project's
  license. `src/UPSTREAM.toml` lists
  each file with its commit and SHA-256. Both are BSD-3-Clause.
- `include/torch/headeronly/util/Exception.h`: this project's build shim. It defines `STD_TORCH_CHECK`, the one torch
  name the FA3 headers use, and only host code calls it.
- `specs/<entry>.json`: one per entry. Each uses vLLM's build of `_vllm_fa3_C`: `sm_90a`, C++20, `-O3`,
  `--use_fast_math`, `--expt-relaxed-constexpr`, `--expt-extended-lambda` and its defines (`VARLEN_ONLY`,
  `PACKGQA_ONLY`, `DISABLE_CLUSTER`, `DISABLE_APPENDKV`, `DISABLE_SM8x`, `CUTLASS_ENABLE_GDC_FOR_SM90` and the rest).
- `manifests/<entry>.manifest`: symbol, the pinned `code-sha256`, block, dynamic shared memory, arguments and
  provenance. The vendored trees are recorded by one digest each (`provenance tree`).
- `sass/<entry>.sass`: the entry's special-function-unit operations (`MUFU.*`, the integer-division reciprocals
  among them) and subroutine calls, counted from `cuobjdump -sass` of the pinned object. These listings are the
  evidence for the approximate instructions (`ex2.approx`, `lg2.approx`, `rcp.approx`) that fast math compiles to
  and that the FA3 declarations cite. They are generated, never edited: `coral-sass-listing` (tools/offline/litmus-isa)
  writes them from the pinned image's `cuobjdump -sass` of the object (`--dump SASS_TEXT --tool TOOL_LINE
  MANIFEST=OUT ...`, one dump for an object holding several entries). kernel-verifiers' `sass_tests` checks them
  against the manifests and the citations.
- `toolchains.json`: nvcc 13.1.80 in the Ubuntu 22.04 `nvidia/cuda` devel image, pinned by digest. It is 22.04 so the
  host encoder built with it (next step) needs no glibc newer than the H100 host's 2.35.

Entries (20), from eight code objects:

| Entry | Kernel | Block | Shared bytes | Params |
| --- | --- | --- | --- | --- |
| `fa3_fwd_hd192_vd128_bf16_causal` | MLA prefill attention, causal (`run_prefill_new_tokens`) | 384 | 216064 | 2560 |
| `fa3_fwd_hd192_vd128_bf16_full` | MLA prefill attention, not causal (FA3's choice when `max_seqlen_q` is 1; vLLM's context chunks) | 384 | 216064 | 2560 |
| `fa3_fwd_hd256_bf16_paged_split_causal` | Qwen3.6 paged attention, causal, split KV | 384 | 232448 | 2688 |
| `fa3_fwd_hd256_bf16_paged_split_full` | the same, not causal (FA3's choice when `max_seqlen_q` is 1), split KV | 384 | 232448 | 2688 |
| `fa3_fwd_hd256_bf16_paged_causal_g8` | Qwen3.6 paged attention, causal, one split, 8 query heads per KV head | 384 | 232448 | 2688 |
| `fa3_fwd_hd256_bf16_paged_full_g8` | Qwen3.6 paged attention, not causal (FA3's choice when `max_seqlen_q` is 1), one split, 8 query heads per KV head | 384 | 232448 | 2688 |
| `fa3_fwd_hd64_vd512_bf16_paged_split_causal` | DeepSeek MLA decode attention (absorbed, `q_v` on), causal, split KV | 384 | 232448 | 2944 |
| `fa3_fwd_hd64_vd512_bf16_paged_split_full` | DeepSeek MLA decode attention, not causal (FA3's choice when `max_seqlen_q` is 1: every decode step), split KV | 384 | 232448 | 2944 |
| `fa3_fwd_hd128_bf16_paged_split_causal_m64` | Llama paged attention, causal, split KV, no run with more than 16 query rows | 256 | 150528 | 2688 |
| `fa3_fwd_hd128_bf16_paged_split_causal` | the same, some run with more than 16 query rows | 384 | 166912 | 2688 |
| `fa3_fwd_hd128_bf16_paged_causal_m64` | Llama paged attention, causal, one split, no run with more than 16 query rows | 256 | 150528 | 2688 |
| `fa3_fwd_hd128_bf16_paged_causal_g4` | the same, some run with more than 16 query rows, 4 query heads per KV head | 384 | 166912 | 2688 |
| `fa3_combine_bf16_k128_s32` | split-KV combine, up to 32 splits, value head dim over 64 | 256 | 17536 | 288 |
| `fa3_combine_bf16_k128_s64` | split-KV combine, 33 to 64 splits, value head dim over 64 | 256 | 18560 | 288 |
| `fa3_prepare_varlen_w{1,2,4,8,16,32}` | `prepare_varlen_num_blocks_kernel<NumWarps, Sort = false>` | 32 x NumWarps | 0 | flat |

- The MLA attention object, `8ae0ca443edb10a538397f6366fabf377fa4267ebdaca13541726946127512a4`, holds the file's three
  kernels: causal, not causal, and sliding-window (not declared). Each is FA3's `cutlass::device_kernel` with
  `num_splits` 1 and PackGQA off: tile 128 x 128, two MMA warpgroups and one producer warpgroup, and the varlen dynamic
  persistent tile scheduler.
- The hd256 split object, `2624484929fae63277a4d7fc72d4378571e7a7ef6b4f36731ca8d9f4de87df41`, holds three kernels
  (not causal, causal, sliding window); the first two are declared. Split, PackGQA and the non-TMA paged K/V load are
  on: FA3 reads a page through TMA only when the page size is a multiple of the tile's `kBlockN` (80 here), so pages
  of 16 positions take the non-TMA load (`get_pagedkv_tma` in `hopper/flash_api.cpp`). Tile 128 x 80.
- The MLA decode object, `3554cc47b7c241c6a51fd8717d485e559583d5e972450e41ea27e621b9a1e58d`
  (`flash_fwd_hdim64_512_bf16_paged_split_sm90.cu`), holds the file's kernels for every runtime switch of
  `run_mha_fwd_` (masks, `q_v` on or off, `only_qv`); two have entries (their SASS listings are written; their declarations
  are ND-C1's), causal and not causal, with `q_v` on, `only_qv` off, Split, PackGQA and the non-TMA paged load on, `kBlockH` 1. Tile 64 x 64, two MMA warpgroups
  (they split the 512 value columns) and one producer warpgroup.
- The hd256 one-split object, `0d546d3c048e83c886d9b37ca4725b90f65d9a693788b37ca2a46092afb22ddd`, holds twelve kernels:
  the three masks times `kBlockH` 16, 8, 4 and 1 (FA3's `PACK_GQA_BLOCK_SWITCH`, which picks the block of query heads
  from the exact query-per-KV-head ratio). Two are declared, causal and not causal, with `kBlockH` 8, Qwen3.6's ratio
  (16/2 at TP1, 8/1 at TP2); a launch with another ratio is not these kernels. The not-causal one is what FA3 runs for
  a pure-decode step (every run one query token).
- The two hd128 objects are `ab36f0c1cd45bd0a6855d0ca38f71dfdce3fa0cabad701eaf2c075455b7ae4b0` (split) and
  `40944bc7c297bce4e9e7485999b1f435e852e914f2e5d856bad1f959eafac3ac` (one split), each built twice with the same digest. Which entry runs
  follows from the step: with `max_seqlen_q * 4 <= 64` (4 query heads per KV head) FA3 takes a tile of 64 rows and one MMA warpgroup
  (`_m64`; `hopper/heuristics.h`, `use_one_mma_wg`), else 128 rows and two. Both tiles have 128 keys. Pages of 16 positions take the non-TMA
  load. Only `causal_g4` has `kBlockH` 4: it reads Q through TMA, 4 heads at a time. **`causal_m64` is right at any
  length:** with requests of 17 to 2,048 rows, which vLLM never gives it, 2,018 of 2,018 cases passed on an H100 (24 December 2026, a check, not a
  receipt). The split `_m64` build was not asked that there; the runs behind its lines ask it for one run of 32 rows. `causal_m64` is as fast as `causal_g4` or faster up to 128 rows, and up to 31 % slower at 2,048. With one split `prepare` never uses its
  divisor of the query tile (`flash_prepare_scheduler.cu:144-149`), so a wrong one changes nothing there; with several it changes how many
  splits are made. The `causal_g4` entry and the block and shared bytes above are what
  vLLM's own launches used.
- The combine object, `e00a58234e0ab34e614f488f4d928247cfe444c71d7f2b8c87b738ac1d6476ca`, holds the file's 48
  instantiations; two are declared, `FlashAttnFwdCombine<tile 8 x 128, kLogMaxSplits 5 or 6, varlen, bf16>`, the ones
  `run_mha_fwd_combine_<bfloat16_t, float, 128>` launches for 17 to 32 and 33 to 64 splits (head dim V 128 or 256).
  vLLM's own steps of at most 512 tokens pass `num_splits = 32`, so they take the first; FA3's heuristic (`num_splits
  = 0`) can pick more than 32 splits, which takes the second.
- The prepare object is `15700f289a8a02e9a81b979d46754557dd9597fc6b252765f47118b9b1975efc`. `NumWarps` is FA3's
  `NUM_WARP_SWITCH` of `ceil(b / 31)` for `b` runs.

How a launch looks: first the prepare kernel (flat arguments, two of them `cutlass::FastDivmod` by value), then the
attention kernel, then, after a split launch, the combine kernel. The attention and combine kernels take one by-value
argument each, their `Params`. The attention `Params` holds TMA descriptors that FA3's host code
(`AttnKernel::to_underlying_arguments`) builds per launch from the operand addresses, shapes and strides. The block and
shared bytes above, and the `Params` sizes, are what the pinned compiler computes for each instantiation
(`AttnKernel::MaxThreadsPerBlock`, `SharedStorageSize`, `sizeof(Params)`); the build checks the `Params` size against
the object (`abi` lines).

How vLLM v0.34.0 calls the hd256 paged kernels (`vllm/v1/attention/backends/flash_attn.py`), which a deployment
follows:

- A step of at most `max_cudagraph_capture_size` tokens (512 by default on H100) passes `num_splits = 32`
  (`flash_attn_max_num_splits_for_cuda_graph`), with full CUDA graphs or not. The split kernel runs; the prepare kernel
  picks each run's own split count, at most 32 (`flash_prepare_scheduler.cu`); the combine kernel always follows.
- A larger step passes `num_splits = 0`: FA3's host heuristic (`hopper/heuristics.h`, `num_splits_heuristic`) picks
  the count from the step's sizes. One split runs the one-split kernel and no combine. A step of more than 992 runs
  always takes one split.
- The scheduler metadata is `1 + 3 * round_up(b, 4)` int32 words for a split launch and `1 + 2 * round_up(b, 4)` for
  one split (causal or sliding window; `b` runs): per-run query lengths, per-run split counts (split only), heads per
  L2 slice, and the tile semaphore, which the prepare kernel zeroes. Its size does not depend on the token count.
- A split launch also needs two f32 work buffers: the partial outputs `[num_splits, Hq, T, 256]` and their log-sum-exp
  values `[num_splits, Hq, T]` for `T` query rows.
- **The wait for a launch before.** Every `fa3_fwd_*` and `fa3_combine_*` kernel has `griddepcontrol.wait`. vLLM starts some of these launches as dependent
  ones, we start none so: assumption `pdl-wait-first` (`coral/trust/assumptions/pdl-wait-first.md`) says what is believed of the wait then.
  `prepare` has only the early trigger, guarded by `enable_pdl`, which our contracts set to false.
- For graph capture, the grids: the attention kernel's is the SM count (the persistent scheduler), the prepare kernel's
  depends on `b` only, and the combine kernel's on `b`, `T` and `max_seqlen_q`. Captured with `max_seqlen_q = T`, the
  combine grid covers every step of the bucket. A padded run (query length 0, `seqused_k` 0) gets no tiles, so no output
  row is written for it.

**Accuracy of the attention entries** (with the combine, where a run is split). The kernel rounds its attention weights to bf16
before the product with V, and that rounding is part of what it computes. Files are of `src/flash-attention/hopper/`.

What is rounded is not the softmax weight. For a query row the key tiles (128 keys at head sizes 128 and 192, 80 at 256, 64 at 64/512;
`tile_size.h`) are cut into the run's splits, `ceil(n / splits)` tiles each (`block.h:28-62`), and a split takes its tiles from the last to
the first. For tile `j` it forms `w = exp(s - M_j)`, `M_j` the largest score `s` of the split's tiles so far (`softmax.h:66-88, 101-131`), adds
`w` to the row sum in f32, **rounds `w` to bf16**, multiplies by V, and rescales what it had by `exp(M_before - M_j)`
(`mainloop_fwd_sm90_tma_gmma_ws.hpp:1292, 1333-1344, 1445-1448`). The division by the row sum comes last; the combine adds the splits in f32
(`flash_fwd_combine_kernel.h:594-607, 681`). Which `M_j` belongs to a key follows from the lengths, the build and the run's split count in the
scheduler data, nothing else.

With `ref` the exact result of those rounded weights, in f64:

`|o - ref| <= h(o) + E P + e^(e + y) TIE + ABS`, with `u = 2^-24`:

- `h(o)`: half a bf16 unit at the stored value. `P = sum p |v|`, `p` the softmax weights.
- `e = u (2 D A + 4 A + 8)`: how far `w` is off before its rounding, in its exponent. `A` is the row's largest `scale sum |q k|`, `D` the
  number of products in a score (576 at 64/512, where both products count). The key's score and the maximum are f32 sums of exact
  products, `(D - 1) A u` each; rounding `c M`, the exponent and `c` costs at most `5 A u`; `ex2.approx` is within 2^-22, `4 u`.
- `y = u (2 L + 10 T + 12 A)`, over `L` keys in `T` tiles: the f32 sums of P V and of the row sum, and for each tile one rescale of both by
  `exp2(c (M_before - M_j))`, with `ex2.approx`, a multiplication, and three roundings of a difference that adds up to at most `2 A`.
  With `S > 1` splits `y` also has `u (24 A + 24 ln L + 2 S + 24)`: a split's log-sum is off by up to `u (4 A + 4.7 ln L)`, `lg2.approx` being
  within 2^-22.6, its own and the largest split's go into one `exp`, and all that counts again in the sum over the splits.
- `E = 1.004 (e^(e + y) - 1)`: the row sum is off by `e` too. The key's own `e` is in `TIE` and is not counted twice. The factor
  1.004 is there because a rounded weight can be 2^-8 larger than the exact one.
- `TIE = sum |v| (rn(w e^e) - rn(w e^-e))`, scaled as the weights are, `rn` the rounding to bf16: what the rounding can give for a weight that
  is off by `e`. A weight near a tie can go to the other side, a whole step.
- `ABS = 2^-126 (2 T + 2 S + 2 + 2 sum |v|)`: these entries are built with `--use_fast_math`, so a value below 2^-126 counts as 0. That can
  happen once in each rescale, each split's part and each step of the combine, and to a weight or a split's scale, which then
  loses its value of V. The tensor core's products have no such flush.
  Each term counts two losses, one where a value is read and one where a result is stored. About half would do if every step lost only
  once, but which of the two a compiled instruction does is not in the source.

**What the declaration asks of its inputs:** `(2 D + 4) A <= 2^23 - 8` for every query row, which keeps `e` at 1/2 or below: `A` at most
32,263 at head size 128, 21,620 at 192, 16,256 at 256 and 7,256 at 64/512. The bound is derived for that range; a weight or a split that is lost
below 2^-126 then costs at most twice 2^-126 of its value. **No verified startup asks
this of a plan:** nobody can hold a prompt's scores at a start. Beside the contracts stand 16,384 for heads of 128, 16,256 for heads of 256 and 7,256 for 64/512 (`MOST_SCORE`), and a test
holds the largest score that Llama 3.1 8B can have to the first. A new model on these kernels needs that calculation. The build flag
has no part in this limit (measured below).

**The row sum** is at least `2^(-2^-24 |m c|)`, `m` the row's largest score and `c = scale log2(e)`: the largest score's own weight is
`exp2` of the rounding error of `m c` (`softmax.h:85`), not exactly 1. Inside the limit above that is at least 0.998. A row that may see no
key has the sum 0, and its result is 0, not a division (`softmax.h:144`, `flash_fwd_combine_kernel.h:607`).

Against the exact attention, without the rounded weights, the same arithmetic gives `h(o) + ((1 + 2^-8) e^(2 e + y) - 1) P + ABS`: each weight moves
by at most 2^-8 of itself. This is the simple consequence, and a weak check: where attention is spread over many keys it lets a wrong
scale through.

Held to an H100 on 24 December 2026 (checks, not receipts), vLLM's host code driving these objects, 1,885 cases, up to 23,160 keys (head size 128 has a table
of its own below):

| Entries | Cases | Worst share of the bound | Worst share of the weak form |
| --- | --- | --- | --- |
| head size 192, one split | 263 | 0.973 | 0.908 |
| head size 256, one split | 273 | 0.959 | 0.855 |
| head size 256, up to 64 splits | 844 | 0.960 | 0.839 |
| head size 64/512, up to 32 splits | 505 | 0.760 | 0.624 |

Planted faults seen, by the bound and by the weak form: softmax scale 6 % off 1,884 and 1,861 of 1,885; one wrong page or key 1,842 and
1,777 of 1,885; a combine that reads 16 rows off 728 and 728 of 728. vLLM's own objects give the same bits as these.

**Where the bound is blind.** It counts one rounding a key and all of them in one direction. That is true and cannot be less by the
arithmetic, but the kernel's own error grows far slower, so at long contexts the bound says little. **The screen** is a second look: the error against
the exact attention, held to twice "one bf16 unit plus 2^-8 of the row's largest result".

Llama 3.1's four entries (head size 128, causal), 2,350 cases up to its whole context, the same machine and day: each of the four ran in 311
cases or more, and none is over either check. The script that computes both has the SHA-256
`cf4da5b0b8c425eb7a104db38c1a9621867527a46490f623944002ebcd685410`.

| Keys, up to | Cases | Worst right result, share of the bound / the screen | Scale 6 % off seen by the bound / the screen | Wrong page or key seen by the bound / the screen | Combine 16 rows off seen by the bound / the screen | Smallest wrong page, in shares of the screen |
| --- | --- | --- | --- | --- | --- | --- |
| 1,000 | 245 | 0.985 / 0.50 | 245 / 245 of 245 | 245 / 245 of 245 | 68 / 68 of 68 | 19.5 |
| 4,096 | 196 | 0.985 / 0.48 | 196 / 196 of 196 | 196 / 196 of 196 | 63 / 63 of 63 | 11.3 |
| 17,700 | 186 | 0.979 / 0.52 | 181 / 186 of 186 | 174 / 186 of 186 | 49 / 49 of 49 | 5.7 |
| 33,000 | 424 | 0.101 / 0.50 | 233 / 424 of 424 | 70 / 424 of 424 | 265 / 265 of 265 | 4.0 |
| 66,000 | 587 | 0.033 / 0.48 | 138 / 587 of 587 | 7 / 587 of 587 | 251 / 344 of 344 | 3.0 |
| 131,072 | 712 | 0.015 / 0.47 | 2 / 712 of 712 | 0 / 712 of 712 | 43 / 453 of 453 | 2.2 |

At the other head sizes the first fault the bound missed was at 10,628 keys. The screen is chosen from measurements, not derived. Over all
runs, ordinary inputs, the largest right result was 0.72 of it (head size 128, 561 keys, 16,960 rows in the step, a run of vLLM's own object) and the
smallest planted fault 1.15 times it. **Its room shrinks with
the keys:** a context longer than 131,072 needs a new look. A right kernel could in principle trip it, since where a row nearly cancels its
error goes with `P` and not with the result.

**How a receipt of these entries is to be judged.** The contract states the bound; the screen is the stricter rule for accepting a receipt.

1. It has rows of at most about 4,000 keys, where the bound alone sees every planted fault. They judge the arithmetic.
2. Longer rows are held to the bound and to the screen. Over the bound: refused. Over the screen: no receipt without a named and reviewed
   exception. Only a made-up input of extremely small or cancelling numbers can have one, where the floor `ABS` really is larger than the
   screen; never an input in the normal range.
3. Every long case carries its planted wrong page and wrong scale, and one of the two checks must see each. The record says which did.
4. One such input is known: weights just under 2^-126 (below) trip the screen on right results, up to 128 times. That input is a case of its
   own, judged by the bound with its floor `ABS`.

Beside this, all 2,350 cases gave the same bits as vLLM's own objects. That says the kernel is vLLM's, not that either is right.

**Small values and large scores**, on the same machine and day:

- *With fast math the floor `ABS` is enough, and it needs `sum |v|`.* Q, K and V below 2^-126, one at a time and together: 1,014 cases, no
  infinity or NaN, worst 0.499 of the bound. All weight on a key with `v = 0` and every other weight just below 2^-126, up to 100,000
  keys: 910 cases, worst 0.47; without the `sum |v|` term the same cases are 108 times over.
- *The limit on `A` lies on the safe side.* All keys equal, one key ahead, one key alone, both signs, all split counts, held to
  `h(o) + 2^-8 P + ABS` alone, 4,056 cases: right for `scale * score` up to 2^16 (worst 0.82), 5.8 times over at 2^20, 70 to 382 times from
  2^23 to 2^30, infinite or NaN from 2^32 on. Nothing between 2^16 and 2^20 was tried.
- *Large scores without the flag are the same.* In 2,496 pairs of cases the build without `--use_fast_math` went wrong in the same cases by the
  same worst values. So these entries keep vLLM's flag.
- *Head size 192* (one split only: the family has no split entry there): 78 cases of small inputs and 130 of lost weights, no infinity or
  NaN, at most 0.46 of the floor used.
- *The floor is the price of the flag, the limit is not.* Built without it, the cases of lost weights stay inside with no floor at all
  (910 cases, 0.92).
- *Run on vLLM's own objects only*, since the family has no entry for them: one split at 64/512 and the combine at up to 16 splits.

The launch path fills the by-value `Params` blobs from the field tables below: `struct_bytes` in `std/backends/gpu/src/layout/fields.rs`,
which is verified. The driver encodes the TMA descriptors: `std/drivers/cuda/src/tensormap.rs`, trust assumption
`cuda-tensormap-encode`. The entries that the H100's contracts can launch are in
`std/kernels/h100-builds/src/binaries/code.rs`; the others are adopted and not bound.

Differences from vLLM's call:

- The MLA entries fix `num_splits` at 1. vLLM's heuristic picks 3 or 4 splits when `max_seqlen_q` is 513 to 768 on 132
  SMs. The hd192 split entry is a follow-up.
- nvcc 13.1.80 here; vLLM v0.34.0's wheel is built with its own CUDA release, so the machine code can differ.

Build through the kernel object builder (`tools/kbuild`, which runs nvcc in the pinned image with a fixed module id and
refuses any digest mismatch; it takes some minutes an object):

```
python3 -I tools/kbuild/cuda_rebuild.py OUT --kernels std/kernels/h100/kernels/sm90-fa3
```

Field tables: each attention and combine entry takes one by-value `Params` struct (`param params b<n>`). The scheduler-metadata
entries (`fa3_prepare_varlen_w*`) take two by-value `cutlass::FastDivmod` parameters instead (`blockm_divmod`,
`blockn_divmod`, `b12` each: `divisor` i32, `multiplier` u32, `shift_right` u32); their tables name each field's own
parameter.
`structs/<entry>.fields` lists its fields (offset, kind, FA3 path), which the clean SIMT reader turns into one arg per
field. They are generated, never written by hand: `tools/kbuild/cuda_rebuild.py` builds `probe/layout_probe.cu` with
the spec `probe/probe.json` names (its nvcc flags, defines and include trees, in the pinned image), runs it, and writes
the tables. The compiler refuses the probe when a struct's member is left out, and a `pad` line states each run of
bytes that no member has, so every byte of a struct is in a line (`tools/kbuild/struct_witness.py` checks it).
Each table pins the probe source, the image, the flag line and its entry's `code-sha256`, and
`cuda_rebuild.py --check-derivable` refuses a table whose pins are no longer the tree's.
`structs/<entry>.elements` says what each pointer of the table is to, `element params 104 bf16 mainloop.ptr_K`: the same probe run a second
time through `probe/elements_probe.cu`, where the compiler gives the member's type. `none` is a live pointer whose type says no format
(`void*`), `null` one that the entry leaves out (`std::nullptr_t`). A table without a pointer has no such file.
