# Adopted gfx90a kernels (Qwen3.6, TP2)

The device kernels the gfx90a catalog contracts declare (`archive/pre-v11-cutover:coral/std/kernels/gfx90a/src/kernels.rs` and the files
beside it; the set's `decl/contracts.txt` lists them). A kernel with no catalog contract has no declaration and boot
refuses it.

- `manifests/<entry>.manifest`: the server's opener pins this whole folder, so no kernel that is broken on purpose is in
  it: those are in `tests/planted/gfx90a-qualify` (`tests/no_planted_fault.rs` holds it). One per adopted entry: code-object symbol, the pinned `code-sha256`, block and
  dynamic shared memory, the argument list, compile-time constants and provenance (source digest; hipcc flags for HIP
  entries, Triton version, warps and stages for Triton entries).
- `specs/<entry>.json`: the AOT build recipe of each entry (source path or module, its SHA-256, kernel, launch
  constants).
- `isa/<entry>.isa`: instruction listings (`llvm-objdump -d --mcpu=gfx90a`, address comments dropped) of the three RoPE
  objects, the norm and SiLU objects and every attention object (`uattn_*`, `vua_*`, `pfx_fwd_*`), each headed by its
  object's `code-sha256`.
- `specs/mfma_probe_bf16_32x32x8.json` (`src/mfma_probe_32x32x8.hip`, own, hipcc 6.4.1): the same probe for
  `v_mfma_f32_32x32x8bf16_1k`, the prefill objects' (`pfx_fwd_*`) instruction, run by the same case. Not deployed.
- `specs/mfma_probe_bf16_16x16x16.json` (`src/mfma_probe.hip`, own): the MFMA accumulation probe, one wavefront
  accumulating `v_mfma_f32_16x16x16bf16_1k` k-steps, the attention objects' instruction; kernel-litmus-mi210's
  `mfma_probe_mi210` case runs it to measure `AccUnit::Mi210Mfma` and checks its listing (`isa/`) issues that
  instruction alone. Not deployed.
- `toolchains.json`: the compilers that reproduce every manifest's `code-sha256`: Triton wheels by file SHA-256 and
  file-list digest (the same PyPI wheels as the sm90-qwen set), hipcc by version.
- `src/`: the sources, byte-identical to the digests the manifests and specs record. `vllm_tree/` holds the verbatim
  vLLM modules (and the minimal stubs they import) for vLLM's causal conv1d update, FLA packed GDN decode, FLA gated
  RMS norm, Triton unified attention and the Triton KV write; its `UPSTREAM.toml` and `README.md` give the upstream repository, commit and per-file record.
  The other files are this project's own.

Adopted entries (25):

| Source | Entries |
| --- | --- |
| `embed.hip` (+ `bf16_rne.h`) | embed_gather_bf16 (bound as an own kernel by `embed.family`: `own/embed/`, `live::embed`) |
| `embed_scaled.hip` (+ `bf16_rne.h`) | embed_gather_scaled_bf16_g3 (`embed.family` too): the gather with Gemma 3 27B's embedding scale, 73.5, applied to each value |
| `embed_rows.hip` | embed_rows_bf16 (`embed.family` too): one card's part of the gather where the cards share the table's rows, zeros for a token whose row another card holds |
| `scale_rows.hip` (+ `bf16_rne.h`) | scale_rows_bf16_g3 (`scale_rows.family`): Gemma 3 27B's embedding scale, 73.5, in place, behind the sum of the cards' parts |
| `rmsnorm.hip` (+ `bf16_rne.h`) | rmsnorm_bf16 (`rmsnorm.family`): the norm by `1 + w` |
| `add_rms.py` | add_rms_bf16_h_n2048 |
| `attn.py` | attn_prep_bf16_qh8_kvh1_d256_h32_p64 (its split-KV decode and combine entries are retired: vLLM's 3D attention serves every step) |
| `moe.py` | moe_topk_bf16_e256_k8 |
| `argmax.hip` | argmax_pack_bf16, argmax_pick_u64 |
| `starts_parted.hip` (`starts_parted.family`) | starts_parted: a step's table of first rows parted into two, so that one contract gives the requests of few rows to vLLM's split pair and the others to its unified kernel (`mixed_kv`) |
| `last_pages.hip` (`last_pages.family`) | last_pages: the last pages of each request, from a given position on, as a table and lengths of their own, so that vLLM's split pair reads those alone (`split_kv_last`) |
| `few_rows_by_input.hip` (`few_rows_by_input.family`) | few_rows_by_input_n4, _n8, _n12, _n16: the first of two launches of a product for up to that many rows on weights stored by input: for each of `parts` ranges of the inputs the sums over it, by the 4x4x4 matrix instruction. A row that the step does not have counts as zeros |
| `ranges_added.hip` (`ranges_added.family`) | ranges_added: the second launch: the ranges' sums added in their order, rounded to bf16 once |
| `prompts_parted.hip`, `rows_laid.hip` (`prompts_parted.family`) | prompts_parted: the rows of a step parted for vLLM's split pair and AMD's paged attention (`mixed_ck`), each request's at the end of its last full page, so that AMD's kernel is given no text that ends inside a page. rows_laid: a step's rows of queries laid together for the two, and their results put back |
| `composable_kernel/paged_attention.hip` (ROCm/composable_kernel f8d3f0dae030, MIT) | ck_paged_bf16_h128_p16_m128: AMD's paged attention for prompts, `FmhaBatchPrefillWithPagedKVCacheKernel`, as it stands, behind an entry with plain arguments: heads of 128, pages of 16 rows, blocks of 128 rows of one head. The number of heads and of the heads that share a key are arguments Built with `-ffp-contract=off`: joined operations would leave a rounding error in the factor by which it rescales its sum at each block of keys, and long texts with large scores would be off (`tests/build_flags.rs`). |
| `vllm_tree` (vLLM a2bcb5657) | fla_gdn_decode_bf16_h8_hv16_k128, uattn_bf16_qh8_kvh1_d256_p64 (unified attention, 2D path, declared as a standby the Qwen target does not select; its K and V inputs are the stored pool values attention prep writes Into, read at full extent through the page table) |
| `vllm_tree` (vLLM a2bcb5657) | vua_decode_bf16_qh8_g8_d256_p64_s16, vua_reduce_bf16_qh8_d256_s16 (unified attention, 3D split-KV path, one declaration of two launches: 16 segments, then `reduce_segments`; the Qwen target prefers it on every step, a deviation from vLLM's per-step 2D/3D choice until per-case selection) |
| `vllm_tree_v035` (vLLM v0.35.0, the MI210 baseline's version) | Gemma 3 27B, two ranks (16 query and 8 KV heads, head 128, page 16): uattn_bf16_qh16_kvh8_d128_p16 and uattn_bf16_qh16_kvh8_d128_p16_w1024 (the 2D path, tile 32; global and window-1024 layers; both also with 128 rows a block, uattn_bf16_qh16_kvh8_d128_p16_m128 and uattn_bf16_qh16_kvh8_d128_p16_w1024_r32_m128, for prompt steps of 1,024 and 2,048 rows), vua_decode_bf16_qh16_g2_d128_p16_s16 with vua_reduce_bf16_qh16_g2_d128_s16 (split-KV decode, tile 16, global layers), the same source with 64 segments (`_s64`, not vLLM's own setting; `engines/gemma3/mi210/src/kernels.rs` says at which step sizes it runs) and the `_w1024` pair (tile 32, the window's tiles split into the 16 segments), and vua_decode_bf16_qh16_g2_d128_p16_s16_w1024_rows_r32 (tile 16, all tiles that a request lists split) for steps in which a request has several rows; vua_reduce_bf16_qh16_g2_d128_s16 joins its segments. vLLM's TRITON_ATTN picks per step: split-KV for a decode batch of at most 16 requests (128 / 8 KV heads, the graph-capture size it snaps to), else 2D. Litmus: kernel-litmus `uattn_gemma_mi210` and `uattn_split_gemma_mi210` with `--hip` |
| `vllm_tree_v035` (vLLM v0.35.0) | ROCM_ATTN's prefill kernel (`prefix_prefill.py` `_fwd_kernel`, vLLM's default MI210 backend's kernel for prefill runs) for the prefill runs of a mixed step, decode runs going to unified attention: pfx_fwd_bf16_qh32_kvh8_d128_p16 (Llama 3.1 8B TP1), pfx_fwd_bf16_qh16_kvh4_d128_p16 (Llama TP2), pfx_fwd_bf16_qh16_kvh8_d128_p16 (Gemma 3 TP2 global layers) and pfx_fwd_bf16_qh16_kvh8_d128_p16_w1024 (its window-1024 layers: the same source at SLIDING_WINDOW 1024, as vLLM passes the layer's window). vLLM's gfx90a launch (BLOCK_M 128, BLOCK_N 64, tile 32, 4 warps, 1 stage) with KV_FROM_CACHE, the pool read through the engine's flash page layout by strides (one object per KV-head count: the K view's token stride is a constexpr), and SKIP_DECODE false (vLLM: true), so every request of the launch is computed. Litmus: kernel-litmus `pfx_fwd_mi210` with `--hip` |
| `vllm_tree` (the KV write's file is byte-identical in vLLM 0.33 and v0.35.0) | kv_write_bf16_kvh8_d128_p16 (TRITON_ATTN's KV write at 8 KV heads, head 128, page 16, tile 1024: Gemma 3 27B's two-rank and Llama 3.1 8B's one-rank programs). Litmus: kernel-litmus `kv_write_mi210` with `--hip` |
| `vllm_tree` (vLLM a2bcb5657), built, not declared yet | kv_write_bf16_kvh1_d256_p64 (vLLM's TRITON_ATTN KV write, `reshape_and_cache_kernel_flash`, the launch of `vllm::unified_kv_cache_update`: each row's key and value into the K and V pools at its slot word, a negative slot skipped; vLLM's 8 warps, 4 stages, tile 256, flat page layout, at the engine's 64-position page; built at vLLM's 1,056-position block its instruction stream equals vLLM's object. Its declaration waits for the step's slot-word port) |
| `vllm_tree` (vLLM a2bcb5657), built, not declared yet | fla_gnorm_rows_bf16_v128_rpb1, _rpb2, _rpb4 (vLLM's FLA gated RMS norm as its Qwen3-Next GDN layer calls it: rows of 128, the shared bf16 weight [128], one group, ROWS_PER_BLOCK 1, 2 or 4 as vLLM's calc_rows_per_block chooses by row count), fla_gnorm_decode_bf16_hv16_v128 (the same vendored source at vLLM's own call, `stride_z_row` 6176) and gdn_z_compact_bf16_hv16_v128 (our z copy, `src/gdn_z_compact.hip`). No plan node launches them; the clean GDN rule runs the H100 build of fla_gnorm_rows_bf16_v128_rpb1 |

## Attention with K and V under 2 GiB (9 entries, `*_r32`)

The Llama 3.1 8B unified and split-decode attention, and that of Gemma 3 27B's 52 layers behind a window where they have a store of their own
(`uattn_*_r32`, `vua_decode_*_r32`). The spec marks K and V `S`, Triton's
`pointer_range` 32, as vLLM's runtime does for a tensor of at most 2^31 - 1 bytes. The kernel then loads K and V with buffer
instructions. Past 2 GiB from the pointer they give zeros, past 4 GiB another page's bytes, with no fault, so each contract
bounds the pool's pages (`pages_in_range32` in the crate's `src/pools.rs`). On one MI210 the unified kernels are 8 to 18 % faster than the
same source without the mark from 1,800 tokens on, the split decodes up to 4.9 %. Gemma's 52 layers behind the window took, with a store of 3,264 pages and
long sequences on one MI210, bare kernels: 4.00 ms for 4.64 at 16 rows, 7.25 for 7.57 at 32 and 14.20 for 16.21 at a prompt of 512. The 10 layers that see the whole sequence have no such build:
their store may pass 2 GiB. The prefix prefill is up to 10 % slower with
it and the KV write gains nothing, so both are built without. The reduce kernels read no page.

## The GDN/conv1d family rows (12 declared, plus 2 helper entries)

gfx90a builds, at the TP2 shape, of the same sources and constants as the sm_90 entries of the same names (no catalog
contract yet): `sgl_gdn_rows_bf16_h8_hv16_k128` (SGLang's GDN at its HIP
tile, BV 32), `fla_gdn_chain{,_fresh}_bf16_h8_hv16_k128`, `conv_rows_{update,fwd}_bf16_cd4096_w4`,
`sgl_conv1d_tree_verify_bf16_cd4096_w4_t{8,16}`, `sgl_conv1d_chain_verify_bf16_cd4096_w4_t{2,3,4}`, and the own copies
`state_slots_copy_w{6144,262144}` (hipcc of ROCm 7.1, named in each spec's `hipcc`). The 2 helper entries
`conv_taps_{gather,scatter}_bf16_cd4096_w4` (own, hipcc of ROCm 7.1) are the taps gather and scatter around the conv
chain, tree and scratch-line kernels. No plan launches any of the 14: `src/launch_digests.rs` holds their digests, no
module of `src/` builds a contract for them, and no run of `qualify` asks them.

## Own kernels (15)

Written for this project from their declarations' contracts (sources in `src/`, build specs in `specs/`); each has a
`K` row that stays an open premise until its MI210 litmus lands.
Their manifests are written when the objects are first built in the pinned image. Each sets one bit of the step's
sticky error word: bit 0 stays the adopted kernels' index check. Two compute values vLLM computes with PyTorch ops
(no kernel to adopt): the rotary table and the attention output gate.

| Source | Entry | What it checks or does | Error bit |
| --- | --- | --- | --- |
| `guard_topk.hip` | guard_topk | the router's top-8 ids over the first 256 lanes of the router row meet top-k's predicate | 1 |
| `guard_argmax.hip` | guard_argmax | the pick is the lowest maximal index of a finite logit row | 2 |
| `ids_pack.hip` | ids_pack_bf16 | writes every layer's router ids as BF16 into this rank's slot of the last all-reduce's id region (after the hidden matrix), zeros in the others; one launch | none |
| `ids_compare.hip` | ids_compare | after the sum, every slot's id lanes equal slot 0's | 3 |
| `rope_table.hip` | rope_table_bf16 | the rotary cos/sin table, vLLM's RotaryEmbedding cache in f32 step for step | none |
| `gate_mul.hip` | gate_mul_bf16_qh8_d256 | the attention output gate after unified attention, `attn * sigmoid(gate)` as vLLM's torch.sigmoid then BF16 multiply | none |
| `gather.py` | gather_rows_i64_b256 | the decode attention's page-table rows over the step's sequences (row `ids[s]` copied to row `s`; vLLM's `_gather_block_tables_kernel` role, which reads device pointer arrays the declarations do not model); built, no declaration names it yet | none |
| `logits_permute.hip` | logits_permute_bf16_w2_vh124160 | the copy after the vocabulary all-gather of the logits: rank-grouped `[2][R][124160]` to row-major `[R, 248320]` (vLLM's `tensor_model_parallel_all_gather` reshape and movedim copy, a PyTorch strided copy with no object to adopt); exact. Declared by `logits.family` and its catalog contract (CPU oracle coral-kernels-cpu `logits_permute`) | none |
| `logits_permute.hip` | logits_permute_bf16_w2_vh64128 | the same copy for Llama 3.1 8B on two ranks: rank-major `[2][R][64128]` (the all-gather of the vocabulary halves) to row-major `[R, 128256]` for the device sampler; exact. Declared by `logits.family` (`in` read, `out` written; `vh` and `world` bound to 64128 and 2), which the clean engine's ABI reader takes its roles from. Built with hipcc 6.4.1 from the ROCm 6.4.1 dev image (the cluster no longer installs 6.4.1; the same job rebuilt the vh124160 object to its pin). Litmus: `scripts/logits_permute_litmus.hip` (oracle under two poisons, input unchanged, guard bytes past both extents, graph replay equal to eager, at 1 to 1024 rows; controls: a rank-swapped oracle, a rank-0-only launch and a changed guard byte are each caught), 48/48 PASS on one MI210 | none |
| `logits_permute.hip` | logits_permute_bf16_w2_vh131104 | the same copy for Gemma 3 27B on two ranks: rank-major `[2][R][131104]` to row-major `[R, 262208]`; exact. Declared by `logits.family` and its catalog contract (CPU oracle `logits_permute`). Built like vh64128 (hipcc 6.4.1 from the ROCm 6.4.1 dev image; the same job rebuilt vh124160 to its pin); litmus: `scripts/logits_permute_litmus.hip` at VH 131104, 48/48 PASS on one MI210 (every control caught) | none |
| `gdn_entry_zero.hip` | gdn_entry_zero_f32_hv16_k128 | the first launch of the GDN decode-row peel: for each decode row whose sequence has no context and is one row (entry word not 0, context word 0, query starts `cu[i + 1] - cu[i] == 1`), every float of that row's state entry set to +0.0, so the packed decode starts it from the zero state as vLLM does; exact; built, no declaration names it yet (the peel declaration lands next) | none |
| `sample.hip` (+ `sample.cuh`) | sample_bf16 | the device sampler, the sampling op (`coral_spec` `ops::sample`) over bf16 logits rows in f32, one 1024-thread workgroup per row: greedy first maximum, else min-p, top-k and top-p cuts and the exponential race over Philox4x32-10 draws; -1 no candidate, -2 a non-finite logit. Declared by the catalog contract (`archive/pre-v11-cutover:coral/std/kernels/gfx90a/src/kernels/sample.rs`, which also declares the H100 build) and `sample.family`; built with hipcc of ROCm 7.1 (`specs/sample_bf16.json`). `src/sample.cu` is the same header's CUDA front end (32-lane warps), built for sm_90 by `std/kernels/h100/kernels/sm90-sampler/specs/sample_bf16*.json` (manifests committed there); it sits here because the pinned nvcc build mounts the source's directory. A `SAMPLE_MUT_*` define of the source plants a fault each; no build with one is kept, and none was served. Litmus: `clean-receipts sample-litmus` (every row judged through one logits-domain witness against coral-kernels-cpu's `oracle::sample`; each planted build must be refused). Manifests are written when the objects are first built; no deployment launches it yet | none |
| `rope_gather.hip` | rope_rows_gather_bf16 | the step's RoPE cosine and sine rows copied by position from a startup table of one `attention.table` row per served position (`half` cosines then `half` sines, vLLM's `cos_sin_cache` layout): `cos[t][k] = table[p][k % half]`, `sin[t][k] = table[p][half + k % half]`, `p = positions[t]`; exact. One 128-thread workgroup per row; a position outside the table writes zero rows. Declared by the catalog contract (`archive/pre-v11-cutover:coral/std/kernels/gfx90a/src/kernels/rope_gather.rs`, operator `rope_rows_gather`, precondition `pos_in_table`) and `rope_gather.family`; built with hipcc of ROCm 7.1 (`specs/rope_rows_gather_bf16.json`). A `ROPE_MUT_*` define of the source plants a fault each (next row, halves swapped, unrepeated row); no build with one is kept, and none was served. CPU oracle coral-kernels-cpu `rope_rows_gather`. Its manifest (`manifests/rope_rows_gather_bf16.manifest`) and family view (`own/rope_gather/`) are generated by `gfx90a_rebuild.py --write` and `family.py --triton manifests OUT --out own/rope_gather`; a rebuild reproduces the object byte for byte. No receipt control yet shows that a read of the neighbouring position is refused: its position is a port, not an index word, so a control that moves index words does not move it, and a wrong row is left to the judge's exact relation | 5 |
| `store_by_input.hip` | store_by_input_bf16 | a product's weights stored a row for each input, once at the load, for the library's products that read them so (`matmul1_by_input` and its neighbours): `to[k * outputs + o] = from[o * inputs + k]` for 16-bit numbers, bit for bit. PyTorch makes this copy of a transposed tensor by its strided copy, which has no object to adopt. One thread a number, so nothing is written behind the last. Declared by `store_by_input.family` and the contracts `store1_by_input` to `store3_by_input` (`src/contracts/products/by_input.rs`); built with hipcc of ROCm 7.1 (`specs/store_by_input_bf16.json`), two builds with the same bytes | none |

## vLLM's skinny GEMM (23 entries, five served)

vLLM's own decode GEMM for 1 to 5 activation rows (`wvSplitK_hf_sml_` and `wvSplitK_hf_`, csrc/rocm/skinny_gemms.cu at
a2bcb5657): device code copied verbatim into `src/wvsplitk_sml.hip` and `src/wvsplitk_hf.hip` (one explicit
instantiation per tile, chosen by `-D WV_YTILE/WV_UNRL/WV_N`). Entries `wvsplitk[_hf]_bf16_k2048_y<Y>_u<U>_n<rows>`:
the tiles vLLM's launcher picks for our five layer GEMMs at 1 to 5 rows on 104 CUs. Built with hipcc 7.1
(`toolchains.json`): 6.4 truncates the kernel's float DPP move. Declarations `wv_gemm_<gemm>_r<rows>`
(25: every GEMM at every row count 1 to 5; the ten `out` and `gdn_out` ones are the gfx90a contracts' skinny GEMM
factory's, the `qkv`, `router` and `gdn_proj` ones have no catalog contract yet; K row
`k_wv_gemm`)
name the tile at exactly one row count, with vLLM's launch words (grid 104, block 64 x 16, waves per group, null
bias).

The served Llama 3.1 8B plans, on one GPU and on two, run this kernel for every matmul at 1, 2 and 4 rows whose
`K * rows` fits its local memory (the crate's `src/contracts/products/skinny.rs`), and hipBLASLt for the rest: one-GPU down at 4 rows,
every other row count, and the head on the gathered rows (a single gathered row on one GPU, where no hipBLASLt pick
serves one row, runs this kernel). The tiles: 2x1 at 1 and 2 rows (`wvsplitk_bf16_y2_u1_n1`,
`wvsplitk_bf16_y2_u1_n2`), 4x1 at 4 (`wvsplitk_bf16_k2048_y4_u1_n4`), each the fastest for a whole step (at 4 rows on
one GPU 2x1 is equal). At 2 rows 4x1 is 3 to 4% faster for qkv alone, half a percent of a step.

Gemma 3 27B on two GPUs runs it for the head alone, at 3 rows too, by the 2x1 tile (`wvsplitk_bf16_y2_u1_n3`): the products of its layers read their weights a row for each input, which these kernels do not. With weights a row for each output, the products of a step on one MI210, one rank, medians of two runs, 28 December 2026: 23.7 ms at
3 rows by 2x1, 24.7 by 4x1, 28.3 in the step of 4 rows. At 5 rows, which no plan has, 4x1 takes 30.3 ms against 33.1 in the step of 8; at 6 rows the
library is the quicker one for the wide product.

Beside pictures, where q, k, v and o stand a second time as the file has them, the two run the 2x1 tile at 3 and 4 rows with the source's own switch
`__HIP__MI3XX__` on (`wvsplitk_bf16_mf_y2_u1_n3`, `wvsplitk_bf16_mf_y2_u1_n4`): it multiplies by `v_mfma_f32_4x4x4bf16_1k`, which the MI210 has too. vLLM
sets the switch for the MI300 alone, so on an MI210 vLLM does not run these builds. A step of 62 layers in a captured graph with real weights, gate-and-up and
down by the library, in ms on one MI210, 28 December 2026:

| rows | all by the library | q, k, v, o without the switch | with it |
| --- | --- | --- | --- |
| 1 | 24.4 | 22.1 | 22.1 |
| 2 | 24.5 | 22.4 | 22.2 |
| 3 | 24.9 | 23.4 | 22.7 |
| 4 | 24.9 | 24.0 | 22.7 |

Matmul time a step (32 layers and the head) in ms on one MI210, one rank, each product timed alone, medians of 6 runs,
noise under 1%. A dash: not timed. vLLM takes 2x2 at 1 row. 3x2 is its tile for o and down only
(`src/wvsplitk_hf.hip`); there it is 1 to 10% slower than 2x2 at 2 rows and 43 to 75% slower than 4x1 at 4. The
hipBLASLt column is the pick of that row count. One-GPU down at 4 rows is the pick in every column.

| GPUs | rows | 2x2 | 4x2 | 4x1 | 2x1 | hipBLASLt |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 12.35 | 12.43 | 12.30 | 12.06 | 16.99 |
| 2 | 1 | 6.27 | 6.38 | 6.34 | 6.22 | 9.35 |
| 1 | 2 | 12.60 | 18.95 | 12.63 | 12.33 | 16.77 |
| 2 | 2 | 6.50 | 9.73 | 6.57 | 6.45 | 9.35 |
| 1 | 4 | 20.44 | - | 14.64 | 14.67 | 16.90 |
| 2 | 4 | 10.95 | - | 7.08 | 7.38 | 9.37 |

The two-GPU live programs of Llama 3.1 8B and Gemma 3 27B launch these builds for their classes of 2 and 4 rows, each
model's tile chosen by measurement (table and timings in `archive/pre-v11-cutover:coral/std/kernels/gfx90a/src/kernels/skinny.rs`; Gemma's down projection
at 4 rows, `K * 4` past LDS, runs hipBLASLt): Llama the 4x1 tile, `wvsplitk_bf16_y4_u1_n2` (no declaration; any K with
`K * 2 <= 32768`) and `wvsplitk_bf16_k2048_y4_u1_n4` (the `k2048` names the Qwen tile set; the object takes any K with
`K * 4 <= 32768`); Gemma the 2x1 tile, `wvsplitk_bf16_y2_u1_n2` and `wvsplitk_bf16_y2_u1_n4` (no declarations). Each
beats the tiles vLLM's MI300-tuned rule picks (per-step GEMM time on one rank: Llama 6.00 against 8.22 ms at 2 rows,
6.63 against 8.63 ms at 4; Gemma 21.84 against 32.76 ms at 2 rows). The clean engine's Llama and Gemma 3 programs (`archive/pre-v11-cutover:coral/engines/clean/lower`)
also launch vLLM's one-row tile `wvsplitk_bf16_k2048_y2_u2_n1` and `wvsplitk_bf16_k2048_y4_u2_n3` at 3 rows, both
onboarded by `wvsplitk.family` (each object takes any K with `K * rows <= 32768`, so Gemma's K 5376, 2048 and 10752 all
fit, down included at 3 rows): on one MI210 at one row it cuts Llama 3.1 8B's decode step from 18.84 to 13.75 ms (hipBLASLt m1
reached 0.87 TB/s).

## vLLM's generated elementwise kernels (23 entries, nothing selects them yet)

The 23 Inductor kernels vLLM's graph-mode parity run launched (host k003-008, compile key 474d814b): `src/inductor/
k_<sha8>.py` byte for byte, with this project's import stub (`src/inductor/torch/`), specs `ind_<sha8>`, manifests
from two pinned Triton 3.8.0 builds whose instruction streams equal vLLM's objects. No declaration names them yet.

The RMS norm entries below run this project's own copies, `src/inductor/k_<sha8>_nf.py`: vLLM's text with one added
pointer, the step's sticky error word after the last pointer, into which a row whose f32 sum of squares is not finite
ORs bit 4 (`0x10`; a NaN or infinity in the row, or an f32 overflow of the sum). vLLM's kernel turns an infinite
element into a finite row (`x * rsqrt(inf) = 0`); the check is one compare per row and adds no memory pass. The
entries keep vLLM's `ind_<sha8>` names, the digest of the vLLM text each copies.

## Llama 3.1 8B norms and SiLU-and-mul (5 entries, onboarded)

Inductor kernels of vLLM v0.35.0's compiled graph for Llama 3.1 8B (the W3 12-13 MI210 compile dump: `l31tp2`, rank
0's files byte for byte, and `l31tp1` for the one-rank SiLU-and-mul), onboarded as own kernels by `norm_act.family`
(`own/norm_act/`, `live::norm_act`) and declared in `decl/` (generated from the gfx90a contracts). The two-rank
SiLU-and-mul's instruction stream equals vLLM's object (`code-text-sha256`, checked by `tools/kbuild/gfx90a_rebuild.py`
against vLLM's cached object); `ind_267af156` is pinned by its own digest (its spec names no vLLM object). The norm is no
kernel of that dump: it is Inductor's output for vLLM's own op, made as `ind_5727e995` below is.

| Entry | Kernel | Operator |
| --- | --- | --- |
| ind_2e3ec014 | the token each row of a step computes on: `last[src[t]]`, which the sampler of the step before wrote, where `has[t]` is 1, else the host's `leaf[t]`; 0 for one outside the vocabulary, tested on 64 bits. TorchInductor's output for one line of PyTorch operations of this project (`src/torch_ops/fed_word.py`; recipe beside the source). vLLM's kernel for this (`_combine_sampled_and_draft_tokens_kernel`) has no range test. A row that the host feeds loads entry 0 and does not use it | none |
| ind_94397b21 | what a step of Llama's draft head starts from, first half: the word's row of the table, normed by `w`, eps 1e-5, into the first 4,096 of a row of 8,192 | `draft_head_input` |
| ind_18337a41 | the second half: the step's own row, normed, behind it | `draft_head_input` |
| ind_f6b4122a | three rows of 4,096 one behind the other | `draft_head_start` |
| ind_02bb28e7, ind_835fd1eb | the rotary turn of the 8 keys of a row `k \| v`, or of the 4 that each of two ranks has | `rotary_k` |
| ind_8936fe52 | the first of the largest of 32,000 logits and the token that a table has for it, or -2 for a row with a logit that is not finite | `draft_head_pick` |
| ind_86034d73 | RMS norm of a 4096-wide row by `w`, eps 1e-5 (`v_rsq_f32`): Inductor's output for vLLM's own op `rms_norm`, no error word | `rmsnorm`, offset 1 |
| ind_da55bf16 | SiLU-and-mul over one of two ranks' 14336-wide gate/up row (OCML `expf`, IEEE division) | `gated_act`, act 2 |
| ind_267af156 | SiLU-and-mul over one rank's 28672-wide gate/up row (the same source at `l31tp1`'s widths, XBLOCK 4096) | `gated_act`, act 2 |

A residual add and norm kernel of the same graph, onboarded by `norm_add.family` (`own/norm_add/`), the own copy with the
error-word check; no plan launches it:

| Entry | Kernel | Operator |
| --- | --- | --- |
| ind_172c63c5 | residual + attention + MLP stored over the attention rows, and its RMS norm | `rmsnorm_of_sum_into`, offset 1 |

The residual add and norm the Llama plans launch is `ind_5727e995` (also in `norm_add.family`; contract
the crate's `src/contracts/rows/add_norm.rs`): what TorchInductor makes of vLLM's own op `fused_add_rms_norm` (`src/vllm_rocm/vllm/ir/ops/
layernorm.py`, unchanged) in vLLM's pinned ROCm image. No line of it is ours; ours is only that the op is compiled alone with
both of its outputs kept. It writes the normed rows and the bf16 sum to two buffers of their own and has no error word.
`src/inductor/k_5727e995.recipe.json` records everything the compiler was given; `tools/kbuild/inductor_op.py` checks it, and
in that image on one GPU generates the source again. vLLM's own server does not launch this exact kernel: its graph
fuses the two adds of a layer into the second launch. It has no receipt.

## Gemma 3 27B two-rank norms and GeGLU (5 entries, onboarded)

Four Inductor kernels of vLLM v0.35.0's compiled graph for Gemma 3 27B on two ranks (the W3 12-13 MI210 compile
dump, `g3tp2`, rank 0's files byte for byte), onboarded as own kernels by `norm_g3.family` (`own/norm_g3/`,
`live::norm_g3`), and vLLM's `gelu_tanh_and_mul` custom op (`src/vllm_rocm`, hipified as vLLM's ROCm build does),
onboarded by `geglu.family` (`own/geglu/`, `live::geglu`). Rows are 5376 wide, weights scale by `1 + w`, eps 1e-6.
The four norms are the own copies with the error-word check (above).

| Entry | Kernel |
| --- | --- |
| ind_b7dc15ae | embedding rows times the bf16 normalizer, stored in place (the first residual), and layer 0's input norm |
| ind_1a0fd7a7 | after attention: `ss = sum(a^2)` (f32 per row) and the pre-MLP norm of `r + rmsnorm(a)(1 + w)` |
| ind_26fedc48 | after the MLP: `h = r + norm(a) + norm(m)` stored f32 and bf16 (the next residual), and the next input norm |
| ind_d4728f66 | the last layer's: as ind_26fedc48 without the bf16 `h`; its norm is the final norm |
| vllm_gelu_tanh_mul_bf16_v8 | `gelu_tanh(g) u` over each 21504-wide gate/up row (vLLM's graph uses erf GELU on ROCm, not Gemma's tanh) |

Not here: the AOT build tools.
