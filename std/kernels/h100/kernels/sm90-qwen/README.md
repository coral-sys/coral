# Qwen3.6 kernels for H100 (sm_90)

The sm_90 code objects of the Qwen3.6 kernel set, built from the same sources as `../gfx90a` (vLLM's Triton and the
project's own HIP C++), so one source serves both targets. Data only: no deployment launches these yet, and no
declaration or trust assumption reads them.

- `specs/<entry>.json`: the build recipe of each entry. Sources are named by path relative to this folder
  (`../gfx90a/src/...`) and pinned by SHA-256. Triton specs keep the gfx90a spec's constants, warps and stages with
  target `cuda:90:32`; nvcc specs keep the gfx90a spec's defines, block and arguments.
- `manifests/<entry>.manifest` (each new code object approved by top, listed in C20's `external`):
  written by the build, in the gfx90a manifest form with `target cuda:sm_90:32`: the
  pinned `code-sha256` (the whole cubin), block (Triton: warps x 32), dynamic shared memory, the arguments, the
  constants and provenance. An entry's arguments and constants equal its gfx90a manifest's, but for
  `range32` (32-bit offsets), which only the AMD compiler knows.
- `toolchains.json`: Triton 3.6.0 and 3.8.0 from PyPI (their NVIDIA backend bundles ptxas), and nvcc 13.1 in the
  `nvidia/cuda` devel image pinned by digest.
- `include/hip/hip_runtime.h`: maps the HIP runtime header the own kernels include to `cuda_runtime.h`, and gives
  HIP's 64-lane `__shfl_xor(v, off, 64)` for 1D blocks of whole 64-lane groups (a warp shuffle below offset 32, a
  shared-memory exchange at 32), so every lane reads the value it reads on gfx90a and a butterfly reduction adds in
  the gfx90a order; with it nvcc compiles the own kernels unchanged. Sources that turn floating-point contraction
  off (`#pragma clang fp contract(off)`, which nvcc ignores) build with `--fmad=false`.
- Reproducible nvcc builds: nvcc names every internal-linkage device symbol (CUB's anonymous-namespace objects in
  the vLLM MoE entries) with a module id it generates from the source path, the file's mtime and the compiler
  process's pid. The build instead runs nvcc's own steps (from `nvcc --dryrun`) with the device compiler reading a
  fixed id, `_<first 8 hex of the source's SHA-256>_<len>_<file name>` (manifest line `provenance image ... module-id
  ...`), so a build gives the same bytes on every host, checkout and run.

Entries for Qwen3.6 on one GPU. Its mixture of experts is not here: vLLM's own builds are in `../sm90-vllm034-moe`.

- TP-independent entries, the same shape on one GPU and on two: add_rms_bf16_h_n2048,
  fla_gnorm_rows_bf16_v128_rpb1, moe_topk (Triton); argmax_pack_bf16,
  argmax_pick_u64, embed_gather_bf16, fed_store_i64, guard_argmax, rmsnorm_bf16, rope_table_bf16, zero_fill_16b (nvcc).
- Entries at the one-GPU (TP1) shapes of gfx90a entries specialized to a two-GPU shard: attention 16 query and 2
  KV heads, GDN 16 key and 32 value heads, conv channels 8192, shared-expert intermediate 512, fused GDN
  projection row 12352, attention projection row 9216, router row 1281, GDN state 524288 floats per sequence. Each
  spec's reason names its gfx90a entry and the constants that changed; names carry the new shapes (for example
  fla_gdn_decode_bf16_h16_hv32_k128, vua_decode_bf16_qh16_g8_d256_p64_s16, guard_topk_r1281).

vLLM's split attention as vLLM launches it on an H100: `vua_decode_bf16_qh16_g8_d256_p64_s16_i32` and
`vua_reduce_bf16_qh16_d256_s16_st3`, from the same source as the two entries without the last part of the name. The
block table is int32, as vLLM passes it, and both have 3 stages, Triton's default for CUDA. `vua_decode_bf16_qh8_g8_d256_p64_s16_i32` and
`vua_reduce_bf16_qh8_d256_s16_st3` are the same at 8 query heads on 1 key head, the half that each of two H100s has.

For Llama 3.1 8B: `rope_rows_gather_bf16` (nvcc), the gfx90a own kernel of the same name: the step's cosine and sine rows by
position, once a step, exact copies of a startup table's rows.

Built, no declaration names them yet: `gdn_entry_zero_f32_hv16_k128` and `gdn_entry_zero_f32_hv32_k128`, the TP2 and TP1
builds of the gfx90a own kernel of the same source (the GDN decode-row peel's entry zero; its declaration lands next).

The GDN/conv1d family rows (`gdn_rows`, `conv1d_rows`, `state_slots_copy`; no contract yet: the
H100 kernels are data, with no crate and no kernel table, `../../README.md`), at TP1 and TP2 shapes. Per lane:
- GDN: `sgl_gdn_rows_*` (SGLang's tree-verify kernel from `src/sglang_tree`, verbatim; one-row lanes and trees),
  `gdn_post_conv_*` then `fla_gdn_chain{,_fresh}_*` (vLLM's FLA fused recurrent; chains), or the chunked composite
  (`gdn_state_gather_*`, the `gdn_*_bt64` entries, `gdn_state_scatter_*`; long prefill runs).
- Conv: `state_slots_copy_*` then `conv_rows_update_*` or `conv_rows_fwd_*` (vLLM's conv in place on the write slot),
  or `conv_taps_gather_*` then `sgl_conv1d_tree_verify_*_t8/_t16` or `sgl_conv1d_chain_verify_*_t2/_t3/_t4` (SGLang's
  conv on scratch lines; the chain's windows go back through `conv_taps_scatter_*`).
- The accept-side copy (the last kept node's draft slot into its ring slot): `gdn_state_scatter_*` and
  `conv_taps_scatter_*`. The `conv_taps_*` entries are the own `gdn_state_copy` source at one conv slot;
  `state_slots_copy_*` is the own `state_slots_copy` source.

The `gdn_conv_*_v034_*`, `gdn_gather_v034_*` and `gdn_scatter_v034_*` builds have vLLM's `launch_pdl` true, so they wait for a launch before them
(`griddepcontrol.wait`). We start none as a dependent launch: assumption `pdl-wait-first` (`coral/trust/assumptions/pdl-wait-first.md`) says what is believed of the wait then.

vLLM v0.34's GDN mixed step (no catalog contract yet, no deployment binds them): the
launches vLLM's `_forward_core` makes for one step of decode rows (or MTP verify rows) first and prefill rows after,
from plan-written step words, in place on one state slot per request (pool slot 0 the null block). Sources verbatim from
v0.34.0 in `src/vllm034` (`UPSTREAM.toml`):
- `gdn_conv_fwd_v034_*` (causal_conv1d_fn; vLLM's conv state layout `[taps][channels]`, 3 taps, 6 with MTP) and
  `gdn_conv_upd_v034_bf16_cd{8192,4096}_w4_s{4_t2,6_t4}` (causal_conv1d_update for the MTP verify rows, 1 and 3
  drafts; the `_x{12288,6144}` declarations are the same binaries run in place on the q|k|v columns of the projection rows, token
  stride the whole TP1 / TP2 projection row).
- `gdn_sig_v034_*` (fused_sigmoid_gating_delta_rule_update: decode rows, 1-D indices; `_d3`: MTP verify rows).
- `gdn_gather_v034_*`, `gdn_scatter_v034_*` (the chunked prefill's state gather and scatter); between them the FLA chunk
  entries above (`gdn_cumsum`, `gdn_kkt`, `gdn_solve_tril`, `gdn_wy`, `gdn_delta_h`, `gdn_chunk_o`) and `gdn_post_conv`,
  whose sources are byte-identical at v0.34. `gdn_post_conv_gexp_*` is the same source built to give the forget gate as a factor, as
  vLLM builds it in front of FlashInfer's rule (`../sm90-fi-gdn`).
- `gdn_gated_norm_v034_bf16_hv16_v128_z6144_rpb1` (`_fused_gdn_gated_rms_norm_kernel`, vLLM v0.34.0's `fused_gdn_gated_norm.py`): the norm at the end of a
  recurrent layer times its gate, which it reads in the projected row, over half of the heads. vLLM's step launches it; it takes a block of more rows from 265 rows on.
- `gdn_row_compact_bf16_w*_s*` (own, the `gdn_z_compact` source): the q / k / v and a / b row copies vLLM makes with
  PyTorch before its decode-row update (`w2048_s12288`, `w1024_s6144`: q and k read from the projection rows after the
  in-place MTP verify conv, TP1 and TP2).

vLLM v0.34's fused GDN MTP verify step (`fused_gdn_decode_post_conv_mtp`, `src/vllm034/csrc/gdn/fused_gdn_decode_kernel.cu`,
CUDA C++ built with nvcc for sm_90a without fast math): `gdn_mtp_post_conv_f32_vh2_silu_split1`, the kernel at fp32 state, 2 value
heads per key head, SiLU output gate and SplitV 1 (no thread-block cluster), grid `(requests, HV, 1)`, block 256. After the
in-place speculative conv it does in one launch what the verify class otherwise does in eight: the q / k L2 norm, the gates,
the delta rule from the snapshot `accepted - 1` names with each position's state stored, and the gated RMS norm against z.
H and HV are launch words, so one build serves TP1 (16 / 32) and TP2 (8 / 16). Declared in its own `decl/` file (contract,
preconditions, gaps); the by-value strides struct is `structs/gdn_mtp_post_conv_f32_vh2_silu_split1.fields`; the CPU oracle is
coral-kernels-cpu `ops::gdn_spec::gdn_verify_gated_rows`. No deployment binds it yet.

vLLM v0.34's GDN decode-only step (`_forward_core_decode_non_spec`, a step with no prefill and no MTP rows; bound by the
decode classes of `archive/pre-v11-cutover:coral/engines/clean/lower`'s GDN rule, `gdn/packed.rs`): two launches per layer over the projection rows,
no copies.
- `gdn_conv_upd_v034_bf16_cd{8192,4096}_w4_s3_t1_x{12288,6144}`: causal_conv1d_update in place on the q|k|v columns of
  each projection row (row stride the whole `[q | k | v | z]` row; vLLM passes no `out`).
- `gdn_packed_v034_bf16_h{16,8}_hv{32,16}_k128_x{12288,6144}`: fused_recurrent_gated_delta_rule_packed_decode
  (`src/vllm_tree` of `../gfx90a`, byte-identical to v0.34.0's file) at vLLM's sm_90 fp32-state launch (BV 4, 1 warp,
  grid `(V / BV, rows * HV)`), q|k|v read from the convolved projection rows and b, a from the `[b | a]` rows.

**A precondition of `gdn_conv_dec_bf16_h16_hv32_k128`:** a padding lane's position word must be 0 as a whole, lane and position. The
kernel forms the taps' address only for a live lane, but reads the taps wherever the position reaches back far enough
(`src/coral/gdn_conv_dec.cu:43-44, 53-54`). With lane 0 and position 7 it read through a null address on an H100 (CUDA error 700).

**`sgl_conv1d_tree_verify_*` writes a second output:** the table of parents, `retrieve_parent_token`, which it works out from the next-token and
next-sibling tables (`src/sglang_tree/sglang/kernels/ops/mamba/causal_conv1d_triton.py:930, 1364`). A contract lists it as an output, and says that the
row of a padding lane is not written. On an H100 all four builds wrote it exactly in 24 of 24 cases (24 December 2026, a check, not a receipt).

**Accuracy of the gated delta rule and its convolution** (the chunked prefill's launches and `gdn_conv_*`, here and in
`sm90-qwen-fp8`). Each launch is held to the sum of the magnitudes of its products, on its own inputs. A share of the row's largest result
is no bound for them: where a row nearly cancels, the result is small and the rounding is not.

Notation: `u = 2^-24`; `h(o)` is half a bf16 unit at the stored value `o`, at most `2^-8 |o|`; `K = 128`; `BT = 64`; `G` is the decay sum
at the chunk's last token, `g` at a token, `dg` a difference of two. Files are of
`../../../mi210/kernels/gfx90a/src/vllm_tree/vllm/third_party/flash_linear_attention/ops/` unless the table says otherwise. The decay `g` is a
running sum of numbers that are not positive: **inside a chunk `0 >= g_0 >= ... >= G`**. Every bound here asks that of its input.

| Launch | What the source does | Bound of `|o - ref|` |
| --- | --- | --- |
| `gdn_kkt` | `beta k` stays f32 and the product runs as **TF32** (Triton's default for f32 on CUDA), which cuts it to 10 mantissa bits (`chunk_scaled_dot_kkt.py:94-106`). The precision of this product is part of the declaration | `(2^-10 + (K + 2 abs(dg) + 8) u) beta e^dg sum abs(k k)` |
| `gdn_wy` | `beta v` and `beta e^g k` are rounded to bf16 before the product (`wy_fast.py:80-81, 95-96`) | `h(o) + (2^-8 + (BT + abs(g) + 10) u) S`, `S` the sum of the magnitudes |
| `gdn_delta_h`, `v_new` | the state is stored in bf16 as `h`, and the product with `w` reads that rounded state (`chunk_delta_h.py:147-163, 177-183`); `ref = u - w h` | `h(o) + (K + 4) u (abs(u) + sum abs(w h))` |
| `gdn_delta_h`, next `h` and the final state | the decayed values are rounded to bf16 before the product with `k` (`:187-203, 245-253`); `ref = h_c e^G + sum k v_new e^(G - g)` | `h(o)` (not for the final state, which is f32) `+ e^G h(h_c)` (not for the first chunk) `+ sum abs(k) e^(G - g) (h(v) + 2^-8 (abs(v) + h(v))) + (BT + 2 abs(G) + 12) u S` |
| `gdn_chunk_o` | the attention weights `W` are rounded to bf16 before the product with `v` (`chunk_o.py:114-134`) | `h(o) + scale (sum (2^-8 abs(W) + (K + 2 abs(dg) + 8) u e^dg sum abs(q k)) abs(v) + BT u sum abs(W v) + (K + abs(g) + 8) u e^g sum abs(q h))` |
| `gdn_conv_*` | each of the four products is a bf16 product, rounded before the f32 sum (`vllm/model_executor/layers/mamba/ops/causal_conv1d.py`: lines 469 and 1078 of `src/vllm034/` for the `v034` builds, 357 and 920 of the `vllm_tree` above for `conv_rows_*`); the slope of SiLU is at most 1.1 | `h(o) + 1.1 (2^-8 + 5 u) sum abs(x w) + 12 u abs(ref)` |

- A difference of two `g` is rounded twice in the exponent (itself, and times `log2 e`), hence the factor 2.
- Each bound has `2^-126 (1 + n (max abs(a) + max abs(b)))` on top: any of the `n` products' operands may count as 0 below 2^-126.
- `gdn_delta_h` is judged **chunk by chunk, between its own outputs**: `h_c` and `v_new` above are the values it stored (for the first chunk,
  the state it was given). They are exactly what its next product reads, so nothing piles up over the chunks. **The first stored `h` has a
  clause of its own:** it is the given state rounded to bf16, `abs(h_0 - state) <= h(state)`. Without it a wrong first `h` that `v_new`
  then follows would pass.
- **Nothing is declared for the whole chain of launches.** Its error goes through each launch's products again in the next chunk, and a
  bound that follows from the arithmetic grows with every chunk until it says nothing. What is known of the chain is measured (below).

Held to an H100 on 24 December 2026 (checks, not receipts), each launch on its own inputs: random inputs, and the real inputs of
all 30 gated-delta-rule layers of Qwen3.6-35B-A3B-FP8 on a 2,048-token prompt, at 8, 16 and 32 value heads. "Share" is the
worst error as a part of the bound; no case is over it.

| Launch | Cases, random / real | Worst share, random / real | Planted fault and how far over the bound, at the least |
| --- | --- | --- | --- |
| `gdn_kkt` | 54 / 300 | 0.344 / 0.971 | largest element 1 % off: 345 of 345, 3.1 or more |
| `gdn_wy`, `w` and `u` | 54 / 300 | 0.992 / 0.992 | largest `u` 4 bf16 steps off: 354 of 354, 1.6 or more |
| `gdn_delta_h`, `v_new` | 54 / 300 | 0.998 / 0.998 | largest value 4 bf16 steps off: 354 of 354, 4.9 or more |
| `gdn_delta_h`, next `h` and final state | 54 / 300 | 0.998 / 0.995 | largest element of the final state 1 % off: 346 of 354 seen, least 0.83 |
| `gdn_chunk_o` | 54 / 300 | 0.994 / 0.997 | scale argument 2 % too large: 354 of 354, 9.9 or more |
| `gdn_conv_*`, `conv_rows_*` | 222 / not run | 0.976 / not run | one of the four products left out: 222 of 222, 130 or more |

- Shares close to 1 come from the last rounding to bf16, which `h(o)` counts exactly.
- The bound of the final state is the widest one, a sum of magnitudes over a whole chunk: its largest element 1 % off is missed in 8 of 354 cases.
- The clause of the first stored `h` held exactly in all 354 cases: it was the given state rounded to bf16.
- **The chain**, measured against the recurrence token by token in f64. The yardstick is 2^-6 of the row's largest value plus one bf16
  unit, and **what counts as the row decides the answer**. On real inputs with the row taken over one GPU's heads only, 11 of 270 cases
  are over it, the worst 6.68 times (layer 6, 8 heads, where that GPU's part of the token is very small). With the row taken over all heads of the
  token, on all GPUs, none is over: the worst is 0.972 (layer 34); on 23 layers of a second prompt it is 0.762. Random inputs reach 1.58.
- The state the chain hands on is off by up to 35 % of the largest value of a row in layers 0 to 2, in rows that nearly cancel. The 400
  tokens decoded from it stay within 0.34 of the yardstick there and within 0.32 in layers 4, 14 and 25.

**The practical tolerance for a receipt** of the chunked prefill: the root mean square of the error at most 0.01 of that of the reference, over the
whole tensor, for the chain's output, its final state and each launch. The kernels' own library tests with 0.005, on random inputs of its own
(flash-linear-attention, `test_chunk` of its `test_gdn.py`, bf16 too; its main branch, not compared with the pinned commit). On real inputs that
number refuses a right kernel: over all 30 layers and five prompts, 1,260 cases an output on an H100 on 24 December 2026 (checks, not
receipts), the output reaches 0.0079, the final state 0.0053 and `gdn_wy` 0.0095; every other launch stays at 0.0045 or below.

- Refused at 0.01 in every case, by the chain's output: no decay, no `beta`, no `dt_bias`, a scale 2 % off, one token late, a first state with k
  and v exchanged. A first state of zeros was refused in 1,252 of 1,260, a neighbour head's in 1,259.
- **Judge the output, never the final state alone:** after 1,024 tokens a layer has often forgotten a wrong first state.
- Weak at 0.01: one token of 1,024 that is not written to the state (251 of 1,260), and one chunk that reads the state before it (623 of 1,260,
  `gdn_chunk_o` alone). The next point sees both.
- **Random inputs see more, if the state decays slowly** (`dt_bias` around -4, as in the model; 200 and 1,024 tokens, 44 cases). There a right kernel keeps
  to the library's 0.005 (output 0.0045, state 0.0035, `gdn_wy` 0.0024), and every fault of the chain is refused in all 44, the one lost token too, and
  so is the one stale chunk. With fast decay (`dt_bias` around 0) a wrong first state is missed in up to 3 of 35.
- The norm of q and k adds 1e-6 under the root (`gdn_post_conv`). Without it, or with 1e-5, ordinary rows show nothing (0 of 72, at 0.005); with one
  zero row and one row scaled by 1e-4 in the case all 72 are refused.

The expert-split MoE's gated add, `moe_shared_gate_add_bf16_h2048` (own, `src/coral/moe_shared_gate_add.cu`): per element
`routed + bf16(bf16(sigmoid(bf16(gate))) x shared)`, every op rounded to bf16 as vLLM v0.34's eager PyTorch runs
`F.sigmoid(expert_gate(x)) * shared` (`qwen2_moe.py`) and `shared_output + fused_output` (`moe_runner.py`), on each rank
before the MoE's one all-reduce. The routed sum before it is vLLM's `moe_sum` (`sm90-vllm034-moe`).

The ungated MoE combine, `moe_shared_add_bf16_h2048` (own, `src/coral/moe_shared_add.cu`; DeepSeek-V2-Lite): per element
`bf16(shared + routed)`, the f32 sum rounded once, as vLLM v0.34's eager PyTorch runs `shared_output + fused_output`
(`moe_runner.py` l.804). Neither input is written, so the routed sum stays the value `moe_sum` wrote (MoE part 3)
until its last reader.

The shared expert as a row's ninth pick, `moe_pick9_bf16_h2048_e256_k8` (own, `src/coral/moe_pick9.cu`; one GPU with all 257
experts): the router's eight picks and weights of each row, copied bit for bit, then pick 256 with `sigmoid(gate . x)` in f32 as its
weight. vLLM's expert kernels then compute the shared expert as expert 256, without a change to them. vLLM writes this pick on
AMD GPUs only, with PyTorch copies (`rocm_aiter_moe.py`), so there was no kernel to vendor. The source says in which order the 2,048
products are added; none passes more than 21 rounded adds. Then come `expf`, one add and one division, each rounded once to f32; the
pinned compiler joins the last step of `expf` with the add, which is one rounding less. The kernel checks no id: the picks are in 0
to 256 where the router's are in 0 to 255. No plan launches it yet.

The same with none for an unused row, `moe_pick9_live_bf16_h2048_e256_k8` (own, `src/coral/moe_pick9_live.cu`): one word more says how many
rows requests have, and each row after those gets -1 nine times. vLLM's expert kernels take -1 for no expert, so such a row costs none of
their time. vLLM has its router write the -1, from a table of bools (`is_padding`); its router does not know the ninth pick.
`moe_pick9_kept_bf16_h2048_e256_k8` is the same source with one define: the ninth pick of such a row stays 256, for the products without an
order by expert, whose bound of the picks every row then reaches.

The nine picks of a row on two GPUs, `moe_pick9_clamp_e256_k8` (own, `src/coral/moe_pick_clamp.cu`): the router's eight reach both GPUs
as copied bytes, each is held to 0 to 255, and pick 256 stands after them. A number in range comes out as it is. The picks are in
0 to 256 for any bits read, so the expert kernels stay inside the weights. No plan launches it yet.

The input of Qwen3.6's drafter, `mtp_in_bf16` (own): the kernel `q_mtp_in` of `../../images/qwen36.cu`, from that source with that image's flags,
so the object is the image's. In one launch it takes a token's row of the table and a hidden row, normalizes each by 1 plus its weight and stores
the two side by side in bf16. vLLM does this with an embedding, two norms and `torch.cat` (`qwen3_5_mtp.py`, `Qwen3_5MultiTokenPredictor.forward`).
It checks no token, so every captured row needs one of the vocabulary. No plan launches it yet.

Built for Native Sparse Attention, no declaration names it yet (its op enters with the typed `OpSpec`):
`uattn_nsa_bf16_qh16_kvh1_d16_p1`, unified attention of the same source at page size 1 over slot lists.

Error-figure sweeps no declaration names, run only by kernel-litmus: `logf_ftz_sweep`, `logf_ftz_ref_probe` and `logf_ftz_opaque` from `src/logf_ftz_sweep.py` (case `logf_ftz`,
whose CPU test also compares the `logf` fingerprint in the SASS listings of the sweep and the GDN images).

Not here: the plan's all-reduces (NCCL's) and the cross-rank id check (ids_pack, ids_compare), which one GPU does not run; the library
GEMMs (cuBLASLt picks replace hipBLASLt's); vLLM's skinny GEMM (wvSplitK), which is AMD-only (on CUDA vLLM runs those
GEMMs in cuBLAS); unified attention's 2D standby path and the Inductor kernels, which no declaration selects.

Launch note: an object whose `shared` exceeds 48 KB must be launched after raising the function's dynamic
shared-memory limit (5 here: gdn_chunk_o 61440 bytes, fmoe m64 up and down 98304, fmoe m128 up and down 65536).

Generated: every entry `decl/contracts.txt` lists is generated from its Rust contract in `coral-kernels-sm90` (the
kernels written one by one under `archive/pre-v11-cutover:coral/std/kernels/sm90/src/kernels/`, the GDN pieces in `archive/pre-v11-cutover:coral/std/kernels/sm90/src/gdn_parts/`);
a contract states its own grid. Edit the contract.
