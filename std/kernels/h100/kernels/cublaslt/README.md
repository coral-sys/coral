# cuBLASLt kernel ids (H100)

One library-call manifest per (product, row bucket) under `manifests/`, each carrying the bucket's serialized
`cublasLtMatmulAlgo_t`. They are recorded on an H100, never edited by hand; `tools/kbuild/lt_rec.py` records new ones
and tries each. Most of those here were recorded by an earlier program that is not in this tree, "the first recorder"
below; a manifest's `provenance recorder` line says which (`kernel-litmus cublaslt_record` is the first one).

The first recorder's picks have these bucket tops: 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 36, 48, 64, 72, 96, 128, 144, 192, 256, 384, 512, 768,
1024, 1536, 2048, 3072, 4096, 6144, 8192, 16384, 32768, 65536. A product's buckets are `(previous top, top]` up to its row limit. `lt_rec.py` has the powers of two alone.

- `products.txt`: the products, one per line;
- `library`: the pinned library, `<file name> <sha256> <version>` (a pick is valid only for the library version it was
  recorded on, so each pinned library has its own manifest set). `library-files` is the same file and digest in the form
  that a server reads.

Most contracts that call the picks are in `std/kernels/h100-products/src/contracts/products/matmul.rs`. A pick gets there by its
line in `std/kernels/h100/builds.txt` and `contract-scaffold sync` (`std/kernels/h100/README.md`, "A contract more"). These have no line
there, so no contract calls them: Gemma 3's (`lt_g3_*`), those of packed rows (`lt_*_pk`, `lt_q36_ba`), `lt_q36_tp2_shared_*`,
`lt_dsv2_gate_up`, `lt_dsv2_kv_b` and `lt_warmup`.

A server opens cuBLASLt only from the pinned library's bytes, and of the picks only those in its own list
(`std/devices/h100/picks.txt`, or the `picks.txt` of `engines/deepseek4/h100-pins` and `engines/qwen36/h100-fp8-pins`).

Addresses: operands A, B and D start at a multiple of 16 bytes, and the workspace of a pick that has one
(`family lt-workspace-max` above 0, split-K picks among them) at a multiple of 256. Else `cublasLtMatmul`
refuses the call: status 15 for an operand, 7 for the workspace. Measured on the pinned library on 24 December 2026, 8 picks (4 with a
workspace: 4, 65,552, 524,304 and 2,064,400 bytes), one pointer moved at a time by 2 to 256 bytes: every offset of an
operand from 16 on ran, no offset of the workspace below 256 did, and each call that ran gave the bytes of the unmoved one.

Recording, on one H100 (BF16 products with a BF16 or FP32 result, one or a batch of them side by side), by `tools/kbuild/lt_rec.py`. It needs numpy, the driver and the pinned library, and no Coral build:
1. Put the products' lines, as in `products.txt`, in a file. In place of the most rows a line may name edges, as `8192,12288,16384`: then it records the classes between these.
2. `python3 lt_rec.py --dry MANIFESTS` runs the same program over a made-up library on any host: it gives the recorded manifests of six products again and sees its planted faults.
3. `env -u LD_LIBRARY_PATH python3 lt_rec.py LIBRARY PRODUCTS OUT` records, tries each pick at both ends of its class, and times it there.
   Of some rows the sum without its largest term has to be refused, or without one for each 4,096 begun of a longer sum: of 10,944 terms one lies inside the bound.

Both recorders keep the first heuristic candidate (workspace up to 32 MiB) that the library's check admits at the
bucket's bottom and top and that does not reduce split-K partials in place. Split-K picks are kept.

**What the first recorder's runs tried.** Each section below names a run of December 2026. In each, a changed word of an algorithm
was refused, every pick passed that program's four checks at both ends of its bucket, and the planted controls were refused on
each new pick, where the section says nothing else. All were on the pinned library.

## DeepSeek-V2-Lite at 16,384 rows

On 28 December 2026 (Seattle) `lt_rec.py` recorded the eight products of its prompts for 8,193 to 16,384 rows on an NVIDIA H100 80GB HBM3. Five
have the algorithm of 8,192 rows; `lt_dsv2_q`, `lt_dsv2_gate_up_cat` and `lt_dsv2_router_f32` have one of their own. All were right at 8,193 and 16,384 rows, and the
planted fault was seen in each; for `lt_dsv2_down` that took three lost terms. What was judged that day was the last of 37 launches over one fill; the program judges the first since.

## DeepSeek-V2-Lite's queries and latents as one product

On 29 December 2026 (Seattle) `lt_rec.py` recorded `lt_dsv2_q_kv_cat`, 3,648 results of 2,048 terms, for 1 to 16,384 rows on an NVIDIA H100 80GB HBM3. All 15 were right. The ten up to 512 rows are
kept: there 27 joined products took 0.10 to 0.13 ms less than the 54 that they stand for; at 2,048 rows they took 0.02 ms and at 8,192 0.34 ms more. With the launch behind them, which reads their row and writes the queries to rows of their own, it was 0.129, 0.120, 0.101, 0.118, 0.128 and 0.103 ms less at 1, 8, 16, 64, 128 and 512 rows.

## Planted controls on the H100

On 14 December 2026 the first recorder's program ran two planted controls, drop-one-term and BF16-partial, on the own output of
each of the 388 picks of that day, at its bucket's top row count, and judged eight sampled elements per control under the
unsplit relation:
- Every pick's own output was accepted.
- drop-one-term was refused on all 388 picks.
- BF16-partial was refused on all but the 14 `lt_g3_down_*` picks.

From the Qwen3.6 EP2 run below on, drop-one-term was the only control.

## Qwen3.6 BF16 picks (12-16)

The 64 picks of the Qwen3.6 BF16 products (`q36_router`, `q36_tp2_qkvz`, `q36_tp2_qkv`, `q36_tp2_ba`, `q36_tp2_head`)
were recorded on 16 December 2026, in a run of 92. The 28 picks of the GDN b/a projection (64 x 2048) and the TP2 out
projection (2048 x 2048) were dropped before committing: those shapes are dsv2_router's and dsv2_o's, and a pick is
chosen by shape.

DeepSeek-V2-Lite's router (`64 x 2048`, `dsv2_router_f32`) is recorded with an FP32 output: 14 more picks. Recorded on an H100 80GB
HBM3 on 25 December 2026 by `tools/kbuild/lt_rec.py`; each pick ran at both ends of its class, twice.

The shared expert's gate (`1 x 2048`, `q36_shared_gate`) is recorded with an FP32 output: 14 more picks. With a BF16
output at `n = 1` the library's candidates need odd workspace sizes, and the pinned matmul refuses every one of them
(vendor error 1). With FP32 the matmul runs. Above 4 rows, the top row's candidates are refused at the bucket's bottom,
so the recorder also tries the bottom's candidates.

## LM-head picks to vLLM's default batch (12-16)

The heads run on emitting rows: requests x (drafts + 1). vLLM serves up to 256 sequences by default, so `q36_head` and
`q36_tp2_head` go to 1024 rows (3 MTP drafts) and `dsv2_head` to 256. That adds 9 picks: buckets 256, 512 and 1024 of
each Qwen head, and 64, 128 and 256 of `dsv2_head`. The run recorded all 31 buckets of the three heads. The 22 buckets
already pinned chose the same algorithms as before, so only the 9 new ones were committed. The queue flagged another
process on that GPU during the run. That changes only the step timings: a pick is the library heuristic's candidate
that passes the checks.

## Qwen3.6 EP2 shared-expert picks (12-16)

The shared expert of the Qwen3.6 EP2 deployment is split across the two ranks, as vLLM v0.34's `Qwen3NextMLP` splits it
(`MergedColumnParallelLinear` gate/up, `RowParallelLinear` down). Each rank runs two products: `q36_tp2_shared_gu`
(512 x 2048, the gate and up halves) and `q36_tp2_shared_down` (2048 x 256, the down projection over its 256 columns).
Neither shape collides with another product's. There are 28 picks (14 row buckets each, up to 8192 rows). Every pick has
workspace 0 (no split-K).

The GPU queue saw one foreign process on the GPU during each of two runs. The two runs' logs and manifests are
byte-identical, so it changed no pick.

## Gemma 3 27B TP1 head (12-16)

`g3_head` is the full-vocabulary head (262208 x 5376, BF16). It runs on emitting rows only, one per request, up to
vLLM's default 256 sequences: 9 picks, buckets 1 to 256.

## Qwen3.6 packed GDN rows (12-16)

`q36_qkvz_pk`, `q36_ba` (D's rows 12352 apart) and `q36_tp2_qkvz_pk`, `q36_tp2_ba_pk` (6176 apart) are the dense GDN
projections writing their columns of one packed row per token (`dense_ldd` in `products.txt`). 56 picks, 14 buckets from 1
to 8192 rows each, recorded on an H100 with the pinned library as the nvidia-cublas 13.2.0.9 wheel ships it. The checks
judged exactly D's written n x m elements, and every other byte of D's span was required to keep its poison.

Against vLLM 0.34's own launch (torch `F.linear`, compact output) on the same host and inputs, at every bucket's
bottom and top row count: the outputs are bit-identical (max difference 0), the columns past n stay untouched, and the
median time ratio (pick over vLLM) is 0.90 to 0.95 (0.99 at worst at the bucket tops). Above 256 rows the two qkvz
products use the half-buckets of the next section.

## Qwen3.6 FP8 b/a at its own dense rows

`q36_ba_dense` is the one-GPU GDN b/a projection (64 x 2048) writing a 64-wide buffer of its own; `q36_ba` writes a
packed row (12352 apart). The 14 picks of `q36_ba_dense` were not recorded separately: each
manifest is `dsv2_router`'s for the same bucket (same n, k, types, dense rows and library, so the recorder's input is
the same) under this product's entry name.

The server of the FP8 weights has lists of its own for this product and for the router, `lt_q36fp8_ba_dense` and `lt_q36fp8_router`. Their builds for 4,097 to 8,192 rows are the picks that were recorded for `q36_ba_dense` and
`q36_router` in that bucket, under the lists' names: the same product, matrix by matrix, so the same file but for its first name.

## DeepSeek-V2-Lite dense layer's merged gate/up (12-16)

`dsv2_gate_up_cat` (21888 x 2048, BF16) is vLLM's `gate_up_proj` of the dense layer 0: each token's row is the gate
then the up outputs, as `silu_and_mul` reads it (the older `dsv2_gate_up` is one 10944-row half). 14 picks, buckets 1 to
8192, recorded on an H100 with the pinned library as the nvidia-cublas 13.2.0.9 wheel ships it.

Against vLLM 0.34's own launch (torch `F.linear`) on the same host and inputs, at every bucket's bottom and top row
count: bit-identical output (max difference 0); median time ratio 0.97, at most 0.99 at the bucket tops. Above 256 rows
it uses the half-buckets of the next section.

## Half-buckets above 256 rows: Qwen3.6 qkvz and DeepSeek gate/up (12-16)

The four GDN input projections `q36_qkvz`, `q36_tp2_qkvz`, `q36_qkvz_pk` and `q36_tp2_qkvz_pk`, and DeepSeek-V2-Lite's
`dsv2_gate_up_cat`, have half-size buckets above 256 rows: 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144 and 8192.
That is 50 picks, 25 of them new. The buckets up to 256 rows are unchanged.

Why: with one pick per power-of-two bucket, these products ran up to 1.42x slower than vLLM just past a bucket's
bottom edge. The pick that the heuristic offers at a bucket's top loses after a tile-count step.

How each algorithm was chosen:
- The candidates are the pinned library's heuristic candidates at the half-bucket's bottom+1, middle and top, plus the
  old pick for the whole bucket. The candidates have workspace 0 for the qkvz products and up to 32 MiB for
  `dsv2_gate_up_cat`.
- The choice is the candidate with the smallest worst time ratio over vLLM 0.34 (torch `F.linear`) across five rows of
  the half-bucket. Only candidates whose output equals `F.linear` exactly are eligible.
- The choices were then recorded by the first recorder, which was given the chosen algorithms: each is the one candidate,
  the library's check admits it at both ends of its bucket, and it was tried like any pick.

Against vLLM 0.34's own launch on the same host, at each new bucket's bottom+1, middle and top (30 rows per product,
median of 100 timings): the output is bit-identical. The worst and mean time ratios (pick over vLLM):

| Product | power-of-two buckets: worst, mean | half-buckets: worst, mean |
|---|---|---|
| `q36_qkvz` | 1.35, 1.11 | 1.17, 1.01 |
| `q36_qkvz_pk` | 1.42, 1.10 | 1.19, 1.02 |
| `q36_tp2_qkvz` | 1.40, 1.07 | 1.14, 0.99 |
| `q36_tp2_qkvz_pk` | 1.33, 1.07 | 1.14, 1.01 |
| `dsv2_gate_up_cat` | 1.94, 1.15 | 1.19, 1.03 |

A per-row-count re-pick would reach 0.84 to 1.04. A pinned pick cannot re-pick per row at serve time.

## Llama 3.1 8B (12-24)

127 picks for one H100: `l31_qkv`, `l31_o`, `l31_gate_up`, `l31_down` and `l31_head`, BF16.

- Up to 256 rows: 19 buckets a product, by the tops above. A step is filled up to the bucket's top.
- Above 256 rows: eight classes of exactly one row count, 512, 640, 768, 944, 1280, 1536, 1872 and 2048. A step is filled up to the next
  class, and the pick's line is `rows N-1 N`. No pick takes a count between two classes. The head has none: it stops at 256 rows.

Why classes: above 256 rows the library's own choice falls into 821 stretches between 257 and 8,192 rows for `l31_qkv`
alone, so a pick for a wide bucket is slow at most of its counts, and one for each count is 239 more kernels to record
and judge. In a replay of a recorded request mix, eight classes cost 0.24 % of all GPU time against a pick for each
count, 1.9 % of the steps above 256 rows. That is computed from measured kernel times, not a serving run. The pick of
a class was the fastest of the library's eight candidates at that count, or the library's first where that lay within
2 %, five timings each, on one weight that stayed in the GPU's cache. Timed again over weights in turn, as a step of
32 layers runs them, all 32 are within 2 % of the best candidate. For 25 of the 32 it is the first one.

The 95 picks up to 256 rows are part of a recording of 334; the others of it, one for each algorithm above 256 rows, are
not here.

In the recording of 334, all passed the four checks at the first and the last row count of their line, and the
dropped term was refused on each.

### One H100's half of each product, for two (12-24)

127 picks more, BF16: `l31_tp2_qkv` (3072 x 4096), `l31_tp2_gate_up` (14336 x 4096), `l31_tp2_o` (4096 x 2048), `l31_tp2_down` (4096 x
7168) and `l31_tp2_head` (64128 x 4096), split as the MI210's `lt_l31_tp2_*`. The buckets and the eight classes are those above. The same recorder.

Up to 256 rows each pick is the library's first candidate; a class's is chosen as above. Timed over weights in turn, all but five of those
timed are within 2 % of the best candidate: `gate_up` at 1536 rows is 2.9 % slower and at 32 rows 3.2 %, `qkv` 4 to 6 % at 1, 8 and 32 rows. Faster
ones for `qkv` and `head` up to 256 rows were recorded in the same way and are not here.

DeepSeek-V4-Flash on one of four H100s has 81 picks for eight products (`products.txt`): `v4_router_f32`, `v4_blocks4_f32` and `v4_blocks128_f32` for up to 8,192 rows, `v4_three_of_a_row_f32` for up to 4,096,
`v4_head` for up to 1,024, `v4_head_whole` for up to 256, and `v4_markov`, the product in its drafter's chain, for up to 32. `v4_three_of_a_row_f32` is the compressor's product, the index's compressor's and that of the index's
weights as one of 2,624 columns: each of its picks ran twice on an H100 within the bound of an exact sum, and in a graph of 21 layers it takes 12.2 us a layer at 8 rows for 22.2 of the three.
Each pick of `v4_markov` ran on an H100 at both ends of its class
within the bound of an exact sum, and a changed algorithm word was refused (`tools/kbuild/lt_rec.py`).
