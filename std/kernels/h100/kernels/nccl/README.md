# H100 NCCL library calls

One manifest per collective an sm_90a program issues through NCCL (`libnccl.so.2`), in library-call form: the entry,
the target, the pinned library's digest (its `code-sha256`), the `vendor-lib` line and one line that says the call:

```text
family coll all-reduce-sum <ranks> <type>
family coll all-gather <ranks> <type>
family coll reduce-scatter-sum <ranks> <type>
family coll broadcast <root> <ranks> <type>
```

with `bf16`, `f32` or `i32` as the type. The line decides; a name that says other than its line is no error, for no program reads a call out of a name. Each has a line in the H100's
launch digests (`src/launch_digests.rs`), which follows from that pin, the tuner's, and the settings that
`std/backends/cuda`'s `nccl.rs` gives a group of the line's size. The row width is not in it. A collective has no code object and no kernel parameters: the call is
`std/backends/gpu`'s `CollCall` (operation, send and receive addresses, element count, element type), run by
`std/drivers/cuda`'s `nccl.rs` under what assumption `std/drivers/cuda` trusts of NCCL. The twins of the MI210 RCCL manifests (`std/kernels/mi210/kernels/rccl`).

| Entry | Call | Operands |
| --- | --- | --- |
| `nccl_all_reduce_sum_h<d>_bf16` (d 2048, 4096, 5376) | `ncclAllReduce`, `ncclSum`, bf16 | in place: one buffer read and written, `rows x hidden` elements |
| `nccl_all_gather_w2_vh<s>_bf16` (s 64128, 124160, 131104) | `ncclAllGather`, bf16 | send `rows x width` read; receive `ranks x rows x width` written, rank `r`'s part at element `r x count` |
| `nccl_all_gather_w2_vh8_i32`, `nccl_all_gather_w2_vh9_f32` | `ncclAllGather`, int32 and f32 | the same with 8 and with 9 numbers a row: a router's two tables, the experts that it chose and the weights, for the GPU that has none |
| `nccl_all_gather_w2_vh17_i32`, `nccl_all_gather_w2_vh18_i32` | `ncclAllGather`, int32 | the same with 17 and with 18 words of 32 bits a row: both tables in one call, 8 experts or, with the shared one, 9, and 9 weights |
| `nccl_all_reduce_sum_w4_h4096_bf16` | `ncclAllReduce`, `ncclSum`, bf16 | in place, on four GPUs, by the tree at every size (the next table says why) |
| `nccl_all_gather_w4_vh32320_bf16`, `nccl_all_gather_w4_vh6_i32`, `nccl_all_gather_w4_vh2_i32`, `nccl_all_gather_w4_vh1024_f32` | `ncclAllGather`, bf16, int32 and f32 | as on two, on four: the shares of the logits, each rank's choice of 512 blocks of the index with their scores, and rank 0's choice of 6 experts and of a draft token, an i64 as two int32, which the other three have none of |
| `nccl_reduce_scatter_sum_w4_h4096_bf16`, `nccl_all_gather_w4_h4096_bf16` | `ncclReduceScatter`, `ncclSum`, and `ncclAllGather`, bf16 | the two halves of the sum of four by rows: rank `q` gets the sum of every rank's rows `q x Q` to `(q + 1) x Q - 1`, and every rank the rows of all; `Q` a quarter of the step's. Both are the plug-in's own kernels (`tuner/sum_four`), which add in the ranks' order; NCCL's reduce-scatter is in no band |
| `nccl_all_reduce_sum_h1_i32` | `ncclAllReduce`, `ncclSum`, int32 | in place: one word a rank, the sum of a broadcast's launch that every rank waits for |
| `nccl_broadcast_h1_i32` | `ncclBroadcast`, root 0, int32 | send `rows` read (rank 0's only); receive `rows` written: rank 0's token column on every rank, one word per pick |

The contracts that call them are in `std/kernels/h100-rows/src/contracts/rows/collective.rs` and, for the experts over two GPUs, in
`std/kernels/h100-experts` and `h100-experts-fp8`; `std/kernels/h100/builds.txt` names the entries that have one. The server of DeepSeek-V4-Flash on four
H100s, `h100-deepseek4-drafts`, is the one served target that runs NCCL. Its sums of up to 4,096 rows run by our own kernels in place of NCCL's
(`tuner/README.md`, "The sum of four GPUs").

**How the bf16 all-reduce rounds.** The manifest names the call, not the algorithm, and the algorithm decides how often the sum is
rounded to bf16. For `n` ranks, `S` the sum of the ranks' magnitudes and `h(o)` half a bf16 unit at the result:

| Algorithm | Roundings | Bound of `|o - sum|` | Same operands at another place of the buffer |
| --- | --- | --- | --- |
| ring (LL, LL128, SIMPLE) | `n - 1`, one at each rank the partial sum passes | `((1 + 2^-8)^(n - 1) - 1) S` | may give another result from 4 ranks on: the rank that begins depends on the place |
| tree | `n - 1`, always in the same order | the same | the same result |
| NVLS (the NVSwitch adds) | one, of the exact sum | `h(o)` | the same result |

At 2 ranks all three are one rounding. **A contract that names no algorithm states `n - 1` roundings, and must not say that a value
depends on its operands alone.** One that states a single rounding pins NVLS: `NCCL_ALGO=NVLS`, or `nvls` for every size in the tuner's
band table. It needs GPUs on one NVSwitch. Left to itself, asked at 128 KiB, 8 MiB and 96 MiB, this library took ring at
all three with 4 ranks, and ring, NVLS and NVLS with 8.

Measured with the pinned library (2.30.7) on 24 December 2026, 4,096 random operand tuples repeated over up to 96
MiB, 9 repeats on every rank: all ranks and all repeats gave the same bits.

| Algorithm | Ranks | Words that depend on their place | Equal to one rounding of the exact sum | Worst error, in 2^-8 S |
| --- | --- | --- | --- | --- |
| ring | 4 | 30 % | 67 % | 2.22 of 3 |
| ring | 8 | 50 % | 50 % | 3.05 of 7 |
| tree | 4 | none | 67 % | 2.09 of 3 |
| tree | 8 | none | 49 % | 2.82 of 7 |
| NVLS | 4 | none | all | 0.97 of 1 |
| NVLS | 8 | none | all | 0.92 of 1 |

Every ring and tree result equals a chain of `n - 1` roundings that begins at some rank.

The entries of one operation and type differ in the row width alone: every one is the same library call at the same pin.
