# MI210 RCCL library calls

One manifest per collective a gfx90a program issues through RCCL (`librccl.so.1`, NCCL's C API), in library-call
form: the entry, the target, the pinned library's digest, the `vendor-lib` line and the `family coll` line that says the call, its ranks and
its element type, in the form that the [README of NCCL's calls](../../../h100/kernels/nccl/README.md) gives.

The pin is `RCCL` in `std/devices/mi210/src/pins.rs`: ROCm 7.2.0's RCCL 2.27.7 (`librccl.so.1`), whose gfx90a kernels
sit in its own fat binary. It loads from a sealed memory file against the process's pinned ROCm closure
([`../rocm/closure-files`](../rocm/closure-files)): every library it needs is a closure file already loaded under its
soname, its `libamdhip64.so.7` among them, so it runs on the closure's one ROCm core-10.2 HIP runtime (a cross-version
pairing that the trust assumption `std/drivers/hip` names, tested by the hardware witness mi210-rccl-abort);
the one library it adds to the closure is ROCm 7.2.0's `librocm_smi64.so.1`. ROCm core-10.2's own RCCL 2.32.3 is not
used: its 5120-byte kernel arguments leave the GPU idle about 16.7 ms per TP2 step on MI210 (about 0.75 ms with
2.27.7). RCCL's InfiniBand probe loads the system `libibverbs` unless `NCCL_IB_DISABLE=1` is set, which the open
requires.

| Entry | Call | Operands |
| --- | --- | --- |
| `rccl_all_reduce_sum_h<d>_bf16` (d 2048, 4096; 5376 under the tree) | `ncclAllReduce`, `ncclSum`, bf16 | in place: one buffer read and written, `rows x hidden` elements |
| `rccl_all_gather_w2_vh<s>_bf16` (s 64128, 124160; 16000, 131104, 2359296, 2408448 under the tree) | `ncclAllGather`, bf16 | send `rows x width` read; receive `ranks x rows x width` written, rank `r`'s part at element `r x count` |
| `rccl_all_gather_w2_vh2_i32` | `ncclAllGather`, int32 | the sampled tokens, each i64 as two int32: send 32 words of every rank read; receive `ranks x 32` words written, rank `r`'s part at word `32 r`. Only the part of the rank that sampled is claimed (`word_join` in `src/contracts/rows/collective.rs`) |
| `rccl_broadcast_h1_i32` | `ncclBroadcast`, root 0, int32 | send `rows` read (rank 0's only); receive `rows` written: rank 0's token column on every rank, one word per pick |

Each collective has an entry per row width; every entry is a call of the same library at the same pin. The contracts
(`mi210/src/contracts/rows/collective.rs`) use the `rccl_tree_*` entries of widths 4096, 5376, 16000, 64128, 131104 and 2 alone, so no server
launches the broadcast or an entry under `BANDS`.

A launch digest names the band table that the group runs under, so one call under two tables is two entries. A manifest whose `family coll` line ends in
`tree` is of the table `BANDS_TREE` of `std/devices/mi210/src/collectives.rs`; its entry is called `rccl_tree_<call>`. Every other one is under `BANDS`.

Moving the RCCL version: read again what `ncclCommGetAsyncError` records for a blocking communicator on one node, and the
defaults of the variables named in assumption `std/drivers/hip`.
