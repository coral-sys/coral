# The 512 largest scores of a row, for H100 (sm_90)

vLLM v0.34.0's kernels, unedited: for each row the places of its 512 largest scores. DeepSeek-V4-Flash picks with them the blocks of its index that a row looks at (`../sm90-v4-index` makes the
scores). Which one vLLM takes hangs on the number of rows of the step.

| Rows | Entry | Launch | Shared bytes |
|---|---|---|---|
| 1 to 8 | `topk_cs8_k512_f32` | grid (rows, 8), a cluster of 8 blocks a row, 1,024 threads | 156,416 |
| 9 to 33 | `topk_cs4_k512_f32` | grid (rows, 4), a cluster of 4 | 221,952 |
| 34 to 64 | `topk_cs2_k512_f32` | grid (rows, 2), a cluster of 2 | 221,952 |
| from 65 | `topk_rows_k512_f32` | grid (rows), one block a row, 1,024 threads | 131,072, and what the kernel declares itself |

**What comes out.** A row of at most 512 scores gets 0, 1, 2, .. and then -1. A longer row gets 512 different places below its length: no score left out is larger than one taken. The places
stand in no order, and of equal scores at the 512th place any may be taken; both can differ from run to run. A negative length counts as 0. The scores are not in the result.

**What a launch needs.** Scores are f32; a row begins at a multiple of 16 bytes and its stride is a multiple of 4 scores. The three cooperative kernels take one argument, a struct of 40 bytes,
and 2,048 pairs (a place and a score, 16 KiB) of workspace a row, which they write before they read. Above 16,384 scores a row takes another way through the first three kernels, above 32,768
through the last.

**Above 64 rows** vLLM has a third kernel, `sampled_topk_kernel`, for steps whose longest row may have 98,304 scores or more (`csrc/sampled_topk.cuh:25`). It is not here: a sequence of 131,072 tokens
has 32,768 blocks. A longer length needs it to stay vLLM's choice; the kernel here stays right, it is only slower there by vLLM's measurement.

- `src/vllm/csrc/`: the six files that the kernels are written in (`UPSTREAM.toml`). `src/inst/` is this project's: a file an entry, which names the one instance, so that an object holds one
  kernel. vLLM compiles the same instances among others in `csrc/cooperative_topk.cu` and `csrc/topk.cu`, the first for sm_90a, the second for sm_90, with the flags that the specs repeat.
- `probe/`: how the compiler lays out the struct, what its pointers are to, and the shared memory that vLLM's own expressions ask for; `structs/` is what it said.
- `specs/`, `manifests/`: the recipes, and what `tools/kbuild/cuda_rebuild.py --write` wrote. Compiler: nvcc 13.1.80 and the CUB of that image.
