# The scores of DeepSeek-V4-Flash's index, for H100 (sm_90a)

In 21 of the model's 43 layers a row of a sequence looks at the 512 closed blocks of four tokens that suit it best. This set scores the blocks; `../sm90-vllm034-topk` picks the 512. Both kernels
are DeepGEMM's (vllm-project/DeepGEMM at the commit that vLLM v0.34.0 pins), unedited; vLLM runs them in a step of tokens.

| Launch | Entry | What |
|---|---|---|
| once a step | `v4_index_plan_r32`, `v4_index_plan_r2048`, `v4_index_plan_r4096` | which of 132 blocks scores which part of which row; up to 32, 2,048 and 4,096 rows; grid 1, 32 threads |
| each layer with an index | `v4_index_score_h64_p32` | the scores; grid 132, 640 threads, 143,428 shared bytes |

**A score** of row `q` and entry `j` is the sum over 64 heads of `weight[q][h] x max(0, query[q][h] . codes[j]) x scale[j]`: queries and codes are 128 numbers of FP8, weights, scales and scores
f32. The query's own scale is not an input: it has to be in the weight.

**A page** is 32 entries: 32 rows of 128 codes, then 32 scales of f32, 4,224 bytes. vLLM's pages have 64 entries; the page is the one template argument in which this build differs from the one
that vLLM's server compiles, and DeepGEMM takes 32 or 64. Two pages of 32 make one part of the product.

**What a launch reads and writes beyond the entries that there are.**
- Lengths count entries. A row is scored in groups of 256: a row of `n` entries gets `256 x ceil(n / 256)` scores, those past `n` made of whatever its last page and page 0 hold. So the row
  stride of the scores is a multiple of 256, and whoever picks from them needs the length.
- Behind a row's last page the kernel reads page 0. Page 0 is always read, whatever the table says.
- A row of no entry gets no score and is not read. The kernel checks no page number.
- The plan is 133 pairs of u32, a row and a part of 256 entries, the last pair the end. The scorer trusts it, and it holds for one list of lengths alone.

**The four tensor maps** are parameters of their own. Two of them lie over the pool, codes and scales of the same pages, so the pool is read in two formats. Their sizes stand in the spec's
`maps_note`. One of them is the pool's number of pages, which no argument holds. A target has one pool and states that number in both maps, in a `family` block; none has yet, so the manifest says
128 bytes for each map. A pool of another size is refused where the server opens it, and by the contract.

Both kernels wait for a launch before them (`gdc_wait`). We start none as a dependent launch: `trust/assumptions/pdl-wait-first.md`.

- `src/index/`: what the two read and `../sm90-fp8-linear` does not carry (`UPSTREAM.toml`); `src/deepgemm` and `src/cutlass` are links to its trees, the same commits.
- `src/inst/`: the text that DeepGEMM compiles at run time, one file an entry. The plan's for 32 rows is what vLLM's server compiled on an H100, line for line, behind our two lines of comment.
- `specs/`, `manifests/`: the recipes, and what `tools/kbuild/cuda_rebuild.py --write` wrote. The flags are DeepGEMM's own; the compiler is this repository's nvcc 13.1.80, vLLM's server compiles with NVRTC 13.0.88.
