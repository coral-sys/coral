# FlashMLA's sparse attention for DeepSeek-V4-Flash's steps of tokens, for H100 (sm_90a)

The attention that vLLM v0.34.0 runs in every layer of a step of tokens, adopted unedited: `flashmla_v4_sparse_h64`, one launch between a planner of `../sm90-v4-flashmla-plan` and the join of `../sm90-flashmla`.

| Launch | Entry | What |
|---|---|---|
| 1 | `flashmla_v4_sched_window` or `flashmla_v4_sched_both` (`../sm90-v4-flashmla-plan`) | splits the rows' entries over 132 parts, in blocks of 64 entries, from the lengths of the two lists; once a step for each kind of layer |
| 2 | `flashmla_v4_sparse_h64` | grid (1, 1, 132), 384 threads, 208,896 shared bytes |
| 3 | `flashmla_combine_bf16_s160` (`../sm90-flashmla`) | joins the parts of a row that was split |

**A row's entries** come from two lists of numbers: those of the attention window, and those of the compressed entries. The kernel reads a list up to the row's length alone, and an
entry -1 as none; every other number below the length is a place in the page store, `page x entries a page + place`, and it checks none of them. Both lists are as long as a whole
multiple of 64.

**A page** of `P` entries is `584 P` bytes: first `P` rows of 576 (448 FP8 numbers, then 64 of bf16), then `P` times eight scale bytes, powers of two, of which seven are used, one
for 64 numbers. So the scales do not stand beside their entry. `P` is a launch argument.

**64 heads.** A GPU has 16 of the model's 64. vLLM fills the queries up to 64 and throws 48 results away; the kernel has no build for fewer.

- `src/v4/`: the files that `../sm90-flashmla` does not carry (`UPSTREAM.toml`); `src/flashmla` and `src/cutlass` are links to its tree, the same commit.
- `probe/`: how the compiler lays out the two by-value parameters; `structs/` is what it said.
- `specs/`, `manifests/`: the recipe, and what `tools/kbuild/cuda_rebuild.py --write` wrote.
