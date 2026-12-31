# The router of DeepSeek-V4-Flash for H100 (sm_90), and the constants of its experts

vLLM v0.34.0's two kernels that choose six of 256 experts for a row and give their weights, adopted verbatim. Both take `sqrt(softplus(x))` of the router's f32 scores, and
divide the six by their sum, times the model's factor of 1.5.

| Entry | Layers | Kernel | Launch |
|---|---|---|---|
| `v4_topk6_f32_e256` | 3 to 42 | `_dsv4_topk_kernel` (`dsv4_topk.py`, Triton): the six best by score and bias; of equal ones the lower number | grid (rows), 32 threads |
| `v4_table_topk6_f32_e256` | 0 to 2 | `dsv4HashTopkSoftplusSqrt<int, int>` (`topk_softplus_sqrt_kernels.cuh`, nvcc): the six that a table names for the row's token; here the six of each row, copied before | grid (ceil(rows / 4)), 128 threads |

The second reads a score at the place that the table gives. **It stays inside its buffers only if each token is below the vocabulary and each number of the table is below 256.**
It checks neither.

`v4_expert_constants_i32` is this project's: one launch at the head of a step writes what the experts' kernels read and no step changes (`src/coral/v4_expert_constants.cu`), so
that the host sends none of it.

`v4_table_rows_i32` is this project's too: the launch before the second kernel, which gives it each row's six numbers from the table and keeps them in 0 to 255 (`src/coral/v4_table_rows.cu`).

`v4_live_choices_i32` is this project's: the launch before the experts, which takes the choices of the rows that no request has out, as vLLM does in its router, and holds the others in range (`src/coral/v4_live_choices.cu`).

`v4_lists_join_i32` and `v4_lists_unlike_i32` are this project's, for a step in which each of four cards chooses the experts itself: behind the last layer they bring a card's lists together, eight layers a
launch, and, behind one gather, count the numbers that are not the first card's (`src/coral/v4_lists_join.cu`, `src/coral/v4_lists_unlike.cu`). The servers on four cards launch them.

`v4_shared_add_bf16_h4096` is this project's sum of the routed and the shared experts, sm90-qwen's source by link, at this model's width.

The first two wait for a launch before them (`cudaGridDependencySynchronize`, `gdc_wait`). We start none as a dependent launch: `trust/assumptions/pdl-wait-first.md` says what is
believed of the wait then.

- `src/coral/`: this project's kernels.
- `src/vllm/csrc/moe/`: the second kernel's two files (`src/UPSTREAM.toml`). The headers that they read are links to `sm90-vllm034-moe/src`, the same release.
- `src/vllm034_tree/`: the first kernel's file and this project's import shims, so that Triton compiles it without torch.
- `specs/`, `manifests/`: the recipes, and what `tools/kbuild/cuda_rebuild.py --write` wrote.
- `toolchains.json`: Triton 3.8.0 and nvcc 13.1.80.
