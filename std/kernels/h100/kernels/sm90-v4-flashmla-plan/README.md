# FlashMLA's planner for its sparse attention, for H100 (sm_90a)

What vLLM v0.34.0 runs once a step for each kind of DeepSeek-V4-Flash's layers, in front of the first one: it splits the rows' entries over 132 parts, in blocks of 64 entries, from the lengths of the
rows' lists. Adopted unedited; FlashMLA has it at `csrc/cuda_kernels/smxx/decode/get_decoding_sched_meta/`.

| Entry | What | Launch |
|---|---|---|
| `flashmla_v4_sched_window` | the plan over the window's list alone | grid 1, 32 threads, 65,540 shared bytes |
| `flashmla_v4_sched_both` | the plan over the window's list and the entries' | the same |

**The rows of a step.** The kernel keeps four words a row in shared memory, one more in all, so these builds take up to 4,096 rows. It checks no count.

`../sm90-flashmla` has the planner of the dense attention, `flashmla_sched_meta`, which can plan for lists too: five words a row, and slower (26 us for one row where vLLM's recording has 11 for this one).
For the same lengths of lists the two write the same plan.

- `src/plan/`: the two files that `../sm90-flashmla` does not carry (`UPSTREAM.toml`); `src/flashmla` and `src/cutlass` are links to its tree, the same commit.
- `probe/`: how the compiler lays out the by-value parameter; `structs/` is what it said.
- `specs/`, `manifests/`: the recipes, and what `tools/kbuild/cuda_rebuild.py --write` wrote.
