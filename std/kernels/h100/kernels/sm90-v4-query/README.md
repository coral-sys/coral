# vLLM's kernel for the queries of DeepSeek-V4's index, for the H100 (sm_90a)

The kernel that vLLM 0.34.0 runs on an NVIDIA GPU before it searches the index of a long text: `IndexerQFp8Kernel` of `vllm/models/deepseek_v4/nvidia/ops/fused_indexer_q_cutedsl.py`, written in
CuTe-DSL. For other GPUs vLLM has one in Triton with the same rules (`common/ops/fused_indexer_q.py`).

| Entry | Built for | Grid | Block | Shared bytes |
| --- | --- | --- | --- | --- |
| `v4_index_query_h64_d128_c1_f32` | one head at a time in a thread, vLLM's below 512 rows; the heads' weights in f32 | 4 blocks a row | 128 | 0 |
| `v4_index_query_h64_d128_c4_f32` | four heads at a time, vLLM's from 512 rows on; the heads' weights in f32 | a block a row | 128 | 0 |

- **What it computes:** 64 heads of 128 numbers a row. The last 64 of a head are turned by the row's position and rounded to bf16; each head is rounded to FP8 with one power of two; and each head's weight is multiplied, in
  f32, by that power and by `scale`, one over the root of the row's 8,192 numbers.
- **Parameters:** each tensor is a struct passed by value, of which the kernel reads the pointer and the steps from row to row and from head to head (`structs/<entry>.fields`, generated). The number of rows stands in it too and is
  read by neither build: a row fills whole blocks. The kernel was built for steps that are multiples of 16 (the queries and the codes), 8 (the table and the weights) and 4 (the results).
- **Against the Triton one, MEASURED** on an H100 (29 December 2026, 21 layers a step, both in one program, one behind the other, each twice): 37.6 us for 159.2 at 4,096 rows, 21.2 for 80.3 at 2,048, 4.5 for 21.2 at 512, 1.7 for 2.0 at 8. Of
  33,554,432 codes and 262,144 weights at 4,096 rows none differs, nor at any other of its eight sizes. Those were the two builds for
  weights in bf16, as vLLM has them. These are the same source with the one other type. `_c1_f32` beside the build for bf16, on an H100 the same day: no code and no weight differs at 1 to 32 rows, given the same weights.

Files:

- `src/vllm034/`: the vendored files, never edited: vLLM's kernel, what it imports of vLLM, and `quack/dsl` of quack-kernels 0.6.5, which sets how a CuTe tensor is indexed. Each is pinned in `src/UPSTREAM.toml`.
- `shim/`: this project's empty package inits, and in the place of two modules of vLLM's warm-up a `kernel_launcher` that compiles the kernel with vLLM's own inputs and options and launches nothing. The heads' weights
  alone have the format of the launch: the kernel turns them into f32 before it uses them, whatever they are.
- `specs/`: vLLM's call, with 64 and with 512 rows, by which it picks the build, and `says`, how `tools/contract-scaffold` reads that call: each tensor's format and the names of its sizes, and which of them are constants of the build. `structs/<entry>.roles`: what the kernel does through each pointer, written by hand.
- `manifests/`, `structs/<entry>.fields`: written by `tools/kbuild/cuda_rebuild.py`. `toolchains.json`: CuTe-DSL 4.8.0, the wheels that vLLM 0.34.0 installs.
