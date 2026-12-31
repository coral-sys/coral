# vLLM 0.34's hyper-connection kernels for H100 (sm_90a)

What vLLM v0.34.0 runs on an H100 for the hyper-connections of DeepSeek-V4-Flash (hidden 4,096, 4 copies, 20 Sinkhorn rounds), adopted verbatim.
vLLM writes them in TileLang, a Python language; TileLang writes one C++ text for each and gives it to nvcc at run time. The texts are kept here and built
ahead.

- `src/inst/`: the texts, byte for byte as vLLM's own run on an H100 kept them, but for the projection alone, which that run did not use.
  `tools/kbuild/tilelang_worker.py` writes all of them, the same bytes, without a card, from vLLM's `tilelang_kernels.py` and the wheels in `tilelang.requirements.txt`. No gate runs it.
- `src/tilelang/include/`: the headers that the texts read, from TileLang 0.1.12's wheel.
- `src/deepgemm/include/`: the source of DeepGEMM's projection, and `src/cutlass`, by link, what it reads. Its weight goes in through a tensor map of TFLOAT32 numbers:
  the card rounds each f32 number to 11 significant bits as it loads it, to the nearest, ties to even.
- `specs/`, `manifests/`, `toolchains.json`: as in the other sets.

| Entry | What | Grid | Block |
| --- | --- | --- | --- |
| `mhc_fused_bf16_h4096_t2` | mix out, store, and project the copies on the next weights; below 16 rows | rows, 12, splits | 128 |
| `mhc_fused_bf16_h4096_t6` | the same, 16 to 32 rows | rows, 4, splits | 128 |
| `mhc_post_bf16_h4096` | mix out alone: above 32 rows, and after the last layer | rows | 128 |
| `mhc_pre_norm_bf16_h4096_s<splits>` | add the partial sums, make the weights, balance the matrix, mix in, norm | rows | 96 |
| `hc_prenorm_bf16_h4096_t4` | the projection alone, one split: before the first layer, and at any size without DeepGEMM | rows, 6 | 1,024 |
| `hc_tf32_bf16_h4096_s<splits>` | the projection alone with the weight in TF32: above 32 rows, and before the first layer at any size | splits times rows / 64, rounded up | 256 |
| `hc_head_bf16_h4096` | the copies after the last layer as one row | rows | 128 |

**Splits.** The projection leaves a partial sum for each of `splits` parts of the width, and the kernel after it has their number compiled in. vLLM takes 8 up to
32 rows. For the projection alone, on 132 cores, 16 up to 1,664 rows, 4 up to 4,224 and 1 above (`compute_mhc_pre_num_splits`). Every build is right at every
number of rows; a size without its own build has fewer or more blocks than cores, which costs time alone.

Each kernel waits for a launch before it (`cudaGridDependencySynchronize`) ahead of its first read. No kernel reads an index word.
