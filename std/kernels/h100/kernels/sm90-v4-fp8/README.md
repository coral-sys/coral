# DeepSeek-V4-Flash's FP8 products on the H100 (sm_90a)

The kernels of [`sm90-fp8-linear`](../sm90-fp8-linear/README.md), which says what they compute and which one vLLM v0.34.0 picks, at the widths that this model has on each of four GPUs.
The sources are that set's own, by link. Built from `deepgemm.json` by `tools/kbuild/deepgemm_sm90.py`: for 1 to 31 rows FlashInfer's `fp8_gemm_kernel_swapAB` (`dgswab_*`), from 32 on
DeepGEMM's `sm90_fp8_gemm_1d2d_impl` (`dg1d2d_*`), each with the tiles that its own heuristic picks for 32, 512 and 2,048 rows. The product by groups (below) is
DeepGEMM's at every number of rows, with builds for 16 and 64 rows too. `picks.txt` has the rows of each.

| Shape (out, in) | Where |
| --- | --- |
| 1536, 4096 | attention: the query's first product (1024 out), then key and value (512); whole on each GPU |
| 8192, 1024 | attention: the query's second product, 16 of its 64 heads; the index's query, whole on each GPU |
| 4096, 2048 | attention: the output's last product, 2 of 8 groups in |
| 1024, 4096 | the shared expert's gate and up, a quarter of each |
| 4096, 512 | the shared expert's down, a quarter in |

The output's first product multiplies each of two groups by a matrix of its own (DeepGEMM's `fp8_einsum`): 1024 out, 4096 in, `*_g2_n1024_k4096`. The rows of a step are rounded by `act8_mn_bf16_e4m3_g128_ue8m0`
of `sm90-fp8-linear`, the scale of a group rounded up to a power of two, as the model's authors do and vLLM does.
