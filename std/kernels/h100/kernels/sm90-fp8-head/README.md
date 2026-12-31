# The output matrix of Qwen3.6's drafter in FP8

A row of 2,048 numbers times the matrix of all 248,320 words, for up to 32 rows: the drafter's last product, once a pass. No checkpoint stores this matrix in FP8. `coral pin` makes it out of the
checkpoint's `lm_head.weight`, and the drafter alone reads it. The kernels are those of [`sm90-fp8-linear`](../sm90-fp8-linear/README.md), by the same rules, under a contract of their own (`std/kernels/h100-products/src/contracts/products/fp8_head.rs`): FlashInfer's for
1 to 31 rows, with the tiles that its rule picks for up to 16, 24 and 31, and DeepGEMM's for 32.

The passes run one of them at every number of rows, `dgswab_n248320_k2048_b128x32_s8_c1`. On an H100 (28 December 2026) three rounded products with it took 523 to 550 us at 1 to 32 rows. The other
two tiles were at most 5 us quicker at the few rows that the rule picks them for, and the matrix in 16 bits took 1,063 to 1,104.

`tools/kbuild/deepgemm_sm90.py` writes the specs, the texts and `picks.txt` from `deepgemm.json`; the sources are `../sm90-fp8-linear`'s, by link. A set of its own: all builds of a set's shape and its
probe stand in one text, so a shape more in another set would change what is pinned there.
