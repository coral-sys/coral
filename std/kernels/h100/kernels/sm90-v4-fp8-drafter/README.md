# The first FP8 product of DeepSeek-V4-Flash's drafter

The results of three layers, joined to 12,288 numbers, times a matrix to 4,096: whole on each GPU, for every row of the model's step and of a prompt. The kernels are those of
[`sm90-v4-fp8`](../sm90-v4-fp8/README.md), by the same rules: FlashInfer's for 1 to 31 rows, DeepGEMM's from 32 on, with the tiles that its rule picks for 32, 48, 192, 512 and 2,048 rows. vLLM ran
the builds for 6, 48 and 192 rows in its recordings. The rule's `256x128` for 2,048 rows is the one it ran for prompts.

`tools/kbuild/deepgemm_sm90.py` writes the specs, the texts and `picks.txt` from `deepgemm.json`; the sources are `../sm90-fp8-linear`'s, by link. A set of its own: all builds of a set's shape and its probe stand in
one text, so a shape more in another set would change what is pinned there.
