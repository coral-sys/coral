# The FP8 products of DeepSeek-V4-Flash at pieces of prompts of 4,096 rows

DeepGEMM's block-FP8 product for two shapes of `../sm90-v4-fp8`, with the builds that its rule takes on 132 cores for 4,096 rows. The rule's builds of the other shapes at this size are pinned already, in
`../sm90-v4-fp8` and `../sm90-v4-fp8-drafter`. vLLM v0.34.0 took both builds here for a prompt step of 3,808 rows on an H100.

`tools/kbuild/deepgemm_sm90.py` writes the specs and the texts from `deepgemm.json`; the sources are `../sm90-fp8-linear`'s, by link. It is a set of its own because all builds of a shape
stand in one text: a size more there would give each object of that set other bytes.
