# The FP8 products of DeepSeek-V4-Flash at the steps over draft tokens

DeepGEMM's block-FP8 product for the shapes of `../sm90-v4-fp8`, with the builds that its rule takes on 132 cores for 33 to 64 rows and for 192: the steps of 8 and of 32 requests with five draft tokens each (48 and 192 rows),
and those of the drafter (40 and 160). vLLM took the same builds in its recordings at 48 and 192 rows. A step of one request has 6 rows, which the builds of that set do.

`tools/kbuild/deepgemm_sm90.py` writes the specs and the texts from `deepgemm.json`; the sources are `../sm90-fp8-linear`'s, by link. It is a set of its own because all builds of a shape
stand in one text: a size more there would give each object of that set other bytes.

A step of 48 rows on the build for 512 is right too; by the rule's own estimate it takes 1.6 to 3.3 times as long, one of 192 rows 1.3 to 1.8 times.
