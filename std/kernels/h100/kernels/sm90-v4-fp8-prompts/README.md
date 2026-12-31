# The FP8 products of DeepSeek-V4-Flash at pieces of prompts of 128 and 1,024 rows

DeepGEMM's block-FP8 product for the shapes of `../sm90-v4-fp8`, with the builds that its rule takes on 132 cores for 128 and for 1,024 rows. The pieces of 512 and 2,048 rows have theirs in that set.
Two builds that the rule names here are pinned elsewhere: 1,024 outputs at 128 rows in `../sm90-v4-fp8-drafts`, 8,192 outputs at 1,024 rows in `../sm90-v4-fp8`.

`tools/kbuild/deepgemm_sm90.py` writes the specs and the texts from `deepgemm.json`; the sources are `../sm90-fp8-linear`'s, by link. It is a set of its own because all builds of a shape
stand in one text: a size more there would give each object of that set other bytes.
