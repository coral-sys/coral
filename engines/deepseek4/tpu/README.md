# coral-deepseek4-tpu

## Role
**Not served, and nothing of it is verified.** DeepSeek-V4-Flash on a mesh of eight TPU v6e chips, cut over the chips by its model graph: the value `tpu_deepseek4` that the shared startup takes. It has how the model is read and cut, its stores, its step sizes, its plans and its settings. The card is the mesh's, by `server/devices/tpu`, and the serving root is V4's own, `engines/deepseek4/tpu-session`.

**What it lacks** `STAND_INS` says: its contracts (`catalog`) are there for every operator and its programs are built (`src/pins_v6e.rs`), and no run of them on chips has been judged. `tests/plans/tests/v4_target.rs` gives its merged units a made-up digest: that speaks of the plans' form and of what the contracts say, and of no program.

What is proved, believed, only tested and not shown stands on [its page](../../../docs/guarantee/05k-target-tpu-deepseek4.md).

Up to 32 requests at once, 40,960 tokens each, prompt and answer together; all requests together share one store of entries, in pages of 128 tokens. Two more stores give a page back once the window of 128 tokens has passed it; what the running requests do not count on there is for chats that wait. How many pages each has, the contracts say (`PAGES`). Each chip has every page, but of the rows of which entries are made only its eighth. Steps of 32 and of 1,024 rows, one in flight; the larger one reads in groups of rows of one request, and the batcher keeps to as many as the plan's own tables have places for.

## Where to start
1. `src/lib.rs`: the target, its stores and settings, and what stands between it and being served.
2. `src/model.rs`: how eight chips read and share the model.
3. `src/plans.rs`: the step sizes, the plans, and the groups of rows.

## Trust
Plain Rust, no proof.

## Entry points
`tpu_deepseek4`, `STAND_INS`, `MODEL`, `LINES`, `PARTS`, `whole_for_a_choice`, `shared_by`, `plans`, `served_plans`, `catalog`, `STEP_SIZES`, `PAGES`, `PAGE_ROWS`, `REQUESTS`, `MAX_REQUEST_TOKENS`
