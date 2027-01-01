# coral-deepseek2-tpu

## Role
DeepSeek-V2-Lite-Chat on 16-bit weights, on a mesh of eight TPU v6e chips: the value `tpu_deepseek2` that the shared startup takes. It has the settings, the plans and the pin of the programs; the card is `server/devices/tpu`, the same as Llama's.

**It is not served.** No command of a served build knows it (`UNFINISHED` in `cli/src/lib.rs`), for the line of `STAND_INS` in `src/target.rs`: no answer of today's programs has been judged on the chips. A build for tests starts it with its flag, and says that nothing served is verified.

**The model graph says how the model is cut** (`std/models/deepseek2/src/ranks.rs`). The plan has eight ranks on the one device, one for each chip. A rank has an eighth of the inner width of the dense layer, of each expert and of the shared block, an eighth of the router's scores and of the head. What is not cut is one node, made once for all ranks: the embedding, the norms, the sums of the residual, the products of queries and latents, the attention with all its 16 heads and the product of its output. Each chip has the whole weights of these. One choice of experts is made for all.

**The pages are dealt to the chips.** A layer has one pool of latents and turned keys, and an eighth of its pages lies on each chip. Free pages are given out from each chip in turn, so that a step reads about as many on one chip as on another.

Up to 256 requests at once, 131,072 tokens each, prompt and answer together; all together have 5,242,880 tokens, 20,480 pages of 256 positions, 2,560 on each chip. Two steps in flight: a step may take its token from the step before on the chips, where the first chip keeps it. A step has 32, 64, 128 or 256 rows with a token of each request, or 512, 1,024 or 2,048 rows with prompts too, these with page lists for all requests or for 32. Each size has two plans: one for any request, and a twin for steps in which nobody draws, whose head takes the largest logit. A prompt is read in pieces, cut behind any token, and short ones go first (`src/policy.rs`). No draft tokens.

## Where to start
1. `src/target.rs`: the target. `src/published.rs`: the configuration of the one model that it serves; another is refused.
2. `src/plans.rs`: the plans with a program an operator, how a whole step is merged, and the step sizes. `src/model.rs`: the room of a position in the pool. `src/policy.rs`: who is read next.

## Trust
Plain Rust, no proof. The verified startup checks the bytes and the plan that it is given.

**Four things are believed of this server that are not believed of Llama's.**
- **Its attention is computed by eight chips together.** Each chip has an eighth of the pages and attends over those; the parts are then put together. That this gives the attention of the whole text is believed of the program (`xla-attention-in-parts`), and no check of the start sees it.
- **What all chips need, each computes for itself.** The contract has ONE node for such a value, so equal bits are believed of all of these, and not of sums alone (`xla-equal-copies`): the embedding, the residual's sums, the norms, the turning, the products for queries and latents, the division that ends the attention, and the attention's output product. If a copy differed, the program would not have done what its contract says, and the claim would say nothing of that run.
- **One kernel is our own.** What a chip finds over its pages is computed by `latent_part`, whose body Coral wrote, with bounds and semaphore checks off (`xla-emitted-text`). A missing wait in it could give one request's numbers to another, and no check of the start would see it.
- **No two rows of a step go to one place of a store.** The 14 programs that attend promise the compiler that, at each of their 27 stores (`xla-kept-promise`); of a program whose promise is false nothing is believed. It is proved of the store by itself, for places that are as its contract says. That each store is handed such places is shown of Llama's programs on v6e, and not of these, since the check takes none of the 14 whole.

## Entry points
`tpu_deepseek2`, `STAND_INS`, `OnMesh`, `made_once`, `plans`, `plans_choosing`, `both_choices`, `whole_steps`, `served_plans`, `ProgramOfStep`, `over_ranks`, `PARTS`, `STEP_SIZES`, `MAX_PAGES`, `PAGE_ROWS`, `published`
