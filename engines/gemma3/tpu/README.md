# coral-gemma3-tpu

## Role
Gemma 3 27B on a mesh of eight TPU v6e chips, as two targets that the shared startup takes: `tpu-gemma3`, text alone (`tpu_gemma3()`), and `tpu-gemma3-pictures`, with the pictures of a request (`tpu_gemma3_pictures()`). It has the settings and the plans; the card is `server/devices/tpu`, the same as Llama's.

What is proved, believed, only tested and not shown stands on a page for each: [text](../../../docs/guarantee/05k-target-tpu-gemma3.md), [with pictures](../../../docs/guarantee/05k-target-tpu-gemma3-pictures.md). What follows is of the text's target up to the paragraph on pictures.

**It is not served, and no command of a served build knows it** (`UNFINISHED` in `cli/src/lib.rs`). A build for tests starts it, with its flag. `STAND_INS` names what is missing: a run of its 16 programs on v6e chips, answers of it that were judged, and that the values which a request lists before its window are numbers. It has one step under way. Two are refused by name until a run on those chips had them beside the store of its window.

**Coral checks the cut over the chips.** The model's own lines (`HALVES` in `std/models/gemma3`) cut the plan into eight ranks, a chip each, all on the one device. The embedding is cut by its rows and the parts are added; the head reads the same array on each chip.

**Two stores of pages.** The 10 layers that see the whole text have 11,264 pages of 128 positions; the 52 with a window of 1,024 have 1,408, whose old pages go. Up to 64 requests at once, each of up to 131,072 tokens, prompt and answer together, and 1,441,792 for all of them; one step in flight, of 32 to 1,024 rows; no pictures and no draft tokens.

**A step is one program** (`Merging::WholeStep`) where each row gives a token, and else two: the layers, and the head over the rows that a table names. All 62 layers are written out one behind the other in a text; a loop over them is not in this tree.

**A step takes its tokens on the chips** (`FedGemma`): chip 0 keeps those that a step chose, and with two steps under way the next one reads them there. With one the host gives them.

**Each step size has two plans** (`GREEDY_TWINS`): one with the sampler, and one that chooses the largest logit alone, for a step in which nobody draws.

**With pictures** (`src/pictures.rs`), unfinished too, a batch of its own computes a picture's 256 rows, each chip 512 of its 4,096 patches, and leaves them in a store of one kept picture. The next step that reads them, of 512 or 1,024 rows, has all of them at once. The store of the whole text has 6,144 pages there.

## Where to start
1. `src/lib.rs`: the target and what it lacks.
2. `src/plans.rs`: the cut into eight ranks, the two stores and the step sizes.
3. The plan at the published sizes through the plan verifier, planted faults, and what a chip holds: `tests/plans/tests/mesh/gemma.rs`.

## Trust
Plain Rust, no proof. The verified startup checks the bytes and the plan that it is given.

## Entry points
`tpu_gemma3`, `tpu_gemma3_pictures`, `STAND_INS`, `served_plans`, `plans`, `STEP_SIZES`, `kernels_of`, `FedGemma`, `PARTS`, `PAGES`, `PAGE_ROWS`, `REQUESTS`
