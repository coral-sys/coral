# coral-tpu-sim

## Role
The whole server of the TPU targets with small models and without a chip: the command, the start with real files, the plan verifier, the backend, the session and the server's own loop. The chips are eight simulated ones (`tests/simulated-programs`), which evaluate the emitter's own texts on the CPU.

**These are not the texts of the served target `tpu`.** Those are frozen, from an earlier emitter, which is not in this tree; the texts here are of the small models and come from the emitter of this tree. The small Llama of `src/llama/twin.rs` has a server made of `tpu-v6e`'s application, so its requests are taken in as there; all other servers are still made of `tpu`'s. The simulated chips of all call themselves v5e.

There are three small models: a Llama, a Gemma 3 (`src/gemma.rs`), whose layers see the whole text or the last 16 places, and one of DeepSeek-V2's (`src/deepseek.rs`), with latents in the pool and experts beside a shared block, whose steps are one program each. The Gemma is there a second time with two stores behind windows (`src/gemma/two_windows.rs`), as DeepSeek-V4 has them. Their plans have the served form: cut into eight ranks, with neighbouring units merged (`src/merged.rs`). The Llama is there a second time as eight v6e chips are to serve it (`src/llama/twin.rs`): 256 requests with page lists much longer than they need, step sizes of 32 to 2,048 rows, one program for a step of answers, and the token of the step before taken on the chips where the host says so. A third form is there for what has to be refused: ranks with a program an operator (`src/llama.rs`). Every answer is compared with a separate program of the model (`src/model.rs`), on prompts whose words no rounding can change (`src/sure.rs`).

Where to start: `tests/merged_faults.rs` and `tests/ranks_faults.rs`, what the start refuses.

| Tests | What they show |
| --- | --- |
| `both/`, run by `merged_<name>.rs` | the server opens, and one changed byte of a file is refused; right words in steps of each size, for ten requests together, for a shared beginning and with too few pages; a row of NaNs ends its own request alone |
| `twin_plans.rs`, `twin_words.rs`, `twin_pages.rs`, `twin_lists.rs` | the Llama as eight v6e chips are to serve it: the plan check takes it, with one program for a step of answers at 32 to 256 rows; up to 256 requests at once with every step size, counted; prompts that go in by pieces beside a hundred running requests; a beginning of 66 pages found again; 120 requests that want more pages than there are; long lists beside a hundred short requests. Each has its words |
| `twin_draws.rs`, `twin_draws_refused.rs` | forty requests that draw among eighty that do not have the words that they have alone; planted, the two plans of each size in the wrong order, and the session refuses who draws |
| `twin_fed.rs` | the same server with steps of answers that never see the host's token: each takes the pick that chip 0 kept, and the words are right |
| `twin_store.rs` | the store of that server promises the compiler that no slot comes twice, and keeps it in steps with free rows; rows without a slot that all stay at -1 are refused by that name |
| `twin_few.rs` | steps with prompts for at most 32 requests have programs of their own: more than 32 go by the ones for 256; a row takes its token from a pick behind the 32nd, and the picks that such a step has no row for come back unchanged. A plan for 32 that is said to take 255 does not start, and a batch of more requests than its lists is refused, after which each has its words by smaller ones |
| `twin_cuts.rs` | prompts cut at any row, inside a page, with two steps under way: chats of four turns have their words and find all that they had |
| `twin_seen.rs` | faults of that server that nothing refuses, each seen in the words: page lists right for the first 32 requests or for the first 64 pages alone, pages read before the step has stored its rows, a layer whose rows are not kept, and a step that takes the last picks where the host gave the token |
| `twin_faults.rs`, `twin_sick.rs` | the same server's start refuses, each by its own reason, parts or weights exchanged inside a step of one program, a pointer twice or left out, a missing text, a token or a page list less, and a program made for other chips; a row of NaNs in a prompt or in an answer ends its own request alone, with more than a hundred others in the step |
| `ranks_faults.rs`, `ranks_places.rs` | a wrong slice, a wrong join or exchanged chips are refused before a program runs; each chip holds its own part, byte for byte |
| `merged_faults.rs` | weights or parts exchanged inside a merged unit, a pointer named twice or left out, a missing text, and programs whose file or data differ from the contract, are refused |
| `whole_plans.rs`, `whole_beside.rs`, `whole_pages.rs` | the Llama with a step of answers as one program: the plan check takes it, its words are those of the form with a program a layer, drawn ones too, and right with too few pages |
| `whole_faults.rs` | inside that program an attention that reads before the step has stored its rows, or a layer whose store is left out, changes the words. No check refuses it, and with old numbers in the pages the first word is still right |
| `deepseek_plans.rs`, `deepseek_opening.rs`, `deepseek_words.rs`, `deepseek_pages.rs` | the small DeepSeek over eight ranks with one program a step: the plan check and the check of the programs' data take it, the mesh opens, and its words are right, for a prompt longer than a step and with too few pages too |
| `deepseek_pool.rs` | each chip's pools, read back as the session ends, have the latent and the turned key of every position within the limit that rounding gives, the same bits on all chips; what is left free beside them was written by nobody |
| `deepseek_faults.rs`, `deepseek_sick.rs` | another rank's weights or pool, the key for the latent and a pool of floats are refused; the gain left out, an attention that reads before the store and a chip's own choice of experts are seen; a row of NaNs ends its own request alone |
| `gemma_plans.rs`, `gemma_tables.rs`, `gemma_words.rs`, `gemma_seen.rs` | the small Gemma: a step is one program, and each of its two stores goes by its own page table; right words with one and with two steps under way; an attention that reads before the store, or a store left out, changes the words |
| `gemma_two_windows.rs`, `gemma_windows_seen.rs` | the Gemma with two stores behind windows of 16 and 8 places: the same requests have their words with one and with two steps under way, when texts outgrow both windows, pages go round, a beginning is found again and clients hang up in the middle. Planted behind all checks, a window's page that another request has already: the words change |

**A sick row.** A second set of chips gets the very same calls without the NaNs, so every row stands at the same place of the same step. The tables of the steps say which rows and positions of pages are the sick requests'. Of all others each result and page is bit for bit the same on both. A number or a NaN that a program lets into the next request's row is seen there (`deepseek_sick.rs`). A row whose scores are NaNs has three different experts of the sixteen, the same on all chips, in the four orders of NaNs that were tried: first, last, and two in which each chip has an order of its own. That it holds in every order is read from the text: it sorts the numbers 0 to 15 by integers made of the scores' bits, and any two integers can be compared. A score that is a NaN goes first, of either sign, so its row takes that expert, has no numbers and no word. A head that does not mark a sick row is planted: its request then has words, and that is seen. Two servers cannot be compared so: the recurrent step rounds its memory by a request's place in the step.

**Copies.** Where every rank keeps a copy of one value, by the plan's certificate, the chips compare the copies after each run (`texts::copies`). They work a sum over the chips out once, so this holds the program's text to account and says nothing of a real collective.

**What it does not show:** speed, memory in use, that XLA keeps a text's meaning, the pinned kernels of the attentions (the texts here use plain operations), the order that a real queue gives two steps in flight, and the served sizes and pins. A page that nobody has written holds NaNs, so a row that reads one has no word; a page that was used before keeps its old numbers.

`CORAL_SIM_NANS=1` makes the chips write down which program first gives a NaN.

## How to run it
The chips compute every number of a program's text, so the tests want the two test crates compiled with optimization; without it a step of 2,048 rows takes many seconds. `Cargo.toml` is read by every proof, so it is said on the command line:

```
cargo test --config 'profile.test.package.coral-simulated-programs.opt-level=3' --config 'profile.test.package.coral-tpu-sim.opt-level=3' -p coral-tpu-sim --test twin_words
```

## Trust
Plain Rust, outside the claim. `strata.toml` refuses a build that ships and reaches it.

## Entry points
`server::target`, `root::open_for`, `texts::all_of`, `chips::SimulatedMesh`, `chips::Programs`, `client::start_for`, `model::WordProgram`.
