# coral-test-plans

## Role

Runs what the plan builders write through the plugins that judge it. Neither a planner nor a model crate may see an op, law or kernel
crate, so these tests live in a crate of their own.

## Trust

Test code only; nothing ships from here. The builders are untrusted, and the checks run here are the real ones.

## Entry points

- `tests/llama_tp1.rs`, `tests/llama_tp2.rs`: Llama 3.1 8B's rows on one and two devices
- `tests/llama_tp2_certificate.rs`: its two-device certificate, through the plan verifier's check
- `tests/llama`: the tests that read the plans of the real Llama 3.1 8B, in a target that builds them once
  (`llama::plans`). `tests/llama` holds the plan verifier's rules and tables, `tests/llama_served` what the engine
  reads of the plans; a new test over those plans is a module of one of them, or of one of those below. A file of its own under `tests` is a program that builds the plans again.
- `tests/llama/llama_values.rs`: the value check on both load plans and the block table's update plans of Llama 3.1 8B
- `tests/llama/table_runs.rs`: those update plans, one for each length of a run: the engine's lengths, and each slot as long as its upload
- `tests/llama/shared_storage.rs`: the one storage a GPU for what a record computes: its size, its one home in the engine's placement, and a buffer placed over one still needed
- `tests/served/declared_kernels.rs`: each served target's plans against what its card's kernels declare: taken as a start builds them, and refused with any one argument of a launch changed. `zero_words` (in `tests` and in `tests/llama`): a word that a contract holds at 0 is held from below too. `tests/kernel_declarations.rs`: what the startup of each card gets for each kernel of its table (`plan/kernel-declarations`, `std/kernels/h100-declarations`, `std/kernels/mi210-declarations`)
- `tests/served/left_in_scratch.rs`: the served contracts whose launches leave each other whole numbers without a range are those that the trust assumption `kernel-contracts` names in limit (8), and `docs/guarantee/50b-what-k-says.md` with it. `tests/served/served_rules.rs`: the rules of one card and of one build, over every served plan.
- `tests/llama/stored_formats.rs`: an operator's format word names the format that its output is stored in
- `tests/llama/worst_case_sizes.rs`: how large a value of a run can get for any prompt, far below what the formats hold, from a committed
  table of the pinned checkpoint's largest weights (`data/llama31_8b_weights.tsv`). `tests/gemma3/worst_case_sizes.rs`: the same for Gemma 3 27B, `tests/qwen36/worst_case_sizes.rs` for Qwen3.6-35B-A3B in 16 bits, and `tests/deepseek/worst_case_sizes.rs` for DeepSeek-V2-Lite, the base and the chat checkpoint; a `weights.rs` beside each reads its table, by `tests/support/weight_sizes.rs`. The scans that hold the tables to the checkpoints are ignored tests, run by name
- `tests/llama/attention_scores.rs`, `tests/gemma3/attention_scores.rs`, `tests/deepseek/attention_scores.rs`: the largest scaled attention score that any prompt can give
  Llama 3.1 8B, Gemma 3 27B and the two checkpoints of DeepSeek-V2-Lite, from their weights (`data/llama31_8b_head_norms.tsv`, `data/gemma3_27b_weights.tsv`, `data/deepseek_v2_lite_score_norms.tsv`, `data/deepseek_v2_lite_chat_score_norms.tsv`) and the errors that the kernel tests allow. An ignored scan each
- `data/act_ranges_fp32.tsv` is evidence: the largest absolute value of each graph node, per layer, of the fp32 reference (transformers) over
  22 teacher-forced sequences of Llama 3.1 8B. `tests/llama/recorded_sizes.rs` alone reads it: it checks the digest and one sentence of
  `docs/guarantee/05i-wrong-numbers.md`, how large each layer's largest attention output is at least.
- `tests/llama/llama_paged.rs`: every attention read and key or value write of those plans, through the plan verifier's checks
- `budget`: how many bytes the uploads of a serving step stage, and the most that they may; `tests/upload_budget.rs` asks it of every target's plans, each model with a few layers of each kind
- `tests/at_open`, `tests/open_table`, `tests/block_writer.rs`, `tests/feed_places.rs`: what a session checks of the plans when it opens, on the
  plans of Llama 3.1 8B and on the test models': a record's places, parameters and keys, pages and request slots, the kept homes and the launches
  packed once; the block table; how a record's block is written, and the feed table in it. Four programs, as the bar stops a program at 30 s
- `h100`, `tests/h100`: the plans of Llama 3.1 8B on one H100 and on two (`two.rs`), from that card's contracts; `qwen36_h100`, `tests/qwen36_h100`: those of the real Qwen3.6-35B-A3B, its 16-bit checkpoint, one
  prompt token a step. Every node has a kernel, the plan verifier takes them with made-up kernels, the bytes on the GPU, and the faults that are refused. Nothing runs on a GPU
- `tests/support/copy_plans.rs`, `tests/tiny/moves.rs`, `tests/h100_moves.rs`: the plans that copy pages and states between the card and the host's memory: what they copy, what each check of `verify_plan` says of them, wrong copies refused by their causes, and their size for Qwen3.6 in 8 bits and Llama 3.1 8B on one H100
- `Ops`, `Law`: the op list and the partition law over it. 
- `tiny`: a two-layer dense model in Llama 3.1's shape at small sizes, so that a whole engine can run on the CPU. Fixed weights
  (`tiny::weights`), plans over the CPU backend's kernels for several requests a record, with paged keys and values
  (`tiny::paged`), what an engine needs of a plan to submit a record (`tiny::record`), and the tokens two
  prompts must give (`tiny::PROMPTS`), and eight for a server test (`tiny::CLIENTS`), with a tokenizer (`tiny::words`). A test model, never a served one
- `tiny::embed`, `tiny::plan`: a table and a sampler, the smallest token model, with a plan for one token of one request
- `tests/feed.rs`, `tests/feed/writer.rs`: plans whose steps may take their token from the step before on the device, the tiny model's and Llama 3.1 8B's cut to
  two layers, on one GPU and on two in every class; without the copy to the second GPU `verify_plan` refuses them. The engine finds,
  writes and checks the table of the fed rows in each of them
- `deepseek`: DeepSeek-V2-Lite at small sizes with made-up weights, on the model's own graph: its plans over the CPU backend's kernels, with a page of
  two widths, and its weights. `tests/deepseek` has them through the plan verifier and in the engine's session, against the tokens and
  last logits of the authors' own code (`tests/hardware/bench/reference`)
- `tests/tiny`: those plans through the plan verifier and on the simulated device, and the tokens against a separate program. `session.rs` there serves
  them in the engine's own session on the CPU backend, with made-up kernels: a test run, not verified. Another small model does the same by one call of `tests/support/cpu_session.rs`
- `authors`: the forward of each new model as its authors' code computes it, over tiny sizes and fixed weights, by hand and apart
  from Coral's graphs and kernels; `tests/gemma3`: Gemma 3's graph walked node by node against it, with planted faults, and in `published_window.rs` against the published code itself at its window of 1,024 tokens
- `gemma3`, `qwen36`: the plans of that tiny Gemma 3, and of a tiny Qwen3.6 with a unit of state a request, over the CPU backend's kernels. `tests/gemma3`, `tests/qwen36` run them
  through the plan verifier and in the engine's own session, whose tokens are the published code's; two requests' states exchanged give other tokens. `tests/gemma3/more_requests_than_slots.rs`: more requests than its 32 request slots through the server's own loop, long prompts beside short ones, clients that leave, few pages. `folded`, `tests/qwen36_folded`, `tests/qwen36_h100/folded.rs`: a stand-in for a kernel that computes the shared expert as one more pick, its weights' places, and wrong places refused
- `tests/support/token_engine.rs`: such plans on the simulated device, record by record, without a session. `start`: what a server's start asks of plans, over the plans of the language-model planner. `tests/support/planner_of.rs`: which planner function each served target uses, held to the target's own plans by `tests/planners_are_the_targets.rs`
- `block`, `tests/block`: a two-layer block-diffusion model at small sizes, the same way: its three plans through the plan
  verifier, and whole requests on the simulated device, each round's block against a separate program
