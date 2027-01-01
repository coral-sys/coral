# coral-server-startup

## Role

The startup that every GPU target of `coral serve` shares. A target gives one value, `Application`, and nothing else but
the functions in it. The startup order itself (command line, banner, pins, serving) is coral-server-command's; this crate
implements its `ServeTarget` once, for every `Application`. It
- looks for the GPUs in the list that the target reads (`Card::gpus`), and refuses one of `--gpus` that is not there, or a
  number of them other than the target's own;
- builds the plans of the pinned `config.json` for these GPUs from the target's kernel catalog, and checks their device
  memory and the place of every persistent buffer, to refuse early (`check_placement`). Nothing rests on that check: the
  plan verifier refuses plans that lay out a persistent buffer differently, and the session's start one that has another
  place;
- where one device of a plan is several chips (`Card::chips`), adds up what lies on each chip at once, by the programs' data, and
  refuses the fullest one by its bytes (`check_chips`), also with the code and the inner values that the programs' manifests name (`src/inside.rs`). Nothing rests on that check either;
- counts the pages of the KV pool where neither the target nor `--pages` names a number
  (`Application::sizing`, which a test that builds a target's plans asks too): it builds the plans for the longest request, sees what they leave of a GPU
  (`Card::card_memory`), and builds them again with as many pages as fit;
- reads each file once, as bytes: the kernels' manifests, only the code objects that the plans' launches name, the
  target's groups, and the checkpoint's files, cut after their headers. Each file of the checkpoint is reported once it
  was read whole (`Pinned::drop_page_cache`), and the program that serves then has Linux drop its cached
  copy. The checkpoint's files are read beside the building of the plans (`src/weights.rs`), all at once and in pieces, by
  eight threads at most. A start that is refused meanwhile ends the reading. Files that are missing or larger than the host's free memory are not begun;
- asks how much host memory this process may still take, before it begins on the checkpoint and the plans (`Card::host_memory`; each card
  that serves asks Linux, `free_host_memory`): the free memory, or less where a control group (of either version) bounds
  it. If it cannot be read nothing is refused here, and the load fails late on a host with too little;
- refuses a load that needs more than that, with each number, once the plans are built (`load_takes`). A load takes
  the files; the scales that startup makes from those in the files; the weight that is on its way to a GPU; a pinned
  ring of 256 MiB for each GPU; its own short slots, which stay pinned; and the host cache of `--host-cache-pages`. The
  weights' other bytes are read where the files have them. The steps' own slots are not in this
  sum: the session counts them and refuses with its own numbers. The last three are pinned, and also have to fit into the
  memory nodes that they come from (`Card::nodes_memory`).
  **Where the card's driver takes each weight as a copy of its own** (`Card::load_holds`, the TPU), nothing is pinned. A
  load then takes the files, the scales, all short copies, of the long ones as many as are on their way at once, and what
  the server itself has (`load_held`). The start says that sum in a line of its own and hands it to the root
  (`OpenRoot`), and the runtime compares it in place of its own sum, which has every weight's copy at once;
- refuses, by the kernel's name, a launch whose manifest no list names or whose object is not there
  (`CardKernels::kernels_not_in`). The verified startup refuses it too, but later and by numbers;
- refuses a machine whose processors lack AVX2, if its sums were compiled for it, as in the server that is handed out
  (`processor.rs`; `tools/served_rustc.sh` gives that flag to the crate of the sums alone). A plain `cargo build` has no such
  flag: its server runs on any x86-64 processor and sums the checkpoint about three times slower;
- hands all of it, as plain data (`coral_plan_schema::open::OpenConfig`), to the target's verified startup (`Root::open`),
  which also starts the session and loads the weights;
- says at the end of each stage how many seconds the start has taken, in a line `<target>: start: <seconds> s: <what has ended>`: the plans
  built, the weight files read, the GPUs open behind the sums and the check of the plans, the weights on the GPUs;
- serves the session over HTTP: `coral-server-worker`'s serving loop with its scheduler (`BatchScheduler`), and the OpenAI
  frontend over the checkpoint's text files (`openai_frontend`, `src/web.rs`). This crate alone brings the two together: the loop
  knows no frontend.

## What a target gives

A target is a card, a model, and what holds for the two together. The fields of `Application` say it:
- the card (`Card`): its GPUs, its kernels' files, its further files and its serving root, the same for every model on it;
- the model, whose crate implements `coral_plan_schema::token_step::TokenFamily`: how its `config.json` is read, which
  tables `coral pin` makes for it, which matrices of the checkpoint `coral pin` also writes in another format
  (`coded_copies`, each into a file of its own; the application names the format, whose crate has the arithmetic), and
  whether a prompt goes in by pieces or token by token. A checkpoint of another model is refused by its kind. This crate
  names no model;
- the pair: the catalog, the function that makes the plans (`PlansOf`), the number of GPUs
  that it serves on and how it runs there (`BootConfig`), what was measured, and the stand-ins.

**This crate uses no planner** (`std/planners`). An application's `plans` calls the one of its choice, and gives the plans with what each is for: `coral_plan_schema::planned::PlannedDeployment`. The planner says which plans run steps and how many, which one runs
after another, what outlives a plan invocation, and which stores of pages there are. The start reads from the plans themselves what they can say, such as which of them write a block table, and refuses a word that does not fit them (`check_uses`). Two planners say it today: that of the
language models (`Plans::planned` of `coral-planner-lm`) and that of block diffusion (`BlockPlan::planned`), which `tests/external/block-diffusion` hands to this start.

A second model on a card is one more constant, and is served under a name of its own.

`BootConfig` says on how many GPUs the target serves, and how (`world`, a `WorldConfig`): the number, the most pages the pool may have for each GPU, the positions of a page, the most plan invocations in flight at once, which the session and the scheduler both get. The rows of a page are those that the model's kernels are built for: two models on one card may differ there, and a kernel with another page refuses the plan by its name. A start on
another number is refused, and the refusal names the target's own. A model that is served on two numbers of GPUs has an application for each, and the command chooses (`cli`). **More than one plan invocation in flight** is one number: `max_in_flight_batches` of `world`, or `--max-in-flight <n>` at a start, 1 without either. The host then sends a step before it has read the tokens of the one before, and the GPU feeds them. It needs plans that take a token on the GPU (the op `FEED_TOKEN` of `coral-plan-schema`). A start with more is refused by name where the host feeds each token, on several GPUs, beside a drafter, and, for a model that keeps states or beside a store behind a window, on a card where no run has shown it to be right (`Card::several_beside_states`, `Card::several_beside_a_window`). No GPU target keeps two: none of their models takes its token on the GPU, so a start that asks for more than one is refused. **The prefix cache** keeps the pages of an answer as with one in flight: once the host has read the token that a step took on the device, the page that the step fills can be kept, so a conversation's next question finds the answer too. If the host never learns such a token, no later page of that request is kept, and `requests_not_reusable` of `GET /metrics` counts it. A model that keeps states finds no answers in any case. Measured with two on Llama 3.1 8B, one H100, at 8 and 32 users (26 December 2026, four pairs a load, a test build that sent the next step before it gave out a first token): a token came 0 to 0.7 % sooner, tokens a second did not rise, and a first token came 5 to 17 % later, since who comes waits one step more. The target `tpu-v6e` has two without the option. **Recurrent states inside a cached sequence.** Of a model that keeps a recurrent state for each request a later request goes on only from a state that stayed. A conversation's last one stays, and one more in each stretch of 32,768 tokens: `--state-every-tokens <n>` says another number, 0 none. Make it no larger: by reckoning on recorded conversations of an agent, 65,536 finds some 3 of 100 tokens fewer where the conversations are short. An agent that cuts or rewrites what it said goes on from the last one before the cut. **The tokens of all who run** (`--running-tokens <n>` at a start; without it, or with 0, there is no limit): nobody gets a request slot beside others unless all of them hold, with 256 tokens to spare for each, no more than so many tokens, in whole pages, and the pages above it are left to the texts that the prefix cache keeps. A request that is longer runs alone. Admission alone goes by it: a running request is never held back, so long outputs can exceed it. A model may keep several stores of pages: those that keep a whole text get the same pages of it, so the limit holds in each. Pages behind an attention window are not counted: a text needs no more there than its window and one step, however long it gets. A prompt may hold some there for tokens that have not gone in yet; what all prompts hold beyond the pages set apart for one plan invocation, the server's loop counts as taken, with or without a limit. Try it where many long conversations run at once and the pages hold more of them than are good for each: fewer run together, so each has its tokens sooner, others wait longer for their first one, and more prefixes of idle conversations stay in the cache. No number was tuned on a card yet.
`BootConfig` also has the decode rules that the target serves. `ServeTarget::rules` tells coral-server-command their ids, and the one
rule that the opened deployment holds is served. A deployment with none of them, with several, or with a rule that is not
among them is refused. A target also gives the longest that a step may take (`step_limit_secs`), which the verified
startup hands to the session's watch. It asserts `BootConfig::right_for` as it is compiled, and a start checks that again
before it reads a file.

Three things follow from the fields, so no target says them twice:
- its options: the shared ones, the root of each group that is `Files::Listed`, and the files of `Card::several` for a
  target on several GPUs (`Application::takes`);
- on how many GPUs it serves: the numbers that have an entry, and only one if its card has no `Card::several`;
- the lines it prints and the names in its refusals: `name`, `Card::called` and the model's.

The value has no default, so a target that leaves out a field does not compile. What was measured with one model on one
card (`Measured`) has to be given anew by each target. A start calls `Root::look_first` before it reads the driver's list
or any file: a variable of the process that the vendor's libraries would misread is refused by its name at once, and the
verified startup checks it again.

A target with a line in `stand_ins` is refused, except for tests: only a start with `--unverified-test-build` goes on,
which only a build with the feature of that name takes, and which says first that nothing served is verified. A plan with
a contract that the card's own kernels do not declare is refused in every build.

`engines/llama31/mi210` is the example. It is in the repository alone, as are the root and the kernels that `Root::open`
needs there, so an application of one's own for such a card needs a checkout. Its tests start a second target, with other
values, through the same startup. `OPTIONS.md` has what an operator can set, what every server says of itself and how it
ends.

## Trust

Plain Rust, no proof. The verified startup checks the bytes and the plan it is given. The model is the one the pinned `config.json` describes, as
the model's crate reads it. The crate names no vendor (`config/lint-rules/vendor-symbols.toml`) and uses no target, root or kernel table
(`config/layers/496-server-startup.toml`).

## Entry points

- `Application` with `BootConfig`, its `WorldConfig` and `DecodeRule`, `Card`, `PlansOf`; `CardKernels`, `Files`, `TargetGroup`, `Several`, `Measured`, `Root` (its `OpenRoot`), `Listed`; `NoSession` and `LoadedSession`: what `Root::open` gives back
- `Application::prepared` with `Setup`, `Application::takes` with `Takes`, `Application::not_opened`, `Application::opened_lines`, `CardKernels::objects_of`, `CardKernels::kernels_not_in`
- `openai_frontend`: the HTTP frontend of a checkpoint for any `ServedEngine`, for the one decode rule of a target's list that the deployment holds; `HttpFrontend`, `ListeningFrontend`, `ReadFile`
- `serve_requests` with `Batching`; `longest`: the most positions of one request, by the model's context and the room of its stores
- `check_uses`: whether a planner's word fits its plans; `check_placement`, `check_chips`, `ChipMemory`, `PlannedMemory`, `load_takes`, `LoadTakes`, `load_held`, `LoadHolds`; `check_points`, `points_allowed`, `Dearest`: a count for speed, on which nothing proved rests; `files`: `named_files`, `MANIFESTS`, `OBJECTS`; `weight_file`

<!-- toolchain-pins: generated by coral/tools/publish.py --pins from the pin files; do not edit -->
## Toolchain

Built and verified with exactly these versions. The linked pin files are the single source of truth.

| Tool | Version | Pinned in |
| --- | --- | --- |
| Verus | release `0.2026.12.27.fb52791` | [Cargo.toml](https://github.com/coral-sys/coral/blob/main/Cargo.toml) (`[workspace.metadata.verus] release`) |
| Rust | `1.100.1` | [rust-toolchain.toml](https://github.com/coral-sys/coral/blob/main/rust-toolchain.toml) (`channel`) |
| vstd | `=0.0.0-2026-12-27-0304`, from crates.io | [Cargo.toml](https://github.com/coral-sys/coral/blob/main/Cargo.toml) (`vstd`) |
| cargo-strata | `0.16.0`, commit `1218361282d4a1f2cdd45cc665d936c66922ceb4` | [tools/lint-tools.env](https://github.com/coral-sys/coral/blob/main/tools/lint-tools.env) (`CARGO_STRATA_REV`) |
| verus-lint-ast | `0.8.119`, commit `1c38fa77a26b8a23e09db17682ca8f22cd963322` | [tools/lint-tools.env](https://github.com/coral-sys/coral/blob/main/tools/lint-tools.env) (`VERUS_LINT_REV`) |
| cargo-verus-mutants | `0.20.10`, commit `879a7fc276873798407b85db65b89fa5b8cba463` | [tools/lint-tools.env](https://github.com/coral-sys/coral/blob/main/tools/lint-tools.env) (`VERUS_MUTANTS_REV`) |

To prove a crate of your own on this one, set `VERUS_Z3_PATH` to the full path of the `z3` that the Verus release has beside its `verus` program. `cargo verus` works without it, but then builds `vstd` and every crate above it again at each call.

The gates (crate layering, source rules, planted controls) run these tools at these commits. Install one with `cargo install --locked --git <repository> --rev <commit> <tool>`; each repository is the `_GIT` line beside its `_REV` in lint-tools.env.
<!-- /toolchain-pins -->
