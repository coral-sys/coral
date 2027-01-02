### 1.1 Platform and ecosystem

Coral is built like LLVM (a fixed compiler core; passes and targets plug in), VS Code (a small editor core;
extensions plug in) or React and Angular (a framework; components plug in). Core and the Serving Engine are a small,
stable framework. They define the contracts a plugin implements (op specs, rewrite law certificates, layout
declarations, memory capabilities, the backend trait) and call plugins only through those contracts, so control flows
from the framework into plugins and a plugin never edits the framework. Models, op families, rewrite passes, kernel
catalogs, device backends and frontends are independent plugins.

**Third-party plugins are a requirement.** An author outside this repository, publishing an independent crate with
no fork and no pull request into Core or the Serving Engine, must be able to add a new model architecture, operator
family, graph rewrite, kernel library, hardware backend or frontend, using only Coral's published plugin contracts.
Every Core or Engine interface is tested against that bar: if a third-party crate would need a variant added to a
closed enum in Core or the Engine, an edit to a central `match`, or access to a private or `pub(crate)` item, the
interface is an architectural defect.

**What is made for a registry, and what needs a checkout.** The packages for all that the list below names are made for a registry. The kernels, the applications and the simulated device are not, and need a checkout. Of those packages
`coral-spec`, `coral-plan-schema` and `coral-sdk` are tried from their archives alone at each run of main (`tools/external_build.sh --packaged`). The others are used by
crates written from outside against a copy of the workspace (`tests/external`). Before a release `tools/release_rehearsal.py` tries every one from its archive,
and those crates against the archives alone. Every build takes `vstd` (Verus's library)
from crates.io, as a user does, at the version that belongs to the pinned Verus release.
With the packages that are made ready an author can:

- prove something about the words of the claim, and check a plan or a rewritten graph and use the result in a proof;
- write a model's graph, an operator, a number format, a step rule, a rewrite of a graph and a planner;
- write an engine or a frontend of their own behind Coral's serving loop, and implement the traits of a device;
- run Coral's own session with a model, a step rule and a device of their own, as `tests/external/session` does, and with a policy of their own, as `tests/external/composed-engine` does.

`coral-sdk` (`sdk/`, its library is `coral`) gathers the names for most of this in one package. Its modules `graph`, `model`, `plan`, `request`, `spec` and `proof` are for every Rust program. `author` is for authors who run
Verus: the promises of the traits there hold only for code that Verus checked. A name is in it when an outside example uses it. The packages below it are needed for the rest: a policy of page reuse, a check of a plan without a session, a store of
one's own, a rewrite law and an engine of one's own.

`coral-std` (`std/`, its library is `coral_std`) gathers ready-made parts, each family behind a feature: models, operators, split laws, number formats and GPU drivers. An author writes with `coral-sdk` and takes from
`coral-std`; both name the same items, so a program mixes them (`tests/external/std-rewrite`).

The packages made ready are those whose manifest says `publish = true`. Their versions are below 1.0: a new minor version (0.1 to 0.2) may break a user's code, a
patch version may not, and nothing more is promised of an interface. The kernels and the backends of the cards that Coral serves on and the
applications are used from a checkout.

**My model reads what an earlier step made: what to write.** The model's graph says which step reads which (`Reach`, `plan/schema`), and the library lists the kind of store. An author writes no store code.

| The model reads | In the graph | Kind of state to name | The kernel's contract owes | When it is wrong |
| --- | --- | --- | --- | --- |
| the step before | `Before` | `KeptStates`, with a store of one cell and `steps_read: Some(1)` | the unit words below; a key of group -3 | the planner: `WrongStore`. The plan check: `KeyForms` (another step), `ReachingDefs` (another request or unit). The start: `ReadsUnflagged` (a first step has none before) |
| every step so far | `Prefix` | `KeptPages`, a store of pages | a key that names the request and walks its positions | `WrongStore`; `KeyForms`; `WindowReads` (the store was said to keep less) |
| the last n steps | `Last(n)` | `KeptPages`, with `steps_read: Some(n)` where every read of the store is a window | the same, from the token's first position on | `KeyForms` (not the graph's n); `WindowReads` (the graph reads farther); `WindowUnsaid` (`steps_read` is left out) |
| the value k steps back, k small | `Before`, on one state that holds the last k values (`tests/external/state/session`) | as for the step before | to write the whole state, all k values, at each step | `KeyForms`: no key names a step further back than one, so a plan whose graph reads one is refused (`tests/external/state/plan`) |
| a piece of a prompt, many tokens in one plan invocation | the same window as for one token | pages: nothing more. `KeptStates`: the same, with pages beside it or without | for a state: one read, the state before the piece, by a key of group -3 at the piece's first token, under a flag; each later token goes on from the token before it (`Carry`), and the last one leaves the new state. The facts about the state are bounded by the parameter that counts the requests. `tests/external/rwkv7` and `mamba2` do so | the planner: `RecurrentWithoutCarry`. The plan check: `Bindings` (the state of another token than the piece's last, or of another request). The start: `ParamFault::Unnamed` (the state is bounded by another count than that of the requests). `ReadsPiece` (such a key in a plan that takes no tokens) |
| a block that is filled over rounds | two edges: one back to the round before, all of them to the prompt | with several requests in one plan invocation: the prompt in `KeptPages`, the round in `KeptStates`. With one request: the request's own part of a buffer (`KeptBufferParts`) | the unit words of a state for the round before; the plan of prompts has none | `BadBinding`, `NotStored` (a wrong parent, or a round that is not the request's last one, as it is sent); the limits of such rounds are below |
| one value that many layers read | several nodes with one source | `KeptPages` | as for the window | Coral's `lm` planner lays out a layer that reads its own pages and those of one more store: `ReadsAnotherLayer` |

**The unit words** of a state. For each batched request, `unit` names its unit of the store and `has` is 0 or 1: with 0 nothing is read. Unit 0 belongs to nobody.
Live batched requests name different units above 0, and those after the live ones name unit 0. A kernel may take two unit words, the one it reads and the one it writes. The group of a key says whose value it names: -3 the step before the batch token's own, -2 the token's own step, -1 the load step (the weights).
Parts to build a contract from are in `std/kernels/contract-parts/src/recurrent.rs`; a contract written from outside is in `tests/external/rwkv7/kernels`.

A store of your own for the same states is `tests/external/unit-state`. The session tells it of one unit, one cell and one flag a batched request, so a state that needs other words needs an edit of Coral.

**Plugin-owned block tables.** Startup opens a plan only when the engine or a plugin writes every table in its invocation block ([what the plan verifier checks](../guarantee/05d-what-the-plan-verifier-checks.md)). Implement `BlockTable` (`plan/dataflow`, named by `WithTables`; re-exported by `coral-sdk` in `coral::author::table`). Each column holds one word per batch token, defined from that token's own request steps and its place among them (seeing no other request, row, batch, or block); the engine writes it, and a per-request kernel reads the first token's word. Use a table to guide how a result is computed (as in `tests/external/plugin-table`), not what it is: no operator takes the table as input, so using a word as a bias or scale computes something outside the contract; that a kernel does not do so is believed and not checked.

At startup, the plan verifier may refuse first with `"a view may load an index word that no integer fact says is written"` (word as a guard; adding the fact hits the checks below) or `"a grid, block, scalar or offset term of a launch loads a memory word"` (word in launch arguments). Startup refuses a plan with `"a plan's inbox cannot be written"` when no library names a table, and refuses by name if:
- a column overlaps another table (`PLUGIN_APART`), leaves the block (`PLUGIN_OUTSIDE`), or has gaps or fewer words than max batch tokens (`PLUGIN_ROWS`);
- a contract derives a place, count, guard, or carry from a table word or from a reader launch's output (`PLUGIN_INDEX`);
- a reader launch runs on the host or writes anything other than 32-bit or `bf16` float results (`PLUGIN_READER`), including scratch memory, copies of the table or an input, whole-number results such as tokens, or filler beside its results (such as the unused heads of a fixed-size launch); each launch of a kernel is judged alone, so one that does not read the table may write anything;
- the plan also has a `TableWriter`.

*Limits.* With no proved laws, every contract fact on the table is asked on each finished block; if one fails, the step is refused (`its batch was refused: BadBinding`), requests retry alone, and one refused alone is not served. The server does not report which fact failed, so test words separately. Two things remain outside the startup check: whether a stated write or named read is true is believed (a launch leaving a fact on its own buffers needs a write it or an earlier launch is stated to make, and a reader needs a prior stated write or named read), and the check follows a reader launch's result by buffer number rather than by bytes, so a later launch reading that memory under another buffer number is not tracked. A plugin's table keeps its own rule, which tracks its bytes under every buffer number of the same memory (`by_memory`, `PLUGIN_INDEX`, `PLUGIN_READER`). Some contracts do not state that kernels skip rows past a request's length, which can belong to another request ([release evidence](../release-evidence.md)); a plugin's table does not change this. Custom per-request state layouts use `TableWriter` (`plan/dataflow`), not yet allowed in served binaries because nothing proves which launch argument the writer matches.

**Six such defects are known on `main`.**

*A plugin's table of places, offsets, counts, or guards.* A plugin's table is data only. Startup refuses any plan whose contract derives what it reads or writes, or how much, from a table word (`PLUGIN_INDEX`), because ownership of a place is not in the words and no check on the block can establish that a place belongs to the request. A kernel needing a custom layout for a request's rows or pages must read the engine's own tables or use a `TableWriter` (above, not yet allowed in served binaries).

*Auxiliary input that later steps of a request read.* A leaf that a request fills, beside that of its tokens, may reach only the request's own output, as its
sampling settings do (`LeafDependence::ByRequestLocal`, `core/spec/src/serving/links.rs`). A value that later steps read, such as a picture or an adapter, is a kind of value of the rule's links
(`GhostAuxiliaryInputKind`, `core/spec/src/serving/aux_inputs.rs`): a step of its own holds it, and a batched request reads that step. A grammar mask whose state is carried from step to step is neither, and cannot be served.
A mask worked out anew at each step from all the tokens before is not refused by this rule; nobody has tried one.

*A value that is made once and then read by every later step of a request*, such as an encoder's output or a pool of memory. Coral has no owner for it. An input with places in the prompt, such as a picture, is served; one for the whole request is refused by name (`ValuesRefused::WholeRequest`).
What is missing is a lifetime as long as the request, and room for the input's number in the key of a prompt's token, which has 32 bits. No model that is served or being prepared needs it.

*A window that reaches before a request's first step.* A model's graph can say that such a window reads zeros, as a causal convolution does (`GraphWire::hist`).
The plan verifier refuses every graph that says so (`check_model_graph`, `graph/verifier`), since the slices of padded values are not checked yet.

*A kernel whose number of batch tokens stands in memory.* A contract can say that a word in memory gives its item count (`item_count`, `core/spec/src/execution/kernel_contract.rs`), as for
a kernel that works on as many batch tokens as another one picked. The plan verifier refuses every plan with such a contract (`counts_kept_x`, `plan/units`).

*A drafter with a table of token embeddings of its own.* A drafter is a small network that proposes draft tokens, and it may keep cached positions in the pages of a request. A start has to find where it takes its
tokens from, since the session checks the token behind the last cached position of each page. It finds that place by the model's own table of embeddings: what a plan of the drafter reads of the plan invocation's block
beside that table is its token (`token_tables`, `plan/dataflow`). So a drafter that keeps cached positions has to look its tokens up in the model's table, as each drafter in the tree does. One that has only a table of its own is refused at
the start (`NoTokens`, `runtime/table-checks`). One that looks tokens up in a second table beside the model's is not noticed: a wrong token there could cost draft tokens, never a token of an answer
([wrong numbers](../guarantee/05i-wrong-numbers.md)). The way out is that the drafter's plugin names its token input, as the decode rule names the model's. It is not built.

**What the serving loop serves, and what not yet.** The calls by which a serving loop sends steps (`BatchExecutor`, `runtime/executor`) name no step: whom a step follows on each kind of parent link the request slot knows, by the rule's links (`EdgeStep`,
`runtime/session`). Two forms are served. A model that takes in its own tokens makes its steps one after the other, each after the slot's last one. A model that fills one block of places over a few rounds (block diffusion) makes rounds that follow both the round before
and the prompt's last step. For the second form: **one output of a fixed number of places behind a prompt (it may be filled block by block)**. The rows of the prompt lie in the request's pages, and what a round leaves lies in the request's one unit; a plan invocation may have a round of each of several requests. A plan invocation has rows of prompts or of rounds, never of both. The start refuses more than one unit a request, and the prefix cache, by name. An example from outside
runs it (`tests/external/block-diffusion`); no target of `coral serve` does, and Coral's own batch scheduler takes no such rule.

Two things do not fit. A model whose rounds read each earlier block at the step that made it, as with keys and values kept for it: the step that a round follows beside the round before never moves, so earlier blocks have to be in what the round before left.
And beam search, where a branch goes on from a step of another branch, and no call moves a slot that has run a step to another slot's step.

Three tiers of engine build on Coral. A tier 1 engine uses only the specification and proves its own theorem. A tier
2 engine uses the verification core, the serving blocks and the plugins, and brings its own roots. A tier 3
deployment uses the Serving Engine as it is and adds plugins. The top-level claim covers tier 3.

Three scalability guarantees follow. Every design is judged by them.

- **Ecosystem scale.** The 10th or the 100th model, op family, rewrite, kernel or hardware target needs no edit to
  Core or the Serving Engine and no central coordination: O(1) work per plugin, all of it in the plugin.
- **Verification scale.** Proof size, compile time and solver cost stay O(1) per plugin and O(1) per function,
  because plugins meet the framework through closed, modular interfaces and opaque specs (section 5). No cost grows
  with the number of models, kernels or GPUs.
- **Runtime scale.** One engine serves any batch size, context length, number of GPUs (world 1 to N) and hardware
  target, with no per-deployment proof.
