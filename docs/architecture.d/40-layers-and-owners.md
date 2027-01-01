## 3. Layers and owners

Coral has seven zones: Core, the graph checks (`graph/`), the plan verifier (`plan/`), the serving blocks, the plugins, the applications and the program. Each is defined by what its crates know. Across them runs the serving boundary: plain Rust above
it (frontends, the serving loop, the server, the applications, the program) reaches checked code only through a serving root, a
crate of `engines/shared` or `engines/<model>/<card>-session`, and only an application and the support of its card (`server/devices/<device>`) use one. Such a root is the checked half of a serving target: it composes the plugins. The application (`engines/<model>/`) is the concrete target over it. The server itself uses one checked crate, `runtime/executor`: the traits
between a server and an engine, and the engine that runs a root's session. Both sides exchange the plain data of `plan/schema` and `runtime/requests` (Layer 1), which uses no
other crate. Kernel catalogs and models are plain data too: of the tiers below them they use Layer 1 alone. The layer files in `config/layers/` hold
this for every kind of dependency.

**Who owns what.** New code goes to the zone whose question it answers:

| Zone | What it owns | The question it answers |
|---|---|---|
| Core (`core/`, and the trusted `runtime/submission/`) | the words of the release claim, the proofs over them, and the record of what was submitted to a GPU | what is claimed, and why does it hold? |
| Graph checks (`graph/`) | a model's graph and the certificate of its rewrites | the same, of the graph, before anything runs |
| Plan verifier (`plan/`) | what a plan is, and every check of it | the same, of the plan, before anything runs |
| Serving blocks (`runtime/`) | sessions, plan invocations and output streams, for any model, kernel or device | how is a checked plan run? |
| Plugins (`std/<kind>/`) | one reusable part each, with its proof where it owes one: a model, a trained drafter, a planner, operators, rewrites, a policy, a backend, a card's measured tables, a writer of tables, kernels, a decode rule, a weight format, a store of device memory, an executor | which parts can be chosen? |
| Applications (`engines/`) | the choice for one model on one card: the serving root, the kernels' pins, the planner and its settings, the scheduling policy, what was measured | which parts does this server take? |
| Program (`cli/`) | the command and the one list of the applications | what can a user start? |

`server/` is no zone of its own. It stands between the serving blocks and the applications: plain Rust that every server shares (HTTP, the serving loop, the scheduling policy's pieces, the start, a card's support). It holds no proof and chooses no model.
It answers none of these questions: it decides who runs when, and a wrong choice there costs speed or a request and never a wrong token, since the engine checks every step that is made from it.

**`runtime/` holds two things: contracts that anybody builds on, and Coral's own implementation of them.**

| Folders of `runtime/` | What they are |
|---|---|
| `requests`, `executor` | **contracts, the small runtime**: the plain data of a request and its output, the traits between a server and what executes, and the standard engine over any executor. An executor of another design needs these two and nothing else of `runtime/` |
| `submission`, `plugin` | **contracts, the device's side**: the trusted records of what a device was given, and the traits that a device, a decode rule and a weight format implement |
| `serving`, `session`, `execution`, `runner`, `output-streams`, `staged-copies`, `session-tables`, `table-checks`, `request-state`, `memory` | **Coral's own verified implementation**, one executor of these contracts: the one that `coral serve` uses. `root-session` closes its types for the serving roots |

Coral's serving loop and batch scheduler (`server/worker`, `server/scheduling-policy`) stand on `requests` and `executor` alone, so they run an executor of somebody else as well
(`tests/external/batch-executor`).

**The checks of a graph and of a plan stand below `runtime/`.** `graph/` and `plan/` are verified code that answers the scientific question
([section 2](30-verified-and-trusted.md)) before anything runs, so no crate of theirs uses one of `runtime/`.

**The claim's words and their proofs are two crates.** `core/spec` (coral-spec) holds the definitions that the release claim reads, and nothing
else: the graph, values, memory, kernel contracts, deployments and runs, and what a request is. So a reviewer of the claim reads that crate of the
core and no proof. `core/theorems` (coral-theorems) holds the proofs over them, and the definitions that only proofs name. Of it the claim reads
the statements of the top theorems, which `tools/claim_roots.toml` lists. `tools/claim_home.py` refuses a definition that stands in the wrong one.

**The claim of any server is one statement in the core.** `release_claim` (`core/spec/src/claim.rs`) says what a server may claim of what it did, of a
`SessionTrace` alone, and names no engine, backend or plugin. `theorem_release` gives it to an engine that shows a fixed list of facts of every run
that its trace can be. The served session shows them: `CheckedExecution::serves` ensures `release_claim` of its trace (`ExecutionState::trace`).

**Every token, and every end of a stream, goes out through one gate.** A session has one `Gate` (`runtime/plugin`). It is made of a seal (`OpenSeal`)
that says what the session was opened from: the deployment, the weights, the decode rule and each file by its digest. A session has the right to one
seal, so it has one gate. `Gate::release_token` lets an item out to a client and asks the whole claim for it. One place calls it: the client's end of a
request's queue (`ReleasedItems`, `runtime/output-streams`). A call may put a token into the queue while it still runs; that end keeps it back until the claim is shown for it, at the end of that call or of a later one that hands
tokens out (`deliver_tokens`), as in our server.
So after each call that may change a running session, but `close`, every token that went out to any client is what the session's own trace tells that
client, and the release claim holds of that trace (`RunningSession::all_claimed` in `runtime/serving`). The server calls nothing for it. The serving
roots hand it on, so a caller outside can prove it of the tokens in its hand (`tests/witness/root-caller`). What the gate does not say is in
[the guarantee](../guarantee/README.md#what-is-claimed).

**A word of the claim or of the plan is named from the crate that owns it.** The graph, the certificate of its rewrites and the traits of operators
and laws are in `graph/ir` (coral-graph-ir), which knows no plan. The plan and the model as the plan verifier takes them, the traits of number formats and decode
rules and the verifier's refusals are in `plan/ir` (coral-plan-ir); `coral-plan-verifier` names at its root the few that its two calls take and give, the same definitions, and hands on no other. A serving root uses no crate
of the core, so the four words of the claim that it needs come from `coral-runtime-serving`.

**Policies stand in two places, by who may reuse them.** `server/scheduling-policy` holds the server's own decisions in plain Rust: which requests go into the next step, and who gets
a request slot or is preempted. `std/policies` holds verified policies that any engine may take, the prefix cache's choices today. A wrong choice of either
costs speed or a request and never a wrong token: the engine checks every step that is built from it.

**Two components have no server callers.** `std/memory/chunk-arena` (`coral-memory-chunk-arena`) is verified code with no trusted code: device memory in chunks that move between kinds of
state while a server runs. The engine still allocates every buffer once at the start, and only `tests/witness/chunk-arena` uses it. `std/executors` (`coral-executor-compiled`) is a buildable
skeleton of an executor for an accelerator that runs one precompiled program for a whole step. It has no device behind it, so it serves nothing, and it is not a second engine. Verus checks it
for panics and overflows and against the contracts of `runtime/executor`, and proves nothing of a device, a program or a token. It is outside the release claim, and `strata.toml` lets no
server, serving root or application reach it.

**The checked execution is the top of the engine.** `runtime/session` (coral-runtime-session) owns everything between the clients and the GPUs, and
proves the release claim of a running session (`CheckedExecution::serves`). It stands on `runtime/execution` and is a crate of its own, so that an edit there or
here reads and proves that part only. What `coral-runtime-execution` keeps for a session, no other crate may call.
