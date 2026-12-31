# Zero-Ceiling Interface Principles, API Naming Standard, and IR Design FAQ

Every serving-path interface in Coral (device calls, session steps, memory
hand-off, collectives and HTTP) follows these rules, so that verification never
puts a ceiling on throughput or latency.

Each principle says what the rule is, then what `main` has. "Has" means that the code
is there; it does not say that the server runs it. No lint
checks this page: a reviewer does.

## Part 1: Five Zero-Ceiling Interface Principles

### 1. Separate submission from completion everywhere

A device launch, a copy, a collective or a read-back is submitted without
waiting. Submission gives an owned handle for the completion, and that handle is
used up exactly once. Verified code never uses `async fn` or `Future`. A blocking
call may stand beside the submission; it never replaces it.

**On `main`: met.**

- The trait `Backend` (`runtime/plugin/src/plugin/backend.rs`) submits by
  `launch`, `replay`, `upload` and `read_into`. A collective goes through `launch`
  or `replay` like any other work. Each can give a `Ticket`.
- `host_query` asks whether a ticket's work has ended, `host_wait` waits for it,
  and `recycle_event` takes the ticket by value and ends it. Work on another stream
  waits on the device, by the `Waits` that each submission takes.
- A client's side never waits either: `Intake::ask`, `PendingAnswer::take` and
  `RequestStream::try_next` (`runtime/serving`) return at once, and `wake_on`
  leaves a number to be woken by. The HTTP frontend is plain Rust and uses tokio.
- A slow client delays only its own request: the emitter reserves a place in that
  request's queue before it runs a plan invocation for it (`Emitter::reserve`).

### 2. Specify what must be computed, never how it is batched or scheduled

A step's contract speaks of the rows of a batch, each with its own request and
its own number of steps. Prompt chunks, single tokens and several tokens a batched request
may stand in one batch. No interface fixes one token a batched request or one way to batch.

**On `main`: met by the types.** `Batch` holds one `BatchEntry` a batched request
(`runtime/table-checks/src/batch.rs`): its first step, how many steps, and
whether the last one gives an output. A decode rule says how many steps it may
add in one plan invocation (`StepRule::width`); the rule of every served target says 1.

### 3. Validate once; per step, check only what is new

Proofs, shapes, file digests, the plan and the captured graphs are checked once,
when the server opens. A step sends work that was checked then. What a step still
checks is what only that step knows, at a cost of O(batched requests).

**On `main`: met in part.** The checks that are made once are in
[architecture.md, "three graphs"](../architecture.d/10-three-graphs.md#from-the-model-to-the-gpu-three-graphs).

- Once: `verify_deployment` checks the plan, and that each of its contracts is
  an instance of the target's own declaration. `Backend::capture` makes a graph that `replay`
  runs again.
- Each step: the numbers of the batched requests are looked at, and the words staged for the
  plan invocation are right as they are written, by proof
  (`build_written_record`, `runtime/table-checks/src/staged_facts/record_build.rs`).
  No word is read back, but for a fact of a contract that no law of the engine
  gives: that one is worked out on the finished block (`ask_facts`). No plan that a
  target serves has one.
- Each step, by request slot, as the server runs: a page has no name, and none is
  compared. `resolve_batched_requests_in_slots` (`runtime/execution/src/session/control/writes/by_request_slot.rs`)
  looks at each batched request's request slot: that it goes on from the batched request's last step, and that its
  pages have room for the new steps. A table of pages on the GPU is compared for the
  batched requests whose list of pages has another number than at the last step (`BlockTable::peek`).
- While the devices compute, `CheckedExecution::wait_and_maybe_submit` looks the next plan invocation up and
  writes all of it but the tokens that are still to come (`open_written_record`).
  After the wait those tokens alone are put in (`close_written_record`). What the
  stores of the states said when it was written is not asked again: it is proved
  that a wait leaves it as it was (`lemma_own_waits`).
- **Not met: one copy grows with the length of the requests.** For each plan invocation
  `page_lists_of_request_slots` (`runtime/session/src/execution_state/submit/block.rs`)
  copies the numbers of all pages of each batched request's request slot, also where no page is new.
- A caller that names each step itself (`submit_plan`) names the request slot of each batched request
  too, and its batched requests are looked up in the same way.

### 4. No hidden allocation or copy on the hot path

A call on the hot path takes the caller's slices or buffers that it can use
again. It makes no new `Vec` or `String` each step. Who owns a buffer, its bounds
and what it is apart from stand in `Ghost` or `Tracked` state, which costs nothing
when the server runs.

**On `main`: not met yet.** Proof state is erased, and `fill_slot` writes the
caller's bytes into a staging slot in place. The step's block is kept from step to
step and written in place (`plan/input-tables`), and so are the request slots, their
lists of pages and the queues of a scheduler iteration. But `Backend::slot_read` returns a new
`Vec` for each read, and the code that looks a plan invocation up, builds it and sends it
makes new lists each step (`resolve_places`, `page_lists_of_request_slots` and `look_early`, for
example).

### 5. Make every expensive hardware boundary explicit

A copy to the device, a read-back, a wait between streams, a collective and a
network send are each a call of their own in the interface. None is hidden in a
small helper.

**On `main`: met by `Backend`.** `upload`, `read_into`, `launch`, `replay`,
`host_wait` and `drain` are separate calls, and every wait between streams is in a
submission's `Waits`.

## Part 2: Rust API Naming Standard

A new public type follows this table. Older names that do not are in the last
column; rename one when you change its interface.

| Kind | Form | Examples on `main` | Not in this form yet |
| --- | --- | --- | --- |
| Handles | `*Handle` | `EngineHandle`, `GraphHandle`, `EventHandle` | |
| Completion of submitted work | `Ticket` | `Backend::Ticket` | |
| Error enums | `*Error` | `ModelError`, `SubmitError` | `FfiErr`, `CallErr`, `CallErrWire`, `ChatErr`, `SliceErr` |
| Config structs | `*Config` | `SessionConfig`, `OpenConfig` | |
| Buffers | `*Buffer` | `DeviceBuffer` | |
| Device types | `Device*` | `DeviceBuffer` | `DevRange` |
| Events | full nouns | `EventExecution` | |

More rules for new code:

- Derive `Copy, Clone, Debug, PartialEq, Eq, Hash` on lightweight IDs and newtypes.
- Implement `Display` and `std::error::Error` on a public `*Error` enum. Few on
  `main` do.
- Do not start a getter's name with `get_` (`cfg.port()`, not `cfg.get_port()`).
- Do not show a third-party type, or a raw string or integer for an ID of ours, in
  a public trait. `Backend` still takes a stream as `u32` and a device as `u64`.

## Part 3: IR Design Rationale FAQ

### 1. Why a static acyclic DAG instead of a general control-flow IR?

The forward pass of a language or diffusion model has a layer structure that is
known when the server opens. The loop over steps is the engine's; each step is a
straight-line DAG, and which step follows which is a DAG of its own, the
[step graph](../architecture.d/10-three-graphs.md#from-the-model-to-the-gpu-three-graphs). On a static DAG, proofs by induction over the graph, about
data flow, the order of collectives and memory, are cheap in Verus: no loop
invariant has to be found for arbitrary control flow.

### 2. Why ops on whole tensors instead of MLIR or StableHLO?

Coral verifies that the server runs the right operations on the right weights
and each request's own state. Each kernel's numeric accuracy is expected, and
no part of that. So an op stands for a whole tensor operation (`Matmul`, `Attend`,
`RmsNorm`, `GatedSilu`, `Rotate`, `Lookup`, `Sample`; `std/ops/dense`), not for the
loops inside it. A production kernel often computes several ops at once, such as
an add and a norm. Its contract then lists those ops as its body, bound to the
nodes of the optimized graph that they compute, and an
all-reduce is a contract whose body is a sum. This keeps proofs small, and no
proof goes into a kernel's loops.

### 3. Why is the set of ops closed when a deployment is built?

A closed set gives exhaustive matching in Verus, one binary encoding, and a
verifier that refuses what it does not know. Who closes it is the purity rule of
[architecture.md, section 4.1](../architecture.d/50-purity.md#41-what-core-and-the-serving-engine-never-contain):
Core holds the interface of an op (`OpSpec`) and statements generic over it. The
list (`OpList`) is built in a plugin, so a new op family is a plugin with its own
lemmas.
