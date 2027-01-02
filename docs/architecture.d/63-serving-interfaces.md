### 6.2 Serving-path interfaces

Every serving-path interface in Coral (device calls, session steps, memory hand-off, collectives, and HTTP) follows these five rules so that verification never puts a ceiling on throughput or latency.

Each rule states the principle and what `main` has today. "Has" means the code exists; it does not say that the server runs it. No lint checks this page: a reviewer does.

#### 1. Separate submission from completion everywhere

A device launch, a copy, a collective, or a read-back is submitted without waiting. Submission gives an owned handle for the completion, and that handle is used up exactly once. Verified code never uses `async fn` or `Future`. A blocking call may stand beside the submission; it never replaces it.

**On `main`: met.**

- The trait `Backend` (`runtime/plugin/src/plugin/backend.rs`) submits by `launch`, `replay`, `upload`, and `read_into`. A collective goes through `launch` or `replay` like any other work. Each can give a `Ticket`.
- `host_query` asks whether a ticket's work has ended, `host_wait` waits for it, and `recycle_event` takes the ticket by value and ends it. Work on another stream waits on the device, by the `Waits` that each submission takes.
- A client's side never waits either: `Intake::ask`, `PendingAnswer::take`, and `RequestStream::try_next` (`runtime/serving`) return at once, and `wake_on` leaves a number to be woken by. The HTTP frontend is plain Rust and uses tokio.
- A slow client delays only its own request: the emitter reserves a place in that request's queue before it runs a plan invocation for it (`Emitter::reserve`).

#### 2. Specify what must be computed, never how it is batched or scheduled

A step's contract speaks of the rows of a batch, each with its own request and its own number of steps. Prompt chunks, single tokens, and several tokens per batched request may stand in one batch. No interface fixes one token per batched request or one way to batch.

**On `main`: met by the types.** `Batch` holds one `BatchEntry` per batched request (`runtime/table-checks/src/batch.rs`): its first step, how many steps, and whether the last one gives an output. A decode rule says how many steps it may add in one plan invocation (`StepRule::width`); the rule of every served target says 1.

#### 3. Validate once; per step, check only what is new

Proofs, shapes, file digests, the plan, and the captured graphs are checked once, when the server opens. A step sends work that was checked then. What a step still checks is what only that step knows, at a cost of O(batched requests).

**On `main`: met in part.** The checks that are made once are in [three graphs](10-three-graphs.md#from-the-model-to-the-gpu-three-graphs).

- Once: `verify_deployment` checks the plan, and that each of its contracts is an instance of the target's own declaration. `Backend::capture` makes a graph that `replay` runs again.
- Each step: the numbers of the batched requests are looked at, and the words staged for the plan invocation are right as they are written, by proof (`build_written_record`, `runtime/table-checks/src/staged_facts/record_build.rs`). No word is read back, except for a fact of a contract that no law of the engine gives: that one is worked out on the finished block (`ask_facts`). No plan that a target serves has one.
- Each step, by request slot, as the server runs: a page has no name, and none is compared. `resolve_batched_requests_in_slots` (`runtime/execution/src/session/control/writes/by_request_slot.rs`) looks at each batched request's request slot: that it goes on from the batched request's last step, and that its pages have room for the new steps. A table of pages on the GPU is compared for the batched requests whose list of pages has another number than at the last step (`BlockTable::peek`).
- While the devices compute, `CheckedExecution::wait_and_maybe_submit` looks the next plan invocation up and writes all of it except the tokens that are still to come (`open_written_record`). After the wait those tokens alone are put in (`close_written_record`). What the stores of the states said when it was written is not asked again: it is proved that a wait leaves it as it was (`lemma_own_waits`).
- Each step, by request slot, `page_lists_of_request_slots` (`runtime/session/src/execution_state/submit/block.rs`) lends each batched request's page list directly through `LentLists` without copying page numbers, so its cost grows with the number of batched requests and not with request length.
- A caller that names each step itself (`submit_plan`) names the request slot of each batched request too, and its batched requests are looked up in the same way.

#### 4. No hidden allocation or copy on the hot path

A call on the hot path takes the caller's slices or buffers that it can use again. It makes no new `Vec` or `String` each step. Who owns a buffer, its bounds, and what it is apart from stand in `Ghost` or `Tracked` state, which costs nothing when the server runs.

**On `main`: not met yet.** Proof state is erased, and `fill_slot` writes the caller's bytes into a staging slot in place. The step's block is kept from step to step and written in place (`plan/input-tables`), and so are the request slots, their lists of pages (lent directly by `page_lists_of_request_slots`), and the queues of a scheduler iteration. But `Backend::slot_read` returns a new `Vec` for each read, and the code that looks a plan invocation up, builds it, and sends it still makes new lists each step (`resolve_places`, `page_lists_of_request_slots`, and `look_early`, for example).

#### 5. Make every expensive hardware boundary explicit

A copy to the device, a read-back, a wait between streams, a collective, and a network send are each a call of their own in the interface. None is hidden in a small helper.

**On `main`: met by `Backend`.** `upload`, `read_into`, `launch`, `replay`, `host_wait`, and `drain` are separate calls, and every wait between streams is in a submission's `Waits`.
