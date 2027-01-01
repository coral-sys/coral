# coral-server-worker

## Role

The serving loop, for any engine that implements coral-runtime-executor's `Engine` (the one checked crate this crate depends on). `ServedEngine::start` runs the engine on a dedicated thread, polls it, and returns the handle that a frontend calls. Every engine starts this way: the server's loop (`src/run.rs`) uses nothing
else of it.

**Terms.** A *scheduler iteration* is one `Scheduler::schedule`. A *plan invocation* runs a batch or performs other work
such as a cache copy. The proof calls that execution a *plan invocation* (`PlanInvocation`). It is *in flight* from
submission until the scheduler observes its end. A *request slot* holds a running request's KV pages and recurrent state.

**No frontend is here.** `ServedEngine` is an `EngineClient` (`coral-frontend-traits`), and `ServedEngine::serve` takes any `Frontend`. Coral's own, over HTTP, is put before it by `server/startup`. So whoever uses this loop and its scheduler with an executor of their own links no HTTP server, no tokenizer and no
chat templates: `tests/external/batch-executor` does it, and its test `links` holds it.

**`SessionHandle`: the state that an engine and its server share.** It holds the waiting clients, the `/health` status, the counters and the stop reason. `start` creates it and passes it to the closure that builds the engine. Any engine, standard or not, uses it to signal that submission answers are ready (`answered`) and
which clients to wake (`clients`). `Clients::wake` waits for no client: if another client's thread holds the list of sleepers just then, the loop gives the wake after the engine's poll, so no engine has to call again. A client that the engine forgets to wake sleeps until the server stops, when the loop wakes everybody. That does not help a client whose stream was never ended: `Engine::close` must end every stream. The `foreign_engine` test in `tests/fake-driver` serves an engine of a different
design over HTTP.

**The standard engine** is `standard_engine`: a session that implements `Executor`, driven by a scheduler (`Scheduler`). Only the engine and its controller (`src/step_loop.rs` and the scheduler) call the session. Every target uses the scheduler `BatchScheduler` (`src/batch_scheduler.rs`): it identifies a running request by its slot and
applies `coral-server-scheduling-policy`'s scheduling decisions through the calls that take a slot (`BatchExecutor`). Anyone can write another scheduler; those calls are all it can ask of the session. Coral's own session, which answers them, is in `coral-runtime-serving`. The rest of this page describes the standard engine.

One thread owns the session, so no lock is held while a device works. In each iteration the controller cancels requests whose client disconnected, admits new requests, wakes the clients that wait for a submission answer, and runs the scheduler. The engine checks before and after each iteration that the session can
continue. With no requests the thread sleeps. Of the requests still waiting for a slot, the controller checks 16 per iteration for a disconnected client: with `n` waiting, a disconnected one is removed within `n / 16` iterations, rounded up. It checks all of them after a sleep, or once the session holds as many
requests as `most`, the number passed to `ServedEngine::start`. A client that submits while an iteration waits for a plan invocation gets its answer after that execution.

**Limits.** The request queue and sleeping-client table are unbounded here, so the frontend must bound them. `ServedEngine::most` sets the maximum requests in the engine (including those waiting for a slot); Coral's HTTP frontend (`coral_server_startup::openai_frontend`) admits no more than that, within its connection and prompt-memory limits (`ServeLimits`), and rejects excess requests with `503` at once without queuing. The session rejects requests when full and is sized to twice that limit (`live_for`). `Clients` maps each sleeping client's ID to its waker so no client code runs inside a session call.

**Who waits.** Requests wait only in the scheduler's queue. When more prompts wait than there are request slots, the request with the most cached prompt tokens gets the next slot on every target; otherwise the target's policy decides. A waiting request that would be passed by one arriving more than 300 s after it ends as `Cancelled` (counted in `requests_refused_as_busy`) and its client is told to try again. Preempted requests go first and are never refused (`coral-server-scheduling-policy`'s `src/slot_line.rs`). Because the queue can hold thousands of requests, the work before a launch goes over it once or twice, never once per candidate.

**Shutdown and failure.** A session that stops by itself ends every stream with an error and rejects every new request. `StopReason` holds the cause before any client sees the error. On shutdown the engine ends the streams, wakes clients, and prints its counters and closing line (`ServedEngine::serve_telling`) before closing the devices (which can take a minute with a large host cache); a device that fails to close is also
reported there (`StopReason::not_at_rest`). If the session stopped by itself or the close failed, `ServedEngine::serve` returns the reason as an error, and the server exits with it. A panic on the session's thread, in a session call or in the scheduler, aborts the process with a message on stderr, so every connection
closes: nothing could then end the streams or wake the waiting clients. `start` installs a panic hook for this. It acts before the session's state is dropped, since that drop can wait for a device forever. The hook does not cover other threads: a panic in an HTTP handler ends only that client's request, and a panic on
a thread that the session starts itself ends that thread and is left to the session to handle. The engine's `health` reads only flags, never the loop's lock: failed (the loop stopped, or the target reports an overdue plan invocation: `with_late_step`), told to stop, or serving.

**Admission and KV pages.** The session rejects a request that may need more token positions than one request is allowed; `BatchScheduler::new` checks that the page pool can hold the longest allowed request. Nobody knows how long an output gets, so a request counts with the pages that it holds, never with those that
it may come to need: one more request gets a slot while its prompt fits and 256 tokens more are free for each running request, and pages are given out in the order of arrival (`coral-server-scheduling-policy`'s `src/active_requests.rs`). When the prefix cache fills the pool with host offloading enabled, cached pages become free only as fast as they are copied to host memory, so an admitted request still reading a long prompt may lack enough pages for its next piece and be passed by later, shorter prompts. Once it has waited past its policy's limit (`SchedulingPolicy::goes_before_all`; immediately if it was preempted mid-answer), any step that assigns it tokens lets it claim free pages for them (even one at a time) ahead of later admitted prompts, with earlier overdue prompts served first. In a step that assigns it no tokens, later prompts may still take free pages. Because those pages belong to its own prompt budget, no other request loses room. When the pool is full and a request lacks a page, the last arrived of the requests behind it in that
order is preempted: it gives up its slot once nothing of it is in flight, stands first in line, and its tokens are computed again (`BatchExecutor::set_aside`). Its client sees a pause and gets no token twice. The request that arrived first is never preempted, so some request can always continue. `requests_set_aside` counts the
preemptions. **Known limit:** a request whose client reads slowly keeps its pages, unless it arrived last. The HTTP frontend closes a connection only when a write blocks for 30 s (`ServeLimits::write_timeout`), so a client that keeps reading a little has no time limit.

**The scheduler iteration.** At most one plan invocation of a batch is in flight, or as many as `--max-in-flight` allows (`Knobs::depth`). An iteration first admits new requests and cancels those whose client disconnected, then launches the next batch. After that launch, while the devices work, it wakes clients and allocates pages for the following batch; then it
waits. Pages belong to request slots: the session allocates and reclaims them, and the scheduler counts them. A store with sliding-window attention is supported beside a store that keeps every token (`src/batch_scheduler/windowed_stores.rs`), including with speculative decoding. Sliding-window stores alone, or more than one plan invocation in flight beside one, are rejected
at scheduler start with an error that names the case.

**The prefix cache.** The session owns it (`coral_runtime_execution::session::control::prefix_cache`); the scheduler decides when to use it (`src/batch_scheduler/marks.rs`). A page is inserted once it is full and the session has checked each of its tokens, including pages with generated tokens. A request that gets a slot continues from the cached
prefix of its prompt and shares those pages with other readers; at its first plan invocation the session checks that its tokens equal those of the cached step. If a request's output is faulty, the session removes that request's pages, and every cached page that extends them, when it checks the output of that plan invocation. When pages are short, the
cache evicts pages that no request reads, least recently used first, mostly after a launch. Looking up a waiting request's prompt marks its cached prefix as used. A lookup takes time proportional to the prompt length, so it runs after a launch, for a few waiting requests in rotation; before a launch it runs only for
requests about to get a slot. With a long queue, pages may be evicted before their request gets a slot; it then recomputes those tokens. A waiting request holds no page. Without a cache, requests still run.

**A request that cannot run ends alone; the server continues.** A request ends as `Unserved` if no plan invocation can be made for it though none is in flight, or if its plan invocation is rejected even when it runs alone. `SchedulerMetrics::unserved` counts it, and a line on stderr says why. Every `SchedulerMetrics` value appears in `GET
/metrics` and, under the same name, in the server's closing line (`EngineCounts`).
A count by reason, such as `coral:records_refused`, has the reason in its label `why`, by the name of the variant of `coral_runtime_requests::CallRefusalWire` (`runtime/requests/src/refusal.rs`): `TokensDiffer`, `NotStored`, `StepClaimed` and so on. Who renames a variant changes that value for operators.

## Trust

Plain Rust, no proof. The session checks every call. Not claimed: that a request is ever answered or finished. If a scheduler loses a request's root (the step handle it was given at admission), the controller ends that request as `Unserved` after 3 iterations, but only if the scheduler reports what it holds
(`Scheduler::has`, `Scheduler::has_one`), as `BatchScheduler` does. Otherwise that request stays open until its client disconnects or the server stops.

## Entry points

- `ServedEngine`: `start` for any engine (or `NoLoop`: why it did not start, and whether the devices came to rest), `with_late_step`, `most` (the number that `start` was given), `rules` (all decode rules that the deployment holds), `serve`, `stop_reason`, and its `EngineClient` implementation
- `SessionHandle`: how an engine wakes its clients and reports its status; `standard_engine`: a session and a scheduler as one engine
- `Executor`, `BatchExecutor`, `RequestQueue`, `PendingAdmission`, `ItemStream`: the session and client interfaces (coral-runtime-executor's)
- `Scheduler`, `NextIteration`, `Clients`, `BatchScheduler`, `SchedulerCounts`, `SchedulerMetrics`
- `RecordLog`: a line for each request (with its input's SHA-256) and each plan invocation, to compare runs; only when a server asks for it. `StopReason`: why an engine stopped. `CachedPromptTokens`: how many prompt tokens of each request came from the prefix cache, reported once by the scheduler and read by `ClientStream`; only when a server asks for it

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
