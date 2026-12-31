---
name: concurrency-design
description: Designs or reviews concurrent actors in Coral, including ownership transfer, race freedom, and fairness premises. Use when working on GPU streams, events, collectives, host/device overlap, uploads, staging buffers, preemption, multi-rank protocols, or liveness; token rules live in capability-design.
---

# Concurrency design

Apply these principles when designing concurrent execution and include the checklist in design notes and reviews. Token rules (unforgeability, monotonic derivation, linearity) live in [`capability-design`](../capability-design/SKILL.md); this skill covers how tokens move between actors.

Before proving anything, try the statement ([`validate-spec`](../validate-spec/SKILL.md)): write out the interleavings that must be refused and an honest overlapping run that must pass. Where states are few, enumerate every interleaving with each actor free to step in any order.

## Coral theorems and references

- Core execution theorems: `theorem_serialization` (overlapped launches act as sequential) and `theorem_physical_safety` in [`core/theorems/src/execution/run.rs`](../../../core/theorems/src/execution/run.rs).
- Execution premises assumed of devices and host: [`core/spec/premises/`](../../../core/spec/premises/README.md).
- What the claim states about concurrent actors: [`docs/guarantee/README.md`](../../../docs/guarantee/README.md).
- Captured graph ordering: [`docs/architecture.d/44-captured-graphs.md`](../../../docs/architecture.d/44-captured-graphs.md).
- Host memory offload and copy queues: [`docs/architecture.d/47-host-memory.md`](../../../docs/architecture.d/47-host-memory.md).

## The model and how Coral proves race freedom

- **Ownership transfer at synchronization (concurrent separation logic, O'Hearn).** As a general design model, each actor reasons only about the permissions it holds, and permissions move only at synchronization points: launch, event record and wait, stream synchronize, collective, and upload completion.
- **How Coral proves race freedom.** Coral does not attach byte-keyed fragments to launches; its tokens (`Submitted`, `Done`) record submission and completion. Instead, the verified plan verifier proves once at startup for each plan that any two launches touching overlapping bytes (at least one writing) are ordered (`race_free` in [`core/spec/src/execution/run.rs`](../../../core/spec/src/execution/run.rs), [`docs/guarantee/05d-what-the-plan-verifier-checks.md`](../../../docs/guarantee/05d-what-the-plan-verifier-checks.md)), and the session's submission rules order accesses across plan invocations. What is trusted of the device is `device_respects_waits` (ordering) and `device_safe` (bytes) in [`core/spec/premises/`](../../../core/spec/premises/README.md).
- **Separate memory model from permissions (Brookes).** Trusted assumptions state ordering or completion facts only (such as "later launches on the waiting stream run after the work captured by the event"). Scope matters (scoped race freedom): stream order and events order work on one device; cross-device visibility lives only inside trusted collective assumptions. Verified ghost code moves tokens along happens-before edges.

## Principles

1. **Transfer only at synchronization.** A permission or token changes holder only at a named synchronization point in verified code. List each point and the rights crossing it. Free, remap, and retire require every outstanding reference back from every holder (streams, events, captured graphs, ranks). Watch for a trusted event-record assumption that moves every right a stream holds when the design intends only a chosen subset.
2. **Event phases.** An event token has explicit phases: unrecorded, recorded (holding a chosen subset and captured work), or waited. A device-side wait requires the recorded phase in host issue order, because waiting on an unrecorded event orders nothing. Recording transfers a chosen subset so the stream keeps its private buffers. Only a host wait or stream synchronize returns rights to the host. Make the wait signature require the recorded token so wait-before-record and re-record-in-flight are type errors.
3. **Every actor's accesses are in the race statement.** Uploads, host staging buffers, and pad rows are execution points with footprints under the same discipline. Do not leave an access class outside the race statement without a removal plan. Keep the source access alive with the stream until synchronize or host event wait; an upload on one stream racing a step on another requires double buffering as a proof obligation.
4. **Never assume collectives are barriers.** Assuming every collective kind is a barrier is false: a send can complete before its receiver starts ([`docs/guarantee/50-trust.md`](../../../docs/guarantee/50-trust.md)). Each GPU's half of a collective is its own call. Assume only the cross-GPU ordering that the trust assumption for that vendor call states for that collective kind: a GPU may read its own result after its own half completes, without concluding a peer's progress from it. State and enforce in the plan verifier that all ranks issue matching collective sequences (including across captured graphs).
5. **Liveness premises and host threading at design time.** Even though the release claim is safety-only, every safety design lists the fairness premises liveness will need: each issued launch and collective eventually completes, peer ranks eventually issue matching collectives, clients eventually read, and event waits form no cycle (given by the plan's strict partial order). In Coral, one host thread owns the session and submits for all GPUs, while client threads share queues with it via `vstd::rwlock` with a `RwLockPredicate` (and GPU startup uses `vstd::thread`). Keep submission on one thread; anything shared with another thread must go through a lock with a verified invariant, never ad-hoc flags.
6. **Litmus tests for hardware ordering.** Every ordering assumed in [`trust/assumptions/`](../../../trust/assumptions/) needs a hardware litmus test on the target device, including misuse orders (wait before record, re-record, graph replay order). CUDA documents that a wait uses the most recently captured state and an unrecorded event is a no-op; never assume HIP or another backend behaves identically without testing it.

## Tools

- **VerusSync (`tokenized_state_machine!`):** useful for protocol state machines tracking which holder has which fragments in which phase (events, collective rendezvous), using `storage_map` to hold tracked fragments. It lacks a fractional strategy, so keep a custom algebra for fractional shares. Compare against a hand-written holder first and adopt only if smaller or cheaper to verify; do not create a second permission vocabulary.
- **Temporal logic libraries (`verus_temporal_logic`):** use for liveness proofs where progress depends on fairness of other actors (`leads_to`, weak fairness, rely/guarantee). Not for safety, and unnecessary when a decreasing measure over one thread's loop proves progress.
- **`vstd` atomic invariants:** use for shared state protected by atomic steps only where a lock with an invariant does not do.
- **GPU race checkers (GPUVerify, Faial):** cross-checks on trusted kernels such as hand-written peer collectives. They supplement, never replace, the happens-before proof.

## Checklist for design notes and reviews

- Each synchronization point named with the exact permissions crossing it.
- Trusted rows state ordering or completion only; permission transfers are verified ghost code.
- Race freedom proved at startup by the plan verifier (and across invocations by session submission rules) or via one general permission/happens-before lemma for new protocols.
- Event phases explicit; wait requires the recorded phase; record transfers a chosen subset.
- Every access class (uploads, staging, pads) included in the race statement or recorded as a limit with a removal plan.
- Free, remap, and retire require all outstanding references returned from every holder.
- Memory-model premise stated with scope (`device_respects_waits`, `device_safe`); cross-device visibility appears only in collective assumptions.
- Collectives not assumed to be barriers; only each vendor call's documented ordering assumed, with matching-order premise stated and checked.
- Hardware litmus test named for every assumed ordering, including misuse orders.
- Liveness fairness premises listed; one thread submits and any cross-thread shared state uses a lock with a verified invariant.
