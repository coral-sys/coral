---
name: orchestrate-work
description: Coordinates multi-person or multi-agent engineering work through disjoint ownership, a named-edge work graph, clean handoffs, fresh-eyes reviews, and structured escalations. Use when splitting an implementation effort across contributors or agents; for critical-path cuts see plan-critical-path, and for splitting one large Verus proof see run-proof-effort.
---

# Orchestrate work

Split large engineering efforts so design authority and implementation execution
do not starve each other. Apply every delegation, concurrency, or review step
strictly within what your tools and user allow; never spawn agents, push, or
merge without permission.

## Responsibilities

Separate four responsibilities so design and execution do not starve each other
(one person may hold several on a small effort):

- **Design and trust:** owns specifications, cross-crate contracts, and trust
  assumptions ([`docs/architecture.d/README.md`](../../../docs/architecture.d/README.md)).
  Keep this authority in one place so contracts and trust assumptions do not
  drift across parallel tracks.
- **Execution:** turns frozen interfaces into green, merged code, managing work
  partitioning and integration throughput.
- **Slice ownership:** owns a disjoint set of crates, modules, or deliverables.
- **Scoped tasks:** executes one bounded change or review in fresh context.

Give contributors goals, invariants, ownership boundaries, and acceptance checks
rather than micromanagement. Handle local proof tactics, formatting, and tests
within frozen specs locally; never invent or weaken a specification, trust
assumption, or cross-module contract locally.

## Ownership and lifecycle hygiene

1. **Disjoint ownership:** assign every active crate, module, or deliverable to
   exactly one owner. Never overlap active scopes.
2. **Fresh context per task:** start a fresh worker or session per distinct
   task, critique, or pull request. Continue an existing one only for the same
   task.
3. **Clean retirement and rotation:** when a domain ends, context drifts, or a
   queue piles up around one lead, write a short handoff note, drain running
   work, and retire or split the lead into disjoint focused leads rather than
   repurposing a bloated thread.
4. **Protect structural work:** reserve capacity for structural refactors and
   core expressiveness alongside feature tracks. Hold a refactor only when it
   directly overlaps the exact same files as an imminent merge.

## Work graph and dispatch

Maintain one flat dependency graph (DAG) of active tasks rather than phase
buckets or prose tables:

1. **Walk backward from end goals:** periodically reconcile merged PRs,
   completed tasks, stale statuses, and newly surfaced work from the target
   acceptance bar (such as [`docs/development.md`](../../../docs/development.md#the-performance-bar)
   and [`docs/guarantee/README.md`](../../../docs/guarantee/README.md)). Surface
   any unowned or unscheduled item. When pausing work, record a wake trigger
   and owner so paused items are not silently forgotten.
2. **Require a named technical reason on every edge:** each dependency must
   cite a concrete code, type, contract, or artifact dependency. Split
   same-file hotspots structurally, and apply
   [`plan-critical-path`](../plan-critical-path/SKILL.md) to cut wave barriers,
   collapse strictly serial same-owner chains into one PR, and partition long
   critical tasks (sized with [`estimate-time`](../estimate-time/SKILL.md)).
3. **Dispatch from one ready frontier:** start zero-dependency tasks by
   critical slack without waiting for unrelated work to finish, while avoiding
   parallel edits to the same files.

## Fresh-eyes audits

Periodically run an independent, read-only, fresh-context review (by a
colleague or a separate review agent, if your setup allows) against live
repository state, open PRs, and the work graph. Have it check for:

- Unowned, stalled, or unblocked items held only by phase boundaries.
- Active branches carrying machinery superseded by a newer design ruling.
- False serial order between PRs with disjoint files and no shared new type.
- Oversized single-worker critical tasks or silent CI and queue slowdowns (see
  [`optimize-integration-velocity`](../optimize-integration-velocity/SKILL.md)
  and [`process-decision-check`](../process-decision-check/SKILL.md)).

Never accept a shortcut that drops a proof, test, review, or check, or weakens
a specification. When an audit catches a missed item, fix the process gap that
hid it, not only the item itself.

## Escalation

Encourage contributors to test proof or design tractability early and escalate
promptly when a task fights the verifier or hits a spec wall. Escalate with a
5-line evidence packet instead of working around a boundary locally:

1. **Blocked clause:** exact spec, contract, or file blocked.
2. **Observed fact:** measured failure, solver behavior, or conflict.
3. **Options:** concrete alternatives and their tradeoffs.
4. **What continues:** independent work proceeding meanwhile.
5. **Crisp question:** the exact ruling needed.

Escalate immediately on any false or vacuous spec clause, trust-assumption or
cross-boundary contract change, lint or generality exception, spec-shaped
solver wall, contradicting hardware measurement, or monolithic file blocking
parallel merges.
