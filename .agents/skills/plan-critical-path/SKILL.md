---
name: plan-critical-path
description: Builds, audits, and compresses an end-to-end critical-path schedule from the final goal backward by locking contracts early, wiring a vertical slice first, cutting false serial edges, and deleting replaced code immediately. Use when planning a milestone, forecasting completion, or shortening a serial schedule.
---

# Plan critical path

Most schedule slips come from false serial dependencies, throwaway stepping
stones, and late end-to-end integration rather than raw coding speed. Plan
backward from the final acceptance bar and compress the longest chain directly.
Apply parallel staffing or review steps only within what your tools and user
allow.

## Steps

1. **Anchor on the acceptance bar and live repository state.**
   Inspect `git fetch origin && git log origin/main`, open pull requests, and
   the target bar (for serving targets, see
   [`docs/development.md`](../../../docs/development.md#the-performance-bar) and
   [`docs/guarantee/README.md`](../../../docs/guarantee/README.md)).
2. **Wire the skeleton first, and try risky ideas cheaply before proving.**
   Follow [`docs/principles.md`](../../../docs/principles.md) principle 1:
   connect the real entry point through the real stack to the top theorem on
   the cheapest faithful stand-in (such as `bash tests/fake-driver/run.sh` on
   CPU) and lock cross-layer interfaces as a small compiling header before
   fanning out work. When performance or hardware feasibility is uncertain, run
   a cheap unverified trial first ([`perf-trial`](../perf-trial/SKILL.md)) so
   you do not invest proof effort in a design that will be discarded.
3. **Build the dependency graph and find the longest chain.**
   Record one owner, a measured duration (see
   [`estimate-time`](../estimate-time/SKILL.md)), named technical dependencies
   (see [`orchestrate-work`](../orchestrate-work/SKILL.md)), and a binary exit
   check per item. Compute the critical path and off-path slack; focus cuts on
   the longest chain. On a fast-moving `main`, plan file-level detail only to
   the next clean cut and keep later cuts as one-line summaries.
4. **Cut false serial edges and throwaway detours.**
   Challenge every edge on the critical path:
   - **No throwaway stepping stones:** do not build an interim design only to
     rewrite it (for example, proving a single-GPU statement before generalizing
     when one plan covers any GPU count). Cancel work superseded by a redesign.
   - **Ban worker-sharing waits and split stacked work:** never serialize two
     tasks that share no file, interface, or machine; assign them in parallel
     when capacity allows. Split stacked deliverables (two backends, or proof
     skeleton plus leaf lemmas via [`run-proof-effort`](../run-proof-effort/SKILL.md)).
   - **Replace wave barriers with anchor and tail splits:** never block
     downstream tracks on an entire wave or phase. Split a structural change
     into a minimal blocking anchor (types, interfaces, module moves, and the
     check refusing the old form) and a non-blocking parallel tail (docs,
     cleanups).
   - **Land foundation before features:** land structural refactors and their
     enforcement check before fanning out feature branches, so features build
     on the new paths instead of rebasing repeatedly.
   - **Collapse strictly serial chains:** put same-owner steps that each depend
     on the previous step on one branch and in one PR so they pay review and CI
     latency once. Split only work that can land in any order.
   - **Decouple interface from implementation:** build adapters, contracts, and
     tests against the frozen interface in parallel with the implementation.
   - **Use standing hardware early:** run early end-to-end checks and profiles
     on any compatible available hardware before waiting on a scarce booking.
5. **Delete old code immediately.**
   Delete replaced code paths, shims, and stale docs in the same change once
   the replacement passes its slice
   ([`docs/principles.md`](../../../docs/principles.md), principle 8), and
   propose closing superseded pull requests to their owners. Leaving two forms
   side by side causes contributors to extend dead paths.
6. **Re-plan after each cut.**
   After a cut lands, re-plan the next cut against live `origin/main`, compare
   actual durations against forecasts, and run a fresh-eyes audit
   ([`orchestrate-work`](../orchestrate-work/SKILL.md#fresh-eyes-audits)).
   Check any new gate or hold with
   [`process-decision-check`](../process-decision-check/SKILL.md).

## Check

- Every item on the critical path has one owner, a measured duration, a binary
  exit check, and zero wave or phase barriers.
- No throwaway stepping-stone tasks remain in the plan or open PRs.
- No feature task blocks a foundation refactor, and strictly serial same-owner
  changes are not split into unnecessary sequential PRs.
- Every replaced code path has a deletion step tied to the replacement's first
  passing slice.
