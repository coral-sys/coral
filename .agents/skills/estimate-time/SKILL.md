---
name: estimate-time
description: Produces calibrated wall-clock and parallel-effort duration estimates for engineering, verification, and hardware tasks, preventing human-day folklore, serial-sum errors, hidden integration tails, and ignored contention. Use when forecasting how long a feature, proof, refactor, trial, or milestone will take.
---

# Estimate time

Forecasting errors usually come from quoting uncalibrated human-day folklore,
summing parallel work serially, or counting only first-draft coding time while
ignoring verification, review, CI queues, and hardware contention.

## Steps

1. **Anchor on measured durations, never folklore.**
   - Do not quote generic "engineering days", "sprints", or "weeks". Pull two
     or three recent comparable durations from local runs or git history before
     giving a number.
   - Separate **active execution time** from named external waits (CI queues,
     maintainer review turnaround, hardware reservations). Never pad work time
     with pipeline wait time, and re-anchor when check latency changes.
   - Quote wall-clock minutes or hours (with timezone for clock ETAs) alongside
     total contributor-hours or agent-hours when work runs in parallel.
   - Concrete local Coral anchors documented in this repository:
     - First devcontainer build and single-crate Verus run (`coral-collections`):
       6 minutes on a 16-core server and 10 minutes on another server
       ([`docs/development.md`](../../../docs/development.md)).
     - Full served-roots `cargo verus build`: about 26 minutes on 6 cores;
       strict `cargo verus focus` with API-safety checks: about 8 minutes on 8
       cores ([`docs/verification.md`](../../../docs/verification.md)).
2. **Separate the serial floor from parallel fan-out.**
   - Split the task into: (a) strictly serial steps (interface freeze,
     dependent probes, integration wiring, final checks), (b) independent
     parallel slices (disjoint files, crates, leaf proofs, per-target tests),
     and (c) fixed overhead (builds, CI, reviews).
   - Compute `wall-clock = serial_chain + max_i(slice_i / throughput) + fixed_overhead`.
     Never sum parallel slices serially, and never divide blindly by worker
     count.
   - Cap effective parallelism at `min(independent slices, available workers,
     build or hardware slots, disjoint file sets, reviewer throughput)`.
3. **Include all four delivery buckets.**
   Every "done and merged" estimate must cover:
   1. **Build or prove:** writing code, specs, tests, or proofs.
   2. **Verify and trim:** fixing failures, trimming solver cost (see
      [`verus-proof-cost`](../verus-proof-cost/SKILL.md)), and running negative
      controls.
   3. **Review and land:** critique rounds, `CI` and `Verify` runs, and
      conflict resolution.
   4. **Hardware or end-to-end validation:** compilation, queue wait,
      benchmarks, and replays.
   If an estimate omits any bucket, label the deliverable plainly (for example,
   "first green draft" rather than "merged").
4. **Split cheap trials from full verified builds.**
   When an idea rests on an unvalidated assumption (speedup, hardware behavior,
   or proof feasibility), quote two numbers:
   - **Stage 1 (cheap trial):** minimal unverified spike or probe to test the
     assumption (see [`perf-trial`](../perf-trial/SKILL.md)).
   - **Stage 2 (full build):** verified, tested, reviewed, and merged work,
     paid only if Stage 1 succeeds.
5. **Classify variance and quote ranges for unknowns.**
   - **Known-shape work** (same pattern recently measured): quote a tight
     wall-clock range.
   - **Unknown-shape work** (unprobed hardware fault, unsplit hard proof, novel
     architecture): quote a **likely / conservative range**, name the specific
     uncertainty driving the upper bound, and time-box a probe before
     committing to a clock ETA. For large proofs, factor in splitting via
     [`run-proof-effort`](../run-proof-effort/SKILL.md).
6. **Check live contention before giving an ETA.**
   Inspect open PRs, CI queue depth, shared hardware availability, hot-file
   overlap, and reviewer load. Adding workers onto a saturated build pool, one
   scarce GPU, or one hot file raises latency instead of lowering it (see
   [`optimize-integration-velocity`](../optimize-integration-velocity/SKILL.md)).
7. **Calibrate against actuals.**
   After completion or any miss over 2x, compare actual wall-clock time and the
   true bottleneck bucket against the forecast so the next estimate improves.

## Check

- Units are wall-clock minutes or hours (never uncalibrated human days), with
  total parallel effort stated when multiple contributors run concurrently.
- The serial floor, parallel fan-out, effective parallelism cap, and all four
  delivery buckets are explicit.
- Unvalidated ideas separate Stage 1 trial time from Stage 2 full build time.
- Unknown-shape tasks carry a range and a named tail risk, not a single guess.
