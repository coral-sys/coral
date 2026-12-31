---
name: optimize-integration-velocity
description: Raises integration velocity (merged, green changes per hour plus critical-path latency) by placing each check where its value beats its cost, keeping build capacity below saturation and main green, and testing CI tooling. Use when adding or tuning any check, gate, CI job, or merge rule, or when queues, build times, or red-branch time grow.
---

# Optimize integration velocity

The objective is merged, green changes per hour across all contributors, with
the critical path weighted, rather than zero late catches on any single change.
Judge every gate, CI job, or merge rule by its effect on queue wait plus wall
time plus the cost of recovering a broken `main`.

See [`models.md`](models.md) for the check-placement and queueing models, and
[`mechanisms.md`](mechanisms.md) for batching, selection, caching, and tooling
hygiene.

## Public CI layout in Coral

- **`.github/workflows/ci.yml` (`CI`):** runs `format` (`tools/fmt_check.sh --all`),
  `lint` (`tools/lint.sh` and workflow script tests), and `clippy`
  (`cargo clippy --locked --workspace --all-targets --features coral-std/full -- -D warnings`).
- **`.github/workflows/verify.yml` (`Verify`):** `tools/public_ci/verify_plan.py`
  inspects `cargo metadata`, source includes, and declared reads to select the
  crates holding a changed file, any crate compiling it in, and all crates that
  depend on them (falling back to all verified crates when uncertain, and
  always proving all crates on `main`), then packs shards using
  `tools/public_ci/verify_costs.tsv`; `tools/public_ci/verify_prove.py` proves
  each shard from a clean build and checks API safety and impl coverage.

## Hard rules

- **Keep pre-integration checks fast and scoped:** target a few minutes for
  per-PR checks (changed files' formatting, fast lints, edited crates' proofs
  and tests). Move slow whole-tree sweeps, mutation suites, and multi-seed
  proofs to post-merge or scheduled jobs with fast culprit naming. Long
  pre-merge checks let other PRs land underneath them, buying rebases and
  merge conflicts rather than safety.
- **No silent passes:** a check or watcher that cannot find a result or skipped
  a crate reports failure or "unknown", never "green". Note that Cargo alone
  does not track Verus flags and may exit 0 on a stale build without verifying;
  always verify from Verus's own results output (as `tools/public_ci/verify_prove.py`
  does).
- **Fix slow checks at the root:** localize, cache, or split a slow step. Never
  raise a timeout, add a retry, or blindly multiply shards (which multiplies
  cold builds and hides the cause).
- **Handle wide changes cleanly:** avoid letting a workspace-wide refactor race
  endlessly against small merges; coordinate a brief overlap window rather than
  freezing unrelated PRs.

## Steps

1. **Measure before deciding.** Collect current per-step wall times, queue wait,
   slot utilization, merges per hour, and red-branch duration with causes. If a
   number is missing, instrument it first; a decision without a baseline cannot
   be evaluated.
2. **Name the binding constraint:** CPU or GPU capacity, serial waiting on one
   resource, red-branch recovery, flaky or slow checks, or review turnaround.
   Optimizing anything else will not raise throughput.
3. **Place checks with the cost/value model** ([`models.md`](models.md), "Where
   a check runs"). Compare `runs_per_day * minutes_per_run * queue_cost`
   against `catch_rate * late_catch_cost` across tiers (local pre-check,
   per-PR CI, merge-time gate, post-merge, periodic). Localize a check to
   changed files or affected crates (`tools/public_ci/verify_plan.py --changed`)
   before placing it before merge.
4. **Never run the same check twice on identical inputs.** Either share a
   content-keyed cache or keep the local check a strict, cheaper subset of CI.
5. **Keep build pools below saturation (near 70% utilization)**
   ([`models.md`](models.md), "Queues"). Cap threads so concurrent jobs times
   threads per job fits the available cores.
6. **Keep `main` green by construction or fast recovery.** Test the exact merge
   result before `main` advances where possible; for post-merge checks, name
   the culprit commit quickly and fix forward or revert ([`mechanisms.md`](mechanisms.md)).
7. **Treat CI scripts and hooks as production code.** Write unit tests and
   negative controls ([`negative-controls`](../negative-controls/SKILL.md)) for
   failure modes (empty inputs, concurrency, full disk, skipped crates) before
   editing workflow scripts (for example `tools/public_ci/test_ci_workflows.py`
   and `tools/public_ci/test_verify.py`).
8. **Encode rules as tests or lints, not prose.** Audit any new gate or hold
   with [`process-decision-check`](../process-decision-check/SKILL.md).
9. **Re-measure after landing** and undo any change whose numbers got worse.

## Signals that call for this skill

- A check or CI step exceeds 10 minutes, or overhead (setup, format, lint)
  exceeds the change's own checks.
- Runners stay above core count in load, queues grow faster than they drain, or
  `main` turns red from merge races more than rarely.
- The same CI failure mode recurs without a test or negative control preventing
  it.
