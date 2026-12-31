# Integration velocity: models

## Objective and measures

Throughput is merged, green changes per hour across all contributors. Four
measures move it:

- **Lead time:** from a change's first push to its merge. Most of lead time is
  usually queue wait, not check execution.
- **Landing frequency:** small, frequent changes conflict less and are cheaper
  to check and revert.
- **Change failure rate:** the share of merges that break `main`.
- **Recovery time:** minutes from a break on `main` to a green branch again.

Optimize the sum of everyone's waiting, weighted by the critical path, rather
than zero late failures on one change. A gate that catches a rare failure at
the cost of several minutes on every PR usually lowers overall throughput.

## Where a check runs

Check tiers, from cheapest per failure caught to most thorough:

1. **Local pre-check:** fast feedback on the change before pushing.
2. **Per-PR CI:** required checks on a single pull request.
3. **Merge-time gate:** exact merged result of a PR or batch tested before
   `main` moves.
4. **Post-merge:** full suite on `main` with fast culprit naming and revert or
   fix-forward.
5. **Periodic:** nightly or scheduled sweeps for slow, rare failures.

For a candidate check at a given tier, compare:

- `cost = runs_per_day * minutes_per_run * cost_per_minute` (including the
  queue wait added to everyone else, not only runner time), against
- `value = catch_rate * late_catch_cost` (cost of catching the same failure one
  tier later: a re-push, a CI round, red-branch minutes times blocked
  contributors, and a revert).

Place the check in the earliest tier where value exceeds cost. Localizing a
check (changed files, edited crates, or dependency-graph selection) reduces its
cost sharply without lowering its catch rate on failures the change can cause,
which is why most pre-merge checks should be localized. A check that fails
rarely and costs minutes belongs post-merge. A check that concurrent merges can
break (a whole-tree cap, a derived file, a renamed symbol) belongs at a
merge-time gate or post-merge rather than per-PR CI alone.

Do not duplicate an expensive CI job as a mandatory local pre-check: either
localize the local check or leave it to CI.

## Queues

Each runner pool is a queue. With utilization `u` (busy fraction), mean wait
scales roughly as `u / (1 - u)` times service time: about 2x at 67%, 4x at 80%,
19x at 95%, and unbounded at or above 100%. Little's law links queue depth and
wait: `jobs_waiting = arrival_rate * mean_wait`.

- Keep each pool's peak utilization near 70%. Size capacity from measured
  demand (`runs_per_hour * minutes_per_run`) against available slots.
- Cutting minutes per run adds as much effective capacity as adding machines,
  at zero hardware cost. Profile where minutes go before scaling runners.
- Reserved slots and priority classes reorder waits without shrinking total
  wait; use them sparingly for critical-path items and return idle slots.
- Avoid oversubscribing hosts: keep `slots * threads_per_slot` within physical
  cores, and cap thread pools in tools that default to all cores.
- Make wedged jobs (full disk, hung process, stalled fetch) visible quickly so
  they do not hold slots while doing nothing.

## Keeping `main` usable

Use two defenses in order:

1. **Green by construction:** test the exact merged tree before `main` moves so
   a race between two individually green PRs cannot break the branch.
2. **Fast recovery:** for everything caught post-merge, identify the culprit
   commit within minutes, fix forward or revert within a fixed window, and let
   contributors branch from the last known green commit rather than stalling.
