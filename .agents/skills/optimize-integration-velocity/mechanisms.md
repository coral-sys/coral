# Integration velocity: mechanisms

Each entry covers what a mechanism does, when it pays off, and what it costs.

## Batching merge queue

A merge queue takes up to N ready PRs, merges them onto current `main` in a
scratch branch, runs the merge-time gate on that combined tree, and lands them
in order on success so `main` equals the tested tree. On failure, it bisects
the batch, ejects the failing PR with its log, and lands the rest.

- **Pays:** whenever concurrent merges break `main` more than rarely, or
  per-PR gates repeat expensive whole-tree checks.
- **Costs:** one gate run per batch, bisection on failure, and maintaining the
  queue service. Landing latency increases by at most one batch interval.
- **Without it:** per-PR checks narrow the race window (by re-testing PRs whose
  affected crates overlap recent merges), but cannot close it completely.

## Dependency-based test and proof selection

Run only what a change can affect: the edited crates, plus their reverse
dependencies for checks whose outcome depends on callers, computed from the
build graph (as `tools/public_ci/verify_plan.py` does from `cargo metadata`,
includes, and declared reads). Files read at runtime (fixtures,
manifests, embedded files) must also be declared in the dependency graph and
checked by a lint, or selection silently misses them.

## Content-keyed result caching

Key every check result by the exact input tree (or the exact inputs the check
reads) and reuse it across local runs, per-PR CI, and post-merge jobs. Rerun
only when inputs change. Shared build caches prevent cold rebuilds after
rescheduling. Never reuse a Cargo artifact to skip Verus verification when
Verus flags or crate selection differ.

## Fail fast and order cheap checks first

Run seconds-long checks (formatting of changed files, crate-layer and AST
lints) first, and stop on the first failed required step unless explicitly
asked to keep going. A run that has already failed should not burn extra CPU.

## Flaky and slow checks

Fix a check that flips without a code change at its root cause or remove it
from the blocking path the same day; never mask it with retries. Localize,
cache, or split a check over its time budget rather than raising its timeout.
Record per-step durations on every run and alert on budget regressions, but do
not fail a PR based on noisy wall-clock timing on shared runners.

## Superseding stale runs

When a contributor pushes a new commit to a PR, cancel older queued or running
CI runs for that PR (`concurrency.cancel-in-progress` on pull requests, as in
`.github/workflows/ci.yml` and `.github/workflows/verify.yml`) so stale heads
do not occupy runner capacity.

## Integration tooling hygiene

Treat CI scripts, dispatchers, and git hooks as production code:

- Write tests covering failure modes before editing: missing or idle stdin,
  concurrent fetches, full disk, skipped targets, and fetch failures.
- Install updates to live scripts atomically (write to a new file, syntax-check,
  and rename over the old file) so running shells never read a half-written file.
- Report what actually ran: a skipped or empty run exits non-zero with a clear
  reason, never exit 0.
- Avoid hidden retries and inflated timeouts: a failure under a lock or cap
  should surface loudly.

## Pre-push hooks

A narrow pre-push hook running a one-second check on changed files (such as
`tools/fmt_check.sh`) saves a full CI round trip per failure at near-zero cost.
Keep hooks fast, fail open only when the tool itself is unavailable, and chain
with any existing hooks rather than overwriting them.
