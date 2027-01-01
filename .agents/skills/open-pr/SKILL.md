---
name: open-pr
description: Prepares and opens a pull request to main from local repository changes, running local CI and Verus checks and writing a clear PR description. Use when asked to draft, prepare, or open a pull request. Never merges, force-pushes, or pushes without being asked.
---

# Open a pull request

Keep pull requests focused, preserve unrelated local work, and report exact
verification results. Who may merge and when is the maintainers' decision; never
merge, force-push, or push to a remote unless the user asks.

## Workflow

1. **Inspect local state:**
   - Run `git status --short --branch` and inspect unstaged, staged, and
     untracked files.
   - Preserve unrelated changes; stage only files that belong to this PR.
2. **Confirm the branch:**
   - Stay on the current feature branch if appropriate; if on `main`, create a
     focused branch from current `origin/main`.
   - Do not reset or overwrite an existing branch unless explicitly asked.
3. **Review the diff and intent:**
   - Inspect `git diff --stat` and `git diff` (and `git diff --staged`).
   - Confirm any generated-looking files are intentional.
   - Recover why the change exists from the request, linked issues, commit
     history, and touched docs or tests. Ask the user if the intent or
     correctness impact is unclear.
4. **Commit cleanly:**
   - Stage only the PR's files and re-check `git diff --staged`.
   - Format commit messages and the PR title with Conventional Commits
     ([`commit`](../commit/SKILL.md)). Commit before running checks that inspect
     `HEAD` (you can amend on your local branch before pushing).
5. **Run local checks** matching the required GitHub checks (`CI` and
   `Pull request title`, described below) for the crates and files you touched.
6. **Push and open the PR** (only when asked to publish):
   - Push the branch (`git push -u origin <branch>`).
   - Open a PR targeting `main` (for example with `gh pr create --base main`).
   - Default to a draft PR (`--draft`) unless the user asks for a ready PR.

## Required checks and running them locally

Pull requests to `main` are gated by two required checks (see
[`optimize-integration-velocity`](../optimize-integration-velocity/SKILL.md#public-ci-layout-in-coral)
for the CI stage table):

- **`CI`** (`.github/workflows/ci.yml`): runs quick lint, changed-file format,
  `clippy` on edited crates, and Verus proofs on edited crates that fit
  (docs-only PRs skip Rust and Verus). Workspace tests run after merge in `Main`
  and nightly, and deferred proofs run in `Verify` and nightly; run
  `cargo test -p <crate>` and, for any proof listed under `GOES TO VERIFY` or
  `GOES TO NIGHTLY` in the summary, `cargo verus focus -p <crate>` locally (preview with
  `python3 tools/public_ci/ci_stages.py plan --changed --stage request --out plan.json < PATHS`).
- **`Pull request title`** (`.github/workflows/pr-title.yml`): checks that the
  title has the form of [`commit`](../commit/SKILL.md).

Run the relevant parts locally before opening a PR (see
[`docs/development.md`](../../../docs/development.md) for the Docker devcontainer
and [`docs/verification.md`](../../../docs/verification.md) for full Verus setup):

- **Format:** `tools/fmt_check.sh` (changed `.rs` files) or
  `tools/fmt_check.sh --all`. Fix `.rs` files, including `verus!` blocks, with
  `python3 tools/rust_form.py --write FILE...` (do not rely on `cargo fmt`).
- **Lint:** run these two commands rather than a plain `tools/lint.sh` (a plain
  run defaults to base-diff mode, fails on `prsize` in this repository, starts
  hour-long mutation suites, and runs `kbuild`, `claimhome`, and `complete`
  without `ci_in_folder.sh`):
  - `tools/lint.sh --no-base --skip doc,external,mutate,manual,skills,scan,kbuild,claimhome,complete`
  - `tools/public_ci/ci_in_folder.sh tools/lint.sh --no-base --only kbuild,claimhome,complete`
    (checks `HEAD`, so commit your changes first; also needs a `Cargo.lock`,
    which `.devcontainer/setup.sh` makes).
  - For a quick local subset: `tools/lint.sh --no-base --only strata,ast`.
  - When editing workflows or CI scripts: `python3 tools/public_ci/test_ci_workflows.py`,
    `tools/public_ci/ci_actionlint.sh`, and `python3 tools/public_ci/test_verify.py`.
- **Clippy:** `cargo clippy --locked --workspace --all-targets --features coral-std/full -- -D warnings`
  (or `cargo clippy -p <crate> --all-targets -- -D warnings` for edited crates).
- **Tests:** `cargo test -p <crate>` on edited crates.
- **Verus proofs:** `touch <crate>/src/lib.rs && cargo verus focus -p <crate>`
  to prove an edited verified crate alone without re-proving every crate below
  it (Cargo may replay an old result without the `touch`), or
  `python3 tools/public_ci/verify_prove.py --crates CRATE... --answer /tmp/ans.json`
  for the strict CI proof path (clean build, API safety, and impl checks).
- **Replay a CI job:** on Ubuntu 24.04, `python3 tools/public_ci/ci_play.py <job>`
  runs a job from `.github/workflows/ci.yml` locally.

## PR description

There is no PR template in this repository. Structure the PR body with these
four sections:

- **Problem:** why the change is needed and links to related issues, not a list
  of edited files.
- **Solution:** design, boundaries, tradeoffs, and what reviewers should focus
  on.
- **What was checked:** exact commands run and their results, plus plain
  reasons for any check skipped or deferred to CI.
- **Trust and proof impact:** whether any specification, proof, premise, or
  trusted code under `trust/` or [`docs/guarantee/50-trust.md`](../../../docs/guarantee/50-trust.md)
  changed. Never claim something is proved when it is only tested.

## Handoff

Report the PR URL, draft or ready status, branch name, commit hash, and exact
checks run (including any skipped or failed checks with reasons).
