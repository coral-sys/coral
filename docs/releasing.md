# Releasing Coral

Releases run from `.github/workflows/release.yml` (**Release** under GitHub Actions), started by hand on `main` in two steps: `dry`, then `publish`. The same two commands can also be run by hand without GitHub.

## 1. Stage a release (`dry`)

Open **Actions -> Release -> Run workflow** on `main` and fill in:

- `action`: `dry` (default)
- `owner`: the crates.io login that owns the crates
- Leave `dry_run`, `digest`, and `go` blank.

This runs `tools/release_prepare.py` on `main`'s head with all release checks and prints the planned upload steps. It uploads nothing and has no access to any secret. Staging takes about 30 minutes (job limit: 3 hours).

When the run is green:

- Read the `manifest` artifact (`manifest.json`) and the upload steps in the run summary. GPU results are listed in the manifest under `gpu_evidence` and are not a check. The `staged-release` artifact (about 53 MB) is kept for 30 days.
- Copy the two values printed in the summary for Step 2: the run's ID (`dry_run`, the long number given in the summary and in the run's URL after `/runs/`, not the small `#N` number) and the 64-digit SHA-256 `digest` of `manifest.json`.

If the run is red, the first line of the summary states why. If the version is already on crates.io in whole or in part, raise the version in `Cargo.toml` and run `dry` again.

## 2. Publish to crates.io (`publish`)

Open **Actions -> Release -> Run workflow** on `main` and fill in:

- `action`: `publish`
- `owner`: the same crates.io login
- `dry_run`: the run's ID from Step 1 (the long number after `/runs/`)
- `digest`: the 64-digit SHA-256 digest from Step 1
- `go`: `release <version>` (for example, `release 0.1.0`)

This downloads the `staged-release` artifact from Step 1 and uploads those exact archives without repacking anything. A required reviewer of the `crates-io` environment must approve the run before any upload starts. Before you approve, compare the `digest` with the one in the dry run's summary.

`main` may advance between Step 1 and Step 2; `publish` uploads what Step 1 staged, as long as that commit remains in `main`'s history. With all crate names already on crates.io, about 65 crates take about 35 minutes. New crate names upload 5 at once and then one every 10 minutes (60 new names take about 9 hours).

## What stops an upload, and how to continue

**Before a reviewer is asked**, `publish` stops if:

- it was started on a branch other than `main`, or `main` moved on between pressing Run and the check;
- `go`, `digest`, or `dry_run` is empty or has the wrong format;
- `dry_run` is not a green `dry` run of `.github/workflows/release.yml` on `main`.

**After approval and before the first upload**, `publish` stops if:

- `digest` does not match the staged `manifest.json`, or the version in `go` does not match the staged version;
- any staged file changed, the staged commit is not in `main`'s history, or `owner` is not an owner in the manifest;
- a crate of this release went up less than 20 minutes ago.

**Concurrent uploads:** two runs of this workflow wait for each other; a third run started while one waits cancels the waiting one. If another upload published recently, `publish` stops (`--alone 20` refuses to run if a crate of this release went up less than 20 minutes ago, including from your own earlier run, or if a crate appears on crates.io mid-run).

**GitHub's 6-hour job limit:** the upload stops itself cleanly after 5 hours 30 minutes and marks the run red with instructions. Wait 20 minutes, then start `publish` again with the exact same `owner`, `dry_run`, `digest`, and `go`. Every crate already on crates.io with the manifest's checksum is skipped automatically.

**Any other stop** (a crates.io refusal, an index delay, or a cancelled run): fix what the error names and start `publish` again with the same inputs (waiting 20 minutes if crates were just uploaded). The `upload-log-<attempt>` artifact holds `release.log`.

| Error | Action |
| --- | --- |
| the destination moved on | `main` changed before `--copy`: stage anew |
| the release's commit is not in its history | public `main` was rewritten or the copy was not made; its owner decides |
| the registry refused | fix what it names (usually login or owner), then run `publish` again |
| the registry does not have it | check the crate's page; if absent, run `publish` again |
| its index does not show it | wait, then run `publish` again |
| other bytes | a version cannot be replaced: raise the version and stage anew |

**What cannot be undone:** an uploaded version stays on crates.io (it can be yanked, not deleted or replaced), a new crate name belongs to the login that uploaded it, and anything pushed publicly may have been read.

## One-time repository setup

A repository administrator must create the `crates-io` environment **before** the first `publish` run. GitHub creates a missing environment automatically with no protection rules, so it must be configured with reviewers first:

1. Create environment `crates-io` under **Settings -> Environments**.
2. Restrict **Deployment branches and tags** to `main` only.
3. Add **Required reviewers**.
4. Add the environment secret `CARGO_REGISTRY_TOKEN`: a crates.io token allowed to publish new versions (and new crates when new names are added).

No other job or environment has access to any secret.

## Releasing by hand without GitHub

The workflow runs the same two scripts you can run locally (requires Python 3.11.4+, `git`, `cargo`, and Verus):

1. **Stage** from a clean checkout of a `main` commit into a new folder outside any git repository:
   ```bash
   git worktree add --detach ../release <commit of main> && cd ../release
   python3 tools/release_prepare.py --commit <40-digit commit> --owner <crates.io login> --out <new folder>
   ```
   `release_prepare.py` verifies the commit, `release/not-public.toml` exclusions, absence of private paths/hosts/keys (`search.tsv`), crate metadata and uniqueness on crates.io, archive builds, `tests/external` tests and proofs, and external dependency checksums. Review `changes.tsv` and `manifest.json` before proceeding. If some crates of this version are already on crates.io, pass `--published FILE` (`<sha256> <name>-<version>.crate` per line).

2. **Preview and run** from the same checkout:
   ```bash
   python3 tools/release_run.py <folder>/manifest.json --digest <digest>
   export RELEASE_BY=<your login>
   python3 tools/release_run.py <folder>/manifest.json --digest <digest> --copy --live
   python3 tools/release_run.py <folder>/manifest.json --digest <digest> --upload --live --alone 20
   ```
   Skip `--copy` when releasing directly from the public repository. `--upload --live` requires `CARGO_REGISTRY_TOKEN` in the environment (revoke it afterwards) and asks you to type the confirmation (or pass `--go FILE` containing `release <version> <digest>`). `--alone MINUTES` refuses to upload if a crate of this release went up within that window, including from your own earlier run. Before `--upload`, make sure the public repository is readable; each crate page links to it. Until the upload finishes, leave the checkout and the staged folder untouched. Crates upload in a fixed order: everything `coral-sdk` depends on, `coral-sdk`, everything `coral-std` depends on, `coral-std`, then the rest.
