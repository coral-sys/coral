#!/usr/bin/env python3
"""Build each non-default Cargo feature of the crates a change affects, one feature at a time (Python 3 standard
library; needs `cargo`).

  feature_check.py --workspace coral --base B [--head H]   the crates affected.py selects (edited plus dependents)
  feature_check.py --workspace coral --all                 every crate
  feature_check.py --workspace coral --package C [--package D ...] [--base B]   those crates (tools/bar.sh: the edited
                                                           ones) plus the dependents' features that forward to them
  feature_check.py ... --only F [--only G ...]            only those features of the selection (tools/bar.sh's
                                                           pre-merge run: `--only release-claim`)
  feature_check.py ... --list                              print the crate:feature pairs, build nothing
  feature_check.py --workspace coral --required-features [--list]   every target with `required-features` (below)

Why: clippy and the tests build default features only, so code under `#[cfg(feature = "...")]` that no job builds
breaks silently (say an `oracle` block that reads a variable a refactor removed: the oracle build, which makes the
release accuracy evidence, breaks on main while every check stays green).

The features come from `cargo metadata --no-deps`, never from a hand list: every feature of a selected crate except
`default` and `mutant` (the switch of the planted negative controls, which must fail to build; lint.sh's mutate step and
the controls jobs build with it). Each runs as
`cargo check -p CRATE --features F --all-targets`, so targets that require the feature build too. The crate list is
affected.py's `packages=` without --edited: a change to a dependency's feature code selects the crates whose
features reach it. With --package (tools/bar.sh's pre-merge run: the crates a change edits), the named crates'
features plus each dependent's feature that forwards to one of them (`C/f`, `C?/f`, `dep:C` or an optional `C`, a
dependency renamed or not) or to a feature already picked this way (`D/g`, or the crate's own `g`), to a fixed
point. That is the subset of the --base selection most likely to break: a test target that needs such a feature
uses the edited crate's API (say a member's feature that forwards a server crate's: the edited-crates-only check
passes an API change that breaks main's feature check). With --base as well, a forwarding
dependent counts only when affected.py selects it (so a parked crate stays out, as it does on coral-next). A
dependent feature whose code reads the edited crate without forwarding to it is still checked only by coral-next.
A crate with no such feature costs nothing.

Before merge, tools/bar.sh checks only `release-claim` (the release build's configuration, which clippy's default
features never compile): its clippy lane takes this file's set (the edited crates' release-claim and the forwarding
dependents', `forwarded`) and runs one `cargo clippy --no-default-features --features ... --all-targets -- -D
warnings` in its warm clippy target directory. The whole matrix would take about a third of a bar's time. The rest
runs after merge in coral-main-tests' `features` job, on the crates edited in its range (`--package`). The
crates of a feature built without defaults (ALONE: release-claim) build in one `cargo check` (`batches`): separate
release-claim runs would take minutes of a bar, each rebuilding the shared crates and first waiting on
cargo's build lock. A failed joint run reruns each crate alone to name the failure. Only with --only: the full
matrix (coral-main-tests) still builds each crate's feature alone.

--required-features checks every workspace target that has `required-features` (a test, bin, example or bench that
cargo builds only with named features on, none of them in SKIP), with exactly those features, as `cargo check -p C --features F --test T
..`: one run per crate and distinct feature set (gated_targets). Clippy --all-targets and cargo test skip such a target
unless all its features are on, and the matrix above builds one feature at a time, only for crates a range edits, so a
target needing two non-default features, or in a crate no recent change touched, was built by no tier.
coral-main-quick's features job runs it on every push to main, in clippy's target directory key (coral-next).

Exit 0 when every check passed (or nothing was selected), 1 when one failed, 2 on a usage or selection error.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Features that are not a build configuration to keep compiling: default (the plain build already covers it) and
# the switch of the planted controls (meant to fail). And the feature of the programs that hold nothing without the cfg of
# tests/fake-driver/run.sh: alone it is refused by the crate itself, and that script builds them with both.
SKIP = ("default", "mutant", "only-by-run-sh")
# Features built without the crate's defaults: `release-claim` can refuse to compile beside a default feature, so it is
# checked as the release-claim build has it.
ALONE = ("release-claim",)


def checked_features(features: dict) -> list[str]:
    """The features of one package (cargo metadata's `features` map) this check builds, sorted."""
    return sorted(f for f in features if f not in SKIP)


def selected(ws: Path, base: str | None, head: str, everything: bool) -> list[str]:
    """affected.py's `packages=` (edited crates plus their dependents; every crate with --all or no base)."""
    cmd = [sys.executable, str(HERE / "affected.py"), "--workspace", str(ws)]
    cmd += ["--all"] if everything or not base else ["--base", base, "--head", head]
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=ws)
    for line in out.stdout.splitlines():
        if line.startswith("packages="):
            return line[len("packages="):].split()
    # affected.py fails closed after printing on an unverified Verus crate; that is lint's finding, not ours. With no
    # packages= line the selection itself failed.
    sys.stderr.write(out.stderr)
    raise SystemExit(f"feature_check: affected.py printed no packages= line (exit {out.returncode})")


def metadata(ws: Path) -> list[dict]:
    """The workspace packages (`cargo metadata --no-deps`)."""
    out = subprocess.run(["cargo", "metadata", "--no-deps", "--offline", "--format-version", "1",
                          "--manifest-path", str(ws / "Cargo.toml")], capture_output=True, text=True)
    if out.returncode != 0:
        sys.stderr.write(out.stderr)
        raise SystemExit(f"feature_check: cargo metadata failed (exit {out.returncode})")
    return json.loads(out.stdout)["packages"]


def pairs(ws: Path, crates: list[str]) -> list[tuple[str, str]]:
    """(crate, feature) for each checked feature of each selected crate, in workspace order."""
    want = set(crates)
    return [(p["name"], f) for p in metadata(ws) if p["name"] in want for f in checked_features(p.get("features", {}))]


def forwarded(packages: list[dict], edited: list[str], allowed: set[str] | None = None) -> list[tuple[str, str]]:
    """(crate, feature) for each checked feature of a crate outside `edited` (and inside `allowed`, when given) that
    forwards to an edited crate (`E/f`, `E?/f`, `dep:E`, or `E` naming an optional dependency) or to a pair already
    picked (`D/g`, `D?/g`, or the crate's own feature `g`), to a fixed point; in workspace order."""
    names = {p["name"] for p in packages}
    hit = set(edited)
    picked: set[tuple[str, str]] = set()
    cand = [p for p in packages if p["name"] not in hit and (allowed is None or p["name"] in allowed)]

    def reaches(p: dict, value: str) -> bool:
        deps = {d.get("rename") or d["name"]: d["name"] for d in p.get("dependencies", []) if d["name"] in names}
        if value.startswith("dep:"):
            return deps.get(value[4:]) in hit
        if "/" in value:
            key, feat = value.split("/", 1)
            dep = deps.get(key.rstrip("?"))
            return dep in hit or (dep, feat) in picked
        return (p["name"], value) in picked or deps.get(value) in hit

    grew = True
    while grew:
        grew = False
        for p in cand:
            for f in checked_features(p.get("features", {})):
                if (p["name"], f) not in picked and any(reaches(p, v) for v in p["features"][f]):
                    picked.add((p["name"], f))
                    grew = True
    return [(p["name"], f) for p in cand for f in checked_features(p.get("features", {})) if (p["name"], f) in picked]


def batches(todo: list[tuple[str, str]], joint: bool = True) -> list[tuple[list[tuple[str, str]], list[str]]]:
    """The cargo runs for `todo`, as (pairs, `cargo check` arguments after the manifest): the crates of each ALONE
    feature together in one run (`-p A -p B --features A/f,B/f --no-default-features`), so the crates they share build
    once under that configuration and cargo's build lock is taken once; every other pair alone (every pair, without
    `joint`). Cargo unifies the features of the crates in one run, as the release build does; a joint failure is
    attributed by `check`."""
    out: list[tuple[list[tuple[str, str]], list[str]]] = []
    groups: dict[str, list[tuple[str, str]]] = {}
    for c, f in todo:
        if f in ALONE:
            groups.setdefault(f, []).append((c, f))
    for f, group in groups.items():
        if len(group) == 1 or not joint:
            out += [([(c, f)], ["-p", c, "--features", f, "--all-targets", "--no-default-features"]) for c, _ in group]
            continue
        args = [a for c, _ in group for a in ("-p", c)]
        out.append((group, args + ["--features", ",".join(f"{c}/{f}" for c, _ in group), "--all-targets",
                                   "--no-default-features"]))
    out += [([(c, f)], ["-p", c, "--features", f, "--all-targets"]) for c, f in todo if f not in ALONE]
    return out


def gated_targets(packages: list[dict]) -> list[tuple[str, list[str], list[tuple[str, str]]]]:
    """Every target of `packages` (cargo metadata) with `required-features`, grouped by crate and feature set:
    (crate, the features in the order the first such target lists them, [(kind, target)]), in workspace order."""
    out: dict[tuple[str, frozenset], tuple[str, list[str], list[tuple[str, str]]]] = {}
    for p in packages:
        for t in p.get("targets") or ():
            feats = t.get("required-features") or []
            kinds = [k for k in t.get("kind") or () if k in ("test", "bin", "example", "bench")]
            if feats and kinds and not set(SKIP) & set(feats):
                out.setdefault((p["name"], frozenset(feats)), (p["name"], list(feats), []))[2].append(
                    (kinds[0], t["name"]))
    return list(out.values())


def gated_args(group: tuple[str, list[str], list[tuple[str, str]]]) -> list[str]:
    """The `cargo check` arguments (after the manifest) for one gated_targets group."""
    crate, feats, targets = group
    return ["-p", crate, "--features", ",".join(feats)] + [a for k, n in targets for a in (f"--{k}", n)]


def cargo_check(ws: Path, args: list[str]) -> int:
    """One `cargo check` run, its time printed."""
    print(f"== feature_check: check {' '.join(args)}", flush=True)
    t = time.monotonic()
    rc = subprocess.run(["cargo", "check", "--manifest-path", str(ws / "Cargo.toml")] + args).returncode
    print(f"feature_check: {' '.join(a for a in args if not a.startswith('-'))} exit {rc} after "
          f"{time.monotonic() - t:.0f} s", flush=True)
    return rc


def check(todo: list[tuple[str, str]], run, joint: bool = True) -> list[str]:
    """Run `batches(todo)` with `run(args) -> exit code`; the failed `crate:feature` names. A joint run that fails is
    attributed by running each of its pairs alone (only on failure); when none fails alone, the joint run itself is
    the failure (fail closed: features that break only together still fail)."""
    failed: list[str] = []
    for group, args in batches(todo, joint):
        if run(args) == 0:
            continue
        if len(group) == 1:
            failed.append(f"{group[0][0]}:{group[0][1]}")
            continue
        alone = [f"{c}:{f}" for (c, f) in group for _, a in batches([(c, f)]) if run(a) != 0]
        failed += alone or ["+".join(f"{c}:{f}" for c, f in group) + " (together only)"]
    return failed


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--workspace", default=str(HERE.parent))
    ap.add_argument("--base")
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--package", "-p", action="append", default=[], metavar="CRATE",
                    help="check this crate's features and the dependents' features that forward to it (repeatable; "
                         "with --base, only dependents affected.py selects)")
    ap.add_argument("--only", action="append", default=[], metavar="FEATURE",
                    help="check only this feature of the selection (repeatable)")
    ap.add_argument("--list", action="store_true", help="print the crate:feature pairs and build nothing")
    ap.add_argument("--required-features", action="store_true",
                    help="check every workspace target that has required-features, with them on (gated_targets)")
    a = ap.parse_args(argv)
    ws = Path(a.workspace).resolve()
    if a.required_features:
        groups = gated_targets(metadata(ws))
        if a.list:
            print("\n".join(f"{c}/{k}/{n}:{','.join(f)}" for c, f, ts in groups for k, n in ts))
            return 0
        start = time.monotonic()
        failed = [f"{g[0]}[{','.join(g[1])}]" for g in groups if cargo_check(ws, gated_args(g)) != 0]
        n = sum(len(g[2]) for g in groups)
        print(f"feature_check: result: {n} feature-gated targets in {len(groups)} runs in "
              f"{time.monotonic() - start:.0f} s, " + (f"FAILED: {' '.join(failed)}" if failed else "all passed"))
        return 1 if failed else 0
    if a.package:
        edited = list(dict.fromkeys(a.package))
        packages = metadata(ws)
        allowed = set(selected(ws, a.base, a.head, False)) if a.base else None
        todo = [(p["name"], f) for p in packages if p["name"] in edited
                for f in checked_features(p.get("features", {}))]
        todo += forwarded(packages, edited, allowed)
        crates = list(dict.fromkeys(edited + [c for c, _ in todo]))
    else:
        crates = selected(ws, a.base, a.head, a.all)
        todo = pairs(ws, crates)
    if a.only:
        todo = [(c, f) for c, f in todo if f in a.only]
    if a.list:
        print("\n".join(f"{c}:{f}" for c, f in todo))
        return 0
    if not todo:
        print(f"feature_check: result: {len(crates)} crates selected, none has a non-default feature to build")
        return 0
    start = time.monotonic()
    # --only (tools/bar.sh's pre-merge run) builds the crates of an ALONE feature together; the full matrix
    # (coral-main-tests' features job) keeps every crate's feature alone, so a crate that builds only beside another
    # is still caught after the merge.
    failed = check(todo, lambda args: cargo_check(ws, args), joint=bool(a.only))
    print("feature_check: built " + " ".join(f"{c}:{f}" for c, f in todo))
    print(f"feature_check: result: {len(todo)} features of {len(crates)} crates in {time.monotonic() - start:.0f} s, "
          + (f"FAILED: {' '.join(failed)}" if failed else "all passed"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
