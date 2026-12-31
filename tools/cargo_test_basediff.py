#!/usr/bin/env python3
"""Judge the bar's failed cargo tests pre-merge by the merge base: tools/bar.sh's test step.

  cargo_test_basediff.py --log LOG --workspace WS --base-rev MB --tree DIR
  cargo_test_basediff.py --log LOG --main-red STEP [--table FILE]

LOG is the test step's cargo output on the head (every `cargo test` of the step, stdout and stderr together). Each
failed test binary is named by cargo's own rerun hint (`error: test failed, to rerun pass `-p CRATE --lib``), and its
failed tests by libtest's `test NAME ... FAILED` lines, whose count must match the binary's `test result: FAILED.
... N failed` line. Only those tests run again, on the merge base MB: `cargo test --manifest-path DIR/<ws>/Cargo.toml
-p CRATE <target> -- --exact NAME..`, one run per failed binary, in the caller's CARGO_TARGET_DIR (the base tree's
crates are other packages to cargo, by path, so they never evict the head's; the registry crates are shared).

DIR holds `git archive MB` of WS's repository, kept across runs and brought to MB file by file (a file whose bytes
match keeps its timestamp), so the base build stays warm; the repository is only read (build containers mount .git
read-only). WS's untracked Cargo.lock goes with it, so the base resolves the head's versions.

A failed test is main's only when all three hold, and is then printed as `main's: NAME` and does not fail the step:
  * the diff does not reach the test's crate: tools/affected.py, run without --edited (the selection the watcher on
    main uses), selects it neither as a crate owning, compiling in (include_str!, include!) or reading (a declared
    `[package.metadata.coral] reads` directory) a changed file, nor as a crate depending on one (any dependency
    kind, transitively), nor as a consumer whose tests check a changed file (config/consumers: `extra_tests=`, the
    crates of `premerge_tests=`), and the diff changes no workspace-wide input (`full=true`: the workspace or root
    manifest, Cargo.lock, the toolchain, .cargo/, a tools/ script outside every crate). Parked crates count
    (CORAL_PARKED=1). A run-time read is known only as the declared-reads lint rule
    (config/lint-rules/declared-reads.toml) makes crates declare it; the bar's own test selection rests on the same
    declarations. Such a test is not run on the base at all;
  * it fails on the base too;
  * its failure message (libtest's `---- NAME stdout ----` block) is the base's, line for line as a multiset, after
    both are normalized: the two workspace roots, bar log dirs, commit shas (lint_controls_basediff's RUN_DIR, SHA),
    temp paths, durations and addresses become placeholders, then lint_basediff.normalize (`:line:col`, numbers).
Every other failure fails it: a test that passes on the base or is not there, a same-name failure with another
message, a test of a crate the diff reaches, a binary whose failures cannot be named (a crash, a doc test, a hint
without `-p`), a failure with no test binary named at all (a build error), a base run that names none of the tests
(it did not build), an affected.py run that fails. A flaky test that fails on the head and passes on the base fails, as
it should. The head's own run is never repeated.

--same-on-base (ci/golden_guard.py run) drops the first condition: every failed test runs again on the base (there,
the main a carried bar merges into), and one failing there too with the same message is main's.

--main-red JOB judges by tools/main_red.toml alone, with no base run: a failed test is main's only when an unexpired
`test = "JOB:CRATE::NAME"` row names it (printed as `main's: NAME` with the row's reason, owner and expiry). It is
for a job on main itself (coral-main-tests' release-claim jobs), where there is no merge base to compare with
and a known red, owned and dated, must not hold the job's range back. Every other failure, and every unjudgeable
binary, fails it.

Prints one line per failed test and last a `cargo_test_basediff: cost ...` line with the seconds spent (bar.sh copies
it into its summary). Exit 0 when every failed test is main's, 1 when one is the change's or cannot be judged, 2 on
a usage or setup error.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lint_basediff  # noqa: E402
import main_red  # noqa: E402
from lint_controls_basediff import RUN_DIR, SHA  # noqa: E402
from sync_tree import remove, sync_tree  # noqa: E402

BINARY = re.compile(r"^\s*(Running|Doc-tests)\s")
TEST_LINE = re.compile(r"^test (?P<name>\S+) \.\.\. (?P<verdict>ok|FAILED|ignored)\b")
RESULT = re.compile(r"^test result: (?P<what>ok|FAILED)\. \d+ passed; (?P<failed>\d+) failed;")
HINT = re.compile(r"^error: test failed, to rerun pass `(?P<args>[^`]*)`")
TARGET = re.compile(r"^-p (?P<pkg>\S+) (?P<kind>--lib|--test \S+|--bin \S+|--bench \S+|--example \S+)$")
BLOCK = re.compile(r"^---- (?P<name>\S+) std(?:out|err) ----$")
ADDR = re.compile(r"\b0x[0-9a-fA-F]+\b")
DURATION = re.compile(r"\b\d+(?:\.\d+)?\s?(?:ns|us|µs|ms|s|secs?|seconds?)\b")
TMP = re.compile(r"(?:/[\w.+@-]+)*/(?:tmp|TMP|shm)[\w.+@-]*(?:/[\w.+@-]*)*")


@dataclass
class Binary:
    """One test binary's run in the log: its failed test names, libtest's failed count, and cargo's rerun hint."""
    failed: list[str] = field(default_factory=list)
    count: int | None = None
    hint: str | None = None
    payload: dict[str, list[str]] = field(default_factory=dict)


def payloads(lines: list[str]) -> dict[str, list[str]]:
    """Each failed test's message: the lines of its `---- NAME stdout ----` block, up to the next block, the
    `failures:` list or the result line."""
    out: dict[str, list[str]] = {}
    name = None
    for ln in lines:
        if m := BLOCK.match(ln):
            name = m["name"]
            out.setdefault(name, [])
        elif ln == "failures:" or RESULT.match(ln) or BINARY.match(ln) or HINT.match(ln):
            name = None
        elif name is not None:
            out[name].append(ln)
    return out


def normalize(lines: list[str], roots: list[str]) -> Counter:
    """A failure message's comparable lines (see the module docstring), as a multiset; blank lines left out."""
    out: Counter = Counter()
    for ln in lines:
        for r in roots:
            ln = ln.replace(r, "<root>")
        ln = RUN_DIR.sub("<run>", ln)
        ln = TMP.sub("<tmp>", ln)
        ln = ADDR.sub("<addr>", ln)
        ln = DURATION.sub("<dur>", ln)
        ln = lint_basediff.normalize(SHA.sub("<sha>", ln))
        if ln.strip():
            out[ln.strip()] += 1
    return out


def parse(log: str) -> list[Binary]:
    """The test binaries of a cargo test log, in order. A hint ends its binary (cargo prints it right after it)."""
    out: list[Binary] = []
    cur, lines = Binary(), []

    def close() -> None:
        if cur.failed or cur.count is not None or cur.hint is not None:
            cur.payload = payloads(lines)
            out.append(cur)

    for ln in log.splitlines():
        if BINARY.match(ln):
            close()
            cur, lines = Binary(), []
            continue
        lines.append(ln)
        if m := TEST_LINE.match(ln):
            if m["verdict"] == "FAILED":
                cur.failed.append(m["name"])
        elif m := RESULT.match(ln):
            cur.count = int(m["failed"])
        elif m := HINT.match(ln):
            cur.hint = m["args"].strip()
            close()
            cur, lines = Binary(), []
    close()
    return out


def failures(log: str) -> tuple[list[tuple[str, list[str], list[str], dict[str, list[str]]]], list[str]]:
    """The failed binaries that can be judged, as (hint, cargo target args, test names, each test's message lines),
    and why the others cannot."""
    judged, unjudged = [], []
    for b in parse(log):
        failed_run = b.hint is not None or (b.count or 0) > 0 or b.failed
        if not failed_run:
            continue
        names = sorted(set(b.failed))
        if b.hint is None:
            unjudged.append(f"a failed test binary with no rerun hint ({', '.join(names) or 'no test named'})")
        elif not (t := TARGET.match(b.hint)):
            unjudged.append(f"`{b.hint}`: not a `-p CRATE <target>` hint (a doc test, or no -p)")
        elif b.count is None or b.count == 0:
            unjudged.append(f"`{b.hint}`: no failed test count (the binary crashed or did not run)")
        elif b.count != len(names):
            unjudged.append(f"`{b.hint}`: {b.count} failed but {len(names)} named")
        else:
            judged.append((b.hint, ["-p", t["pkg"], *t["kind"].split()], names, b.payload))
    return judged, unjudged


def reached(ws: Path, rev: str) -> tuple[bool, dict[str, str]]:
    """Whose tests the diff REV...HEAD can change: (every crate's, {crate: how it is reached}). The crates
    tools/affected.py selects without --edited (the selection coral-main-tests' watcher uses): `packages=` (a crate
    owning, compiling in or reading by a declared `reads` directory a changed file, and every crate depending on one;
    every crate for a workspace-wide input), `extra_tests=` (consumer and exec-data readers whose tests check a changed
    file) and the crates of `premerge_tests=` (named tests run because they check a changed file). Parked crates are
    kept (CORAL_PARKED=1). RuntimeError when affected.py fails or prints no `packages=` line."""
    p = subprocess.run([sys.executable, str(HERE / "affected.py"), "--workspace", str(ws), "--base", rev],
                       cwd=ws, capture_output=True, text=True, env=dict(os.environ, CORAL_PARKED="1"))
    out = dict(ln.split("=", 1) for ln in p.stdout.splitlines() if re.match(r"^[a-z_]+=", ln))
    if p.returncode or "packages" not in out:
        raise RuntimeError(f"tools/affected.py --base {rev[:12]} exited {p.returncode}: "
                           f"{(p.stderr or p.stdout).strip()[-300:]}")
    if out.get("full") == "true":
        return True, {}
    how = {c: "it owns, compiles in or reads a changed file, or depends on a crate that does" for c in
           out["packages"].split()}
    for c in out.get("extra_tests", "").split():
        how.setdefault(c, "its tests check a changed file (config/consumers)")
    for item in out.get("premerge_tests", "").split():
        how.setdefault(re.split(r"[\[/=]", item, maxsplit=1)[0], f"its pre-merge test {item} checks a changed file")
    return False, how


def base_checkout(ws: Path, rev: str, tree: Path) -> Path:
    """Bring TREE to REV of WS's repository (`git archive` of the top level, then sync_tree); WS's path inside it."""
    top = subprocess.run(["git", "-C", str(ws), "rev-parse", "--show-toplevel", "--show-prefix"], capture_output=True,
                         text=True)
    if top.returncode != 0:
        raise RuntimeError(f"git rev-parse failed: {top.stderr.strip()}")
    root, prefix = (top.stdout.splitlines() + ["", ""])[:2]
    staging = tree.parent / (tree.name + ".new")
    remove(staging)
    staging.mkdir(parents=True)
    p = subprocess.Popen(["git", "-C", root, "archive", "--format=tar", rev], stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE)
    with tarfile.open(fileobj=p.stdout, mode="r|") as tf:
        tf.extractall(staging, **({"filter": "tar"} if hasattr(tarfile, "tar_filter") else {}))
    err = p.stderr.read().decode(errors="replace")
    if p.wait() != 0:
        raise RuntimeError(f"git archive {rev} failed: {err.strip()}")
    rel = prefix.strip().rstrip("/")
    # The workspace's lockfile is not tracked (coral/Cargo.lock is ignored): the base builds with the head's, so it
    # resolves the same versions, offline, and cargo adjusts only what the base's manifests change.
    lock, base_lock = ws / "Cargo.lock", staging / rel / "Cargo.lock"
    if lock.is_file() and not base_lock.exists():
        shutil.copyfile(lock, base_lock)
    sync_tree(staging, tree)
    remove(staging)
    return tree / rel if rel else tree


def base_verdicts(out: str) -> dict[str, str]:
    """libtest's verdict per test name in a base run's output: ok, FAILED or ignored."""
    return {m["name"]: m["verdict"] for ln in out.splitlines() if (m := TEST_LINE.match(ln))}


def judge_main_red(step: str, table: Path, judged: list, bad: bool, now=None) -> int:
    """--main-red JOB (`step`): each failed test is main's only when an unexpired main_red.toml row names it."""
    try:
        red, problems = main_red.entries(table, now or dt.datetime.now(dt.timezone.utc))
    except (OSError, ValueError) as e:
        print(f"cargo_test_basediff: {table} cannot be read ({e}): every failure judged")
        return 1
    for line in problems:
        print(line)
    for hint, targs, names, _ in judged:
        for n in names:
            if e := red.get(f"test:{step}:{targs[1]}::{n}"):
                print(f"main's: {n} (`{hint}`; red on main in tools/main_red.toml: {e['why']}; owner {e['owner']},"
                      f" until {e['until']})")
            else:
                bad = True
                print(f"this change's: {n} (`{hint}`; no unexpired tools/main_red.toml row "
                      f"test = \"{step}:{targs[1]}::{n}\")")
    print("cargo_test_basediff: cost none")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--log", required=True, type=Path)
    ap.add_argument("--workspace", type=Path)
    ap.add_argument("--base-rev", default="", help="the merge base (empty: none, every failure is judged)")
    ap.add_argument("--tree", type=Path, help="the kept base tree (bar.sh: $CARGO_TARGET_DIR/test-base)")
    ap.add_argument("--main-red", metavar="JOB", help="judge by tools/main_red.toml's test rows of JOB, no base run")
    ap.add_argument("--table", type=Path, default=HERE / "main_red.toml", help="with --main-red: the table")
    ap.add_argument("--same-on-base", action="store_true",
                    help="judge every failed test on the base, the crates the diff reaches included (ci/golden_guard.py"
                         " run: the base is the main the PR's carried bar merges into)")
    a = ap.parse_args(argv)
    if a.main_red is None and (a.tree is None or a.workspace is None):
        ap.error("--workspace and --tree are required without --main-red")
    try:
        log = a.log.read_text(errors="replace")
    except OSError as e:
        print(f"cargo_test_basediff: cannot read {a.log}: {e}")
        return 2
    judged, unjudged = failures(log)
    for why in unjudged:
        print(f"this change's (cannot be judged on the base): {why}")
    if not judged and not unjudged:
        print("cargo_test_basediff: the step failed but no failed test binary is named (a build error?): judged")
        print("cargo_test_basediff: cost none")
        return 1
    if a.main_red is not None:
        return judge_main_red(a.main_red, a.table, judged, bool(unjudged))
    if not a.base_rev:
        for hint, _, names, _ in judged:
            for n in names:
                print(f"this change's: {n} (`{hint}`; no merge base)")
        print("cargo_test_basediff: cost none")
        return 1
    costs, bad = [], bool(unjudged)
    # A test of a crate the diff reaches is the change's whatever the base does: not run there.
    try:
        every, how = (False, {}) if a.same_on_base else reached(a.workspace.resolve(), a.base_rev)
    except (RuntimeError, OSError, ValueError) as e:
        print(f"cargo_test_basediff: the crates the diff reaches cannot be read ({e}): every failure judged")
        return 1
    kept = []
    for hint, targs, names, msgs in judged:
        why = "a workspace-wide input changed" if every else how.get(targs[1])
        if why:
            bad = True
            for n in names:
                print(f"this change's: {n} (`{hint}`; tools/affected.py selects {targs[1]}: {why})")
        else:
            kept.append((hint, targs, names, msgs))
    if not kept:
        print("cargo_test_basediff: cost none")
        return 1
    a.tree.parent.mkdir(parents=True, exist_ok=True)
    with open(a.tree.parent / (a.tree.name + ".lock"), "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print(f"cargo_test_basediff: another run holds {a.tree}.lock: every failure judged")
            return 1
        t0 = time.monotonic()
        try:
            bws = base_checkout(a.workspace.resolve(), a.base_rev, a.tree)
        except (RuntimeError, OSError, tarfile.TarError) as e:
            print(f"cargo_test_basediff: base tree at {a.base_rev[:12]} failed ({e}): every failure judged")
            return 1
        costs.append(f"archive {time.monotonic() - t0:.0f} s")
        roots = [str(a.workspace.resolve()), str(bws)]
        for hint, targs, names, msgs in kept:
            t0 = time.monotonic()
            argv_ = ["cargo", "test", "--manifest-path", str(bws / "Cargo.toml"), *targs, "--", "--exact", *names]
            print(f"== base {a.base_rev[:12]}: {' '.join(argv_[:2] + argv_[4:])}", flush=True)
            p = subprocess.run(argv_, capture_output=True, text=True, errors="replace")
            costs.append(f"`{hint}` {time.monotonic() - t0:.0f} s")
            got = base_verdicts(p.stdout + p.stderr)
            base_msgs = payloads((p.stdout + p.stderr).splitlines())
            if not got:
                tail = "\n".join((p.stdout + p.stderr).splitlines()[-15:])
                print(f"   the base run named no test (rc {p.returncode}; it did not build?):\n{tail}")
            for n in names:
                v = got.get(n)
                if v == "FAILED":
                    head_m, base_m = normalize(msgs.get(n, []), roots), normalize(base_msgs.get(n, []), roots)
                    if head_m and head_m == base_m:
                        print(f"main's: {n} (`{hint}`; fails on the merge base too, with the same message)")
                        continue
                    bad = True
                    only = sorted((head_m - base_m).elements())[:3] or ["(no message on the head)"]
                    print(f"this change's: {n} (`{hint}`; fails on the merge base too, but with another message: "
                          f"{' | '.join(only)})")
                    continue
                bad = True
                why = {"ok": "passes on the merge base", "ignored": "ignored on the merge base",
                       None: "not run on the merge base"}[v]
                print(f"this change's: {n} (`{hint}`; {why})")
    print(f"cargo_test_basediff: cost {', '.join(costs)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
