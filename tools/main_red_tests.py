#!/usr/bin/env python3
"""The tests main fails today, as coral-main-tests' latest completed run on main shows them, for a red-fix's bar.

Two red-fixes that each fix one of main's failing tests would deadlock: each one's bar runs the whole crate and fails
on the test the other fixes. For a red-fix pull request (land.py's express():
label `red-fix`/`redfix`, or a title starting `red-fix:`), tools/bar.sh's test lane excuses a failed test binary whose
every failed test also failed in main's latest completed coral-main-tests run. Every other failure still fails the bar.

  main_red_tests.py fetch [--repo OWNER/NAME] [--run ID]
      Where the lander runs (it needs `gh`): prints main's failed tests, comma-separated `<package>::<test>` (libtest's
      full test name), read from the failed jobs' logs of the latest completed coral-main-tests run on main, after a
      `# run <id> <head sha> <conclusion>` line on stderr. Exit 1 when no completed run or a failed job's log cannot
      be read: the caller then excuses nothing. --run ID reads that run instead (a replay).
  main_red_tests.py judge --main LIST --package PKG --rc RC --log LOG
      In tools/bar.sh, for one failed test binary of package PKG (exit code RC, output LOG): exit 0 and print one
      `excused: <package>::<test>` line per failed test when the binary failed only by tests LIST (fetch's output)
      names; else exit 1. Read fail closed: LOG must name at least one `test X ... FAILED` line, and either RC is
      libtest's 101 with their count equal to its `test result: FAILED. ... N failed` line, or RC is the bar's cap
      (124, 137) with no result line yet (the binary was stopped after those failures; its rest is left to
      coral-main-tests, as for any binary at the cap). A panic outside a test, a crash or a truncated log is never
      excused.

  main_red_tests.py mains --record FILE --base REV --repo DIR --package PKG --program NAME --rc RC --log LOG --changed FILE
      In tools/bar.sh, for one failed test binary of any request: exit 0 and print one `mains: <package>/<program>::<test>, red in main's run <id> of <commit>` line per failed test when every one of them is main's own. FILE is the
      lander's record of main's last runs, which it lays on each build host every two minutes (RECORD_S: an older one says nothing): {"t", "runs": [{"id", "sha", "whole", "programs": {"<package>/<program>": {test: digest}}}]}, the
      oldest run first. A test is main's when the newest run at or below REV that ran its program has it red with the same panics (messages: how many, where and what each says), and the request neither changes the file where it fails or its program's, nor says its name
      in a line that it adds or takes away, nor names it in its text as the red that it cures (`red-test:`, CORAL_PR_BODY). The binary has to have run to its end. No answer excuses nothing.
      A binary that died with no red test (a signal, an exit that is not libtest's 101) is main's when main's own died in the same way: `mains: <package>/<program>, exit <how>, red in ..`.
      What no program can see: a test that stops at the same words while more is wrong behind them. A test that says how many or which it found shows it; one that says only `assertion failed` does not.

A job log groups each test binary's run under `main-tests: <package> <target>: ...` (ci/main_tests_run.py, the
coral-main-tests runner); a `test X ... FAILED` line is X of the package of the group above it. A test is matched by
package and libtest name, not target (a name two targets of one package share is matched by either).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

WORKFLOW = "coral-main-tests.yml"
GROUP = re.compile(r"main-tests: ([A-Za-z0-9_-]+) [A-Za-z0-9_-]+(?: \(part \d+/\d+\))?: ")
FAILED = re.compile(r"(?:^|\s)test (\S+) \.\.\. FAILED\s*$")
RESULT = re.compile(r"test result: FAILED\. \d+ passed; (\d+) failed")
LIBTEST_FAILED_RC = 101
CAP_RCS = (124, 137)  # tools/bar.sh's per-binary cap: `timeout --foreground -k 5` (124), then its KILL (137)


def log_failures(text: str) -> set[str]:
    """`<package>::<test>` for each `test X ... FAILED` line of a coral-main-tests job log, by the group above it."""
    out, pkg = set(), None
    for ln in text.splitlines():
        g = GROUP.search(ln)
        if g:
            pkg = g.group(1)
            continue
        f = FAILED.search(ln)
        if f and pkg:
            out.add(f"{pkg}::{f.group(1)}")
    return out


RECORD_S = 1800
STAMP = re.compile(r"^\S+Z ")
DIED = re.compile(r"^main-tests: ([\w-]+) ([\w-]+)(?: \(part \d+/\d+\))?: FAILED \(exit (-?\d+)\) in ")
HEAD = re.compile(r"^(?:##\[group\])?main-tests: ([\w-]+) ([\w-]+)(?: \(part \d+/\d+\))?: (?:ok|FAILED) in ")
BLOCK = re.compile(r"^---- (\S+) stdout ----$")
PANIC = re.compile(r"^thread .* panicked at (\S+?:\d+:\d+):$")


def panics(text: str) -> dict[str, list[tuple[str, str]]]:
    """{failed test: [(the place, the message) of each panic]} of one test binary's output, in libtest's own `failures:` part. A test that fails without a panic has none."""
    out: dict[str, list[tuple[str, str]]] = {}
    at, said = None, None
    for ln in text.splitlines():
        ln = STAMP.sub("", ln)
        if m := BLOCK.match(ln):
            at, said = out.setdefault(m[1], []), None
        elif at is None:
            continue
        elif ln == "failures:" or ln.startswith("test result: "):
            at = None
        elif m := PANIC.match(ln):
            at.append((m[1], ""))
            said = True
        elif said and ln.startswith(("note: run with `RUST_BACKTRACE", "stack backtrace:", "thread '")):
            said = None
        elif said:
            at[-1] = (at[-1][0], f"{at[-1][1]}{ln}\n")
    return out


def messages(text: str) -> dict[str, str]:
    """{failed test: a digest of its panics}, "" for one without any. Not in it: the folder that the tree lies in, an address, and in which order the threads of a test said theirs."""
    plain = lambda s: re.sub(r"\b0x[0-9a-f]+\b", "0x", re.sub(r"/[^\s'\"`]*?/(?=coral/|debug/|tmp/)", "", s)).strip()  # noqa: E731
    return {t: hashlib.sha256("\0".join(sorted(f"{f}\1{plain(m)}" for f, m in ps)).encode()).hexdigest()[:16] if ps else "" for t, ps in panics(text).items()}


def programs(text: str) -> dict[str, dict[str, str]]:
    """{`<package>/<program>`: {failed test: digest}} of a coral-main-tests job log, {} for a program that passed. One that died, no test of it red, has the one name "" and how it ended. For the lander's record."""
    parts: dict[str, list[str]] = {}
    died: dict[str, dict[str, str]] = {}
    at = None
    for ln in text.splitlines():
        ln = STAMP.sub("", ln)
        if m := HEAD.match(ln):
            at = parts.setdefault(f"{m[1]}/{m[2]}", [])
        elif (m := DIED.match(ln)) and int(m[3]) != LIBTEST_FAILED_RC:
            died[f"{m[1]}/{m[2]}"] = {"": f"exit {m[3]}"}
        elif ln.startswith("##["):
            at = None
        elif at is not None:
            at.append(ln)
    return {k: {f[1]: said.get(f[1], "") for ln in v if (f := FAILED.search(ln))} or died.get(k, {}) for k, v in parts.items() for said in [messages("\n".join(v))]}


def red_at(runs: list[dict], program: str, holds) -> dict[str, tuple[str, dict]]:
    """{test: (digest, the run)} of the program's newest answer among the runs whose commit `holds` says is at or below the base. A run that was cut takes no red away."""
    red: dict[str, tuple[str, dict]] = {}
    for r in runs:
        if program in r["programs"] and holds(r["sha"]):
            red = {**({} if r["whole"] else red), **{t: (d, r) for t, d in r["programs"][program].items()}}
    return red


def mains(record: dict, now: float, holds, package: str, program: str, rc: int, log: str, changed: list[str], diff: str, text: str = "") -> list[str] | None:
    """The `mains:` line of each failed test of a binary that failed by main's own tests alone, else None."""
    failed = [m[1] for ln in log.splitlines() if (m := FAILED.search(ln))]
    counts = [int(m[1]) for m in RESULT.finditer(log)]
    if not failed and rc not in (0, LIBTEST_FAILED_RC, 124) and now - record["t"] <= RECORD_S:  # it died: main's when main's program ends in the same way, and the request edits none of its files
        how, run = red_at(record["runs"], f"{package}/{program}", holds).get("", ("", None))
        if how == f"exit {128 - rc if rc > 128 else rc}" and not any(re.search(rf"/tests/{re.escape(program)}(?:\.rs$|/)", f) for f in changed):
            return [f"mains: {package}/{program}, {how}, red in main's run {run['id']} of {run['sha'][:12]}"]
    if not failed or rc != LIBTEST_FAILED_RC or counts != [len(failed)] or now - record["t"] > RECORD_S:
        return None
    red, here, at = red_at(record["runs"], f"{package}/{program}", holds), messages(log), panics(log)
    out = []
    for t in failed:
        digest, run = red.get(t, ("", None))
        files = {f"coral/{place.split(':')[0]}" for place, _ in at.get(t, ())}
        if not digest or here.get(t) != digest or files & set(changed) or any(re.search(rf"/tests/{re.escape(program)}(?:\.rs$|/)", f) for f in changed):
            return None
        if re.search(rf"(?m)^[+-].*\b{re.escape(t.rsplit('::', 1)[-1])}\b", diff) or re.search(rf"(?m)^red-test:.*::{re.escape(t)}\s*$", text):
            return None
        out.append(f"mains: {package}/{program}::{t}, red in main's run {run['id']} of {run['sha'][:12]}")
    return out


def gh(path: str) -> str:
    return subprocess.run(["gh", "api", path], capture_output=True, text=True, check=True, timeout=120).stdout


def fetch(repo: str, run_id: str | None = None) -> tuple[dict, set[str]]:
    """main's latest completed coral-main-tests run (or run `run_id`) and its failed tests."""
    if run_id:
        run = json.loads(gh(f"repos/{repo}/actions/runs/{run_id}"))
    else:
        runs = json.loads(gh(f"repos/{repo}/actions/workflows/{WORKFLOW}/runs?branch=main&status=completed&per_page=1"))
        if not runs.get("workflow_runs"):
            raise RuntimeError("no completed coral-main-tests run on main")
        run = runs["workflow_runs"][0]
    jobs = json.loads(gh(f"repos/{repo}/actions/runs/{run['id']}/jobs?per_page=100"))["jobs"]
    tests: set[str] = set()
    for j in jobs:
        if j.get("conclusion") == "failure":
            tests |= log_failures(gh(f"repos/{repo}/actions/jobs/{j['id']}/logs"))
    return run, tests


def judge(main: set[str], package: str, rc: int, log: str) -> tuple[bool, list[str]]:
    """(excused, the binary's failed tests as `<package>::<test>`) for one failed test binary: one that ran to its end
    (libtest's rc 101, the FAILED lines counted by its one result line), or one bar.sh's cap stopped (`timeout`'s
    124, or 137 for its KILL) after FAILED lines and before any result line; either way every FAILED test in `main`."""
    failed = [f"{package}::{m.group(1)}" for ln in log.splitlines() if (m := FAILED.search(ln))]
    counts = [int(m.group(1)) for m in RESULT.finditer(log)]
    ended = rc == LIBTEST_FAILED_RC and len(counts) == 1 and counts[0] == len(failed)
    capped = rc in CAP_RCS and not counts and "test result:" not in log
    return bool(failed) and (ended or capped) and all(t in main for t in failed), failed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--repo", default="uw-syfi/llm-eq")
    f.add_argument("--run", help="a run id instead of main's latest completed run")
    j = sub.add_parser("judge")
    j.add_argument("--main", required=True, help="fetch's output: comma-separated <package>::<test>")
    j.add_argument("--package", required=True)
    j.add_argument("--rc", type=int, required=True)
    j.add_argument("--log", required=True)
    m = sub.add_parser("mains")
    for name in ("--record", "--log", "--changed", "--repo"):
        m.add_argument(name, required=True, type=Path)
    for name in ("--base", "--package", "--program"):
        m.add_argument(name, required=True)
    m.add_argument("--rc", type=int, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "mains":
        git = lambda *x: subprocess.run(["git", "-C", str(a.repo), *x], capture_output=True, text=True, errors="replace")  # noqa: E731
        try:
            diff = git("diff", "-U0", "--no-color", "--no-ext-diff", a.base, "HEAD")
            said = mains(json.loads(a.record.read_text()), time.time(), lambda sha: git("merge-base", "--is-ancestor", sha, a.base).returncode == 0, a.package, a.program, a.rc,
                         a.log.read_text(encoding="utf-8", errors="replace"), a.changed.read_text().split("\n"), diff.stdout, os.environ.get("CORAL_PR_BODY", "").replace("\r", "")) if diff.returncode == 0 else None
        except (OSError, ValueError, KeyError, TypeError) as e:
            print(f"main_red_tests: no answer: {type(e).__name__}: {str(e)[:160]}", file=sys.stderr)
            return 1
        print("\n".join(said or []))
        return 0 if said else 1
    if a.cmd == "fetch":
        try:
            run, tests = fetch(a.repo, a.run)
        except (subprocess.SubprocessError, OSError, ValueError, KeyError, RuntimeError) as e:
            print(f"main_red_tests: main's failed tests could not be read ({e}); nothing is excused", file=sys.stderr)
            return 1
        print(f"# run {run['id']} {run['head_sha']} {run['conclusion']}", file=sys.stderr)
        print(",".join(sorted(tests)))
        return 0
    main_set = {t.strip() for t in a.main.split(",") if t.strip()}
    try:
        with open(a.log, encoding="utf-8", errors="replace") as fh:
            log = fh.read()
    except OSError:
        return 1
    ok, failed = judge(main_set, a.package, a.rc, log)
    if ok:
        print("\n".join(f"excused: {t}" for t in failed))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
