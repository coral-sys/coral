#!/usr/bin/env python3
"""ci_tests.py --plan plan.json --shard NAME [--list]: builds and runs the tests of one shard of ci_plan.py, documented examples too.

A piece is a crate, or one of its test programs as CRATE/PROGRAM. A crate that has such pieces is itself all the rest: its library, its programs, its examples and each test program without a line."""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import ci_plan  # noqa: E402


def commands(mine: list[str], crates: dict[str, tuple[bool, list[str]]], cut: set[str], few: dict[str, int] | None = None) -> list[list[str]]:
    """The calls of `cargo test`. CRATES: whether each has a library, and its test programs. CUT: every piece that is one program. FEW: how many tests of a piece run at once, where it is not one for each processor: it has a call of its own."""
    few = few or {}
    of_cut = {p.split("/")[0] for p in cut}
    limit = lambda p: ["--", f"--test-threads={few[p]}"] if p in few else []
    whole = [p for p in mine if p in crates and p not in of_cut]
    out = [[x for c in whole if c not in few for x in ("-p", c)]] if set(whole) - set(few) else []
    out += [["-p", c, *limit(c)] for c in whole if c in few]
    out += [["-p", p.split("/")[0], "--test", p.split("/")[1], *limit(p)] for p in mine if "/" in p and p in few]
    for c in sorted({p.split("/")[0] for p in mine} & of_cut):
        named = [p.split("/")[1] for p in mine if p.startswith(f"{c}/") and p not in few]
        library, programs = crates[c]
        if c in mine:
            named += [t for t in programs if f"{c}/{t}" not in cut]
            out.append(["-p", c, *(["--lib"] if library else []), "--bins", *(x for t in named for x in ("--test", t)), *limit(c)])
            if library:
                out.append(["-p", c, "--doc"])
        elif named:
            out.append(["-p", c, *(x for t in named for x in ("--test", t))])
    return out


def of_list(said: str) -> set[str]:
    """The tests in what a test program says to `--list --format terse`."""
    return {ln.removesuffix(": test") for ln in said.splitlines() if ln.endswith(": test")}


def built(piece: str) -> tuple[str, Path] | None:
    """The test program PIECE, built, and the folder that cargo runs it in."""
    crate, program = piece.split("/")
    p = subprocess.run(["cargo", "test", "--locked", "--no-run", "-p", crate, "--test", program, "--message-format=json-render-diagnostics"], cwd=ROOT, stdout=subprocess.PIPE, text=True)
    made = [m for m in map(json.loads, filter(lambda ln: ln.startswith("{"), p.stdout.splitlines())) if m.get("executable") and m["target"]["name"] == program and m["target"]["kind"] == ["test"]]
    return (made[0]["executable"], Path(made[0]["manifest_path"]).parent) if p.returncode == 0 and len(made) == 1 else None


def ask(exe: str, home: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([exe, *args], cwd=home, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")


def told(line: str) -> None:
    print(f"ci_tests: {line}", flush=True)
    if at := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(at, "a") as f:
            f.write(line + "\n\n")


def apart(piece: str, own: list[str], here: bool) -> int:
    """The test program PIECE, whose tests run one after the other, each in a process of its own: what one keeps in a `static` is gone before the next. The tests OWN, its largest, have a shard of their own.
    HERE: these; else all others. Every test of the program is in one of the two, by the program's own list. 0: all passed."""
    if not (at := built(piece)):
        told(f"{piece}: FAILED: it did not build, or not as one program")
        return 1
    every, ignored = ask(*at, "--list", "--format", "terse"), ask(*at, "--list", "--format", "terse", "--ignored")
    tests = of_list(every.stdout) - of_list(ignored.stdout)
    if every.returncode or ignored.returncode or not tests or set(own) - tests:
        told(f"{piece}: FAILED: no list of its tests, or without {' '.join(sorted(set(own) - tests)) or 'any'}")
        return 1
    want, passed, red = own if here else sorted(tests - set(own)), 0, []
    for name in want:
        t0 = time.monotonic()
        got = ask(*at, "--exact", name)
        good = got.returncode == 0 and "test result: ok. 1 passed;" in got.stdout
        passed += good
        print(f"ci_tests: {name}: {'ok' if good else 'FAILED'} in {time.monotonic() - t0:.0f} s" + ("" if good else f", {ended(got.returncode)}\n{got.stdout}"), flush=True)
        red += [] if good else [f"{name} ({ended(got.returncode)})"]
    told(f"{piece}: {len(tests)} tests in the tree; here {passed} of {len(want)} passed, each by itself; the other {len(tests) - len(want)} are asked in {'its shard' if here else 'the shard large-tests'}"
         + (f"; FAILED: {'; '.join(red)}" if red else ""))
    return int(bool(red))


def ended(code: int) -> str:
    return f"killed by {signal.Signals(-code).name}" if code < 0 else f"exit {code}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--shard", required=True)
    ap.add_argument("--list", action="store_true", help="say what the shard asks, and run nothing")
    a = ap.parse_args()
    plan = json.loads(a.plan.read_text())
    shard = next(s for s in plan["shards"] if s["name"] == a.shard)
    mine, apart_of = shard["pieces"], ci_plan.large(ci_plan.LARGE)
    if big := shard.get("large"):
        if a.list:
            print("\n".join(f"{p}: {t}" for p, ts in big.items() for t in ts))
            return 0
        return max(apart(p, ts, True) for p, ts in big.items())
    if not mine:
        print("\n".join(["ci_tests: no test is asked, for", *plan["why"]]))
        return 0
    meta = json.loads(subprocess.run(["cargo", "metadata", "--no-deps", "--format-version", "1", "--locked"], cwd=ROOT, check=True, stdout=subprocess.PIPE).stdout)
    crates = {p["name"]: (any({"lib", "proc-macro"} & set(t["kind"]) for t in p["targets"]), sorted(t["name"] for t in p["targets"] if t["kind"] == ["test"] and not t.get("required-features")))
              for p in meta["packages"]}
    print(f"ci_tests: {a.shard}: {len(mine)} pieces: {' '.join(mine)}", flush=True)
    red, few = 0, ci_plan.at_once(ci_plan.COSTS)
    for piece in (p for p in mine if p in apart_of):
        if a.list:
            print(f"each test of {piece} by itself, without {' '.join(apart_of[piece])}")
        elif apart(piece, apart_of[piece], False):
            red = 1
    for args in commands([p for p in mine if p not in apart_of], crates, {p for p in ci_plan.costs(ci_plan.COSTS) if "/" in p}, few):
        cmd = ["cargo", "test", "--locked", "--no-fail-fast", *args]
        if a.list:
            print(" ".join(cmd))
        elif subprocess.run(cmd, cwd=ROOT).returncode:
            red = 1
            print(f"ci_tests: FAILED: {' '.join(cmd)}", flush=True)
    return red


if __name__ == "__main__":
    sys.exit(main())
