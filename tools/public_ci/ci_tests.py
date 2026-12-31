#!/usr/bin/env python3
"""ci_tests.py --plan plan.json --shard NAME [--list]: builds and runs the tests of one shard of ci_plan.py, documented examples too.

A piece is a crate, or one of its test programs as CRATE/PROGRAM. A crate that has such pieces is itself all the rest: its library, its programs, its examples and each test program without a line."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--shard", required=True)
    ap.add_argument("--list", action="store_true", help="say what the shard asks, and run nothing")
    a = ap.parse_args()
    plan = json.loads(a.plan.read_text())
    mine = next(s["pieces"] for s in plan["shards"] if s["name"] == a.shard)
    if not mine:
        print("\n".join(["ci_tests: no test is asked, for", *plan["why"]]))
        return 0
    meta = json.loads(subprocess.run(["cargo", "metadata", "--no-deps", "--format-version", "1", "--locked"], cwd=ROOT, check=True, stdout=subprocess.PIPE).stdout)
    crates = {p["name"]: (any({"lib", "proc-macro"} & set(t["kind"]) for t in p["targets"]), sorted(t["name"] for t in p["targets"] if t["kind"] == ["test"] and not t.get("required-features")))
              for p in meta["packages"]}
    print(f"ci_tests: {a.shard}: {len(mine)} pieces: {' '.join(mine)}", flush=True)
    red = 0
    for args in commands(mine, crates, {p for p in ci_plan.costs(ci_plan.COSTS) if "/" in p}, ci_plan.at_once(ci_plan.COSTS)):
        cmd = ["cargo", "test", "--locked", "--no-fail-fast", *args]
        if a.list:
            print(" ".join(cmd))
        elif subprocess.run(cmd, cwd=ROOT).returncode:
            red = 1
            print(f"ci_tests: FAILED: {' '.join(cmd)}", flush=True)
    return red


if __name__ == "__main__":
    sys.exit(main())
