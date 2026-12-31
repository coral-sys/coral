#!/usr/bin/env python3
"""What the slow jobs of ci.yml have to ask for a change: the crates whose tests run, in which shards, and whether the pretend GPU, the outside users and the pages' tools are asked. (Python 3.11, git, cargo.)

  ci_plan.py --event pull_request --head SHA --out plan.json [--github-output FILE]    HEAD is GitHub's merge of the request into its base
  ci_plan.py --event push --out plan.json [--github-output FILE]                       everything
  ci_plan.py --changed --out plan.json < PATHS                                         for these paths, one a line (to try it by hand)

The choice is verify_plan.py's: the crates that hold or read a changed file, all that stand on them, and everything where it is not sure. Three things are added, for tests do more than proofs:
a crate also stands on what its tests alone name; a test opens files of other folders while it runs, and says them as `../..` in its text; and every crate is asked, not the proved ones alone."""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
sys.path.insert(0, str(HERE))
import verify_plan  # noqa: E402

COSTS = HERE / "ci_test_costs.tsv"
LARGE = HERE / "ci_large_tests.tsv"
FAKE = "coral-fake-driver"
GPU_PARTS = ["1", "2", "3", "4", "by-hand"]  # run.sh --part K/4, and what only runs by hand on a GPU use: it is compiled
BUDGET = 1700  # seconds of a shard on the machine of ci_test_costs.tsv; GitHub's took three quarters of its time in the first runs
PROCESSORS = 3.9  # how many the build of the whole workspace kept busy, of 4
AVERAGE = (12.0, 18.0, 14.0)
EXAMPLES = 1.0  # the documented examples of a crate: cargo starts a program for them in every crate, 65 s for 113 on GitHub
# verify_plan.py cannot list what these read, for a name is put together or a build script asks. Read by hand: all of it is in the crate's folder, or behind a link of it, or said in its text as `../..`.
# A crate that is not here and whose reads it cannot list is asked for every change.
READ_BY_HAND = {"cargo-coral", "coral-cpu-kernels", "coral-fake-driver", "coral-server-command", "coral-test-plans", "coral-test-planted-texts"}
# Its `../..` stands behind a device's folder of kernels that it is given, never behind its own.
BEHIND = {"coral-contract-scaffold": "std/kernels"}
ABOVE = re.compile(r'"/?((?:\.\./)*\.\.(?:/[^"\\\n]*)?)"')


def of_a_test(rel: str) -> bool:
    """Whether no other crate can have this file's code: it is a test program's, or a module that only tests compile."""
    return bool(re.search(r"/(tests|benches|examples)/|(_tests?|/tests?)\.rs$", rel))


def for_tests(tree: verify_plan.Tree, metadata: dict) -> verify_plan.Tree:
    """TREE with what tests stand on and open, and every crate as one to ask. `opens`: what a crate's own tests open, which says nothing of the crates above it; "." is the whole tree."""
    tree.on = {p["name"]: {d["name"] for d in p["dependencies"] if d.get("path")} for p in metadata["packages"]}
    tree.proved = set(tree.at)
    tree.guess -= READ_BY_HAND
    if gone := sorted(n for n in (READ_BY_HAND | set(BEHIND)) - set(tree.at)):
        raise SystemExit(f"ci_plan: read by hand, and no crate of the workspace: {' '.join(gone)}")
    tree.opens = {n: set() for n in tree.at}
    for n, at in tree.at.items():
        for f in (tree.ws / at).rglob("*.rs"):
            rel = f.relative_to(tree.ws).as_posix()
            if "/target/" in rel or tree.owner(rel) != n:
                continue
            own = of_a_test(rel[len(at):])
            for said in ABOVE.findall("\n".join(ln for ln in f.read_text(encoding="utf-8", errors="replace").split("\n") if not ln.lstrip().startswith("//"))):
                for base in (tree.ws / at, f.parent):
                    to = Path(os.path.normpath(base / said))
                    found = [to] if to.exists() else sorted(to.parent.glob(glob.escape(to.name) + "*")) if to.parent.is_dir() else []  # else the beginning of a name
                    for r in (t.relative_to(tree.ws).as_posix() for t in found if t.is_relative_to(tree.ws)):
                        r = BEHIND.get(n, r) if r == "." else r
                        if r == "." and not own:
                            tree.guess.add(n)
                        elif r == "." or not (r + "/").startswith(at + "/") and not (at + "/").startswith(r + "/"):
                            (tree.opens if own else tree.reads)[n].add(r)
    return tree


def reached(tree: verify_plan.Tree, paths: list[str]) -> dict:
    """verify_plan.reached, and the crates whose own tests open a changed file."""
    asks = verify_plan.reached(tree, paths, unread=())  # what no proof reads a test may
    if "every" in asks:
        return asks
    code = bool(asks["crates"] or asks["outside"])
    own = {n for n, rs in tree.opens.items() if code and "." in rs or any(p == r or p.startswith(r + "/") for r in rs for p in paths)}
    return {**asks, "crates": asks["crates"] | own, "why": [*asks["why"], *(f"{n}: its own tests open a changed file" for n in sorted(own - asks["crates"]))]}


def costs(file: Path) -> dict[str, tuple[float, float, float]]:
    rows = [ln.split("\t") for ln in file.read_text().splitlines() if ln and not ln.startswith("#")]
    return {r[0]: (float(r[1]), float(r[2]), float(r[3])) for r in rows}


def at_once(file: Path) -> dict[str, int]:
    """The pieces of which fewer tests than processors run at once, for they hold more memory than GitHub's machine has: the fifth number of their lines."""
    return {r[0]: int(r[4]) for ln in file.read_text().splitlines() if not ln.startswith("#") and len(r := ln.split("\t")) > 4}


def large(file: Path) -> dict[str, list[str]]:
    """The tests that take over 13 GB by themselves, by their program: CRATE/PROGRAM -> names. They have a shard of their own. Of these programs every test runs in its own process, one after the other."""
    out: dict[str, list[str]] = {}
    for ln in file.read_text().splitlines():
        if ln and not ln.startswith("#"):
            piece, test, gb = ln.split("\t")
            if float(gb) <= 13 or test in out.setdefault(piece, []):
                raise SystemExit(f"ci_plan: {file.name}: {test}: a test of 13 GB or less, or named twice")
            out[piece].append(test)
    return out


def pieces(crates, cost) -> list[str]:
    """What is dealt: each crate, and each of its test programs that has a line of its own."""
    return sorted([*crates, *(p for p in cost if p.split("/")[0] in crates and "/" in p)])


def seconds(tree, mine, cost) -> float:
    below = verify_plan.closure({p.split("/")[0] for p in mine}, tree.on)
    build = cost["(outside)"][0] + sum(cost.get(c, AVERAGE)[0] for c in below) + sum(cost.get(p, AVERAGE)[1] for p in mine)
    return build / PROCESSORS + sum(cost.get(p, AVERAGE)[2] for p in mine) + EXAMPLES * sum("/" not in p for p in mine)


def split(tree, items: list[str], cost) -> list[list[str]]:
    """The fewest shards that each stay under BUDGET, the costliest pieces first, each to the shard that is then the shortest."""
    alone = {i: seconds(tree, [i], cost) for i in items}
    for n in range(1, len(items) + 1):
        shards: list[list[str]] = [[] for _ in range(n)]
        for i in sorted(items, key=lambda i: (-alone[i], i)):
            min(shards, key=lambda s: (seconds(tree, [*s, i], cost), len(s))).append(i)
        if all(len(s) < 2 or seconds(tree, s, cost) <= BUDGET for s in shards):
            return [sorted(s) for s in shards if s]
    return []


def plan(tree, asks: dict, cost) -> dict:
    whole = "every" in asks
    crates = set(tree.at) if whole else set(asks["crates"])
    items = pieces(crates, cost)
    made = [{"name": f"tests-{k}", "pieces": s, "reckoned": round(seconds(tree, s, cost))} for k, s in enumerate(split(tree, items, cost), 1)]
    if big := {p: ts for p, ts in large(LARGE).items() if p in items}:
        made.append({"name": "large-tests", "pieces": [], "large": big, "reckoned": 90 * sum(map(len, big.values())) + 420})
    if sorted(p for s in made for p in s["pieces"]) != items:
        raise SystemExit("ci_plan: a crate is in no shard, or in two")
    if whole and FAKE not in crates:
        raise SystemExit(f"ci_plan: {FAKE} is no crate of the workspace: the pretend GPU would never be asked")
    code = whole or bool(asks["crates"] or asks["outside"])
    # No list is empty: GitHub would skip the job, and a skipped job is red. `nothing` runs nothing and says why.
    return {"why": [f"everything: {asks['every']}"] if whole else asks["why"], "code": code, "outside": whole or bool(asks["outside"]),
            "shards": made or [{"name": "nothing", "pieces": [], "reckoned": 0}],
            "gpu": GPU_PARTS if FAKE in crates else ["nothing"],
            "asked": len(crates), "crates": len(tree.at), "left_out": sorted(set(tree.at) - crates)}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--event", choices=["pull_request", "push"])
    ap.add_argument("--changed", action="store_true")
    ap.add_argument("--head")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--github-output", type=Path)
    a = ap.parse_args(argv)
    if a.changed == bool(a.event):
        ap.error("one of --event and --changed")
    if a.changed:
        paths: list[str] | str = sys.stdin.read().splitlines()
    else:
        paths = verify_plan.of_request(a.head) if a.event == "pull_request" else f"the event is {a.event}"
    meta = json.loads(subprocess.run(["cargo", "metadata", "--no-deps", "--format-version", "1"], cwd=WS, capture_output=True, text=True, check=True).stdout)
    tree = for_tests(verify_plan.Tree(WS, meta), meta)
    cost = costs(COSTS)
    tests = {f"{p['name']}/{t['name']}" for p in meta["packages"] for t in p["targets"] if t["kind"] == ["test"]}
    if gone := sorted(p for p in cost if p != "(outside)" and p not in tree.at and p not in tests) + sorted(p for p in large(LARGE) if p not in cost):
        raise SystemExit(f"ci_plan: lines of {COSTS.name} or {LARGE.name} that fit no crate and no test program: {' '.join(gone)}")
    made = plan(tree, {"every": paths} if isinstance(paths, str) else reached(tree, paths), cost)
    a.out.write_text(json.dumps(made, indent=1) + "\n")
    print("\n".join(made["why"][:40]))
    for s in made["shards"]:
        print(f"{s['name']}: {len(s['pieces']) or sum(map(len, s.get('large', {}).values()))} pieces, {s['reckoned'] / 60:.0f} min on the machine of {COSTS.name}")
    print(f"asked: the tests of {made['asked']} of {made['crates']} crates; the pretend GPU: {' '.join(made['gpu'])}; outside users: {made['outside']}; tools and cargo doc: {made['code']}")
    if a.github_output:
        with a.github_output.open("a") as f:
            f.write(f"tests={json.dumps([s['name'] for s in made['shards']])}\ngpu={json.dumps(made['gpu'])}\n")
            f.write(f"code={str(made['code']).lower()}\noutside={str(made['outside']).lower()}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
