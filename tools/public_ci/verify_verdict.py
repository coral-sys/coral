#!/usr/bin/env python3
"""What the workflow Verify proved, held against its plan (verify_main.py): green only when every crate of the workspace and every crate of tests/external has a result of its own of this commit. (Python 3 standard library.)

  verify_verdict.py --plan plan.json --answers DIR --commit SHA [--summary FILE]

A crate or a shard without an answer is red. A plan that asks for nothing is green with its reason. Whether each job ran to its end is ci_verdict.py's to say, the step behind this one.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def verdict(plan: dict, answers: dict[str, dict], commit: str) -> tuple[list[str], list[str]]:
    """What is red, and what is told."""
    red, told = [], []
    if plan["commit"] != commit:
        red.append(f"the plan is of commit {plan['commit']}, and this run is of {commit}")
    if not plan["why"]:
        red.append("the plan gives no reason")
    asked = {s["name"]: s for s in plan["shards"]}
    if sorted(c for s in asked.values() for c in s["crates"]) != sorted(plan["crates"]) or sorted(p for s in asked.values() for p in s["outside"]) != sorted(plan["outside"]) or len(asked) != len(plan["shards"]):
        red.append("the plan's shards do not hold its crates, each once")
    if not asked:
        red.append("the plan has no shard")
    proved = outside = functions = 0
    for name, s in asked.items():
        a = answers.get(name)
        if a is None:
            red.append(f"{name}: no answer, so nothing is known of {' '.join([*s['crates'], *s['outside']])}")
            continue
        if a["commit"] != commit:
            red.append(f"{name}: its answer is of commit {a['commit']}")
        if a["asked"] != s["crates"] or a["outside"] != s["outside"]:
            red.append(f"{name}: its answer is of other crates than the plan's")
        red += [f"{name}: {w}" for w in a["wrong"]]
        got = {c: n for c, n in a["proved"].items() if type(n) is int and n > 0}
        red += [f"{name}: {c} is not proved" for c in s["crates"] if c not in got]
        red += [f"{name}: {c}, of tests/external, is not proved" for c in s["outside_crates"] if c not in got]
        if s["outside"] and not s["outside_crates"]:
            red.append(f"{name}: no crate is expected of {' '.join(s['outside'])}")
        proved += sum(c in got for c in s["crates"])
        outside += sum(c in got for c in s["outside_crates"])
        functions += sum(got.values())
    if stray := sorted(set(answers) - set(asked)):
        red.append(f"answers that the plan did not ask: {stray}")
    told.append(f"{len(plan['crates'])} crates asked, {proved} with \"0 errors\"; {len(plan['outside'])} parts of tests/external with {sum(len(s['outside_crates']) for s in asked.values())} crates, {outside} with \"0 errors\"; {functions} functions")
    told.append(f"{len(plan['left_out'])} not asked, for the change does not reach them: {' '.join(plan['left_out'])}" if plan["left_out"] else "none left out")
    return red, told


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--answers", type=Path, required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--summary", type=Path)
    a = ap.parse_args(argv)
    try:
        plan = json.loads(a.plan.read_text())
        answers = {f.name.removesuffix(".json"): json.loads(f.read_text()) for f in sorted(a.answers.rglob("*.json")) if f.resolve() != a.plan.resolve()}
        red, told = verdict(plan, answers, a.commit)
        why = plan["why"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        red, told, why = [f"an answer cannot be read: {type(e).__name__}: {e}"], [], []
    lines = [f"Verify: {'red' if red else 'green'}", *(f"- RED {r}" for r in red), *(f"- {t}" for t in told), *(f"- why: {w}" for w in why)]
    print("\n".join(lines))
    if a.summary:
        with a.summary.open("a") as f:
            f.write("\n".join(lines) + "\n")
    return 1 if red else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
