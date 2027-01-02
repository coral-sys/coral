#!/usr/bin/env python3
"""The workflow Verify (verify.yml, verify-crates.yml): every crate and every outside part, proved in full behind a push to main or dev. (Python 3.11 standard library; git, and cargo for `plan`.)

  verify_main.py classify --github-output FILE               whether this push brings more than pages: code=true, or code=false. What is not known is code
  verify_main.py plan --out FILE [--github-output FILE]      every crate that asks for Verus and every part of tests/external, found in the tree, in SHARDS shards; the commit that is checked out is the one proved
  verify_main.py since --commit SHA [--summary FILE]         prints commits since the last full green Verify on that branch and whether Nightly is overdue; never fails

One run of code proves at a time per branch. GitHub keeps one more waiting per branch, the one that came last, and it promises no order. So a run reads that branch's head when its turn has come and proves that: whatever took the place of
a push that waited has that push in it. The proved commit is in the name of an artifact of the last job, `verified-<commit>`."""
from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import subprocess
import sys
import urllib.parse
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import ci_base  # noqa: E402
import ci_docs  # noqa: E402
import nightly_when  # noqa: E402
import verify_plan  # noqa: E402
from nightly_when import asked  # noqa: E402

SHARDS = 4  # at once, so that pushes, requests and the nightly find machines beside them
# Seconds on GitHub's machine, to deal the shards by and for nothing else: a job of proofs takes this share of verify_costs.tsv; the outside crates need Coral's built for them, once a shard, and then so much each.
CRATES, OUTSIDE_BUILT, OUTSIDE_EACH = 0.82, 330.0, 9.0
WORKFLOW = "verify.yml"
VERIFIED = re.compile(r"verified-([0-9a-f]{40})")
RUNS = 20  # so many green ones are looked at: each is a question of its own to GitHub, and the last job has five minutes
CANNOT = (OSError, http.client.HTTPException, KeyError, ValueError, TypeError, AttributeError, subprocess.CalledProcessError)  # an answer that breaks off is no OSError


def pushed(event: dict) -> tuple[str | None, str]:
    """The commit that this push stands on, and how that is known."""
    return ci_base.pushed_from(event, event["after"])


def why_code(event: dict) -> list[str]:
    """Why this push has to be proved; nothing when it changes pages alone, that no build and no test reads."""
    try:
        base, how = pushed(event)
        if base is None:
            return [f"{how}, so it is not known what it changes"]
        paths = [p for p in ci_base.git("diff", "--no-ext-diff", "--no-renames", "--name-only", "-z", base, event["after"]).split("\0") if p]
        return ci_docs.why_code(paths, ci_base.WS, base)
    except CANNOT as e:
        return [f"it is not known what this push changes ({type(e).__name__})"]


def unasked(ws: Path) -> list[str]:
    """The crates with Verus code that ask for no proof, by the check that the lint makes (tools/affected.py)."""
    import affected
    return affected.verify_errors(affected.crates(ws))


def outside_crates(ws: Path) -> dict[str, list[str]]:
    """Part of tests/external -> its crates that ask for Verus. external_build.sh is red for one with Verus code that does not ask."""
    out: dict[str, list[str]] = {}
    top = ws / verify_plan.OUTSIDE
    for f in sorted(top.rglob("Cargo.toml")):
        at = f.relative_to(top).parts
        package = verify_plan.tomllib.loads(f.read_text()).get("package", {})
        if "target" not in at and ((package.get("metadata") or {}).get("verus") or {}).get("verify") is True:
            out.setdefault(at[0], []).append(package["name"])
    return out


def deal(tree: verify_plan.Tree, crates_of: dict[str, list[str]], cost: dict, shards: int = SHARDS) -> list[tuple[list[str], list[str], float]]:
    """Every crate and every outside part over SHARDS, so that the longest is short, by the table and with main's folder: (crates, parts, seconds). The parts have no folder and build Coral's crates for themselves,
    once a shard, so they stand together in as few shards as serve."""
    def price(crates: list[str], parts: list[str]) -> float:
        return (CRATES * verify_plan.seconds(tree, crates, (), cost, set()) if crates else 0.0) + (OUTSIDE_BUILT + OUTSIDE_EACH * sum(len(crates_of[p]) for p in parts) if parts else 0.0)
    best: list = []
    for k in range(1, shards + 1):
        made: list[tuple[list[str], list[str]]] = [([], []) for _ in range(shards)]
        for p in sorted(crates_of, key=lambda p: (-price([], [p]), p)):
            min(made[:k], key=lambda s: price(s[0], [*s[1], p]))[1].append(p)
        for c in sorted(tree.proved, key=lambda c: (-price([c], []), c)):
            min(made, key=lambda s: (price([*s[0], c], s[1]), len(s[0])))[0].append(c)
        now = [(sorted(c), sorted(p), price(c, p)) for c, p in made]
        if not best or max(s[2] for s in now) < 0.9 * max(s[2] for s in best):  # one shard more that builds Coral again has to be worth it
            best = now
    return best


def plan(tree: verify_plan.Tree, crates_of: dict[str, list[str]], commit: str, cost: dict, branch: str = "main") -> dict:
    """In the form that verify_prove.py and verify_verdict.py read."""
    if not tree.proved or not tree.outside or set(crates_of) != set(tree.outside):
        raise SystemExit("verify_main: no crate to prove, no outside part, or parts that two ways of looking do not agree on")
    made = [{"name": f"verify-{k}", "crates": c, "strict": [x for x in c if x in tree.strict], "outside": p, "outside_crates": sorted(x for q in p for x in crates_of[q]), "reckoned": round(s)}
            for k, (c, p, s) in enumerate(deal(tree, crates_of, cost), 1)]
    return {"commit": commit, "why": [f"a push to {branch}: every crate, whatever it changes"], "crates": sorted(tree.proved), "outside": sorted(tree.outside), "left_out": [], "shards": made}


def last_verified(head: str, ask=asked, branch: str = "main") -> str | None:
    """The newest commit before HEAD that a full Verify proved on BRANCH. Whoever opens a pull request can upload an artifact of any name: so one counts only from a green run of this very workflow, for a push to BRANCH of this
    repository, and only when its commit stands before HEAD."""
    if not branch:
        return None
    here = os.environ["GITHUB_REPOSITORY"]
    known: list[str] = []
    q = urllib.parse.quote(branch, safe="")
    for r in ask(f"workflows/{WORKFLOW}/runs?branch={q}&event=push&status=success&per_page={RUNS}")["workflow_runs"][:RUNS]:
        if (r["conclusion"], r["event"], r["head_branch"], r["path"].split("@")[0]) != ("success", "push", branch, f".github/workflows/{WORKFLOW}") or {r["repository"]["full_name"], r["head_repository"]["full_name"]} != {here}:
            continue
        names = {m[1] for a in ask(f"runs/{r['id']}/artifacts?per_page=100")["artifacts"] if a["workflow_run"]["id"] == r["id"] and (m := VERIFIED.fullmatch(a["name"]))}
        # Two such names are no answer, and a push of pages alone has none.
        if len(names) == 1 and (sha := names.pop()) != head and ci_base.ancestor(sha, head):
            known.append(sha)
        if len(known) == 5:  # not the first alone: of two runs that waited, the one that began later may be the older one, and it proved the newer commit
            break
    return min(known, key=lambda sha: int(ci_base.git("rev-list", "--count", f"{sha}..{head}")), default=None)


def since(head: str, event: dict, ask=asked) -> list[str]:
    """What the last job says of the commits that no full green Verify has proved before."""
    branch = ci_base.branch_of(event)
    why = ""
    if branch is None:
        last, why = None, " (push ref is not a branch)"
    else:
        try:
            last = last_verified(head, ask, branch=branch)
        except CANNOT as e:
            last, why = None, f" (GitHub's list of runs cannot be read: {type(e).__name__})"
    try:
        if last:
            said, base = f"since the last full green Verify, of {last[:12]}", last
        else:
            base, how = pushed(event)
            said = f"no earlier full Verify known{why}: " + (f"from {how}" if base else f"and {how}")
        if not base:
            return [f"Commits: {said}"]
        log = [ln for ln in ci_base.git("log", "--format=%h %s", f"{base}..{head}").splitlines() if ln]
    except CANNOT as e:
        return [f"Commits: no earlier full Verify known{why}, and git does not say what this push brings ({type(e).__name__})"]
    return [f"Commits {said}, {base[:12]}..{head[:12]}, {len(log)}:", *(f"  {ln}" for ln in log[:50]), *([f"  and {len(log) - 50} more"] if len(log) > 50 else [])]


def out(at: Path | None, text: str) -> None:
    if at:
        with at.open("a") as f:
            f.write(text + "\n")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["classify", "plan", "since"])
    ap.add_argument("--github-output", type=Path)
    ap.add_argument("--summary", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--commit")
    a = ap.parse_args(argv)
    if a.what == "plan":
        if red := unasked(WS):
            print("\n".join(f"RED: {r}" for r in red))
            return 1
        meta = subprocess.run(["cargo", "metadata", "--no-deps", "--format-version", "1", "--manifest-path", str(WS / "Cargo.toml")], capture_output=True, text=True, check=True)
        commit = ci_base.git("rev-parse", "HEAD").strip()
        made = plan(verify_plan.Tree(WS, json.loads(meta.stdout)), outside_crates(WS), commit, verify_plan.costs(verify_plan.COSTS), branch=ci_base.branch_of() or "branch")
        a.out.write_text(json.dumps(made, indent=1) + "\n")
        out(a.github_output, f"commit={commit}")
        print(f"proved is {commit}: {len(made['crates'])} crates of the workspace, {len(made['outside'])} parts of {verify_plan.OUTSIDE} with {sum(len(s['outside_crates']) for s in made['shards'])} crates")
        for s in made["shards"]:
            print(f"{s['name']}, about {s['reckoned']} s with main's folder: {' '.join([*s['crates'], *(f'{verify_plan.OUTSIDE}/{p}' for p in s['outside'])])}")
        return 0
    try:
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    except CANNOT:
        event = {}
    if a.what == "classify":
        why = why_code(event)
        out(a.github_output, f"code={str(bool(why)).lower()}")
        print("\n".join(["code, so every crate is proved:", *why[:20]] if why else ["pages alone, that no build and no test reads: nothing is proved, and no push that waits is displaced"]))
        return 0
    lines = [*since(a.commit or os.environ.get("GITHUB_SHA", "HEAD"), event, asked), *nightly_when.late(asked)]
    print("\n".join(lines))
    out(a.summary, "\n".join(["", "```", *(ln.replace("`", "'") for ln in lines), "```"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
