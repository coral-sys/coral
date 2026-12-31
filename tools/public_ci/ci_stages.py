#!/usr/bin/env python3
"""The one planner of the public CI: what a change can reach, and in which of three stages each part of it is asked. (Python 3.11, git, cargo.)

  ci_stages.py plan --out FILE                              by the event that GitHub gives (GITHUB_EVENT_NAME, GITHUB_EVENT_PATH)
  ci_stages.py plan --out FILE --stage S --changed < PATHS  for these paths, one a line (to try it by hand)
  ci_stages.py kind                                         whether a request changes pages alone; the step's output `docs`
  ci_stages.py verdict --plan FILE --answers DIR            the last job: each job answered, and what ran and what went on is all that the change reaches

Stages: `request` (a pull request: the edited crates alone), `main` (each push: the crates that the change reaches, as many as fit), `nightly` (everything). An item is `verus CRATE`, `check CRATE`, `tests CRATE`,
`tests CRATE/PROGRAM` or `suite NAME`. Every item that a change reaches is either run here or named with the stage it goes on to, and its seconds. An item whose cost nobody measured counts as too large, so it goes on.
The nightly asks everything, so nothing that goes on is lost: test_nightly.py proves that over the whole workspace."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
sys.path.insert(0, str(HERE))
import ci_base  # noqa: E402
import ci_docs  # noqa: E402
import ci_plan  # noqa: E402
import verify_plan  # noqa: E402

WORKFLOW = "main.yml"
# Seconds of one job, by the tables of costs. GitHub's machines take some 0.85 of ci_test_costs.tsv's; verify_costs.tsv's hold there as they are.
REQUEST_VERUS, REQUEST_CHECK = 240, 150  # behind some 25 s of setup, under the 5 minutes
MAIN_VERUS, MAIN_VERUS_JOBS, MAIN_TESTS, MAIN_TESTS_JOBS = 520, 2, 540, 1  # so that a push that asks everything has the theorems too. On GitHub, setup and all, a job of proofs takes 0.75 to 0.91 of its price, one of tests filled to 590 took 368 to 546 s; the plan and the last job take a minute more
MAIN_VERUS_BARE = 430  # of a job that finds no folder of main (verify_built.py): there a price is 1.0 to 1.2 of itself
STRICT = 120  # tools/api_safety.py builds below the crates that plain Rust calls once more, by plain rustc: 76 to 122 s in GitHub's logs
STRICT_KEPT = 30  # the same when the folder that main keeps (verify_built.py) holds what is below them
LATE = 60  # a job of proofs may be so much longer than its budget before it leaves crates out (`here`)
CHECK_SHARE = 0.5  # a type check of a crate and its tests beside their build
# The suites: seconds on GitHub's machine, the first stage that has them, and the job there. Main asks its own whatever the change is; the nightly's go on to it when code changes.
SUITES = {"format": (30, "main", "style"), "format-all": (400, "nightly", ""), "lint": (90, "main", "style"), "clippy": (150, "main", "build"), "doc": (120, "main", "build"),
          "python": (480, "nightly", ""), "outside-users": (390, "nightly", ""), **{f"gpu {k}": (s, "nightly", "") for k, s in {"1": 950, "2": 950, "3": 710, "4": 770, "by-hand": 370}.items()}}


FORM = re.compile(r"(^|/)(rustfmt\.toml|rust-toolchain(\.toml)?)$|^tools/(rust_form\.py|lint-tools\.env)$")  # as tools/fmt_check.sh: with another of these every file is asked, on main already
NAMES_FOLDER = {"Cargo.toml", "outside.lock", "rust-toolchain.toml", ".cargo/config.toml", "tools/public_ci/verify_built.py"}  # with another of these, verify_built.py takes no folder that was kept


class Trees:
    """The crate graph as proofs see it and as tests see it, with the two tables of costs."""

    def __init__(self, ws: Path, metadata: dict):
        self.proofs = verify_plan.Tree(ws, metadata)
        self.tests = ci_plan.for_tests(verify_plan.Tree(ws, metadata), metadata)
        self.verus_cost = verify_plan.costs(verify_plan.COSTS)
        self.test_cost = ci_plan.costs(ci_plan.COSTS)
        self.large = set(ci_plan.at_once(ci_plan.COSTS))  # what holds many GB: main's machine has no swap

    def verus_s(self, names, built_but: set[str] | None = None) -> float:
        """A job that proves NAMES: with the folder that main keeps, but for the crates BUILT_BUT; None: without it."""
        strict = set(names) & self.proofs.strict
        kept = built_but is not None and not (verify_plan.closure(strict, self.proofs.on) - strict) & built_but
        return verify_plan.seconds(self.proofs, names, (), self.verus_cost, built_but) + (0 if not strict else STRICT_KEPT if kept else STRICT)

    def built_but(self, paths: list[str] | str) -> set[str] | None:
        """What main's folder lacks after a change of PATHS; None: it is not known, or the folder is of another lock, compiler or Verus."""
        return None if isinstance(paths, str) or NAMES_FOLDER & set(paths) else verify_plan.stale(self.proofs, paths)

    def tests_s(self, pieces) -> float:
        return ci_plan.seconds(self.tests, pieces, self.test_cost)

    def edited(self, paths: list[str]) -> set[str]:
        """The crates that hold one of these files themselves, but for a page that no crate reads."""
        return {n for p in paths if (n := self.tests.owner(p)) and not (verify_plan.PAGE.search(p) and not self.tests.readers(p))}


def affected(t: Trees, paths: list[str] | str) -> dict:
    """Every item that the change reaches, and why."""
    proofs = {"every": paths} if isinstance(paths, str) else verify_plan.reached(t.proofs, paths)
    tests = {"every": paths} if isinstance(paths, str) else ci_plan.reached(t.tests, paths)
    every_proof, every_test = "every" in proofs, "every" in tests
    verus = t.proofs.proved if every_proof else proofs["crates"]
    parts = t.proofs.outside if every_proof else proofs["outside"]
    crates = set(t.tests.at) if every_test else tests["crates"]
    code = every_proof or every_test or bool(verus or parts or crates)
    items = {f"verus {c}" for c in verus} | {f"verus tests/external/{p}" for p in parts} | {f"tests {p}" for p in ci_plan.pieces(crates, t.test_cost)}
    items |= {f"suite {s}" for s in SUITES if (code or s == "lint")  # the lint reads the pages too
              and (not s.startswith("gpu ") or ci_plan.FAKE in crates) and (s != "outside-users" or every_test or tests["outside"])}
    if not isinstance(paths, str) and not any(FORM.search(p) or p.endswith(".rs") and (WS / p).is_file() for p in paths):
        items.discard("suite format")  # no Rust file is new or changed
    why = ([f"everything: {proofs['every']}"] if every_proof and every_test else [f"every proof: {proofs['every']}", *tests["why"]] if every_proof else [f"every test: {tests['every']}", *proofs["why"]] if every_test
           else list(dict.fromkeys([*proofs["why"], *tests["why"]])))
    return {"items": items, "why": why, "known": not isinstance(paths, str), "edited": set() if isinstance(paths, str) else t.edited(paths), "docs": not code, "built_but": t.built_but(paths)}


def cost_of(t: Trees, item: str, built_but: set[str] | None) -> float | None:
    """The seconds of ITEM in a job of its own, with all that it stands on and main's folder lacks; None: nobody measured it."""
    kind, name = item.split(" ", 1)
    if kind == "suite":
        return SUITES[name][0]
    if kind == "verus":
        if name.startswith("tests/external/"):
            return t.verus_cost[name][1] + verify_plan.SETUP if name in t.verus_cost else None
        return t.verus_s([name], built_but) if name in t.verus_cost else None
    if name not in t.test_cost:
        return None
    return t.tests_s([name]) if kind == "tests" else CHECK_SHARE * sum(t.test_cost[name][:2]) / ci_plan.PROCESSORS


def fill(names: list[str], jobs: int, budget: float, price) -> tuple[list[list[str]], list[str]]:
    """NAMES in their order, each into the job that is then the shortest if it stays under BUDGET; and those that fit in none."""
    made: list[list[str]] = [[] for _ in range(jobs)]
    left = []
    for n in names:
        best = min(range(jobs), key=lambda k: (price([*made[k], n]), k))
        if price([*made[best], n]) <= budget:
            made[best].append(n)
        else:
            left.append(n)
    return made, left


def of_main(t: Trees, a: dict) -> tuple[dict[str, list[str]], dict[str, str]]:
    """The jobs of a push to main with their items, and where every other item goes."""
    cost = {i: cost_of(t, i, a["built_but"]) for i in a["items"]}
    known = lambda kind: sorted((i.split(" ", 1)[1] for i, s in cost.items() if i.startswith(f"{kind} ") and s is not None), key=lambda n: (n.split("/")[0] not in a["edited"], cost[f"{kind} {n}"], n))  # noqa: E731
    verus, _ = fill([n for n in known("verus") if n in t.proofs.at], MAIN_VERUS_JOBS, MAIN_VERUS, lambda ns: t.verus_s(ns, a["built_but"]))
    tests, _ = fill([n for n in known("tests") if n not in t.large], MAIN_TESTS_JOBS, MAIN_TESTS, t.tests_s)
    jobs = {f"proofs-{k}": [f"verus {n}" for n in v] for k, v in enumerate(verus, 1)} | {f"tests-{k}": [f"tests {n}" for n in v] for k, v in enumerate(tests, 1)}
    for s, (_, stage, job) in SUITES.items():
        if stage == "main":
            jobs.setdefault(job, []).extend([f"suite {s}"] if f"suite {s}" in a["items"] else [])
    here = {i for v in jobs.values() for i in v}
    return jobs, {i: "nightly" for i in a["items"] - here}


def of_request(t: Trees, a: dict) -> tuple[dict[str, list[str]], dict[str, str]]:
    """The jobs of a pull request: the edited crates that fit. All else goes where a push of it to main would ask it."""
    ordered = lambda names, kind: sorted((n for n in names if cost_of(t, f"{kind} {n}", a["built_but"]) is not None), key=lambda n: (cost_of(t, f"{kind} {n}", a["built_but"]), n))  # noqa: E731
    [verus], _ = fill(ordered(a["edited"] & t.proofs.proved, "verus"), 1, REQUEST_VERUS, lambda ns: t.verus_s(ns, a["built_but"]))
    [check], _ = fill(ordered(a["edited"], "check"), 1, REQUEST_CHECK, lambda ns: sum(cost_of(t, f"check {n}", None) or 0 for n in ns))
    jobs = {"proofs": [f"verus {n}" for n in verus], "check": [f"check {n}" for n in check]}
    a["items"] |= {f"check {n}" for n in a["edited"]}
    here = {i for v in jobs.values() for i in v}
    main, _ = of_main(t, {**a, "items": {i for i in a["items"] if not i.startswith("check ")}})
    there = {i for v in main.values() for i in v}
    return jobs, {i: "main" if i in there or i.startswith("check ") else "nightly" for i in a["items"] - here}


def here(t: Trees, stage: str, names: list[str], built_but: set[str] | None) -> tuple[list[str], list[str]]:
    """What a job of proofs asks of NAMES, and what it sends on. The plan reckons with a folder as of the commit before; only the job knows whether one came and what it lacks (BUILT_BUT). When that takes the job over its time, it keeps what fits."""
    budget = REQUEST_VERUS if stage == "request" else MAIN_VERUS_BARE if built_but is None else MAIN_VERUS
    if not names or t.verus_s(names, built_but) <= budget + LATE:
        return names, []
    [fits], left = fill(names, 1, budget, lambda ns: t.verus_s(ns, built_but))
    return fits, left


def plan(t: Trees, stage: str, paths: list[str] | str, commit: str, asked: str) -> dict:
    a = affected(t, paths)
    jobs, on = (of_request if stage == "request" else of_main)(t, a)
    seconds = {i: None if (s := cost_of(t, i, a["built_but"])) is None else round(s) for i in a["items"]}
    # `shards` is what ci_tests.py reads.
    return {"stage": stage, "commit": commit, "range": asked, "known": a["known"], "docs": a["docs"], "why": a["why"], "affected": sorted(a["items"]), "jobs": jobs, "goes_on": dict(sorted(on.items())), "seconds": seconds,
            "reckoned": {j: round(t.verus_s([i[6:] for i in v], a["built_but"]) if j.startswith("proofs") and v else t.tests_s([i[6:] for i in v]) if j.startswith("tests") and v else sum(seconds[i] or 0 for i in v)) for j, v in jobs.items()},
            "shards": [{"name": j, "pieces": [i[6:] for i in v]} for j, v in jobs.items() if j.startswith("tests")]}


def of_pages(paths: list[str], commit: str, asked: str) -> dict:
    """The plan of a request that changes pages alone, and no page that a build or a test reads: without cargo, so within a second. The whole lint reads them on main."""
    return {"stage": "request", "commit": commit, "range": asked, "known": True, "docs": True, "why": [f"{len(paths)} changed files, all of them pages or pictures that no build and no test reads"],
            "affected": ["suite docs", "suite lint"], "jobs": {"docs": ["suite docs"], "check": [], "proofs": []}, "goes_on": {"suite lint": "main"}, "seconds": {"suite docs": 12, "suite lint": SUITES["lint"][0]},
            "reckoned": {"docs": 12, "check": 0, "proofs": 0}, "shards": []}


def wrong_in(p: dict) -> list[str]:
    """What is wrong with the plan itself: an item that is neither run nor sent on, or both, or sent on to nowhere."""
    ran = [i for v in p["jobs"].values() for i in v]
    reached, on = set(p["affected"]), p["goes_on"]
    later = {"request": {"main", "nightly"}, "main": {"nightly"}}[p["stage"]]
    red = [] if p["known"] or p["stage"] == "main" else [f"it is not known what this request changes, so its edited crates would go unchecked: {p['why'][0]}"]
    red += [f"{i} is reached by the change, and neither run here nor named as going on" for i in sorted(reached - set(ran) - set(on))]
    red += [f"{i} is run or sent on, and the change does not reach it" for i in sorted((set(ran) | set(on)) - reached)]
    red += [f"{i} is run here and sent on" for i in sorted(set(ran) & set(on))] + [f"{i} is in two jobs" for i in sorted({i for i in ran if ran.count(i) > 1})]
    red += [f"{i} goes on to {w!r}, which is no later stage" for i, w in on.items() if w not in later]
    red += [f"{i} is run here, and nobody measured it" for i in ran if p["seconds"].get(i) is None]
    return red + ([] if len(ran) + len(on) == len(reached) else [f"{len(ran)} run and {len(on)} go on, of {len(reached)}"]) + ([] if p["why"] and p["range"] else ["the plan gives no reason or no range"])


def as_it_went(p: dict, answers: dict[str, dict]) -> tuple[dict, list[str]]:
    """The plan with what its jobs of proofs sent on (`here`) named as going on; and what is wrong with that."""
    p, red = {**p, "jobs": dict(p["jobs"]), "goes_on": dict(p["goes_on"])}, []
    for j, got in answers.items():
        for i in got.get("goes_on") or []:
            if not (j.startswith("proofs") and i.startswith("verus ") and i in p["jobs"].get(j, ())) or i in got["counts"]:
                red.append(f"{j}: {i} is not a proof of its own that it can send on")
                continue
            p["jobs"][j] = [x for x in p["jobs"][j] if x != i]
            p["goes_on"][i] = "main" if p["stage"] == "request" else "nightly"
    return p, red


def verdict(p: dict, answers: dict[str, dict], commit: str) -> list[str]:
    p, sent = as_it_went(p, answers)
    red = sent + wrong_in(p) + ([] if p["commit"] == commit else [f"the plan is of commit {p['commit']}, and this run of {commit}"])
    for j, items in p["jobs"].items():
        if not (got := answers.get(j)):
            red.append(f"{j}: no answer, so nothing is known of {', '.join(items) or 'it'}")
            continue
        red += [f"{j}: {w}" for w in got["wrong"]] + ([] if got["commit"] == commit else [f"{j}: its answer is of commit {got['commit']}"])
        red += [f"{j}: {i} gave no count" for i in items if not (type(got["counts"].get(i)) is int and got["counts"][i] > 0)]
    return red + [f"{j}: an answer that the plan did not ask" for j in sorted(set(answers) - set(p["jobs"]))]


def told(p: dict) -> list[str]:
    s = lambda i: f"{i} ({'cost not known' if p['seconds'][i] is None else str(p['seconds'][i]) + ' s'})"  # noqa: E731
    out = [f"Asked: {p['range']}", *p["why"][:40], f"The change reaches {len(p['affected'])}: {sum(map(len, p['jobs'].values()))} run here, {len(p['goes_on'])} go on."]
    out += [f"RUNS HERE, {j}, {len(v)}, about {p['reckoned'][j]} s: {', '.join(map(s, v)) or 'nothing'}" for j, v in p["jobs"].items()]
    for where, more in (("main", " (or from there to the nightly, when main has more to ask)"), ("nightly", " (no later push asks these for this change: the nightly alone does)")):
        if on := [i for i, w in p["goes_on"].items() if w == where]:
            out.append(f"GOES TO {where.upper()}, {len(on)}{more}: {', '.join(map(s, on))}")
    return out


def trees() -> Trees:
    meta = json.loads(subprocess.run(["cargo", "metadata", "--no-deps", "--format-version", "1"], cwd=WS, capture_output=True, text=True, check=True).stdout)
    t, programs = Trees(WS, meta), {f"{p['name']}/{x['name']}" for p in meta["packages"] for x in p["targets"] if x["kind"] == ["test"]}
    if gone := sorted((set(t.test_cost) | t.large) - set(t.tests.at) - programs - {"(outside)"}):
        raise SystemExit(f"ci_stages: lines of {ci_plan.COSTS.name} that fit no crate and no test program: {' '.join(gone)}")
    return t


def by_event(commit: str) -> tuple[str, list[str] | str, str]:
    """The stage, the changed files or why they are not known, and the range in words, by what GitHub says started the run."""
    event = os.environ.get("GITHUB_EVENT_NAME", "")
    if event not in ("pull_request", "push"):
        return "main", f"the event is {event or 'none'}", f"everything at {commit[:12]}"
    said = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    if event == "push":
        return "main", *ci_base.of_push(said, WORKFLOW)
    head = said["pull_request"]["head"]["sha"]
    return "request", verify_plan.of_request(head), f"what the request at {head[:12]} changes in its base"


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["kind", "plan", "verdict"])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--stage", choices=["request", "main"])
    ap.add_argument("--changed", action="store_true")
    ap.add_argument("--plan", type=Path)
    ap.add_argument("--answers", type=Path)
    a = ap.parse_args(argv)
    commit = ci_base.git("rev-parse", "HEAD").strip()
    if a.what == "verdict":
        p = json.loads(a.plan.read_text())
        answers = {f.stem: json.loads(f.read_text()) for f in sorted(a.answers.glob("*.json"))}
        red, p = verdict(p, answers, commit), as_it_went(p, answers)[0]
        lines = [*(f"RED: {r}" for r in red), "every job answered, and nothing that the change reaches is missing" if not red else f"{len(red)} faults", *told(p)]
        print("\n".join(lines))
        if at := os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(at, "a") as f:
                f.write("\n\n".join(lines) + "\n")
        return bool(red)
    if a.changed:
        stage, paths, asked = a.stage or "main", sys.stdin.read().splitlines(), "the paths given by hand"
    else:
        stage, paths, asked = by_event(commit)
    pages = stage == "request" and isinstance(paths, list) and ci_docs.docs_only(paths)
    if at := os.environ.get("GITHUB_OUTPUT"):
        with open(at, "a") as f:
            f.write(f"docs={str(pages).lower()}\n")
    if a.what == "kind":
        print("pages alone" if pages else "code, or not sure")
        return 0
    p = of_pages(paths, commit, asked) if pages else plan(trees(), stage, paths, commit, asked)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(p, indent=1) + "\n")
    print("\n".join(told(p)))
    if red := wrong_in(p):
        print("\n".join(f"RED: {r}" for r in red))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
