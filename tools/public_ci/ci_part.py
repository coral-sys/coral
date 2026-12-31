#!/usr/bin/env python3
"""ci_part.py JOB --plan FILE --answer FILE: runs what ci_stages.py's plan gives this job, and writes its answer: a count for each item, and what is wrong.

The answer is written in each case. An item without a count is red here already, and once more in the last job, as is a job without an answer."""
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
import ci_stages  # noqa: E402
import ci_times  # noqa: E402

FOLDER = "tools/public_ci/ci_in_folder.sh"
# A suite: its calls, and the words that carry its count, summed.
SUITES: dict[str, tuple[list[list[str]], str]] = {
    # Of the files that changed since the commit that the plan starts from (`of_suites`); of all of them where it names none. The nightly asks all.
    "format": ([["tools/fmt_check.sh", "--all"]], r"^rust_form: (\d+) files: "),
    # Not asked there: doc is a suite of its own, external the nightly's, mutate and manual its faults; skills and scan read files that this repository does not have; and what lint.sh compares with a base:
    # every limit is absolute here, so new trusted code or a changed trust assumption without its reader's sign, a new crate to publish and a planted fault taken away are not seen.
    "lint": ([["tools/lint.sh", "--no-base", "--skip", "doc,external,mutate,manual,skills,scan,kbuild,claimhome,complete"], [FOLDER, "tools/lint.sh", "--no-base", "--only", "kbuild,claimhome,complete"]], r"^   step \w+: rc=0()"),
    "clippy": ([["cargo", "clippy", "--locked", "--workspace", "--all-targets", "--features", "coral-std/full", "--message-format=json-render-diagnostics", "--", "-D", "warnings"]], r'^\{"reason":"compiler-artifact"()'),
    "doc": ([["tools/lint.sh", "--no-base", "--only", "doc"]], r"^   step doc: rc=0()"),
}


def run(cmd: list[str], quiet: str = "") -> tuple[int, str]:
    """Runs CMD in the workspace: (its exit code, all that it said). Its lines are printed as they come, but for those that begin with QUIET."""
    print("$ " + " ".join(cmd)[:400], flush=True)
    p = subprocess.Popen(cmd, cwd=WS, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    said = []
    for ln in p.stdout or ():
        said.append(ln)
        if not quiet or not ln.startswith(quiet):
            print(ln, end="", flush=True)
    return p.wait(), "".join(said)


def total(pattern: str, said: str) -> int:
    """The sum of the numbers that PATTERN finds, or how often it stands there when it holds none."""
    return sum(int(n) if n else 1 for n in re.findall(pattern, said, re.M))


def of_suites(names: list[str], asked: str) -> tuple[dict[str, int], list[str]]:
    """ASKED: the range that the plan is of, in its words."""
    counts, wrong = {}, []
    for name in names:
        calls, pattern = SUITES[name]
        if name == "format" and (since := re.match(r"([0-9a-f]{12})\.\.[0-9a-f]{12}: ", asked)):
            calls = [["tools/fmt_check.sh", "--base", since[1]]]
        for cmd in calls:
            code, said = run(cmd, '{"reason"' if name == "clippy" else "")
            counts[f"suite {name}"] = counts.get(f"suite {name}", 0) + total(pattern, said)
            wrong += [f"{' '.join(cmd)[:120]} ended with {code}"] if code else []
    return counts, wrong


def of_check(crates: list[str]) -> tuple[dict[str, int], list[str]]:
    code, said = run(["cargo", "clippy", "--locked", "--all-targets", *(x for c in crates for x in ("-p", c)), "--message-format=json-render-diagnostics", "--", "-D", "warnings"], '{"reason"')
    seen: dict[str, int] = {}
    for m in (json.loads(ln) for ln in said.splitlines() if ln.startswith('{"reason":"compiler-artifact"')):
        at = Path(m["manifest_path"]).parent
        seen[at.as_posix()] = seen.get(at.as_posix(), 0) + 1
    meta = json.loads(subprocess.run(["cargo", "metadata", "--no-deps", "--format-version", "1"], cwd=WS, capture_output=True, text=True, check=True).stdout)
    home = {p["name"]: Path(p["manifest_path"]).parent.as_posix() for p in meta["packages"]}
    return {f"check {c}": seen.get(home[c], 0) for c in crates}, [f"cargo clippy ended with {code}"] if code else []


def of_proofs(stage: str, asked: list[str]) -> tuple[dict[str, int], list[str], list[str]]:
    """The counts, what is wrong, and what goes on because main's folder did not come or lacks much."""
    changed = Path(os.environ.get("CARGO_TARGET_DIR") or WS / "target").parent / ci_times.CHANGED
    built = os.environ.get("BUILT") == "true" and changed.is_file()
    t = ci_stages.trees()
    crates, on = ci_stages.here(t, stage, asked, t.built_but(json.loads(changed.read_text())) if built else None)
    print(f"ci_part: {'with' if built else 'without'} the folder that main keeps; {len(crates)} of {len(asked)} crates are proved here" + (f", GOES ON: {' '.join(on)}" if on else ""), flush=True)
    if not crates:
        return {}, [], on
    at = Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "verus-answer.json"
    at.unlink(missing_ok=True)
    code, _ = run([sys.executable, str(HERE / "verify_prove.py"), *(["--apart"] if built else []), "--crates", *crates, "--answer", str(at)])
    got = json.loads(at.read_text()) if at.exists() else {"proved": {}, "wrong": ["verify_prove.py gave no answer"]}
    return {f"verus {c}": got["proved"].get(c, 0) for c in crates}, [*got["wrong"], *([f"verify_prove.py ended with {code}"] if code else [])], on


def of_tests(job: str, plan: Path, pieces: list[str]) -> tuple[dict[str, int], list[str]]:
    code, said = run([sys.executable, str(HERE / "ci_tests.py"), "--plan", str(plan), "--shard", job])
    passed = total(r"^test result: ok\. (\d+) passed;", said)
    print(f"ci_part: {passed} tests passed in {len(pieces)} pieces", flush=True)
    return {f"tests {p}": passed for p in pieces}, [f"ci_tests.py ended with {code}"] if code else []


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("job")
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--answer", type=Path, required=True)
    a = ap.parse_args()
    items = (plan := json.loads(a.plan.read_text()))["jobs"][a.job]
    names = [i.split(" ", 1)[1] for i in items]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=WS, capture_output=True, text=True, check=True).stdout.strip()
    counts, wrong, on = {}, ["it was cut before it ended"], []

    def write() -> None:
        a.answer.parent.mkdir(parents=True, exist_ok=True)
        a.answer.write_text(json.dumps({"job": a.job, "commit": commit, "counts": counts, "wrong": wrong} | ({"goes_on": [f"verus {c}" for c in on]} if on else {}), indent=1) + "\n")
    write()
    if not items:
        print("\n".join([f"{a.job}: nothing to ask here, for", *plan["why"]]))
        wrong = []
    else:
        try:
            if a.job.startswith("proofs"):
                counts, wrong, on = of_proofs(plan["stage"], names)
            else:
                counts, wrong = of_suites(names, plan["range"]) if items[0].startswith("suite ") else of_check(names) if a.job == "check" else of_tests(a.job, a.plan, names)
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as e:
            wrong = [f"{type(e).__name__}: {e}"]
        wrong += [f"{i} gave no count" for i in items if not counts.get(i) and i.removeprefix("verus ") not in on]
    write()
    print("\n".join([*(f"ci_part: {i}: {n}" for i, n in counts.items()), *(f"ci_part: RED: {w}" for w in wrong)]))
    return bool(wrong)


if __name__ == "__main__":
    sys.exit(main())
