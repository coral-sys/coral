#!/usr/bin/env python3
"""ci_python.py [--in-folder] [--list]: every Python suite of this tree (test_*.py), four at a time; exit 1 when one fails or runs no test.

What is not asked stands in LEFT, a file or a folder, each with its reason, and is named at every run. A line there that fits no suite is red, so none outlives its cause."""
from __future__ import annotations

import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIMIT_S = 900
OURS = "it reads files of the repository where Coral is written"
VERUS = "it needs Verus, which this job does not install"
JAX = "it needs the pinned JAX, which this job does not install: tools/tpubuild/tests/run.sh installs it and asks these suites, and names those that are a run of their own; by hand"
LEFT = {
    "tools/bar_tests/": "they test tools/bar.sh, the check of the repository where Coral is written",
    "tools/test_bar.py": "it runs tools/bar_tests",
    "tools/lint_tests/": "tools/test_lint.py runs them: the lint's planted cases",
    "tools/test_lint.py": OURS,
    "tools/test_lint_tool_kinds.py": OURS,
    "tools/test_affected.py": OURS,
    "tools/test_api_safety.py": OURS,
    "tools/test_cap_delta.py": OURS,
    "tools/test_pr_size.py": OURS,
    "tools/test_red_tests.py": OURS,
    "tools/test_rule_controls.py": OURS,
    "tools/test_served_plan_crates.py": OURS,
    "tools/test_text_lines.py": OURS,
    "tools/test_api_safety_traits.py": VERUS,
    "tools/test_impls.py": VERUS,
    "tools/tpubuild/hw/evidence/": "it needs numpy and JAX, which this job does not install: tools/tpubuild/env/run.sh has both, and its two suites are started by it, by hand",
    "tools/tpubuild/tests/": JAX,
    "tools/kbuild/test_cutedsl_compare.py": "it needs the CuTe-DSL wheels, which the setup does not install",
    "tools/kbuild/test_rebuild_sm90.py": "it needs Triton 3.8.0, which the setup does not install",
}
# In a folder of LEFT, and asked all the same: they need nothing beside Python.
ASKED = ["tools/tpubuild/tests/test_provenance.py"]
# They read git's paths as coral/..: `ci_in_folder.sh ci_python.py --in-folder` asks these and no other.
IN_FOLDER = ["tools/hardware/compared-replays/test_compared_replays.py", "tools/kbuild/test_stage_sources.py", "tools/test_assumed_changes.py", "tools/test_outside_lock.py", "tools/test_replay_sources.py"]


def left(path: str) -> str | None:
    return None if path in ASKED else next((k for k in LEFT if path == k or k.endswith("/") and path.startswith(k)), None)


def ask(path: str) -> tuple[str, int, int, float, str]:
    """(the suite, its exit code, how many tests ran, its seconds, what it said)."""
    t0 = time.monotonic()
    try:
        p = subprocess.run([sys.executable, path], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", timeout=LIMIT_S)
        code, said = p.returncode, p.stdout
    except subprocess.TimeoutExpired as e:
        code, said = 124, (e.stdout or b"").decode(errors="replace") + f"\nstopped after {LIMIT_S} s"
    ran = sum(map(int, re.findall(r"^Ran (\d+) tests?", said, re.M))) - sum(map(int, re.findall(r"\bskipped=(\d+)", said)))
    return path, code, ran, time.monotonic() - t0, said


def main() -> int:
    names = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.split("\0")
    every = [n for n in names if re.search(r"(^|/)test_\w+\.py$", n)]
    folder = "--in-folder" in sys.argv[1:]
    mine = [n for n in every if not left(n) and (n in IN_FOLDER) == folder]
    for k, why in LEFT.items():
        if not folder:
            print(f"ci_python: not asked: {k} ({sum(left(n) == k for n in every)} suites): {why}")
    stale = [k for k in LEFT if not any(left(n) == k for n in every)] + [n for n in [*IN_FOLDER, *ASKED] if n not in every]
    if "--list" in sys.argv[1:]:
        print("\n".join(mine))
        return 0
    red, tests = [f"{k} stands in a list of ci_python.py and fits no suite" for k in stale], 0
    with ThreadPoolExecutor(4) as pool:
        for path, code, ran, took, said in pool.map(ask, mine):
            good = code == 0 and ran > 0
            tests += ran
            print(f"ci_python: {'ok' if good else 'FAILED'}: {path}: {ran} tests, exit {code}, {took:.0f} s", flush=True)
            if not good:
                print(said, flush=True)
                red.append(f"{path}, exit {code}, {ran} tests")
    print(f"ci_python: {len(mine) - len([r for r in red if 'fits no suite' not in r])} of {len(mine)} suites passed, {tests} tests ran")
    print("\n".join(f"ci_python: RED: {r}" for r in red))
    return bool(red)


if __name__ == "__main__":
    sys.exit(main())
