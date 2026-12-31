#!/usr/bin/env python3
"""Tests for tools/bar.sh, lint_controls.sh, control_shards.py, affected.py's consumer table and the CI workflow mirrors
they keep. Run: python3 coral/tools/test_bar.py [-j N] [--durations N] [Class[.test_name] ...] (from anywhere).

Parallel runs: with no test named, or with -j N, the tests are dealt into N parts (default min(8, cores) with no test
named; 1, the plain serial unittest run, when tests are named without -j, as lint_controls.sh's parts and shards do),
heaviest first by the seconds recorded in control_shards.tsv (control_shards.py's deal), and each part is this runner
on its ids in its own process. Each part's output is printed whole as it ends (unittest's own blocks, FAILED and Ran
lines, so known_red.py and lint_controls_basediff.py read it as a serial run's); the exit code is 1 when any part
failed. Serial, the whole suite takes over ten minutes on a pool slot.

Layout: this file is the runner and holds no test. Each class is in bar_tests/test_<name>.py, found by glob (no list
to edit); the two large classes (Bar, ControlSelection) are split into parts, one file per topic, each a plain class
with `PART_OF = "<Class>"`, assembled over `<Class>Case` in bar_tests/bar_harness.py (setUp and the helpers more than
one part uses), so a test id stays `<Class>.test_name` whatever file holds it. layout_problems() in the harness
enforces the rules on every run; tools/test_lint.py's plan() selects an edited file's tests by file_test_ids().
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "bar_tests"))
import bar_harness  # noqa: E402


def load_tests_here() -> None:
    """Import every test file, assemble the classes and put them in this module (so `Class[.test_name]` arguments,
    unittest's loader and control_shards.py's id listing find them here)."""
    problems = bar_harness.layout_problems(Path(__file__).resolve())
    if problems:
        sys.exit("test_bar: the suite's layout is broken:\n  " + "\n  ".join(problems))
    mods = []
    for path in bar_harness.control_files():
        name = f"bar_tests_{path.stem}"
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        mods.append(mod)
    globals().update(bar_harness.assemble(mods))


load_tests_here()


def test_ids(names: list[str]) -> list[str]:
    """The ids (Class.test_name) the names select, in listing order; every test with no name."""
    loader, module = unittest.defaultTestLoader, sys.modules[__name__]
    suite = loader.loadTestsFromNames(names, module) if names else loader.loadTestsFromModule(module)

    def flat(s):
        for t in s:
            yield from (flat(t) if isinstance(t, unittest.TestSuite) else [t])

    return [f"{type(t).__name__}.{t._testMethodName}" for t in flat(suite)]


def parts(ids: list[str], n: int) -> list[list[str]]:
    """IDS dealt into at most N non-empty parts, heaviest first by control_shards.tsv (control_shards.py's deal)."""
    import control_shards
    try:
        suite = Path(__file__).resolve().relative_to(control_shards.ROOT).as_posix()
    except ValueError:
        suite = "coral/tools/test_bar.py"
    out: dict[str, list[str]] = {}
    for ln in control_shards.deal(["\t".join([suite, *ids])], n):
        k, _, *tids = ln.split("\t")
        out.setdefault(k, []).extend(tids)
    return [out[k] for k in sorted(out, key=int)]


def run_parallel(ids: list[str], jobs: int, passthrough: list[str]) -> int:
    """Run IDS in up to JOBS processes, one part each; print each part's output whole as it ends."""
    split = parts(ids, jobs)
    start, procs = time.monotonic(), []
    for k, part in enumerate(split, 1):
        out = tempfile.TemporaryFile("w+")
        procs.append((k, part, out, subprocess.Popen([sys.executable, str(Path(__file__).resolve()), *passthrough,
                                                      *part], stdout=out, stderr=subprocess.STDOUT,
                                                     stdin=subprocess.DEVNULL)))
    print(f"test_bar: {len(ids)} tests in {len(split)} parts (-j {jobs}), each printed whole when it ends", flush=True)
    failed, pending = [], list(procs)
    while pending:
        for item in list(pending):
            k, part, out, p = item
            if p.poll() is None:
                continue
            pending.remove(item)
            out.seek(0)
            print(f"== test_bar part {k}/{len(split)} ({len(part)} tests): rc {p.returncode} after "
                  f"{time.monotonic() - start:.0f} s", flush=True)
            sys.stdout.write(out.read())
            sys.stdout.flush()
            out.close()
            if p.returncode != 0:
                failed.append(str(k))
        if pending:
            time.sleep(0.2)
    print(f"test_bar: {len(ids)} tests in {len(split)} parts in {time.monotonic() - start:.0f} s: "
          + (f"parts {', '.join(failed)} failed" if failed else "every part passed"))
    return 1 if failed else 0


def main(argv: list[str]) -> int:
    jobs, names, passthrough, other = None, [], [], False
    it = iter(argv)
    for a in it:
        if a in ("-j", "--jobs"):
            jobs = int(next(it))
        elif a == "--durations":
            passthrough += [a, next(it)]
        elif a.startswith("-"):
            other = True  # an option of unittest's own: its serial run
            passthrough.append(a)
        else:
            names.append(a)
    if jobs is None:
        jobs = 1 if names else min(8, len(os.sched_getaffinity(0)))
    if jobs > 1 and not other:
        ids = test_ids(names)
        if len(ids) > 1:
            return run_parallel(ids, jobs, passthrough)
    unittest.main(argv=[sys.argv[0], *passthrough, *names], verbosity=2)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
