#!/usr/bin/env python3
"""Hygiene check 17 (coral/tools/hygiene.py): a Python test puts no new upper bound on a time read from the wall clock.

A test process waits for a core on a busy host, so `assertLess(time.monotonic() - t0, 2.0)` fails there with the code
under test unchanged. Bound the
CPU time (`time.process_time()`; `sum(os.times()[:4])` with the child processes) or a count of operations. A test that a wait
ended before its timeout has no CPU time to read: keep the bound far under that timeout and take a row here.

Found, in every tracked `test_*.py`: `assertLess`, `assertLessEqual` or an `assert a < b` whose smaller side holds a call
of time.time, time.monotonic or time.perf_counter, or a name the same function assigns from a difference that holds one.
A lower bound (`assertGreaterEqual`) passes. The Rust rule is config/lint-rules/wall-clock-asserts.toml."""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path

CLOCKS = {"time", "monotonic", "perf_counter"}
# The upper bounds that are let stand, per file: a count only falls, and a file at none leaves.
ALLOWED = {
    "coral/tests/hardware/bench/test_stress_diff.py": 1,
}


def _clock(node: ast.AST) -> bool:
    return any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in CLOCKS
               and isinstance(n.func.value, ast.Name) and n.func.value.id == "time" for n in ast.walk(node))


def wall_clock_bounds(text: str) -> list[int]:
    """The lines of a test file's text that bound a wall-clock time from above."""
    out: set[int] = set()
    for fn in ast.walk(ast.parse(text)):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        names = {t.id for n in ast.walk(fn) if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)
                 and any(isinstance(b, ast.BinOp) and isinstance(b.op, ast.Sub) and _clock(b) for b in ast.walk(n.value))}

        def timed(e: ast.AST) -> bool:
            return _clock(e) or (isinstance(e, ast.Name) and e.id in names)

        for n in ast.walk(fn):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.args \
                    and n.func.attr in ("assertLess", "assertLessEqual") and timed(n.args[0]):
                out.add(n.lineno)
            elif isinstance(n, ast.Assert):
                for c in ast.walk(n.test):
                    if isinstance(c, ast.Compare):
                        sides = [c.left, *c.comparators]
                        for a, op, b in zip(sides, c.ops, sides[1:]):
                            small = a if isinstance(op, (ast.Lt, ast.LtE)) else \
                                b if isinstance(op, (ast.Gt, ast.GtE)) else None
                            if small is not None and timed(small):
                                out.add(n.lineno)
    return sorted(out)


def check_wall_clock(ws: Path, allowed: dict[str, int] | None = None) -> list[str]:
    """Findings over the repository's tracked test files (`ws` is coral/; a standalone checkout has no ci/)."""
    allowed = ALLOWED if allowed is None else allowed
    root = ws.parent if (ws.parent / "ci").is_dir() else ws
    pre = "" if root != ws else "coral/"
    ls = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--", "test_*.py", "*/test_*.py"], capture_output=True)
    errs = []
    for rel in sorted({r for r in ls.stdout.decode().split("\0") if r}):
        p = root / rel
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        got = wall_clock_bounds(text) if "time." in text and "assert" in text else []
        cap = allowed.get(pre + rel, 0)
        if len(got) > cap:
            errs.append(f"wall-clock-bound: {pre + rel}: {len(got)} upper bounds on a wall-clock time (lines "
                        f"{', '.join(map(str, got))}), {cap} allowed: a busy host fails them; bound the CPU time "
                        "(time.process_time) or count operations (tools/wall_clock.py)")
        elif len(got) < cap:
            errs.append(f"wall-clock-bound: {pre + rel}: {len(got)} left, {cap} allowed: lower its row in "
                        "tools/wall_clock.py, so the count only falls")
    return errs
