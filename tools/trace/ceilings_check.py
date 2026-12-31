#!/usr/bin/env python3
"""Refuse a trace_check ceiling that was loosened without being re-recorded.

`ceilings.json` values are recorded from a named trace and never raised to make a run pass. This compares the file
with its copy at a base revision (default: the merge base with origin/main). A value that moved the loose way (a
ceiling up, a floor such as `overlap.collective` down, a number replaced by anything that is not a number, a key
removed) must come with that profile's `_basis` naming a different trace and a different rule. A whole profile
removed is refused unless it is listed in `DROPPABLE` (a reviewed edit of this file). New profiles and tightened
values pass.

`ceilings_check.py [--base REV]`: one line per refused change, exit 1 if any; exit 0 when the base has no copy (the
file is new) or nothing loosened.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILE = "coral/tools/trace/ceilings.json"
# Lower bounds (loosening one means lowering it): every key under `overlap.`. A new lower-bound check must be named
# under that prefix or added here.
FLOOR_PREFIXES = ("overlap.",)
# Profiles a PR may remove outright (each entry is a reviewed edit of this checker). Empty: removing one is refused.
DROPPABLE: frozenset[str] = frozenset()


def number(v: object) -> bool:
    """A JSON number: int or float, never a bool (Python's bool is an int)."""
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def loosened(key: str, old: float, new: object) -> bool:
    if not number(new):
        return True  # a string, list, object, bool or null where a number was: trace_check no longer reads that bound
    return new < old if key.startswith(FLOOR_PREFIXES) else new > old


def rise_errors(old: dict, new: dict) -> list[str]:
    """Why ceilings document `new` loosens `old` without re-recording, one line each."""
    errs = []
    for name, prof in (old.get("profiles") or {}).items():
        cur = (new.get("profiles") or {}).get(name)
        if cur is None:
            if name not in DROPPABLE:
                errs.append(f"profile {name} removed (its checks would no longer run); list it in DROPPABLE to allow")
            continue
        ob, nb = prof.get("_basis") or {}, cur.get("_basis") or {}
        rerecorded = bool(nb.get("trace")) and nb.get("trace") != ob.get("trace") and nb.get("rule") != ob.get("rule")
        for key, was in prof.items():
            if key.startswith("_") or not number(was):
                continue
            if key not in cur:
                change = f"{key} removed (was {was:g})"
            elif loosened(key, was, cur[key]):
                change = f"{key} loosened {was:g} -> {cur[key]!r}"
            else:
                continue
            if not rerecorded:
                errs.append(f"profile {name}: {change} without a re-recorded _basis (a new trace and a new rule)")
    return errs


def base_copy(rev: str | None) -> tuple[dict | None, str]:
    """The ceilings document at `rev` (default: merge base with origin/main), or None and why."""
    root = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    if root.returncode:
        return None, "not in a git checkout"
    top = root.stdout.strip()
    if rev is None:
        mb = subprocess.run(["git", "-C", top, "merge-base", "HEAD", "origin/main"], capture_output=True, text=True)
        if mb.returncode:
            return None, "no merge base with origin/main"
        rev = mb.stdout.strip()
    show = subprocess.run(["git", "-C", top, "show", f"{rev}:{FILE}"], capture_output=True, text=True)
    if show.returncode:
        return None, f"no {FILE} at {rev[:12]} (a new file)"
    return json.loads(show.stdout), rev[:12]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", help="revision to compare with (default: merge base with origin/main)")
    a = ap.parse_args(argv)
    old, why = base_copy(a.base)
    if old is None:
        print(f"ceilings_check: nothing to compare ({why})")
        return 0
    errs = rise_errors(old, json.loads((HERE / "ceilings.json").read_text()))
    for e in errs:
        print(f"FAIL {e}")
    print(f"ceilings_check: {len(errs)} loosened without re-recording (base {why})")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
