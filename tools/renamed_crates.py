"""The table of crates that were renamed after a card compared their sources (`renamed OLD NEW`, Rust names), and its one reader. replay_sources.py
holds the saved comparisons by it, and main's lists of what it asked (ci/vacuity_verdict.py) read by it. A file of its own, for main's programs run on machines with Python 3.10, where
replay_sources.py does not."""
from __future__ import annotations

import re

RENAMES = "release/replays/renames"  # from coral/


def said(text: str) -> list[str]:
    return [x for x in text.split("\n") if x and not x.startswith("#")]


def compared_names(text: str, out: list[str]) -> dict[str, str]:
    """Map current Rust identifiers back to the spelling in the saved comparisons. Remove with those comparisons."""
    previous, restore, compared = set(), {}, set()
    for line in said(text):
        if m := re.fullmatch(r"compared (coral_\w+)", line):
            compared.add(m[1])
        elif m := re.fullmatch(r"renamed (coral_\w+) (coral_\w+)", line):
            old, new = m.groups()
            if old in previous or new in restore:
                out.append(f"{RENAMES}: replay-sources: rename is not one to one: {line}")
            previous.add(old)
            restore[new] = old
        else:
            out.append(f"{RENAMES}: replay-sources: invalid rename record: {line}")
    for name in sorted(restore.keys() & previous):
        out.append(f"{RENAMES}: replay-sources: {name} is both an old and a new name")
    for name in sorted(restore.keys() & compared):
        out.append(f"{RENAMES}: replay-sources: {name} already occurred in compared sources")
    return restore
