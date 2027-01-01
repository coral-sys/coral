#!/usr/bin/env python3
"""Names every manual fault (.verus-mutants.toml) that the pinned tool refuses, and not the first alone.

  manual_sites.py VERUS_MUTANTS WORKSPACE

lint.sh's step `sites` runs it behind a red `verus-mutants list --manual-only`, which ends at the first fault whose text is not
where its entry says. This asks the tool again over a copy of the list without the faults that it has named, until it takes the rest, so
every word is the tool's. It decides nothing: the step is red by the tool's first answer, and this always exits 0."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

LIST = ".verus-mutants.toml"
MOST = 60  # questions, about half a second each
ENTRY = re.compile(r"(?ms)^\[\[manual_mutant\]\].*?(?=^\[(?!manual_mutant)|^\[\[manual_mutant\]\]|\Z)")


def value(entry: str, key: str) -> str:
    m = re.search(rf'(?m)^{key} = "([^"]+)"', entry)
    return m[1] if m else ""


def named(said: str, text: str) -> list[str]:
    """The entries of the list `text` that the tool's answer names: by its id, or where a file cannot be read, by that file."""
    entries = ENTRY.findall(text)
    words = {w.rstrip(".") for w in re.findall(r"[\w./-]+", said)}
    by_id = [e for e in entries if value(e, "id") in words]
    return by_id or [e for e in entries if (f := value(e, "file")) and any(w == f or w.endswith("/" + f) for w in words)]


def ask(vm: str, ws: Path, text: str) -> tuple[int, str]:
    """The tool's answer over the list `text`, which has to lie in the workspace's own folder: the files are found from there."""
    fd, at = tempfile.mkstemp(prefix=".verus-mutants.asked-", suffix=".toml", dir=ws)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        r = subprocess.run([vm, "verus-mutants", "list", "--manual-only", "--manifest-path", at], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        return r.returncode, r.stderr.strip()
    finally:
        os.unlink(at)


def main(vm: str, ws: Path) -> None:
    text, told = (ws / LIST).read_text(), 0
    for _ in range(MOST):
        rc, said = ask(vm, ws, text)
        if rc == 0:
            print(f"manual_sites: {told} manual faults are refused, each named above; the tool takes the rest")
            return
        out = named(said, text)
        if not out:
            print(f"manual_sites: the tool names no fault of {LIST}, so there may be more: {said}")
            return
        for e in out:
            text, told = text.replace(e, "", 1), told + 1
            print(f"manual fault {value(e, 'id')}: {said}")
    print(f"manual_sites: {told} named after {MOST} questions, and there are more")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], Path(sys.argv[2]).resolve())
