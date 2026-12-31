#!/usr/bin/env python3
"""ci_times.py TARGET: gives each file of the checkout that has not changed since TARGET was kept the time that it had then.

Cargo builds a crate again when a file of it is newer than its build, and a fresh clone has only new files. TARGET holds the list of the files that it was built from, each with its
checksum and time. A file with the same checksum gets that time back, any other keeps its new one, so what changed is built again. The list of this checkout then takes its place.
The names of the files that are new, changed or gone since then are written beside TARGET, in ci-changed.json."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

CHANGED = "ci-changed.json"


def put_back(root: Path, target: Path) -> tuple[int, int]:
    """(files that got their old time, all files)."""
    at = target / "ci-times.json"
    old = json.loads(at.read_text()) if at.exists() else {}
    names = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], check=True, capture_output=True, text=True).stdout.split("\0")
    now, same = {}, 0
    for n in filter(None, names):
        p = root / n
        if p.is_symlink() or not p.is_file():
            continue
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if (was := old.get(n)) and was[0] == sha:
            os.utime(p, ns=(was[1], was[1]))
            same += 1
        now[n] = [sha, p.stat().st_mtime_ns]
    at.write_text(json.dumps(now))
    (target.parent / CHANGED).write_text(json.dumps(sorted(n for n in {*old, *now} if (old.get(n) or [""])[0] != (now.get(n) or [""])[0])))
    return same, len(now)


if __name__ == "__main__":
    same, every = put_back(Path.cwd(), Path(sys.argv[1]))
    print(f"ci_times: {same} of {every} files are as they were when the build folder was kept")
