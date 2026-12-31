"""A copy of a source tree that cargo can go on building in: a file whose bytes did not change keeps its time.

`python3 sync_tree.py SRC DST [NAME..]` makes DST hold SRC, but for SRC's own entries of those names (tools/external_build.sh).
Python's `__pycache__` folders are never copied: another step's python writes and renames files there while the copy runs.
tools/cargo_test_basediff.py keeps its checkout of the base this way."""
from __future__ import annotations

import filecmp
import os
import shutil
import sys
from pathlib import Path


def sync_tree(src: Path, dst: Path, skip: frozenset[str] = frozenset()) -> None:
    """Make DST hold exactly SRC's files, but for `__pycache__` folders and the entries of SRC itself that SKIP names; a file whose bytes
    already match keeps its timestamp (cargo's fingerprint)."""
    if dst.is_symlink() or (dst.exists() and not dst.is_dir()):
        dst.unlink()
    dst.mkdir(parents=True, exist_ok=True)
    keep = set()
    for e in os.scandir(src):
        if e.name in skip or e.name == "__pycache__":
            continue
        keep.add(e.name)
        to = dst / e.name
        if e.is_dir(follow_symlinks=False):
            if to.is_symlink() or (to.exists() and not to.is_dir()):
                to.unlink()
            sync_tree(Path(e.path), to)
        elif e.is_symlink():
            target = os.readlink(e.path)
            if to.is_symlink() and os.readlink(to) == target:
                continue
            remove(to)
            os.symlink(target, to)
        else:
            if to.is_file() and not to.is_symlink() and filecmp.cmp(e.path, to, shallow=False):
                continue
            remove(to)
            shutil.copy2(e.path, to)
            os.utime(to)  # a changed file is newer than any earlier build of it
    for e in os.scandir(dst):
        if e.name not in keep:
            remove(Path(e.path))


def remove(p: Path) -> None:
    if p.is_dir() and not p.is_symlink():
        shutil.rmtree(p)
    elif p.exists() or p.is_symlink():
        p.unlink()


if __name__ == "__main__":
    sync_tree(Path(sys.argv[1]), Path(sys.argv[2]), frozenset(sys.argv[3:]))
