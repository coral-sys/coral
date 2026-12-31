#!/usr/bin/env python3
"""Which checked roots a request's check proves, beside the crates it edits (tools/bar.sh; Python 3 standard library).

A checked root (hygiene.py --roots) is proved with check-api-safety, and its run alone refuses a new `requires` below it that it does not meet, and a
function below it that is now believed. To prove one takes seconds; what it stands on, the kernel crates and the engine, takes six to ten minutes to
build. So before the merge a root is asked when
  - its own sources name an item whose contract the request changes, in any crate that it stands on (contract_items.py says what a contract is), or
  - it stands on plain data alone (api_safety.py's is_plain_data) and the request changes some of that: nothing long is built for it.
One that the request edits is proved as an edited crate. Every other reason is main's: coral-main-verus proves each root that a landing can change, at its
next sweep, and names the landing that broke it. The last line says how many were left, of how many, and which.

Usage: checked_roots.py METADATA WORKSPACE BASE ROOTS EDITED CHANGED
  ROOTS and EDITED are lists of crates, one argument each; CHANGED is a file of changed paths, from the repository's root. Prints the roots to prove on
  its first line. Exit status 0; anything else: every root is to be proved.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
import api_safety  # noqa: E402
import contract_items as ci  # noqa: E402

OUTSIDE = ("tests/", "examples/", "benches/")  # of a crate: no part of its library


def of_library(rel: str) -> bool:
    return rel.endswith(".rs") and not rel.startswith(OUTSIDE) and not rel.endswith(("_tests.rs", "/tests.rs"))


def changed_names(files: dict[str, tuple[str | None, str | None]]) -> set[str]:
    """The changed contracts of one crate's changed library files, {path: (old, new)}, as far as they have names."""
    return set().union(*(ci.changed_contracts(old, new) or () for old, new in files.values()))  # None: a file that cannot be judged


def chosen(roots: list[str], below: dict[str, set[str]], edited: set[str], plain: set[str], changed: dict[str, dict[str, tuple[str | None, str | None]]], sources) -> dict[str, str]:
    """{root to prove: why}. `below`: what each root stands on; `changed`: {crate: {path: (old, new)}} of the edited crates' library files; `sources(root)`: the root's own texts."""
    out = {r: f"stands on {hit[0]} and plain data alone" for r in roots if below[r] <= plain and (hit := sorted(edited & below[r]))}
    for r in roots:
        if r in out:
            continue
        names = set().union(*(changed_names(changed.get(c, {})) for c in edited & below[r]))
        if names and (hit := next((h for t in sources(r) if (h := ci.find(names, t))), None)):
            out[r] = f"names {hit}"
    return out


def main(argv: list[str]) -> int:
    meta, ws, base, roots, edited = json.load(open(argv[0], encoding="utf-8")), Path(argv[1]).resolve(), argv[2], argv[3].split(), set(argv[4].split())
    top = Path(subprocess.run(["git", "-C", str(ws), "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True).stdout.strip())
    by = {p["name"]: p for p in meta["packages"] if p.get("source") is None}
    home = {n: Path(p["manifest_path"]).resolve().parent for n, p in by.items()}

    def stands_on(root: str) -> set[str]:
        seen, todo = set(), [root]
        while todo:
            more = {d["name"] for d in by[todo.pop()]["dependencies"] if d.get("kind") is None and d["name"] in home} - seen
            seen |= more
            todo += more
        return seen

    def old(path: str) -> str | None:
        p = subprocess.run(["git", "-C", str(top), "show", f"{base}:{path}"], capture_output=True)
        return p.stdout.decode("utf-8", "replace") if p.returncode == 0 else None

    def now(path: Path) -> str | None:
        return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else None
    below = {r: stands_on(r) for r in roots}
    changed: dict[str, dict[str, tuple[str | None, str | None]]] = {}
    for f in filter(None, Path(argv[5]).read_text(encoding="utf-8").split("\n")):
        for n in edited & set().union(*below.values()):
            if (top / f).is_relative_to(home[n]) and of_library((top / f).relative_to(home[n]).as_posix()):
                changed.setdefault(n, {})[f] = (old(f), now(top / f))

    def sources(n: str) -> list[str]:
        return [p.read_text(encoding="utf-8", errors="replace") for p in sorted((home[n] / "src").rglob("*.rs")) if of_library(p.relative_to(home[n]).as_posix())]
    why = chosen(roots, below, edited, {n for n in home if api_safety.is_plain_data(by[n], ws)}, changed, sources)
    print(*why)
    left = [r for r in roots if r not in why]
    for r in why:
        print(f"checked root {r}: proved here, {why[r]}")
    print(f"checked roots left to coral-main-verus: {len(left)} of {len(roots)}" + (f" ({' '.join(left)}): they name no item whose contract this request changes" if left else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
