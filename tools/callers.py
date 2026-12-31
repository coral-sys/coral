#!/usr/bin/env python3
"""callers.py METADATA WS BASE: the crates that a change of something public can break and that the request does not edit, for its check to compile (bar.sh, clippy step).

A request compiles the crates that it edits. A caller in another crate was compiled by main alone: a changed signature turned all four parts of the pretend card's tests red behind a green check. To compile all that
depends on an edited crate takes minutes in a check's own folder. So: the public names whose form the request changes (a function's head, a type's body, a name that is gone), and of the crates that depend on an
edited one those whose Rust text says such a name. METADATA: `cargo metadata`'s output; WS: the workspace; BASE: the merge base. Prints

  names <name> ..      what changed for others
  crate <name>         a crate to compile, with its tests, a line each
  fault <id>           a planted fault (config/planted-faults) whose text says a name, public or not, or a field that the request takes away or changes the form of: no crate has that text, so no build of a
                       crate reads it. The one whose name the fewest say comes first
  beside <id>          one that only stands in a file that the request edits
  pretend              the programs of the pretend card say one: they are compiled with their cfg (tests/fake-driver)

With `--ghost` behind them only the `fault` and `beside` lines, and names that a proof alone says (a `spec fn`, a `proof fn`) count as well: for the look by Verus, which reads ghost code (bar.sh ghost_begin). Those of the crate with the least source come first there: that look has a clock, reads all faults of a crate in one build, and
coral-runtime-execution alone can fill it.

With `--manual` only a line `manual <id>` for each manual fault (`[[manual_mutant]]` of .verus-mutants.toml) that the request adds or edits, that stands in a file that it edits, or whose planted text says a name or
a field that it takes away or changes the form of.

A name in a comment or a text counts too: it costs seconds, never an error."""

import collections
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lost_names_of_main as own  # noqa: E402

PRETEND = "coral-fake-driver"
PUB = re.compile(r"^\s*pub\s")
GHOST = re.compile(r"\b(?:spec|proof)\b[^{;]*?\bfn\b")


def compiled(text: str) -> list[tuple[int, int, int, str]]:
    """The items that a plain compile reads: not what a proof alone says (`spec fn`, `proof fn`)."""
    lines = text.splitlines()
    return [i for i in own.items(text) if not i[3] or not GHOST.search(lines[i[0] - 1])]


def public(text: str, of=compiled) -> list[tuple[int, int, int, str]]:
    """Those of them that another crate can say."""
    lines = text.splitlines()
    return [i for i in of(text) if not i[3] or PUB.match(lines[i[0] - 1])]


def fields(text: str) -> dict[str, set[str]]:
    """The fields and variants of the types of a file, by the type's name."""
    lines, out = text.splitlines(), {}
    for first, seen, _, name in own.items(text):
        if name and re.search(r"\b(?:struct|enum|union)\s+\w", lines[first - 1]):
            out.setdefault(name, set()).update(re.findall(r"(?m)^\s*(?:pub(?:\([^)]*\))?\s+)?([A-Za-z_]\w+)\s*(?::(?!:)|[,({]|$)", "\n".join(lines[first:seen - 1])))
    return out


def heads(text: str, items: list[tuple[int, int, int, str]]) -> dict[str, set[str]]:
    """The heads of the items by their names, blanks aside: what a caller has to agree with."""
    lines, out = text.splitlines(), {}
    for first, seen, _, name in items:
        if name:
            out.setdefault(name, set()).add(" ".join(" ".join(lines[first - 1:seen]).split()))
    return out


def forms(diff: str, old, new, seen=public) -> set[str]:
    """The names (`seen`: the public ones, or all) whose form a `git diff -U0` changes, outside tests: a line of it stands in the head or in the type, or the name is gone. One that stands in another changed file of the crate with the same
    head has moved: its callers say it as before, or lint finds the import that is lost."""
    out: set[str] = set()
    gone: dict[str, dict[str, set[str]]] = {}
    there: dict[str, dict[str, set[str]]] = {}
    for part in re.split(r"(?m)^diff --git ", diff):
        a, b = re.search(r"(?m)^--- a/(.*)$", part), re.search(r"(?m)^\+\+\+ b/(.*)$", part)
        file = (a or b)[1] if a or b else ""
        if not file.endswith(".rs") or re.search(r"/(tests|benches|examples)/|/tests\.rs$|_tests\.rs$", file):
            continue
        was, now = old(file) if a else "", new(file) if b else ""
        w, n = seen(was), seen(now)
        before, after, crate = heads(was, w), heads(now, n), file.split("/src/")[0]
        for name, h in after.items():
            there.setdefault(crate, {}).setdefault(name, set()).update(h)
        gone.setdefault(crate, {}).update({name: h for name, h in before.items() if name not in after})
        for m in re.finditer(r"(?m)^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", part):
            for text, known, at, k in ((was, w, m[1], m[2]), (now, n, m[3], m[4])):
                if k != "0":  # what is new in the file breaks nobody
                    out |= {x for x in own.around(text, set(range(int(at), int(at) + int(k or 1))), known) & before.keys() & after.keys() if before[x] != after[x]}
    for crate, names in gone.items():
        out |= {name for name, h in names.items() if not h <= there.get(crate, {}).get(name, set())}
    return out - {""}


def crate_of(file: str) -> str:
    """The folder of the crate in which a source stands, from the repository's root."""
    return file.split("/src/")[0]


def lost_fields(diff: str, old, new) -> dict[str, set[str]]:
    """By crate, the fields and variants that a type had and has not any more; a type that is gone counts with its own name (forms)."""
    out: dict[str, set[str]] = {}
    for part in re.split(r"(?m)^diff --git ", diff):
        a, b = re.search(r"(?m)^--- a/(.*\.rs)$", part), re.search(r"(?m)^\+\+\+ b/(.*\.rs)$", part)
        if a and b:
            now = fields(new(b[1]))
            out.setdefault(crate_of(a[1]), set()).update(f for t, had in fields(old(a[1])).items() if t in now for f in had - now[t])
    return out


def says_field(text: str, field: str) -> bool:
    """`x.field`, `field: ..` or `field` alone in a list, as in `Options { field, .. }`; also a variant behind its type."""
    return bool(re.search(rf"(?:\.|::){field}\b|\b{field}\s*:(?!:)|[{{,]\s*{field}\s*[,}}]", text))


def faults(ws: Path, names: list[tuple[str, set[str], bool]], lost: dict[str, set[str]], edited: set[str], reaches) -> tuple[list[str], list[str]]:
    """The planted faults that a change can break: those whose own text says a name or a field that it changes, the rarest first (`open` is said by dozens that mean another), and those that only stand in one of
    the `edited` files. `names`: a crate, names of it, and whether no other crate sees them; `lost`: by crate. `reaches(file, crate, alone)`: whether that file's crate is this one or, but for `alone`, depends on it."""
    said: dict[str, set[str]] = {}
    beside = []
    every = set().union(*(n for _, n, _ in names), *lost.values())
    for f in sorted((ws / "config/planted-faults").glob("*.toml")):
        text = f.read_text(encoding="utf-8")
        if not every & set(re.findall(r"\w+", text)) and not any(e in text for e in edited):
            continue
        for name, e in tomllib.loads(text).get("planted_features", {}).get("expect", {}).items():
            new = set()
            edits = e.get("edit", []) if isinstance(e, dict) else []
            for x in edits:
                said_here, file = every & own.words(x.get("with", "")), x.get("file", "")
                for crate, some, alone in names if said_here else ():
                    if some & said_here and reaches(file, crate, alone):
                        new |= some & said_here
                for crate, some in lost.items() if said_here else ():
                    if (hit := {n for n in some & said_here if says_field(x["with"], n)}) and reaches(file, crate, False):
                        new |= hit
            if new:
                said[name] = new
            elif any(x.get("file") in edited for x in edits):
                beside.append(name)
    many = collections.Counter(n for ns in said.values() for n in ns)
    return sorted(said, key=lambda f: (min(many[n] for n in said[f]), f)), beside


def manual(ws: Path, before: str, names: list[tuple[str, set[str], bool]], lost: dict[str, set[str]], edited: set[str], reaches) -> list[str]:
    """The manual faults to ask. `before`: the list of them at the base; the others as in faults()."""
    rows = lambda text: {m["id"]: m for m in tomllib.loads(text).get("manual_mutant", [])}  # noqa: E731
    path = ws / ".verus-mutants.toml"
    had, now = rows(before), rows(path.read_text(encoding="utf-8")) if path.is_file() else {}
    out = []
    for name, m in now.items():
        file, said = m["file"], own.words(m.get("with", ""))
        if (m != had.get(name) or file in edited or any(some & said and reaches(file, crate, alone) for crate, some, alone in names)
                or any(reaches(file, crate, False) and any(says_field(m["with"], n) for n in some & said) for crate, some in lost.items())):
            out.append(name)
    return out


def dependents(packages: list[dict], edited: set[str]) -> set[str]:
    """The workspace's crates that depend on one of these, through any number of others, for their tests too."""
    out, todo = set(), set(edited)
    while todo:
        todo = {p["name"] for p in packages if p["name"] not in out | edited and {d["name"] for d in p["dependencies"]} & todo}
        out |= todo
    return out


def main(argv: list[str]) -> int:
    ghost, by_hand = argv[3:] == ["--ghost"], argv[3:] == ["--manual"]
    if len(argv) != 3 + ghost + by_hand:
        print(__doc__, file=sys.stderr)
        return 2
    ws, base = Path(argv[1]).resolve(), argv[2]
    git = lambda *a, check=True: subprocess.run(["git", "-C", str(ws), *a], capture_output=True, text=True, check=check, errors="replace").stdout  # noqa: E731
    top = Path(git("rev-parse", "--show-toplevel").strip())
    read = lambda f: (top / f).read_text(encoding="utf-8", errors="replace") if (top / f).is_file() else ""  # noqa: E731
    old = own.old_texts(git, base)
    diff = git("diff", "-U0", "--no-renames", base, "--", ":/*.rs")
    if not diff and not by_hand:
        return 0
    before = lambda f: old.get(f, "")  # noqa: E731
    items = own.items if ghost else compiled
    seen_outside = lambda text: public(text, items)  # noqa: E731
    names = forms(diff, before, read, seen_outside)
    packages = [p for p in json.loads(Path(argv[0]).read_text())["packages"] if p.get("source") is None]
    at = {Path(p["manifest_path"]).resolve().parent.relative_to(top.resolve()).as_posix(): p["name"] for p in packages}

    def crates(files: list[str]) -> set[str]:  # the nearest folder above a file that is a crate's
        return {at[d] for f in files if (d := next((x for x in map(Path.as_posix, Path(f).parents) if x in at), None)) is not None}
    here = git("diff", "--name-only", "--no-renames", base, "--", ":/*.rs").splitlines()
    edited = crates(here)
    may = dependents(packages, edited)
    # A planted fault stands within a crate, so a name that no other crate sees counts for it too, in its own crate.
    up = {c: dependents(packages, {c}) | {c} for c in edited}
    inner, folder = {}, ws.relative_to(top.resolve()).as_posix()
    for part in re.split(r"(?m)^(?=diff --git )", diff)[1:]:
        if m := re.match(r"diff --git a/(\S+\.rs) ", part):
            inner.setdefault(crate_of(m[1]), []).append(part)
    seen = [(c, forms("".join(parts), before, read, seen_outside), False) for c, parts in inner.items()]
    seen += [(c, forms("".join(inner[c]), before, read, items) - wide, True) for c, wide, _ in seen]

    def reaches(file: str, crate: str, alone: bool) -> bool:
        name = at.get(crate, "")
        return bool(crates([f"{folder}/{file}"]) & ({name} if alone else up.get(name, set())))
    lost, files = lost_fields(diff, before, read), {f.removeprefix(f"{folder}/") for f in here}
    if by_hand:
        for f in manual(ws, git("show", f"{base}:{folder}/.verus-mutants.toml", check=False), seen, lost, files, reaches):
            print("manual", f)
        return 0
    first, beside = faults(ws, seen, lost, files, reaches)
    if ghost:
        size = {n: sum(f.stat().st_size for f in (top / d / "src").rglob("*.rs")) for d, n in at.items()}
        whole = {f: "fault" for f in first} | {f: "beside" for f in beside}
        for f in sorted(whole, key=lambda f: size.get(f.removeprefix("PF-").rsplit(".", 1)[0], 0)):
            print(whole[f], f)
        return 0
    for f in first:
        print("fault", f)
    for f in beside:
        print("beside", f)
    if not names:
        return 0
    said = subprocess.run(["git", "-C", str(top), "grep", "-lwE", "|".join(sorted(names)), "--", "*.rs"], capture_output=True, text=True).stdout.splitlines()
    says = crates(said)
    print("names", *sorted(names))
    for c in sorted(says & may - {PRETEND}):
        print("crate", c)
    if PRETEND in says and PRETEND in may | edited:
        print("pretend")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
