#!/usr/bin/env python3
"""core/spec holds the words of the release claim and nothing else, and core/ holds them nowhere else.

What may stand is listed here, and all else is refused. Words that have no place there at all (`broadcast`, `static`, `include!` and the like) are
verus-lint's, claim-home-words.

Judged at one commit, by the same reader that asks the Core lead's sign (claim_reach.py) and from the same roots (claim_roots.toml):
  edge      its manifest has the tables and keys of TABLES and PACKAGE and no other: one dependency, the workspace's `vstd`, a library at src/lib.rs, no
            other target and no build script. The keys of INHERITED, which only describe the package for a registry, stand there as the workspace's (`workspace = true`)
  proof     each fn is a `spec fn`, but the proof fns that claim_roots.toml lists under `beside`: three lemmas about a private field, which nothing
            outside its module can state. Each is a plain `pub proof fn`, once, at the top of its module
  runs      so no fn runs, wherever it stands, and nothing holds one: no `fn(..)` type
  unread    each definition is read by the claim: reached from the roots, through other definitions. One that the reader does not know is unread
  elsewhere what the claim reads does not stand in core/theorems, nor in another crate of core/ that is built on core/spec and that claim_roots.toml
            does not list under `sign` or `coming`: an edit there would ask nobody. But the roots themselves, whose edits ask wherever they stand
  build     each condition of the build, in a `cfg` or `cfg_attr`, is one of CONDITIONS: whether Verus reads the text. So no definition says another
            thing in a test, with a feature or under a planted control. The guard in lib.rs that refuses the feature `mutant` is the one exception
  beside    each `pub use` is a plain `pub` and gives out a definition or a module of this crate, followed through `self::`, renames, private imports and
            globs. No static, and no file but src/, premises/, Cargo.toml, README.md and a LICENSE with the bytes of coral/LICENSE, each a plain file
  not read  the claim or the crate could not be read whole. Refused, never passed: nothing found is no answer

Not seen: what the claim reads in std/, which claim_roots.toml signs in part and by choice (a definition that moves there asks when it moves); fns that a
`derive` writes; and what a macro of `vstd` or the workspace's entry for `vstd` holds.

Usage: claim_home.py [--rev REV] [--git-dir DIR]     the counts, then each finding with its file and line
Exit status: 0 the crate holds the claim's words alone, 1 a finding, 2 a tool error.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tomllib
from collections import Counter
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import claim_reach  # noqa: E402
import needs_sign  # noqa: E402

HOME, PROOFS = "coral/core/spec/", "coral/core/theorems/"
PACKAGE = {"name", "version", "edition", "publish", "description", "metadata"}
INHERITED = {"license", "repository", "homepage", "keywords", "categories"}
TABLES = {"package", "lib", "dependencies", "features", "lints"}
MAY_LIE = re.compile(r"src/(?!main\.rs|bin/).*\.rs|premises/([^/]+\.toml|README\.md)|Cargo\.toml|README\.md")
KINDS = ("edge", "proof", "runs", "unread", "elsewhere", "build", "beside", "not read")
SHOWN = 20
# Each is looked for anywhere in a file whose comments and strings are blanked. What stands before a `fn`, back to the end of what precedes it, says its mode.
FN = re.compile(r"(?P<head>[^;{}\]]*)\bfn\s+(?P<name>\$?\w+)")
POINTER = re.compile(r"\bfn\s*\(")
STATIC = re.compile(r"(?<!')\bstatic\s+(?:mut\s+)?(?P<name>\w+)\s*:")
MODE = re.compile(r"\b(?:spec|proof|axiom)\b")
DATA = re.compile(r"\b(?:struct|enum|union|type|const)\s+(?!(?:fn|unsafe|extern|async)\b)(?P<name>[A-Za-z_]\w*)")
USE = re.compile(r"\bpub(?P<to>\s*\([^)]*\))?\s+use\b(?P<path>[^;]+);")
CONDITIONS = {"verus_keep_ghost", "not(verus_keep_ghost)"}
CONDITION = re.compile(r"\b(?:cfg(?:_attr)?\s*(?P<open>\()|cfg\w*\s*!)")
GUARD = re.compile(r'#\[cfg\(not\(coral_mutant_check\)\)\]\s*#\[cfg\(all\(feature = "mutant", not\(verus_keep_ghost\)\)\)\]\s*::core::compile_error!')


class Finding(NamedTuple):
    kind: str
    item: str
    at: str  # file:line from the repository root
    why: str


class Claim(NamedTuple):
    tree: claim_reach.Tree
    read: set[str]  # every definition that the claim reads
    faults: list[str]  # why it was not read whole
    roots: dict[str, list[str]]  # claim_roots.toml
    starts: set[str]  # where the walk begins: its roots, and those that are found


def files_at(git_dir: Path, rev: str) -> tuple[dict[str, str], list[str]]:
    """The files of HOME at `rev`: ({path: text}, each that is no plain file: a link, a program, another repository)."""
    rows = [row.split("\t", 1) for row in needs_sign.trust_sign.git_bytes(git_dir, "ls-tree", "-r", "-z", "--full-tree", rev, "--", HOME).decode().split("\0") if row]
    odd = [path for meta, path in rows if meta.split()[0] != "100644"]
    rows = [(meta, path) for meta, path in rows if meta.split()[1] == "blob"]
    raw = subprocess.run(["git", "-C", str(git_dir), "cat-file", "--batch"], input="".join(f"{meta.split()[2]}\n" for meta, _ in rows).encode(), capture_output=True, check=True).stdout
    out, at = {}, 0
    for _, path in rows:
        eol = raw.index(b"\n", at)
        end = eol + 1 + int(raw[at:eol].split()[2])
        out[path], at = raw[eol + 1:end].decode(), end + 1
    return out, odd


def license_at(git_dir: Path, rev: str) -> str | None:
    """The text of coral/LICENSE at `rev`. None: there is none."""
    got = subprocess.run(["git", "-C", str(git_dir), "cat-file", "blob", f"{rev}:coral/LICENSE"], capture_output=True)
    return None if got.returncode else got.stdout.decode()


def read_by_the_claim(git_dir: Path, rev: str) -> Claim:
    """What the claim reads at `rev`. The walk is that of needs_sign.measure."""
    roots = needs_sign.roots_at(git_dir, rev)
    tree = claim_reach.Tree(git_dir, rev)
    faults = [] if roots else [f"{needs_sign.ROOTS_FILE} is not there or is empty"]
    faults += [f"premise row {path}: no TOML, or without the names it is about" for path, text in tree.rows.items() if not needs_sign.row_of(text)]
    tree.rows = {path: text for path, text in tree.rows.items() if needs_sign.row_of(text)}
    tree.outside = set(roots.get("outside", []))
    faults += [f"root {x} of {needs_sign.ROOTS_FILE} is defined nowhere" for k in ("premises", "conclusions", "contracts") for x in roots.get(k, [])
              if not (tree.add_contract(x) if k == "contracts" else x in tree.defs)]
    faults += [f"`ends` names {x}, which is no root of `contracts`" for x in roots.get("ends", []) if x not in roots.get("contracts", [])]
    rows = tree.row_premises()
    faults += [f"premise row {row}: its predicate is defined nowhere" for row, keys in rows.items() if not keys]
    contracts = [*roots.get("contracts", []), *tree.shown(), *{k for x in roots.get("ends", []) if x in tree.defs for k in tree.above(x)}]
    for key in contracts:
        tree.add_contract(key)
    opened = [key for key in tree.open_statements(contracts) if tree.add_contract(key)]
    starts = {*roots.get("premises", []), *roots.get("conclusions", []), *contracts, *tree.axioms, *opened, *(k for keys in rows.values() for k in keys)}
    if not starts & tree.defs.keys():
        faults.append(f"{needs_sign.ROOTS_FILE} has no root that is defined: the claim reads nothing")
    read = tree.reach(sorted(starts & tree.defs.keys()))
    faults += dict.fromkeys(tree.unread)
    faults += [f"`{name}`, read by {min(by)}, is defined nowhere" for name, by in sorted(tree.unknown.items())]
    return Claim(tree, read, faults, roots, starts)


def elsewhere(claim: Claim) -> list[Finding]:
    """What the claim reads in std/kernels/manifest or a crate of core/ or support/, or in runtime/submission, where an edit of it asks nobody, or that is for proofs alone."""
    tree, signed = claim.tree, (*claim.roots.get("sign", []), *claim.roots.get("coming", []))
    above = {tree.crates.get(HOME[:-1])}
    while more := {name for name, needs in tree.needs.items() if needs & above} - above:
        above |= more
    out = []
    for key in sorted(claim.read - claim.starts):
        file = tree.file[key]
        if file.startswith(PROOFS) or file.startswith(("coral/core/", "coral/graph/ir/", "coral/plan/ir/", "coral/support/", "coral/std/kernels/manifest/", "coral/runtime/submission/")) and not file.startswith((HOME, *signed)) and tree.crates.get(file.split("/src/")[0]) in above:
            text = next(text for path, text in tree.text.values() if path == file)
            at = re.search(rf"\b(?:fn|struct|enum|type|const)\s+{re.escape(key.rsplit('::', 1)[-1])}\b", claim_reach.blank(text))
            out.append(Finding("elsewhere", key, f"{file}:{text.count(chr(10), 0, at.start()) + 1 if at else 1}", "the claim reads it; its place is core/spec"))
    return out


def edges(manifest: str) -> list[tuple[str, str]]:
    """(what, why it may not stand) for each entry of a manifest that is not one of a library of `vstd` alone."""
    m = tomllib.loads(manifest)
    given = m.get("dependencies", {})
    out = [(name, "stands in `dependencies`; the crate needs the workspace's `vstd` alone") for name, how in given.items() if (name, how) != ("vstd", {"workspace": True})]
    out += [(name, "is no table that the crate's manifest may have") for name in m.keys() - TABLES]
    out += [(f"package.{key}", "is no key that the crate's manifest may have") for key in m.get("package", {}).keys() - PACKAGE - INHERITED]
    out += [(f"package.{key}", "is not the workspace's (`workspace = true`)") for key in sorted(INHERITED & m.get("package", {}).keys()) if m["package"][key] != {"workspace": True}]
    lib = {"path": "src/lib.rs", **m.get("lib", {})}
    return out + [(f"lib.{key}", "the library is src/lib.rs, of the usual kind") for key, value in lib.items() if key != "name" and (key, value) != ("path", "src/lib.rs")]


def conditions(plain: str, bare: str) -> list[tuple[int, str]]:
    """(offset, text) of each condition of the build: what a `cfg(..)` or `cfg_attr(..)` in an attribute asks, and the word of a `cfg!(..)` or the like. `bare` is the
    file with its comments and strings blanked, `plain` with its comments alone."""
    def end(at: int, opened: str, closed: str, stop: str = "") -> int:
        depth = 0
        for i in range(at, len(bare)):
            depth += (bare[i] in opened) - (bare[i] in closed)
            if depth < 0 or not depth and bare[i] in stop:
                return i
        return len(bare)

    spans = [(m.start(), end(m.end(), "[", "]")) for m in re.finditer(r"#\s*!?\s*\[", bare)]
    return [(m.start(), re.sub(r"\s", "", plain[m.end():end(m.end(), "(", ")", ",")] if m["open"] else m[0])) for m in CONDITION.finditer(bare)
            if not m["open"] or any(a < m.start() < b for a, b in spans)]


def own_name(tree: claim_reach.Tree, mine: set[str], to: tuple[str, ...], at: tuple[str, ...]) -> bool:
    """Whether `to`, in a `pub use` of the module `at`, is a definition, a variant or a module of the crate. What the reader cannot follow is not."""
    full = tree._full(to, at)
    return tree._here(to, at) in mine or full[0] == at[0] and full in tree.names or len(to) > 1 and to[-1] in tree.enums.get(tree._here(to[:-1], at), ())


def judge(git_dir: Path, rev: str) -> tuple[list[Finding], str]:
    """(every finding at `rev`, the counts)."""
    files, odd = files_at(git_dir, rev)
    tree, read, faults, roots, _ = claim = read_by_the_claim(git_dir, rev)
    mine = {key for key in tree.defs if tree.file[key].startswith(HOME)}
    beside, named = set(roots.get("beside", [])), set()
    last = lambda key: key.rsplit("::", 1)[-1]  # noqa: E731
    known = Counter((tree.file[key], last(key)) for key in mine for _ in tree.reads[key])

    out = [Finding("not read", "", "", why) for why in faults]
    if not mine:
        out.append(Finding("not read", "", HOME, "no definition was found in it"))
    if HOME + "Cargo.toml" not in files:
        out.append(Finding("not read", "", HOME, "it has no manifest"))
    out += [Finding("edge", what, HOME + "Cargo.toml", why) for what, why in edges(files.get(HOME + "Cargo.toml", ""))]
    out += [Finding("beside", path, path, "is no plain file") for path in odd]
    where: dict[tuple[str, str], str] = {}  # (file, name): the line of the item
    for path, text in files.items():
        inside = MAY_LIE.fullmatch(path.removeprefix(HOME))
        if path == HOME + "LICENSE" and text == license_at(git_dir, rev):
            continue
        if not inside:
            out.append(Finding("beside", path, path, "lies beside the crate's words"))
        if not inside or not path.endswith(".rs"):
            continue
        plain, mod = claim_reach.blank(text), "::".join(tree._module(path))
        if path == HOME + "src/lib.rs":
            plain = GUARD.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), plain, count=1)
        bare = claim_reach.STRING.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), plain)
        close = claim_reach.braces(bare)

        def add(kind: str, item: str, at: int, why: str) -> None:
            out.append(Finding(kind, item, f"{path}:{bare.count(chr(10), 0, at) + 1}", why))  # noqa: B023  (called in this turn of the loop alone)

        items = [(m["name"], m.start("name")) for m in DATA.finditer(bare)]
        for m in FN.finditer(bare):
            mode, full, at = MODE.search(re.sub(r"\([^()]*\)", "", m["head"])), f"{mod}::{m['name']}", m.start("name")
            if mode and mode[0] == "spec":
                items.append((m["name"], at))
            elif mode and mode[0] == "proof" and " ".join(m["head"].split()) == "pub proof" and full in beside - named and all(re.search(r"\bverus!\s*\Z", bare[:a]) for a, b in close.items() if a < at < b):
                named.add(full)
            else:
                add("proof" if mode else "runs", full, at, f"{mode[0]} fn" if mode else "a fn that runs")
        for m in POINTER.finditer(bare):
            add("runs", f"{mod}::fn", m.start(), "a pointer to a fn that runs")
        for m in STATIC.finditer(bare):
            add("beside", f"{mod}::{m['name']}", m.start(), "a static: no definition of the claim is one")
        met = Counter()
        for name, at in sorted(items, key=lambda x: x[1]):
            met[name] += 1
            where.setdefault((path, name), f"{path}:{bare.count(chr(10), 0, at) + 1}")
            if met[name] > known[path, name]:
                add("unread", f"{mod}::{name}", at, "the reader of the claim does not know it")
        for at, text in conditions(plain, bare):
            if text not in CONDITIONS:
                add("build", text, at, "no condition that a definition of the claim may have")
        for m in USE.finditer(bare):
            inner = [x[1] for a, b in sorted(close.items()) if a < m.start() < b and (x := re.search(r"\bmod\s+(\w+)\s*\Z", bare[:a]))]
            names, globs = claim_reach.use_paths([m["path"]], twice := [])
            if m["to"] or twice:
                add("beside", " ".join(m[0].split()), m.start(), "one name for two things" if twice else "a `pub use` for a part of the crate, which can give out what a module imports")
                continue
            for to in (*names.values(), *globs):
                if not own_name(tree, mine, to, (*tree._module(path), *inner)):
                    add("beside", "::".join(to), m.start(), "a second name for what another crate defines, or one that cannot be followed")
    out += [Finding("not read", key, needs_sign.ROOTS_FILE, "`beside` lists it and it is no proof fn there") for key in sorted(beside - named)]
    out += [Finding("unread", key, where.get((tree.file[key], last(key)), tree.file[key]), "the claim does not read it") for key in sorted(mine - read)]
    out += elsewhere(claim)
    n = Counter(f.kind for f in out)
    return out, (f"claim-home: {len(mine)} definitions in {sum(p.endswith('.rs') for p in files)} files, {len(mine & read)} read by the claim; "
                 + ", ".join(f"{k} {n[k]}" for k in KINDS))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rev", default="HEAD")
    ap.add_argument("--git-dir", type=Path)
    a = ap.parse_args(argv)
    git_dir = a.git_dir or Path(subprocess.run(["git", "rev-parse", "--absolute-git-dir"], capture_output=True, text=True, check=True).stdout.strip())
    found, counts = judge(git_dir, a.rev)
    print(counts)
    for kind in KINDS:
        some = [f for f in found if f.kind == kind]
        for f in some[:SHOWN]:
            print(f"error[claim-home/{kind}]: {f.at}: {f.item} {f.why}".replace(": : ", ": "))
        if len(some) > SHOWN:
            print(f"error[claim-home/{kind}]: and {len(some) - SHOWN} more")
    return 1 if found else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # noqa: BLE001  (a crash is a tool error, never a pass)
        print(f"claim-home: tool error: {type(e).__name__}: {e}")
        sys.exit(2)
