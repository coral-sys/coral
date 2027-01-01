#!/usr/bin/env python3
"""A move gains no right and loses no guard: tools/lint.sh's gate rights.

A rule says by path what it reads (`include = ["std/**"]`), and a layer says what its crates may use. When a pull request moves a file or a crate to a
folder that a rule does not name, the rule passes and nobody is told that it reads the file no more; and a crate that joins another layer may use what
that one may. So with a base, two things are red, each by its name. Nothing in a pull request's body lifts them: the list follows the file, or the right
comes in a change of its own.

1. A guard lost. Each file that the change moves, renames, splits or copies is judged at both places: a list below that reads the old path at the base must
   read the new one at the head, by the head's own lists; and a list that spares files (SPARES) spares it no more than before.
     <rule id>            a rule of config/lint-rules/: what its `include` and `exclude` leave
     <rule id>.<key>      any other list of paths of that rule, with the `count` of an entry
     <file>.toml:<key>    a list of paths in verus-lint.toml, strata.toml or tools/, or paths that are keys there: of each test
                          in config/consumers those that start it. Of a table with `dir`: that folder without its `exclude_dirs`
     <file>.py:<name>     in tools/ and ci/, the constant `name`: each tuple, list or set of paths by itself, a path, or a regular expression over paths; an
                          entry of a dictionary as `name[key]`. A pair of such lists is what is read and what is left out of it
   A part of a file, a copy, and a file with more than one line of ten changed count for the lists of trust alone (STRICT); the other lists are asked about
   files that moved whole.
   Code that goes from a crate's `src/` into its own `tests/` leaves the server and loses no guard (`left_for_tests`); it may gain no right.
   So does code that goes to a crate under tools/ or tests/ which no server can build in (`left_the_server`): the lists say what a server runs. But the lists of
   TRUST read on: what is trusted there, or asks for a sign, follows the file, or its row goes out by name, which the Core lead signs: each of these lists stands
   in a file whose edit asks for that sign. A regular expression has no rows and follows. The gate prints each such file.
   A test file (verus-lint.toml, `test_files`) is judged by the rules with `tests = true` alone. NOT_READERS holds the lists that read no file; a name
   that the base has not there does not count, so no change takes a list out of its own way.
   A file that goes from core/theorems into core/spec becomes words of the release claim, and is judged there as they are (`into_the_claim`): by core/spec's own rules, and its edits ask the
   Core lead's sign. So a rule that leaves core/spec out by its own words, at the base and at the head, loses nothing: its `include` names core/theorems alone, or its `exclude` names core/spec. This
   holds where tools/claim_home.py has nothing to say of the file, so the claim reads each definition in it and no proof came along, and where the code is the same word for word. Each other list is asked as ever.
2. A right gained. Each crate whose folder changes, and each new crate made of moved files (half of its Rust files or more), may use nothing that it, or the crates its files come from,
   might not use at the base: by its layer in config/layers/, every crate of the layers in `may_depend_on`, the outside crates of `external_allow`, and
   what `external_deny`, `deny`, `deny_normal` and `external_build` kept from it.

`moves` is the one reader of what moved.

Not seen: for a lint, what went to another place in part; for a list of trust, a file whose text changed by more than half as it moved, or a copy by more than a quarter while its source stayed as it was; code that goes to a
file which was there before; the move of a file that is no
Rust file and no manifest; a list that a program builds while it runs, or that a fn holds in another form than `startswith` or a regular expression, which are read as `<file>.py:<fn>()`; a path in a workflow, a shell script or a Rust file; a
Python list that spares files and now spares the new one; a list that is narrowed while nothing moves; a crate's root that is a copy
by nothing but the lines with which every root begins; a file of `tests/` that a macro, a build script or a symbolic link brings into the server; a file that joins a crate which was there
before and may use more, or a new crate of which less than half its Rust files moved there; a table of strata.toml that names a crate by its name; for code that
left the server, a path that is put together while a build script runs, from pieces none of which says tools/ or tests/, and a server that comes to use such a crate later
(config/layers/ refuses that edge, and the rule cross-crate-paths the path).

Usage: move_rights.py --workspace WS [--base REV]
Exit status: 0 nothing gained or lost, 1 refused, 2 a tool error.
"""

from __future__ import annotations

import argparse
import ast
import functools
import os
import posixpath
import re
import subprocess
import sys
import tempfile
import tomllib
from collections import Counter, defaultdict
from collections.abc import Iterator
from fnmatch import fnmatchcase
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cap_delta  # noqa: E402
import claim_home  # noqa: E402
import claim_reach  # noqa: E402
from hygiene import _glob_regex  # noqa: E402

Move = tuple[str, str]  # (old path, new path), from coral/ on; a path outside of it as `../ci/x.py`
Lists = dict[str, list["Paths"]]  # by the name that the gate prints
TESTS = "verus-lint.toml:ast.test_files"  # the list that says which files are tests
OWN = "coral/tools/move_rights.py"
READ_BY = ("coral/verus-lint.toml", "coral/strata.toml", "coral/config", "coral/tools", "ci")
LISTS_IN = ("coral/config/layers", "coral/config/lint-rules")  # the folders of READ_BY that moved there; the planted faults beside them hold no list of paths
RUST = ".rs"  # what verus-lint reads
CODE = (RUST, "/Cargo.toml")  # the files whose move is judged
# Keys of lists that give a file a right. By the key alone, whatever the rule: call no list of watched files so.
SPARES = {"exclude", "allow", "home", "uncounted", "accept", "test_files", "exclude_dirs", "revealed_in", "symbols", "test_callers"}
# Lists that read no file. strata.toml's zones: each crate is in one, and cargo-strata judges a crate that joined another by that one's place in the
# order. hygiene.py's copies of what strata.toml, config/layers/ and config/lint-rules/ say: it compares them, so they follow or are red. Who is told of a finding,
# how long a probe takes, what other libraries are called, where a file may stand that is in no crate (`files` of strata.toml: cargo-strata refuses a crate's folder there, so no such entry can follow a file into a crate),
# the words with which needs_sign.py says why a file of LOCK_PATHS asks.
NOT_READERS = {"strata.toml:group", "strata.toml:files", "tools/hygiene.py:STRUCTURAL_RULES", "tools/hygiene.py:ZONE_CARVE_OUTS", "tools/hygiene.py:KIND_BORDER",
               "tools/hygiene.py:FACADE_HOME",  # what lies in std/ in no crate: no file of a crate, wherever a crate goes
               "tools/lint_baseline.py:BL_OWNERS", "ci/mutants_verdict.py:OWNERS",
               "ci/vacuity_verdict.py:BASELINE_S", "tools/claim_reach.py:EXTERNAL", "tools/needs_sign.py:INPUTS"}
# The first folders of a crate. A list that names another one is not read as a list of paths, so a move from or to a crate elsewhere is an error (`known_folders`). The second
# ones are common words too: a text counts as a path with a `/` behind them, and a regular expression with one, or with `coral/` before.
TOPS, WORDS = ("core", "std", "engines", "cli", "tests", "tools"), ("support", "graph", "plan", "runtime", "server")
PATH = re.compile(rf"(?:coral/)?(?:{'|'.join(TOPS + WORDS)}|[*]{{1,2}})/[^\s:]*\Z|(?:core|std|engines|cli)\Z")
OF_PATHS = re.compile(rf"(?:{'|'.join(TOPS)})\b|\b(?:{'|'.join(WORDS)})/|coral/\(+(?:\?:)?(?:{'|'.join(WORDS)})\b")  # what a regular expression over paths names
IN_FN = re.compile(rf"(?:coral/)?(?:(?:{'|'.join(TOPS[:4] + WORDS)})[|)(]*/|tests/\(?\w)")  # what a fn asks of the code that ships, or of one crate of tests/; what one asks of tests/ or tools/ alone tells a test from code
MATCHERS = {"compile", "search", "match", "fullmatch", "sub", "findall", "finditer"}
SHOWN = 3
# The lists that say what is trusted, whom a change asks, what the stop list leaves out and which crate may reach which: a part of a file and a copy count there
# too. For every other list, a lint's or a suite's, only a file that moved whole (`in_part`), since a finding holds the change and nothing lifts it.
STRICT = re.compile(r"tcb-inventory\Z|strata\.toml:|tools/(?:claim_roots\.toml|needs_sign\.py|stop_list\.py):")

# Of these, what is asked of code that left the server too. The stop list is not: it says which forms a server's code may not have.
TRUST = re.compile(r"tcb-inventory\Z|strata\.toml:|tools/(?:claim_roots\.toml|needs_sign\.py):")
NO_SERVER = ("tools/", "tests/")  # the folders whose crates no server is made of; each other crate counts as a server's
BRINGS = re.compile(r"\b(?:mod|include\w*|macro_rules|path)\b|\.rs\b")  # a word that may let one Rust file bring in another


class Paths:
    """One list: globs and folders, or one regular expression. One that `spares` files says how `much`: the count of an `allow` entry. In
    one `of_crates` an item is the folder of one crate: `support/sha256` is not std/drivers/hip. In a `loose` one, as affected.py reads config/consumers, the `*` of
    a glob crosses folders."""

    def __init__(self, items: list[str], spares: bool = False, regex: bool = False, much: int = 1, of_crates: bool = False, loose: bool = False):
        self.items, self.spares, self.regex, self.much, self.of_crates, self.loose = frozenset(items), spares, regex, much, of_crates, loose

    def names(self, path: str) -> bool:
        if self.of_crates:
            return crate_of(path) in self.items
        if self.loose:
            return any(fnmatchcase(f"coral/{path}", x) for x in self.items)
        return any(re.search(x, f"coral/{path}") or re.search(x, path) if self.regex else covers(x, path, folders=True) for x in self.items)


class Rule(Paths):
    """What `include` and `exclude` of a rule leave of the files that end with `of`, and of the test files where it says `tests = true`. With `folders`, both
    name folders: a pair of a Python tool, or `dir` and `exclude_dirs` of a table of strata.toml, which judges crates."""

    def __init__(self, include: list[str] | None, exclude: list[str], folders: bool = False, tests: bool = False, of: str = RUST):
        super().__init__([f"+{x}" for x in include or ["**"]] + [f"-{x}" for x in exclude])
        self.include, self.exclude, self.folders, self.tests, self.of = include, exclude, folders, tests, of

    def names(self, path: str) -> bool:
        def any_of(patterns: list[str]) -> bool:
            return any(covers(x, path, self.folders) for x in patterns)
        return path.endswith(self.of) and (self.include is None or any_of(self.include)) and not any_of(self.exclude)


def in_tree(path: str) -> str:
    """The path of a Move from the repository's root on."""
    return path[3:] if path.startswith("../") else f"coral/{path}"


def crate_of(path: str) -> str:
    """The folder of the crate that holds the file `path`."""
    return re.split(r"/(?:src|tests|benches|examples)/|/(?:Cargo\.toml|build\.rs)\Z", path)[0]


@functools.lru_cache(maxsize=None)
def glob(pattern: str) -> re.Pattern:
    return re.compile(_glob_regex(pattern) + r"\Z")


def covers(pattern: str, path: str, folders: bool = False) -> bool:
    """Whether `pattern`, a glob, a file or a folder (`std/ops`, `std/ops/`), takes in `path`. `a/receipts` names a/receipts.rs too. With `folders`, a
    glob names a folder with all in it, as cargo-strata reads `std/*`; to verus-lint `std/*` is the files right in std."""
    pattern = pattern.removeprefix("coral/")
    if re.search(r"[*?{\[]", pattern):
        return glob(pattern).match(path) is not None or folders and glob(f"{pattern.rstrip('/')}/**").match(path) is not None
    return path == pattern or path.startswith(pattern) and (pattern.endswith("/") or path[len(pattern)] in "/.")


def git(ws: Path, *args: str, env: dict[str, str] | None = None, stdin: str | None = None) -> bytes:
    p = subprocess.run(["git", "-C", str(ws), *args], input=None if stdin is None else stdin.encode(), capture_output=True, env=env)
    if p.returncode != 0:
        raise RuntimeError(f"git {args[0]} failed: {p.stderr.decode(errors='replace').strip()}")
    return p.stdout


def blobs(ws: Path, ids: list[str], env: dict[str, str] | None = None) -> dict[str, str]:
    """{id: text} of git's blobs."""
    raw, at, out = git(ws, "cat-file", "--batch", env=env, stdin="".join(f"{b}\n" for b in ids)), 0, {}
    for b in ids:
        eol = raw.index(b"\n", at)
        end = eol + 1 + int(raw[at:eol].split()[2])
        out[b], at = raw[eol + 1:end].decode(errors="replace"), end + 1
    return out


ROOTS = ("/src/lib.rs", "/src/main.rs")


BEGINS = re.compile(r"""//[^\n]*|/\*.*?\*/|b?r(\#*)".*?"\1|b?"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])'|(?P<cut>\#!?\[|(?:(?:::)?(?:core|std)::)?\bcompile_error!\s*[(\[{])|(?P<open>[(\[{])|(?P<close>[)\]}])""", re.S)


def without_beginnings(text: str) -> str:
    """A Rust text without its attributes and its `compile_error!` calls, each whole, on however many lines rustfmt lays it: from its first sign to the bracket
    that closes it. Brackets in a string, a character or a comment close nothing."""
    out, at, deep, start = [], 0, 0, 0
    for m in BEGINS.finditer(text):
        if not deep and m["cut"]:
            deep, start = 1, m.start()
        elif deep and (m["cut"] or m["open"]):
            deep += 1
        elif deep and m["close"]:
            deep -= 1
            if not deep:
                out.append(text[at:start])
                at = m.end()
    return "".join(out) + text[start if deep else at:]


def own_lines(text: str, roots: bool) -> Counter:
    """The lines of a Rust file that can say where it comes from: with a word in them. Between two crates' `roots` not their comments, attributes and the guard of
    the planted controls, with which every crate begins: two short roots are alike by these alone. What leaves a root for a file that is none keeps them."""
    lines = [x.strip() for x in (without_beginnings(text) if roots else text).splitlines()]
    if roots:
        lines = [x for x in lines if not x.startswith("//")]
    return Counter(x for x in lines if len(re.findall(r"\w", x)) > 2)


def parts(ws: Path, base: str, head: str, env: dict[str, str] | None = None) -> list[Move]:
    """(old, new) for each new Rust file whose lines stand, more than half of them, among those that one file lost: git compares two files by size
    first, and never calls a small part of a large file a copy."""
    rows = git(ws, "diff-tree", "-r", "-z", "--no-renames", base, head, "--", "*.rs", env=env).decode().split("\0")
    came, went, ids = {}, {}, set()
    for meta, path in zip(rows[::2], rows[1::2]):
        _, _, was, now, status = meta.split()
        if status in "AMD":
            (came if status == "A" else went)[path] = (was, now)
            ids |= {was, now}
    if not came or not went:
        return []
    zero = "0" * 40
    read = blobs(ws, sorted(ids - {zero}), env) | {zero: ""}
    lost_at: dict[bool, dict[str, list[tuple[str, int]]]] = {True: defaultdict(list), False: defaultdict(list)}  # line: the files that lost it, and how often, for a new root and for another file
    for path, (was, now) in went.items():
        for root, at in lost_at.items():
            for line, n in (own_lines(read[was], root and path.endswith(ROOTS)) - own_lines(read[now], root and path.endswith(ROOTS))).items():
                at[line].append((path, n))
    out = []
    for path, (_, now) in came.items():
        shared: Counter = Counter()
        lines = own_lines(read[now], path.endswith(ROOTS))
        for line, n in lines.items():
            for source, m in lost_at[path.endswith(ROOTS)].get(line, ()):
                shared[source] += min(n, m)
        if shared and (best := shared.most_common(1)[0])[1] * 2 > lines.total():
            out.append((best[0], path))
    return out


def moves(ws: Path, base: str, head: str, env: dict[str, str] | None = None) -> list[Move]:
    """Each file that is at `head` under another path than at `base`, by git's own detection: a renamed one; a new one that was a part of a file which the
    change edits too (a split, `parts`); and a copy of a file that stays as it was, the first half of a move in two steps. A new manifest that is like another
    crate's is no part of it."""
    own = lambda path: path.removeprefix("coral/") if path.startswith("coral/") else f"../{path}"  # noqa: E731
    found, roots = [], []
    for how in (["-M", "-C"], ["-M", "-C75%", "--find-copies-harder", "--diff-filter=C"]):
        out = git(ws, "diff-tree", "-r", "-z", "-l0", "--diff-filter=RC", *how, "--name-status", base, head, *(["--", "*.rs"] if len(how) > 2 else []), env=env).decode().split("\0")
        for i in range(0, len(out) - 2, 3):
            if out[i][0] == "R" or out[i + 2].endswith(RUST):
                found.append((out[i + 1], out[i + 2]))
                roots += [found[-1]] * (out[i][0] == "C" and out[i + 1].endswith(ROOTS) and out[i + 2].endswith(ROOTS))
    text = blobs(ws, sorted({at for old, new in roots for at in (f"{base}:{old}", f"{head}:{new}")}), env)
    alike = set()   # copies that are none; each is judged by itself, for git may name such a root first and the true source second
    for old, new in roots:
        lines = own_lines(text[f"{head}:{new}"], True)
        if 2 * (lines & own_lines(text[f"{base}:{old}"], True)).total() <= lines.total():
            alike.add((old, new))
    came: dict[str, str] = {}
    for old, new in found:
        if (old, new) not in alike:
            came.setdefault(own(new), own(old))
    for old, new in parts(ws, base, head, env):
        came.setdefault(own(new), own(old))
    return [(old, new) for new, old in came.items()]


def texts(ws: Path, rev: str, under: tuple[str, ...] = READ_BY, names: str = r"(?!coral/config/planted-faults/).*\.toml|(coral/tools|ci)/(?!test_)[^/]+\.py", env: dict[str, str] | None = None) -> dict[str, str]:
    """The files `under` some folders whose path is one of `names`, at `rev`: without more, those that hold the lists. A file that `rev` has at the earlier place of a folder
    that moved goes by its place of today, or the lists of a commit from before the move would be read by nobody, and nothing would be lost."""
    rows = [r.split("\t", 1) for r in git(ws, "ls-tree", "-r", "-z", "--full-tree", rev, "--", *under, *(was for now, was in claim_reach.MOVED_FOLDERS.items() if now in LISTS_IN and under == READ_BY), env=env).decode().split("\0") if r]
    want = [(path, meta.split()[2]) for meta, path in rows if meta.startswith("100") and re.fullmatch(names, path)]
    if under == READ_BY:
        for folder in LISTS_IN:
            claim_reach.home(folder, [path for path, _ in want])  # refuses one that is moved by half
    read = blobs(ws, [b for _, b in want], env)
    return {claim_reach.as_today(path): read[b] for path, b in want}


def toml_lists(name: str, table: object, rule: bool, key: str = "", much: int = 1) -> Iterator[tuple[str, Paths]]:
    """(name, list) of each list of paths under `table`, a table of a TOML file. Of a `rule`, `include` and `exclude` are one. `much`: the
    `count` of the table that holds it."""
    if isinstance(table, dict):
        if rule and not key:  # one without either reads every file
            yield name, Rule(table.get("include"), table.get("exclude", []), tests=table.get("tests") is True)
        starts = defaultdict(list)  # paths as keys: config/consumers says so which tests a changed file runs. Each test: all paths that start it
        for k, v in table.items():
            for test in (v if isinstance(v, list) else [""]) if PATH.match(k) else ():
                starts[f"[{test}]" if isinstance(test, str) and test else ""].append(k)
        for test, paths in starts.items():
            yield f"{name}:{key}{test}", Paths(paths, loose=True)
        if not rule and isinstance(table.get("dir"), str):
            yield f"{name}:{key}", Rule([table["dir"]], table.get("exclude_dirs", []), folders=True, of="/Cargo.toml")
        for k, v in table.items():
            if not (rule and not key and k in ("include", "exclude") or not rule and "dir" in table and k in ("dir", "exclude_dirs")):
                yield from toml_lists(name, v, rule, key if PATH.match(k) else f"{key}.{k}" if key else k, table["count"] if isinstance(table.get("count"), int) else 1)
    elif isinstance(table, list) and any(isinstance(x, dict) for x in table):
        for x in table:  # each table by what names it, else all under one name
            own = next((str(x[k]) for k in ("name", "id", "item", "function") if k in x), "") if isinstance(x, dict) else ""
            yield from toml_lists(name, x, rule, f"{key}[{own}]" if own and not PATH.match(own) else key)
    elif key.rpartition(".")[2] not in ("help", "reason"):
        items = [x for x in (table if isinstance(table, list) else [table]) if isinstance(x, str) and PATH.match(x)]
        if items:
            words = re.sub(r"\[[^]]*\]", "", key).split(".")
            yield f"{name}.{key}" if rule else f"{name}:{key}", Paths(items, spares=not SPARES.isdisjoint(words), much=much)


def python_lists(name: str, text: str) -> Iterator[tuple[str, Paths]]:
    """(name, list) of each list of paths, path and regular expression in the constants of a Python file."""
    constants = {t.id: top.value for top in ast.parse(text).body if isinstance(top, (ast.Assign, ast.AnnAssign)) and top.value is not None
                 for t in (top.targets if isinstance(top, ast.Assign) else [top.target]) if isinstance(t, ast.Name)}
    constants |= {x.target.id: x.value for top in [*constants.values()] for x in ast.walk(top) if isinstance(x, ast.NamedExpr)}  # named inside another: needs_sign.py's LOCK_PATHS
    tops: list[tuple[str, ast.AST]] = []
    for said, value in constants.items():
        if isinstance(value, ast.Dict) and all(isinstance(k, ast.Constant) for k in value.keys):  # each entry by itself, and the keys as one list
            tops += [(said, ast.Tuple(value.keys)), *((f"{said}[{k.value}]", v) for k, v in zip(value.keys, value.values))]
        else:
            tops.append((said, value))
    tops += [(top.name, top) for top in ast.parse(text).body if isinstance(top, ast.FunctionDef)]

    def strings(node: ast.AST) -> list[str] | None:
        """What a list of texts holds, or the constant that is one; None for anything else."""
        node = constants.get(node.id) if isinstance(node, ast.Name) else node
        items = [x.value for x in node.elts if isinstance(x, ast.Constant) and isinstance(x.value, str)] if isinstance(node, (ast.Tuple, ast.List, ast.Set)) else None
        return items if items is not None and len(items) == len(node.elts) else None
    for said, value in tops:
        pair = [strings(x) for x in value.elts] if isinstance(value, ast.Tuple) and len(value.elts) == 2 else []
        if None not in pair and pair and pair[0] and all(PATH.match(x) for x in pair[0] + pair[1]):
            yield f"{name}:{said}", Rule(pair[0], pair[1], folders=True)
            continue
        if isinstance(value, ast.FunctionDef):  # of a fn only what is asked of a path there: any other text may be a message or a path that it builds
            def begins(node: ast.AST) -> list[str]:
                """The folders of `x.startswith(..)`."""
                if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "startswith" and node.args):
                    return []
                x = node.args[0]
                return [y for y in strings(x) or ([x.value] if isinstance(x, ast.Constant) and isinstance(x.value, str) else []) if PATH.match(y) and IN_FN.match(y)]
            halves = set()  # `a and not b` is one list: what is read, and what is left out of it
            for node in ast.walk(value):
                if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
                    read = [x for x in node.values if begins(x)]
                    out = [x.operand for x in node.values if isinstance(x, ast.UnaryOp) and isinstance(x.op, ast.Not) and begins(x.operand)]
                    if read and out:
                        halves.update(map(id, read + out))
                        yield f"{name}:{said}()", Rule([y for x in read for y in begins(x)], [y for x in out for y in begins(x)], folders=True, of="")
            for node in ast.walk(value):
                if id(node) in halves:
                    continue
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.args:
                    x, how = node.args[0], node.func.attr
                    said_there = strings(x) or ([x.value] if isinstance(x, ast.Constant) and isinstance(x.value, str) else [])
                    if items := begins(node):
                        yield f"{name}:{said}()", Paths(items)
                    elif how in MATCHERS and isinstance(x, ast.Constant) and said_there and IN_FN.search(x.value):
                        yield f"{name}:{said}()", Paths(said_there, regex=True)
            continue
        taken = set()  # what a list or a call before it took
        for node in ast.walk(value):  # outer nodes first
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in MATCHERS and node.args and isinstance(
                    x := node.args[0], ast.Constant) and isinstance(x.value, str):
                taken.add(id(x))
                # With re.M it is read over a file's lines: needs_sign.py's pattern of in-image.sh has the word `pins`, no file.
                of_lines = any(isinstance(f, ast.Attribute) and f.attr in ("M", "MULTILINE") for a in [*node.args[1:], *(k.value for k in node.keywords)] for f in ast.walk(a))
                if OF_PATHS.search(x.value) and not of_lines:
                    yield f"{name}:{said}", Paths([x.value], regex=True)
            elif isinstance(node, (ast.Tuple, ast.List, ast.Set)):
                items = [x for x in node.elts if isinstance(x, ast.Constant) and isinstance(x.value, str) and PATH.match(x.value)]
                taken.update(map(id, items))
                if items:
                    yield f"{name}:{said}", Paths([x.value for x in items])
            elif isinstance(node, ast.Constant) and id(node) not in taken and isinstance(node.value, str) and PATH.match(node.value):
                yield f"{name}:{said}", Paths([node.value])


def left_out(base: dict[str, str]) -> set[str]:
    """NOT_READERS, but for what the base's own does not have."""
    for top in ast.parse(base.get(OWN, "")).body:
        if isinstance(top, ast.Assign) and getattr(top.targets[0], "id", "") == "NOT_READERS":
            return NOT_READERS & ast.literal_eval(top.value)
    return NOT_READERS


def known_folders(moved: list[Move], crates: list[dict[str, dict]]) -> None:
    """Refuses a move from or to a crate whose first folder PATH does not know: the lists that name it would be read by nobody."""
    ends = {crate_of(path) for move in moved for path, side in zip(move, crates) if crate_of(path) in side}
    if other := sorted(at for at in ends if at.split("/")[0] not in TOPS + WORDS):
        raise RuntimeError(f"no list that names {other[0].split('/')[0]}/ is read, and files move from or to {other[0]}: add the folder to TOPS or WORDS of {OWN}")


def lists(files: dict[str, str], out_of_it: set[str] = NOT_READERS) -> Lists:
    """Every list of paths in `files`, but for those `out_of_it`."""
    out: Lists = defaultdict(list)
    for path, text in files.items():
        short = path.removeprefix("coral/")
        if short.startswith(("config/layers/", "config/planted-faults/")):  # Layers reads the first
            continue
        if path.endswith(".py"):
            found = python_lists(short, text)
        elif short.startswith("config/lint-rules/"):
            rules = tomllib.loads(text).get("ast", {}).get("rules", {})
            found = [x for rule, table in rules.items() for x in toml_lists(rule, table, rule=True)]
            for name, paths in found:
                paths.of_crates = rules[re.split(r"[.:]", name, maxsplit=1)[0]].get("kind") == "crate_classes"  # `rule.key`, or `rule:key` with paths as its keys
        else:
            found = toml_lists(short, tomllib.loads(text), rule=False)
        for name, paths in found:
            if re.match(r"[^\[.]*\.[^\[.]*", f"{name}.")[0].rstrip(".") not in out_of_it:
                out[name].append(paths)
    return out


@functools.lru_cache(maxsize=None)
def leaves(x: str, left: frozenset[str]) -> bool:
    """Whether the item `x` of a list takes in one of the files that move: asked once for each, a move of a thousand files asked it a million times."""
    return any(covers(x, old, folders=True) for old in left)


def follows(was: Paths, new: str, left: frozenset[str], before: list[Paths], after: list[Paths]) -> bool:
    """Whether the list `was`, one of `before`, reads `new` at the head, where the lists of its name are `after`. The list may have been edited: it is the
    one with the most of its paths but those of moved files (`left`), of two such the one in its place; a single path or expression, one that the base has not."""
    if isinstance(was, Rule) or any(x.items == was.items and x.names(new) for x in after):
        return any(x.names(new) for x in after)
    others = set() if was.regex else {x for x in was.items if not leaves(x, left)}
    kin = [x for x in after if x.regex == was.regex]
    if len(before) == 1 or not others:
        return any(x.names(new) and (len(before) == 1 or x.items not in [y.items for y in before]) for x in kin)
    most = max((len(others & x.items) for x in kin), default=0)
    same = [x for x in kin if most and len(others & x.items) == most]
    at = after[before.index(was)] if before.index(was) < len(after) else None
    return at.names(new) if at in same else any(x.names(new) for x in same)


def without_tests(all_of: Lists) -> tuple[Lists, list[Paths]]:
    """(the lists that also judge a test file, which files are tests)."""
    return {name: kept for name, some in all_of.items() if (kept := [x for x in some if isinstance(x, Rule) and x.tests])}, all_of.get(TESTS, [])


def lost_by(moved: list[Move], base: Lists, head: Lists, stay: frozenset[str] = frozenset(), verified: frozenset[str] = frozenset(), part: frozenset[Move] = frozenset(),
            helpers: frozenset[Move] = frozenset(), gone: frozenset[Move] = frozenset()) -> dict[str, list[Move]]:
    """`_lost_by`, where a test file is judged by the rules for tests alone, at the place where it is one. So a file that becomes a test by its move is lost to
    every other rule. But not the tests that leave a file whose code stays (its path is one of `stay`) or goes to a file that is no test. Nor a class of
    crates whose file goes to a crate that Verus checks, one of `verified`: that is the class with no list. The
    moves of a `part` of a file count for the lists of STRICT alone. And the code that left the server for its own crate's tests, `helpers`, needs no guard: of
    it only a right gained is named. Of the code that is `gone` from every server the lists of TRUST are asked too."""
    tests0, is_test0 = without_tests(base)
    tests1, is_test1 = without_tests(head)
    out: dict[str, list[Move]] = defaultdict(list)
    kinds = {(old, new): (any(x.names(old) for x in is_test0), any(x.names(new) for x in is_test1)) for old, new in moved}
    code = stay | {old for (old, _), (_, now) in kinds.items() if not now}
    for was_test in (False, True):
        for now_test in (False, True):
            some = [move for move, kind in kinds.items() if kind == (was_test, now_test) and not (kind == (False, True) and move[0] in code)]
            # a rule that a shipped file leaves by becoming a test is one without `tests`
            for name, files in (_lost_by(some, tests0 if was_test else base, tests1 if now_test else head) if some else {}).items():
                out[name] += [move for move in files if move not in helpers and (move not in gone or TRUST.match(name) and not taken_out(name, move[0], base, head)) and (move not in part or STRICT.match(name)) and not (crate_of(move[1]) in verified and any(x.of_crates for x in base.get(name, [])))]
    for name, files in _gained_by(sorted(helpers | gone), base, {name: some for name, some in head.items() if name != TESTS}).items():
        # that its calls do not count as a server's (`test_callers`) is no right of code that left the server
        out[name] += [move for move in files if move not in out[name] and not (move in gone and name.endswith(".test_callers"))]
    return {name: files for name, files in out.items() if files}


def _lost_by(moved: list[Move], base: Lists, head: Lists) -> dict[str, list[Move]]:
    """{name of a list: the moved files that it read at the base and reads no more, or that it spares more than before}."""
    out: dict[str, list[Move]] = {}
    left = frozenset(old for old, _ in moved)
    for name, before in base.items():
        after = head.get(name, [])
        gone = [(old, new) for old, new in moved if any(not was.spares and was.names(old) and not follows(was, new, left, before, after) for was in before)]
        if gone:
            out[name] = gone
    return out | _gained_by(moved, base, head)


def _gained_by(moved: list[Move], base: Lists, head: Lists) -> dict[str, list[Move]]:
    """{name of a list: the moved files that it spares more than before}."""
    out: dict[str, list[Move]] = {}

    def room(side: list[Paths], path: str) -> int:
        return sum(x.much for x in side if x.spares and x.names(path))

    for name, after in head.items():
        rule = base.get(name.partition(".")[0], [])  # one that did not read the file at all, or is new, spares it nothing more by an entry
        came = [(old, new) for old, new in moved if room(after, new) > room(base.get(name, []), old) and (re.search(r"\.(?:toml|py):", name) or any(x.names(old) for x in rule))]
        if came:
            out[name] = came
    return out


class Layers:
    """The crates of one revision and what each may use, as cargo-strata places them: a crate is of the first layer that holds it, by its name where the
    layer lists `crates`, else by its folder."""

    def __init__(self, files: dict[str, str], crates: dict[str, str]):
        self.crates = crates  # {name of a crate: its folder}
        self.layers = [layer for path in ["coral/strata.toml", *sorted(x for x in files if x.startswith("coral/config/layers/"))] for layer in tomllib.loads(files.get(path, "")).get("layer", [])]
        self.of = {name: next((x for x in self.layers if self.holds(x, name, at)), None) for name, at in crates.items()}

    @staticmethod
    def holds(layer: dict, name: str, at: str) -> bool:
        if any(fnmatchcase(name, x) for x in layer.get("exclude", [])):
            return False
        if "crates" in layer:
            return any(fnmatchcase(name, x) for x in layer["crates"])
        return covers(layer.get("dir", "/"), at, folders=True) and not any(covers(x, at, folders=True) for x in layer.get("exclude_dirs", []))

    def name_of(self, crate: str) -> str:
        return (self.of.get(crate) or {}).get("name", "")

    def uses(self, crate: str) -> set[str]:
        """The crates of ours that `crate` may use."""
        may = (self.of.get(crate) or {}).get("may_depend_on", [])
        return {x for x in self.crates if self.name_of(x) in may}

    def at(self, path: str) -> str | None:
        """The crate that holds the file `path`: the nearest."""
        return max((name for name, folder in self.crates.items() if path.startswith(f"{folder}/")), key=lambda name: len(self.crates[name]), default=None)


def gained(moved: list[Move], base: Layers, head: Layers, there: set[str] = frozenset()) -> dict[str, list[str]]:
    """{crate: what it may use now and might not}, for each crate whose folder changed and each new one that is made of moved files: half of its Rust
    files at least, of all those `there`. A layer of ours is named
    when it holds a crate that is new to it; an outside crate by its name."""
    made_of = defaultdict(set)  # new crate: the crates that its files come from
    for old, new in moved:
        if (to := head.at(new)) and to not in base.crates and (by := base.at(old)):
            made_of[to].add(by)
    for crate in list(made_of):
        inside = f"{head.crates[crate]}/"
        if 2 * sum(new.startswith(inside) and new.endswith(RUST) for _, new in moved) < sum(x.startswith(f"coral/{inside}") and x.endswith(RUST) for x in there):
            del made_of[crate]
    out = {}
    for crate in head.crates:
        was = {crate} if crate in base.crates else made_of.get(crate, set())
        if not was or base.crates.get(crate) == head.crates[crate]:
            continue
        if head.of[crate] is None:
            if any(base.of[x] for x in was):
                out[crate] = ["anything, for no layer holds it any more"]
            continue
        might = {crate, *was}.union(*(base.uses(x) for x in was))
        might |= {new for new, by in made_of.items() if by <= might}  # a part of what it might use
        got = {f"layer {head.name_of(x)}" for x in head.uses(crate) - might}
        now, before = head.of[crate], [base.of[x] or {} for x in was]
        allowed = [x.get("external_allow") for x in before]
        if None not in allowed:  # else it might use any
            any_of = {x for some in allowed for x in some}
            got |= {f"outside crate {x}" for x in now.get("external_allow", ["*"]) if x not in any_of}
        for key in ("external_deny", "deny", "deny_normal"):
            kept = set.intersection(*(set(x.get(key, [])) for x in before))
            got |= {f"{x}, which `{key}` kept from it" for x in kept - set(now.get(key, []))}
        if all(x.get("external_build") for x in before) and not now.get("external_build"):
            got.add("any outside crate in its build script, which `external_build` kept from it")
        if got:
            out[crate] = sorted(got)
    return out


def in_part(ws: Path, base: str, head: str, moved: list[Move], stay: frozenset[str], env: dict[str, str] | None = None) -> frozenset[Move]:
    """The moves that took a file's place but in part: neither the same bytes, nor nine lines of ten equal with the old path gone."""
    ids = [dict(reversed(r.split("\t", 1)) for r in git(ws, "ls-tree", "-r", "-z", "--full-tree", rev, env=env).decode().split("\0") if r) for rev in (base, head)]
    pairs = {(old, new): [side[in_tree(x)].split()[2] for side, x in zip(ids, (old, new))] for old, new in moved}
    read = blobs(ws, sorted({b for pair in pairs.values() for b in pair}), env)

    def whole(old: str, was: str, now: str) -> bool:
        a, b = (Counter(x.strip() for x in read[k].splitlines() if x.strip()) for k in (was, now))
        return was == now or old not in stay and 10 * (a & b).total() >= 9 * max(a.total(), b.total())
    return frozenset(move for move, pair in pairs.items() if not whole(move[0], *pair))


def taken_out(name: str, old: str, base: Lists, head: Lists) -> bool:
    """Whether each row by which a list of this name read `old` is gone at the head."""
    def rows(side: Lists) -> set[str]:
        return {f"+{y.removeprefix('+')}" for x in side.get(name, []) if not x.regex for y in x.items if not y.startswith("-")}
    by = {x for x in rows(base) if covers(x[1:], old, folders=True)}
    return bool(by) and not by & rows(head) and not any(x.regex and x.names(old) for x in base[name])


def left_for_tests(ws: Path, head: str, moved: list[Move], crates: dict[str, dict], env: dict[str, str] | None = None) -> frozenset[Move]:
    """The moves from `src/` into `tests/` of the same crate, where the server builds nothing: none, for a crate whose `tests/` holds a file or folder that
    something else names, by a `#[path]`, an `include!` or as a target of a manifest. Such a file may bring in the others."""
    out = {(old, new) for old, new in moved if crate_of(old) == crate_of(new) in crates and old.startswith(f"{crate_of(old)}/src/") and new.startswith(f"{crate_of(new)}/tests/")}
    if not out:
        return frozenset()
    named = set()  # paths from coral/ on
    for path, text in texts(ws, head, ("coral",), r"coral/.*\.rs", env).items():
        path = path.removeprefix("coral/")
        crate = crate_of(path)
        if "tests" in text and not path.startswith(f"{crate}/tests/"):
            said = re.findall(r'\bpath\s*=\s*r?#*"([^"]*)"', text)
            for call in re.findall(r"\binclude(?:_str|_bytes)?!([^;]*)", text):  # each text of a concat!, and all of them as the one path that they make
                some = re.findall(r'"([^"]*)"', call)
                said += [*some, "".join(some), "".join(some[1:])]
            named |= {posixpath.normpath(f"{at}/{x.lstrip('/')}") for x in said for at in (posixpath.dirname(path), path.removesuffix(RUST), crate)}
    for at, given in crates.items():
        targets = [given.get("lib", {}), *(x for kind in ("bin", "example") for x in given.get(kind, [])), {"path": given["package"].get("build")}]
        named |= {posixpath.normpath(f"{at}/{x['path']}") for x in targets if isinstance(x.get("path"), str)}
    held = {crate_of(new) for _, new in out if any(x == f"{crate_of(new)}/tests" or x.startswith(f"{crate_of(new)}/tests/") for x in named)}
    return frozenset(move for move in out if crate_of(move[1]) not in held)


def owner(path: str, crates: dict[str, dict]) -> str | None:
    """The folder of the crate that holds the file `path`: the nearest."""
    return max((at for at in crates if path.startswith(f"{at}/")), key=len, default=None)


def needs(given: dict, root: dict, at: str) -> tuple[set[str], set[str]]:
    """(the names, the folders) of the crates that a server gets with the crate `at`: its dependencies and those of its build script, optional ones and those of one
    platform too, under the name of the package. Its tests' own are left out."""
    names, folders = set(), set()
    shared = root.get("workspace", {}).get("dependencies", {})
    for some in (given, *given.get("target", {}).values()):
        for kind in ("dependencies", "build-dependencies", "build_dependencies"):
            for name, how in some.get(kind, {}).items():
                for said, base in ((how, at), (shared.get(name), "") if isinstance(how, dict) and how.get("workspace") else (None, "")):
                    said = said if isinstance(said, dict) else {}
                    names |= {said.get("package", name)}
                    folders |= {posixpath.normpath(f"{base}/{said['path']}".lstrip("/"))} if isinstance(said.get("path"), str) else set()
    return names, folders


IN_CRATE = re.compile(r"/(?:src|tests|benches|examples)/")  # what cargo compiles of a crate; Rust beside these folders is its build script's


def said_in(path: str, text: str) -> str:
    """The text of a file as far as it can name a path: a Rust file without its lines of comment and its texts with a blank in them, which are prose but in a build script,
    where they may be a command; with each escape as the character it stands for, and once more all of its string literals as one, since `concat!` may take a path to pieces."""
    if not path.endswith(RUST):
        return text
    text = "\n".join(x for x in text.split("\n") if not x.lstrip().startswith("//"))
    text = re.sub(r"\\x([0-7][0-9a-fA-F])|\\u\{([0-9a-fA-F_]{1,8})\}", lambda m: chr(min(int((m[1] or m[2]).replace("_", "") or "0", 16), 0x10FFFF)), text)
    if IN_CRATE.search(path):
        text = re.sub(r'"[^"\n]*[ \t][^"\n]*"', '""', text)
    return text + "\n" + "".join(re.findall(r'"([^"]*)"', text))


def built_in(ws: Path, head: str, crates: dict[str, dict], there: set[str], env: dict[str, str] | None = None) -> tuple[set[str], set[str]]:
    """(the crates, the single files under NO_SERVER) that a server at `head` may be made of, from coral/ on. In doubt it is.

    Each crate outside of NO_SERVER is, with all that it needs (`needs`), and all that one of them needs. And what is named: any mention of a path under NO_SERVER, in whatever
    form and in any Rust file outside of it, but in a comment line or prose; in a link; in cargo's config; and in any other file whose name a Rust file outside of it says, but prose (.md). Of a manifest, its
    targets and the workspace's `patch` and `replace`. A file that is named counts alone if it brings in no other, else its whole crate does, and so it is with a folder. A build script with
    the bare name `tools` or `tests` in a text has all of them built in. In a crate under NO_SERVER that is built in, each path that goes up counts, by its last words."""
    root = tomllib.loads(texts(ws, head, ("coral/Cargo.toml",), r"coral/Cargo\.toml", env).get("coral/Cargo.toml", ""))
    outside = [x.removeprefix("coral/") for x in there if x.startswith(tuple(f"coral/{y}" for y in NO_SERVER))]
    files_of: dict[str | None, list[str]] = defaultdict(list)
    for path in outside:
        files_of[owner(path, crates)].append(path)
    of = {path: at for at, some in files_of.items() for path in some}
    by_name: dict[str, set[str]] = defaultdict(set)
    for at, given in crates.items():
        by_name[given["package"]["name"]].add(at)
    files: set[str] = set()
    got: set[str] = set()
    todo = [at for at in crates if not at.startswith(NO_SERVER)]

    def take(tail: str, whole: bool = True) -> None:
        """What `tail` names: a path from coral/ on, its way up taken off, or if it is not `whole` the last words of one."""
        tail = re.sub(r"\A(?:\.\./|\./|/)+", "", posixpath.normpath(tail.rstrip(".") or "."))
        if tail in ("..", ".", ""):
            return
        for path in outside:
            if path == tail or not whole and path.endswith(f"/{tail}"):
                files.add(path)
                text = texts(ws, head, (f"coral/{path}",), r".*\.rs", env).get(f"coral/{path}")
                if text is None or BRINGS.search(said_in(path, text)):
                    todo.append(of[path] or "")
            elif path.startswith(f"{tail}/") or not whole and f"/{tail}/" in path:
                todo.append(of[path] or "")

    def mentions(under: str, up: bool) -> None:
        """Takes what the files `under` a folder name; with `up`, what a path that begins with `..` names too. Each Rust file is read, and of the others those with such a word."""
        found = subprocess.run(["git", "-C", str(ws), "grep", "--full-name", "-lzIE", r"\b(tools|tests)/" + (r"|[.][.]/" if up else ""), head, "--", f":(top){under}"], capture_output=True, env=env)
        if found.returncode > 1:
            raise RuntimeError(f"git grep failed: {found.stderr.decode(errors='replace').strip()}")
        paths = {x.split(":", 1)[1] for x in found.stdout.decode().split("\0") if x}
        rows = [r.split("\t", 1) for r in git(ws, "ls-tree", "-r", "-z", "--full-tree", head, "--", under, env=env).decode().split("\0") if r]
        here = [(path, meta) for meta, path in rows if up or not path.startswith(tuple(f"coral/{y}" for y in NO_SERVER))]
        rust = [(path, meta.split()[2]) for path, meta in here if path.endswith(RUST) and not meta.startswith("120000")]
        read = blobs(ws, sorted({b for _, b in rust}), env)
        said = {b: said_in(path, read[b]) for path, b in rust}
        every = "\n".join(said.values())
        more = [(path, meta.split()[2]) for path, meta in here if meta.startswith("120000") or path in paths and not path.endswith((RUST, "/Cargo.toml", ".md"))
                and ("/.cargo/" in path or posixpath.basename(path) in every)]
        said |= blobs(ws, sorted({b for _, b in more}), env)
        links = {path for path, meta in here if meta.startswith("120000")}
        for path, b in more:
            if path in links and (at := posixpath.normpath(posixpath.join(posixpath.dirname(path), said[b])).rpartition("coral/")[2]).startswith(NO_SERVER + ("tools", "tests")):
                take(at)  # the folder tools/ itself too
        want = rust
        for tail in {x for text in said.values() for x in re.findall(r"\b(?:tools|tests)/[\w./-]+", text)}:
            take(tail)
        for tail in {x for text in said.values() for x in re.findall(r"\.\./[\w./-]+", text)} if up else ():
            take(tail, whole=False)
        # only a build script, outside of these folders, can put a path together word by word
        if any(re.search(r'"(?:[^"\n]*/)?(?:tools|tests)/*"', said[b]) for path, b in want if not IN_CRATE.search(path)):
            todo.extend(at for at in crates if at.startswith(NO_SERVER))

    mentions("coral", up=False)
    for some in (root.get("patch", {}), {"": root.get("replace", {})}):
        for how in (x for table in some.values() for x in table.values()):
            if isinstance(how, dict) and "path" in how:
                take(how["path"])
    while todo:
        at = todo.pop()
        if at in got or at not in crates:
            continue
        got.add(at)
        given = crates[at]
        names, folders = needs(given, root, at)
        todo += [x for name in names for x in by_name[name]] + [x for x in crates if x in folders]
        targets = [given.get("lib", {}), *(x for kind in ("bin", "example") for x in given.get(kind, [])), {"path": given["package"].get("build")}]
        for x in targets:
            if isinstance(x.get("path"), str) and ".." in x["path"]:
                take(x["path"])
        if at.startswith(NO_SERVER):
            mentions(f"coral/{at}", up=True)
    return got, files


def left_the_server(ws: Path, head: str, moved: list[Move], crates: dict[str, dict], there: set[str], tests: list[Paths], env: dict[str, str] | None = None) -> frozenset[Move]:
    """The moves out of a server's crates, or from `src/` into `tests/` of one crate under NO_SERVER, to a place that no server is made of (`built_in`). A test of a server's
    crate, one of `tests` or a file beside its `src/`, was in no server where it stood: it leaves only beside code of its crate that leaves for the same crate."""
    out = {(old, new) for old, new in moved if new.startswith(NO_SERVER) and owner(new, crates)
           and (not old.startswith(NO_SERVER) or old.startswith(f"{crate_of(new)}/src/") and new.startswith(f"{crate_of(new)}/tests/"))}
    if not out:
        return frozenset()
    built, files = built_in(ws, head, crates, there, env)
    left = {(old, new) for old, new in out if owner(new, crates) not in built and new not in files}
    code = {(crate_of(old), owner(new, crates)) for old, new in left if old.startswith(f"{crate_of(old)}/src/") and not any(x.names(old) for x in tests)}
    return frozenset((old, new) for old, new in left if old.startswith(NO_SERVER) or old.endswith("/Cargo.toml") or (crate_of(old), owner(new, crates)) in code)


# A rule's `test_callers` leaves the checks in a file unjudged. These pairs alone make that good, each with its reason: (the list, the instance beside its rule that judges those checks).
JUDGED_BESIDE = {
    "planted-checks-run.test_callers": "simulated-checks-run",  # the simulated device, its backend and the block-diffusion plugins: no crate that ships may reach them (strata.toml, `deny_reach`), and tests/witness runs their checks
}


def judged_beside(texts_of: dict[str, str], some: Lists, name: str, file: str) -> bool:
    """Whether the list `name` spares `file` nothing, by the texts and lists `some` of one revision: the instance that JUDGED_BESIDE names for it reads the file and spares it by none of its lists, takes no
    allow comment, names folders and no whole tree, and says the same as the rule in every key but its files, who calls for a test, and those of allow comments."""
    beside = JUDGED_BESIDE.get(name)
    rules = {k: t for path, text in texts_of.items() if path.startswith("coral/config/lint-rules/") for k, t in tomllib.loads(text).get("ast", {}).get("rules", {}).items()} if beside else {}
    own, other = rules.get(name.partition(".")[0]), rules.get(beside or "")
    if own is None or other is None or other.get("overridable", False) or not other.get("include") or not all(re.match(r"[\w-]+/[\w-]+/", x) for x in other["include"]):
        return False
    said = [{k: v for k, v in t.items() if k not in ("include", "test_callers", "overridable", "report_unused_allow")} for t in (own, other)]
    return said[0] == said[1] and any(not x.spares and x.names(file) for x in some.get(beside, [])) and not any(x.spares and x.names(file) for at, xs in some.items() if at.startswith(f"{beside}.") for x in xs)


CLAIM, PROOFS = "core/spec/", "core/theorems/"


def spares_the_claim(name: str, new: str, *sides: Lists) -> bool:
    """Whether the list `name` is a rule that leaves `new`, a file of core/spec, out by its own words on each of `sides`: it reads core/theorems alone, or its `exclude` names core/spec."""
    def by_its_words(rule: Paths) -> bool:
        return isinstance(rule, Rule) and not rule.folders and (bool(rule.include) and all(x.startswith(PROOFS) for x in rule.include) or any(x.startswith(CLAIM) and covers(x, new) for x in rule.exclude))
    return ":" not in name and not STRICT.match(name) and all(side.get(name) and all(map(by_its_words, side[name])) for side in sides)


def words(text: str, *renamed: tuple[str, str]) -> str:
    """The code of a Rust file, word by word, without comments and trailing commas, each path that begins with the crate `was` begun with `now` for each (was, now) of `renamed`."""
    code = " ".join(re.findall(r"\w+|[^\w\s]", claim_reach.NOISE.sub(lambda m: " " if m[0].startswith(("//", "/*")) else m[0], text)))
    for was, now in renamed:
        code = re.sub(rf"\b{was} : :", f"{now} : :", code)
    return re.sub(r", ([)\]}>])", r"\1", code)


def into_the_claim(ws: Path, base: str, head: str, moved: list[Move], crates: list[dict[str, dict]], env: dict[str, str] | None = None) -> frozenset[Move]:
    """The moves out of core/theorems into core/spec whose code is the same word for word, but for the names of the two crates in its paths, and of which claim_home.py finds nothing at `head`:
    the claim reads each definition, and nothing else is there. If it could not read the claim whole, there is none; nor for a file without a definition, or whose paths begin with `super`, which means another module there."""
    some = [(old, new) for old, new in moved if old.startswith(f"{PROOFS}src/") and new.startswith(f"{CLAIM}src/") and new.endswith(RUST)]
    names = [side.get(at.rstrip("/")) for side, at in zip(crates, (PROOFS, CLAIM))]
    if not some or None in names:
        return frozenset()
    proofs, claim = (x.get("lib", {}).get("name", x["package"]["name"]).replace("-", "_") for x in names)
    was, now = (texts(ws, rev, tuple(in_tree(move[k]) for move in some), r".*\.rs", env) for k, rev in enumerate((base, head)))
    code = {move: [words(was[in_tree(move[0])], ("crate", proofs), (claim, "crate")), words(now[in_tree(move[1])])] for move in some}
    same = [move for move, (a, b) in code.items() if a == b and not re.search(r"\bsuper\b", b) and (claim_home.DATA.search(b) or claim_home.FN.search(b))]
    if not same:
        return frozenset()
    before = {k: os.environ.get(k) for k in env or {}}
    os.environ.update(env or {})  # claim_home.py reads the merged tree with git, whose objects `env` says
    try:
        found = claim_home.judge(ws, head)[0]
    finally:
        for k, v in before.items():
            if v is None:
                del os.environ[k]
            else:
                os.environ[k] = v
    if any(f.kind == "not read" for f in found):
        return frozenset()
    return frozenset(move for move in same if not any(in_tree(move[1]) in (f.at, f.at.rpartition(":")[0]) for f in found))


def manifests(ws: Path, rev: str, env: dict[str, str] | None = None) -> dict[str, dict]:
    """{folder of a crate: its manifest} at `rev`."""
    read = texts(ws, rev, ("coral",), r"coral/.+/Cargo\.toml", env)
    return {path.removeprefix("coral/").removesuffix("/Cargo.toml"): given for path, text in read.items() if "package" in (given := tomllib.loads(text))}


def judge(ws: Path, base: str, head: str, env: dict[str, str] | None = None, told: list[Move] | None = None) -> tuple[dict[str, list[Move]], dict[str, list[str]]]:
    """(lost_by, gained) between two revisions of the repository. `told` gets the moves that left the server."""
    moved = [(old, new) for old, new in moves(ws, base, head, env) if old.endswith(CODE) and new.endswith(CODE)]
    if not moved:
        return {}, {}
    was, now = (texts(ws, rev, env=env) for rev in (base, head))
    for folder in LISTS_IN:  # by today's names (texts)
        claim_reach.home(folder, now, "the base has some" if any(x.startswith(folder + '/') for x in was) else "")
    skip = left_out(was)
    there = set(git(ws, "ls-tree", "-r", "-z", "--full-tree", "--name-only", head, env=env).decode().split("\0"))
    stay = frozenset(old for old, _ in moved if in_tree(old) in there)
    part = in_part(ws, base, head, moved, stay, env)
    crates = [manifests(ws, rev, env) for rev in (base, head)]
    known_folders(moved, crates)
    verified = frozenset(at for at, given in crates[1].items() if given["package"].get("metadata", {}).get("verus", {}).get("verify") is True)
    layers = [Layers(files, {given["package"]["name"]: at for at, given in some.items()}) for files, some in zip((was, now), crates)]
    helpers = left_for_tests(ws, head, moved, crates[1], env)
    before = lists(was, skip)
    gone = left_the_server(ws, head, moved, crates[1], there, before.get(TESTS, []), env)
    if told is not None:
        told += sorted(gone)
    after = lists(now, skip)
    lost = {name: left for name, files in lost_by(moved, before, after, stay, verified, part, helpers, gone).items()
            if (left := [move for move in files if not judged_beside(now, after, name, move[1])])}
    if any(spares_the_claim(name, new, before, after) for name, files in lost.items() for _, new in files):
        if claimed := into_the_claim(ws, base, head, moved, crates, env):
            print("rights: moved into core/spec word for word and read by the claim, so the rules that leave core/spec out are not asked of:\n  " + "\n  ".join(f"{old} -> {new}" for old, new in sorted(claimed)))
        lost = {name: left for name, files in lost.items() if (left := [move for move in files if move not in claimed or not spares_the_claim(name, move[1], before, after)])}
    return lost, gained(moved, *layers, there)


def report(lost: dict[str, list[Move]], got: dict[str, list[str]]) -> list[str]:
    """What the gate prints."""
    out = [f"error[rights]: {name} loses or spares {len(files)} moved file(s): " + "; ".join(f"{old} -> {new}" for old, new in files[:SHOWN])
           + (f"; and {len(files) - SHOWN} more" if len(files) > SHOWN else "") for name, files in sorted(lost.items())]
    out += [f"error[rights]: {crate} may use what it might not before it moved: {', '.join(what)}" for crate, what in sorted(got.items())]
    if out:
        out.append("rights: a list follows the file to its new place, in the same change; a right that is needed comes in a change of its own. No line in the body lifts this")
    return out or ["rights: no move gains a right or loses a guard"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workspace", required=True, type=Path)
    ap.add_argument("--base", default="", help="base revision; empty: no pull request, nothing moved")
    a = ap.parse_args(argv)
    if not a.base:
        print("rights: no base revision (not a pull request)")
        return 0
    with tempfile.TemporaryDirectory(prefix="move-rights-objects-", dir=cap_delta.scratch_dir()) as objdir:
        tree, base, _, env = cap_delta.landing_tree(a.workspace.resolve(), a.base, objdir)
        told: list[Move] = []
        lost, got = judge(a.workspace, base, tree or "HEAD", env, told)
    if told:
        print(f"rights: {len(told)} moved file(s) left every server, so only the lists of trust are asked of them:\n  " + "\n  ".join(f"{old} -> {new}" for old, new in told))
    print("\n".join(report(lost, got)))
    return 1 if lost or got else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # noqa: BLE001  (a crash is a tool error, never a refusal)
        print(f"rights: tool error: {type(e).__name__}: {e}")
        sys.exit(2)
