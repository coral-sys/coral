#!/usr/bin/env python3
"""The stop list's mechanical part: tools/lint.sh gate stoplist.

The stop list names forms that must not grow. With a base, this gate refuses a pull request (its
landing delta, as tools/pr_size.py measures it: HEAD merged into the base, minus the base) that adds any of:

  (a) enum   a variant of a closed enum listed in tools/stop_list_enums.txt (one `Name` per line: Op, MetaKind, the
             per-family kind enums of core and the serving blocks). Each listed enum is found by name: its one
             definition `enum <Name>` in the workspace's non-test .rs files, on the base and on HEAD, so moving an
             enum to another file needs no list edit. The base's variants are the baseline; a variant name the enum
             did not have on the base fails, wherever it now lives. A name that defines no enum on HEAD while its line
             stays is an error the body line cannot pass (drop the line with the enum); so is a name with two or more
             definitions, unless the line carries a path hint (`Name path`, a file or a directory) that picks one. A
             line dropped while its enum still exists fails too.
  (b) clause a new per-kind retire clause: an identifier holding `calls_<kind>_held` (a fn, a lemma such as
             `lemma_calls_<kind>_held_intro`, a field) in any .rs file of the workspace whose `calls_<kind>_held` the
             base's .rs files never name. The one allowed form is the kind-agnostic `calls_synced_held`.
  (c) world1 a new world-1-only specialization in a theorem or proof file (a non-test .rs file holding `verus!`):
             - a guard: `world == 1`, `self.world() == 1`, `world <= 1`, `world < 2`, `1 == world` (any identifier
               holding `world`), in code or comments;
             - prose in a comment: `at world 1` (also for/on/in/only), `world-1`, `world 1 only`; `world 1..N` is not
               one;
             - a name: an identifier holding `world1` or `world_1` (`lemma_x_world1`, `World1Plan`) that the base's .rs
               files never name.
             Guards and prose are counted per kind over the changed files on both sides, so moving one between files
             passes and only a higher count fails (the baseline only shrinks).
  (d) item   a new per-family boot reader file: a module item_<name>.rs (or item_<name>/) of runtime/plugin/src the
             base does not have. A rename of an existing item_ module passes (the count does not grow).

The Day-0 anti-copy categories (e)-(j) count sites per file, in the non-test code of their scope: main's count of a
file (the base side, through a rename) is its ceiling, so a file at 0 gains none and a new file starts at 0. A site
whose key (a fn or static name, a literal) leaves another changed file in the same change is a move and passes. For
(e), a fn whose text is that of one its file lost, but for names changed one to one, is that fn renamed and passes. A
file whose count drops prints `stop-list: (<kind>) <file>: <base> -> <head>` (a burn-down number; nothing to edit).
`stop_list.py --workspace WS --census` prints each category's total over the working tree.

  (e) arity  a fn (spec, proof or exec) with 8 or more parameters besides self, and an `allow` or `expect` of
             `clippy::too_many_arguments`; in core/, std/, engines/ and cli/, less the trusted crates of support/ and the vendors' drivers (BINDINGS: the C ABI). The parameters of a
             kernel contract or a part of one are not counted: they are the kernel's buffers, and the attribute it stands
             under makes one struct of them (contract_item; every other category counts such a fn, its `allow` too).
  (f) lemma_def  a new fn named `lemma_<x>_def`, or a new `pub proof fn` with no requires and an empty body whose
             ensures is a call of a closed spec fn of its file compared by `==` or `<==>` (a renamed pass-through),
             that no base .rs file names; in core/, std/, engines/ and cli/. Callers use the spec fn's own lemmas.
  (g) global a `static NAME: Mutex/RwLock/Atomic*` in core/, std/, engines/ and cli/, less BINDINGS (the other global
             forms are config/lint-rules/no-global-state.toml's) and the ones that NUMBERS names, each by its file and name.
  (h) intlemma a proof fn whose parameters are all integers and whose requires/ensures use `*`, `/` or `%`, in core/,
             runtime/, engines/ and cli/, outside core's math base (MATH: support/math/): state the fact once there and call
             it. A method is none: it says something of its `self`.
  (i) strdispatch a string-literal match arm (`"lit" =>`) or comparison (`== "lit"`, `!= "lit"`) in plan/ir/,
             core/spec/, runtime/, engines/ and cli/, less the trusted crates of support/: dispatch on a typed value parsed
             once at the edge.

  (j) family a retiring lookup that finds an op's family by its plugin name, in core/, engines/, cli/ and std/: a call of
             coral_kernel_contract::item's `family_of(..)` or `schema_table(..)` (in that crate, imported from an
             `item` module, qualified `item::`, or `family_of` on an argument naming a `plugin`); a scan of
             `SpecOp::NAMED` or of item's `FAMILIES`; and `<op>.plugin` compared (`==`, `!=`), matched or looked up
             with `.contains(..)`. A string literal is not needed: `family_of(&op.plugin)` counts. Every `use`
             importing one counts too (from an `item` module, `item::*`, or under any alias, also `SpecOp as S`),
             and a call through an alias counts as the call, so a rename hides nothing. The definitions
             are exempt; the key is the lookup and its enclosing fn, so a call moved with its fn is a move.

  (k) kind   a new closed list of model kinds in shared code (core/, runtime/): what a library adds there is data (a
             plugin, a declaration row), so no shared type may list it. The words are KIND_WORDS: operators, kinds of
             state, decode rules, model families. A list is one of
             - an enum with two variants (their names or the types they carry) that hold a word, or one and a word in
               the enum's name, or any entries under a name that ends in Kind, Shape or Bank (KIND_NAME: a new
               enum only; one more entry in an old one is a note); also inside a macro_rules body;
             - a call of a macro that writes an enum (`enum $name`, defined anywhere) with two such names in it;
             - two integer constants of one type in one file whose names hold a word (`type StateKind = u8; const
               PAGED: StateKind = 0;`), also as `Name(0)`, `0x1` or `1 << 0`; a size (a `usize`, or `MAX_..`) is none.
             Refused: such a list that the base's shared code does not have, and one more entry in one it has, listed
             in tools/stop_list_enums.txt or not, and a copy of one beside it. A move, and a rename that adds no entry,
             pass. An enum of errors passes by its name (ERROR_NAME: `..Fault`, `..Refused`, `..Cause`, `FaultKind`), a
             constant of one too (NO_KIND_CONST), and so do the constants of BINDINGS (a vendor's header has them). A
             list in the crate of its own kind (std/models/, std/ops/) is not in shared code. Any other new enum is
             printed as a note with its entries, for the reader, and so is a new struct with two fields that hold a
             word (`paged: Option<..>, recurrent: Option<..>`).
  (l) mark   a negative group number in shared code that the base's shared code does not have. An ItemKey's
             negative groups are marks of what a value is (-2: a token row), so the set of numbers is a closed list too.
             Read where a group is written, compared or asked for: `group: -5`, `group: term(-5, ..)`, `k.group == -5`,
             `is_const(t.group.den(), -5)`, `key(-5, 0)`, or a constant of a changed file in those places. More uses of
             a number that is there pass; when its last use goes, it may not come back.

Override: one or more pull request body lines `stop-list-ok: <Name> lead, <reason>` pass every hit; each
accepted hit and the line are printed. A closed list, (a), (k) and (l), is part of what the claim's code says about
models, so it needs the Core lead's own line (`stop-list-ok: Core lead, <reason>`). The body is read only when there is a hit (CORAL_PR with gh or GH_TOKEN, else
CORAL_PR_BODY; cap_delta.read_pr_body): an unreadable body with a hit fails, and says so.

Without a base (main, the main watcher) there is no pull request: only the list file is checked (each listed enum has
one definition in the working tree). Reads the changed files, one `git grep` per side for the listed enums'
definitions and one `git grep -F` over the base; under 1 s on a typical change.

Not detected here (judgment, not syntax): a marker type, a name in an array or a spec fn for each kind; a list of kinds in words that KIND_WORDS lacks (add the word, or list the enum),
per-shape dataflow proofs, dual-record or view-swap bridges, transition fallbacks, long-lived branches, and staged-word
re-derivation in serve that does not name a `calls_<kind>_held` clause.

Usage: stop_list.py --workspace WS [--base REV | --census]
Exit status: 0 nothing added (or every hit signed), 1 refused, 2 a tool error.
"""

from __future__ import annotations

import argparse
import collections
import functools
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cap_delta  # noqa: E402
import rust_items  # noqa: E402  (the Rust tokenizer and item scanner)

LIST_REL = "tools/stop_list_enums.txt"
SIGN_PREFIX = "stop-list-ok:"
SIGN_LINE = re.compile(r"^stop-list-ok:\s*(?P<lead>[^,]*\b(?:lead|orchestrator)\b[^,]*?)\s*,\s*(?P<reason>\S.*)$",
                       re.IGNORECASE)
SIGN_FORM = "stop-list-ok: <Name> lead, <reason>"

CORE_LINE = re.compile(r"^stop-list-ok:\s*core lead\s*,", re.IGNORECASE)
CORE_SIGNS = ("enum", "kind", "mark")  # the hits that only the Core lead's line passes

SYNCED = "calls_synced_held"
# The clause an identifier names: `calls_<kind>_held` as whole `_`-parts (`lemma_calls_picks_held_intro` names
# calls_picks_held).
CLAUSE = re.compile(r"(?:^|_)(calls_[a-z0-9]+(?:_[a-z0-9]+)*?_held)(?=_|$)")
WORLD1_NAME = re.compile(r"(?i:(?:^|_)world_?1(?:_|$))|World_?1(?![0-9a-z])")
# A guard on world 1: an identifier holding `world` (a field, a call `world()`) compared with 1 (a literal suffix such
# as 1usize is still 1; 1.0 and 1..N are not), or 1 == it.
GUARD = re.compile(r"[\w.]*world\w*\s*(?:\(\s*\))?\s*(?:==|<=)\s*1(?![\d.])"
                   r"|[\w.]*world\w*\s*(?:\(\s*\))?\s*<\s*2(?![\d.])"
                   r"|(?<![\w.])1(?:[a-z]+)?\s*==\s*[\w.]*world\w*")
# Prose, matched in the comment part of a line only.
PROSE = re.compile(r"(?i)\b(?:at|for|on|in|only)\s+world\s*1(?!\.\.|\d)|\bworld-1(?!\.\.|\d)|\bworld\s*1\s+only\b")
ITEM = re.compile(r"^runtime/plugin/src/(item_[A-Za-z0-9_]+)(?:\.rs$|/)")


@dataclass
class Entry:
    status: str  # git's letter: A, M, D, R, C, T
    path: str  # workspace-relative; the old path for a deletion
    old: str | None = None  # the old path of a rename or copy


@dataclass
class Hit:
    kind: str  # enum, clause, world1, item, kind, mark, or a Day-0 category
    where: str  # file[:line]
    what: str


class Change:
    """The two sides of a change, as judge() reads them. The git-backed one is GitChange; the controls use a fake."""

    entries: list[Entry]

    def read(self, side: str, path: str) -> str | None:  # side: "base" or "head"; None: no such file
        raise NotImplementedError

    def base_names(self, keys: set[str]) -> set[str]:  # the keys some .rs file of the base names
        raise NotImplementedError

    def base_items(self) -> set[str]:  # the item_ module names under runtime/plugin/src on the base
        raise NotImplementedError

    def grep(self, side: str, pattern: str) -> list[str]:  # the .rs files with a line matching an extended regex
        raise NotImplementedError

    def enum_defs(self, side: str, names: set[str]) -> dict[str, dict[str, list[str]]]:
        """{name: {path: variants}}: every definition of `enum <name>` in the side's non-test .rs files."""
        raise NotImplementedError


# --- (a) closed enums -------------------------------------------------------------------------------------------------

def parse_list(text: str | None) -> tuple[dict[str, str | None], list[str]]:
    """The list file's {enum name: path hint or None}, and its malformed lines."""
    out: dict[str, str | None] = {}
    bad: list[str] = []
    for ln, line in enumerate((text or "").splitlines(), 1):
        t = line.strip()
        if not t or t.startswith("#"):
            continue
        cols = t.split()
        if len(cols) > 2 or not re.fullmatch(r"[A-Za-z_]\w*", cols[0]):
            bad.append(f"{LIST_REL}:{ln}: `{t}` is not `EnumName` (or `EnumName path/hint`)")
        elif cols[0] in out:
            bad.append(f"{LIST_REL}:{ln}: `{cols[0]}` is listed twice")
        else:
            out[cols[0]] = cols[1].rstrip("/") if len(cols) == 2 else None
    return out, bad


def enum_variants(text: str, names: set[str]) -> dict[str, list[str]]:
    """{name: its variant names} of each `enum <name>` in Rust source `text`, outside #[cfg(test)] (one scan)."""
    s = rust_items.Scan(rust_items.tokens(text))
    out: dict[str, list[str]] = {n: [] for n in names if n in s.enums}
    for kind, path, ident in s.defs:
        if kind == "variant" and (n := path.split("::")[-1]) in out:
            out[n].append(ident)
    return out


def enum_grep(names: set[str]) -> list[str]:
    """`git grep` arguments matching a line that may define one of `names` (the scanner then decides)."""
    alt = "|".join(sorted(names))
    return ["grep", "-l", "-I", "-w", "-E", "-e", f"enum[[:space:]]+({alt})"]


def defs_in(texts: dict[str, str | None], names: set[str]) -> dict[str, dict[str, list[str]]]:
    """{name: {path: variants}} of each `enum <name>` defined in the non-test .rs files among `texts`."""
    out: dict[str, dict[str, list[str]]] = {}
    for path, text in sorted(texts.items()):
        if text is None or not path.endswith(".rs") or rust_items.is_test_path(path):
            continue
        for name, vs in enum_variants(text, {n for n in names if n in text}).items():
            out.setdefault(name, {})[path] = vs
    return out


def hinted(hint: str | None, paths) -> list[str]:
    """The paths a hint picks: the file itself, or any file under the directory it names."""
    return [p for p in paths if hint is not None and (p == hint or p.startswith(hint + "/"))]


def pick(name: str, hint: str | None, defs: dict[str, list[str]]) -> tuple[str | None, str | None]:
    """(the file of the watched `enum name`, None) or (None, why it cannot be told)."""
    if len(defs) == 1:
        return next(iter(defs)), None  # one definition: a hint is not needed, so a stale one does not matter
    if not defs:
        return None, (f"{LIST_REL}: `{name}`: no `enum {name}` in the workspace's non-test .rs files; drop the line "
                      "with the enum")
    got = hinted(hint, defs)
    if len(got) == 1:
        return got[0], None
    where = ", ".join(sorted(defs))
    why = (f"the hint `{hint}` picks {len(got)} of them" if hint is not None
           else f"add a path hint (`{name} path/to/file.rs`) naming the watched one")
    return None, f"{LIST_REL}: `{name}`: {len(defs)} definitions of `enum {name}` ({where}); {why}"


def still_exists(hint: str | None, defs: dict[str, list[str]]) -> list[str]:
    """The head definitions a dropped line still watches: all of them, or the ones its hint picks among several."""
    return sorted(defs) if hint is None or len(defs) == 1 else hinted(hint, defs)


def enum_findings(c: Change) -> tuple[list[Hit], list[str]]:
    head, bad = parse_list(c.read("head", LIST_REL))
    base, _ = parse_list(c.read("base", LIST_REL))
    names = set(head) | set(base)
    hdefs, bdefs = c.enum_defs("head", names), c.enum_defs("base", names)
    hits: list[Hit] = []
    errors = list(bad)
    for name, hint in sorted(head.items()):
        path, why = pick(name, hint, hdefs.get(name, {}))
        if path is None:
            errors.append(why)
            continue
        if name not in base:
            continue  # newly listed: its variants are the baseline
        bpath, _ = pick(name, base[name], bdefs.get(name, {}))
        if bpath is None:
            continue  # no one definition on the base: no baseline to compare with
        was = bdefs[name][bpath]
        for v in hdefs[name][path]:
            if v not in was:
                hits.append(Hit("enum", path, f"adds variant `{name}::{v}` to closed enum `{name}`; add the case as "
                                              "data (a plugin, a declaration row), not a variant"))
    for name, hint in sorted(base.items()):
        if name not in head and (left := still_exists(hint, hdefs.get(name, {}))):
            hits.append(Hit("enum", LIST_REL, f"drops `{name}` from the watched list while `enum {name}` is still "
                                              f"defined ({', '.join(left)})"))
    return hits, errors


# --- (b) clauses and (c) world-1 names: identifiers the base never names ----------------------------------------------

def idents(text: str) -> set[str]:
    return {t for t in rust_items.tokens(text) if re.match(r"[A-Za-z_]", t)}


def first_line(text: str, needle: str) -> int:
    i = text.find(needle)
    return text.count("\n", 0, i) + 1 if i >= 0 else 0


def new_name_findings(c: Change, rs_changed: list[str], scope: set[str]) -> list[Hit]:
    """(b) and the name part of (c): keys first named on the head side of a changed file and nowhere in the base."""
    clauses: dict[str, tuple[str, str]] = {}  # key -> (file, identifier) of its first head occurrence
    worlds: dict[str, tuple[str, str]] = {}
    for f in rs_changed:
        text = c.read("head", f)
        if text is None or ("calls_" not in text and "orld" not in text and "ORLD" not in text):
            continue
        for ident in sorted(idents(text)):
            for m in CLAUSE.finditer(ident):
                if m.group(1) != SYNCED:
                    clauses.setdefault(m.group(1), (f, ident))
            if f in scope and WORLD1_NAME.search(ident):
                worlds.setdefault(ident, (f, ident))
    if not clauses and not worlds:
        return []
    known = c.base_names(set(clauses) | set(worlds))
    hits = []
    for key, (f, ident) in sorted(clauses.items()):
        if key not in known:
            hits.append(Hit("clause", f"{f}:{first_line(c.read('head', f) or '', ident)}",
                            f"`{ident}` adds the per-kind retire clause `{key}`; the one allowed form is the "
                            f"kind-agnostic `{SYNCED}`"))
    for key, (f, ident) in sorted(worlds.items()):
        if key not in known:
            hits.append(Hit("world1", f"{f}:{first_line(c.read('head', f) or '', ident)}",
                            f"`{ident}` names a world-1-only specialization; every theorem holds for world 1..N"))
    return hits


# --- (c) world-1 guards and prose: per-kind counts that may only drop -------------------------------------------------

def world_lines(text: str | None) -> dict[str, list[tuple[int, str]]]:
    """{"guard"|"prose": [(line number, stripped line)] once per match}."""
    out: dict[str, list[tuple[int, str]]] = {"guard": [], "prose": []}
    if not text or "world" not in text.lower():
        return out
    for n, line in enumerate(text.splitlines(), 1):
        if "orld" not in line:
            continue
        for _ in GUARD.finditer(line):
            out["guard"].append((n, line.strip()))
        cut = line.find("//")
        if cut >= 0:
            for _ in PROSE.finditer(line[cut:]):
                out["prose"].append((n, line.strip()))
    return out


def world_count_findings(c: Change, pairs: list[tuple[str | None, str | None]]) -> list[Hit]:
    """pairs: (base path, head path) of each changed theorem/proof file (None: absent on that side)."""
    base: dict[str, collections.Counter] = {"guard": collections.Counter(), "prose": collections.Counter()}
    head: dict[str, list[tuple[str, int, str]]] = {"guard": [], "prose": []}
    for bp, hp in pairs:
        if bp:
            for k, ls in world_lines(c.read("base", bp)).items():
                base[k].update(t for _n, t in ls)
        if hp:
            for k, ls in world_lines(c.read("head", hp)).items():
                head[k] += [(hp, n, t) for n, t in ls]
    label = {"guard": "a world-1 guard", "prose": "world-1-only prose"}
    hits = []
    for k in ("guard", "prose"):
        b, h = sum(base[k].values()), len(head[k])
        if h <= b:
            continue
        left = collections.Counter(base[k])
        new = []
        for f, n, t in head[k]:
            if left[t] > 0:
                left[t] -= 1
            else:
                new.append(f"{f}:{n}: {t}")
        shown = "; ".join(new[:5]) + (f"; and {len(new) - 5} more" if len(new) > 5 else "")
        hits.append(Hit("world1", "", f"raises the count of {label[k]} in theorem/proof files from {b} to {h} "
                                      f"(new: {shown}); every theorem holds for world 1..N"))
    return hits


# --- (d) item_ files --------------------------------------------------------------------------------------------------

def item_findings(c: Change) -> list[Hit]:
    new: dict[str, str] = {}
    renamed: set[str] = set()
    for e in c.entries:
        m = ITEM.match(e.path) if e.status != "D" else None
        if not m:
            continue
        if e.status in "RC" and e.old and ITEM.match(e.old):
            renamed.add(m.group(1))
        elif e.status in "ARC":
            new.setdefault(m.group(1), e.path)
    if not new:
        return []
    have = c.base_items()
    return [Hit("item", path, f"adds the per-family boot reader `{mod}`; extend the one generic declaration reader "
                              "instead") for mod, path in sorted(new.items()) if mod not in have and mod not in renamed]


# --- (e)-(j) Day-0 anti-copy counts: per file, may only drop ----------------------------------------------------------

INTS = frozenset({"int", "nat", "u8", "u16", "u32", "u64", "u128", "usize",
                  "i8", "i16", "i32", "i64", "i128", "isize"})
# core's math base, the one home of an integer lemma.
MATH: tuple[str, ...] = ("support/math/",)
LEMMA_DEF = re.compile(r"^lemma_\w+_def$")
GLOBAL_TYPE = re.compile(r"^(?:Mutex|RwLock|Atomic\w+)$")
# What binds a vendor's C library, whose calls have its many parameters. The simulated CPU device (tests/simulated-driver) is not among them.
BINDINGS: tuple[str, ...] = ("support/real-axioms/", "support/sha256/", "std/drivers/cuda/", "std/drivers/ffi/", "std/drivers/hip/")
# A counter that numbers what has to be the only one in the process, and that nobody else reads: (file, name) -> why. The Core lead signs each.
NUMBERS: dict[tuple[str, str], str] = {
    ("std/drivers/pjrt/src/library.rs", "NEXT"): "numbers what has to be the only one in the process; read by nobody else",
    ("std/backends/compiled/src/seam/life.rs", "NEXT_HANDLE"): "numbers what has to be the only one in the process; read by nobody else; no proof rests on two of them being different",
}
# kind -> (roots, excluded prefixes); a path is in scope when it starts with a root and with no excluded prefix.
SCOPES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "arity": (("core/", "tests/block-diffusion-plugins/", "tests/simulated-backend/", "tests/simulated-driver/", "std/", "engines/", "cli/", "support/", "graph/", "plan/", "runtime/", "server/"), BINDINGS),
    "lemma_def": (("core/", "tests/block-diffusion-plugins/", "tests/simulated-backend/", "tests/simulated-driver/", "std/", "engines/", "cli/", "support/", "graph/", "plan/", "runtime/", "server/"), ()),
    "global": (("core/", "tests/block-diffusion-plugins/", "tests/simulated-backend/", "tests/simulated-driver/", "std/", "engines/", "cli/", "support/", "graph/", "plan/", "runtime/", "server/"), BINDINGS),
    "intlemma": (("core/", "tests/simulated-driver/", "std/kernels/manifest/", "std/drivers/", "std/policies/prefix-cache/src/page_use.rs", "std/memory/", "engines/", "cli/", "support/", "graph/", "plan/", "runtime/"), MATH),
    "strdispatch": (("plan/ir/", "core/spec/", "support/collections/src/few.rs", "std/policies/prefix-cache/src/page_use.rs", "std/memory/", "engines/", "cli/", "support/", "graph/", "plan/", "runtime/"), ("plan/schema/", "support/real-axioms/", "support/sha256/")),  # plan/schema as runtime/requests/: there the words of a contract are parsed
    "family": (("core/", "tests/block-diffusion-plugins/", "tests/simulated-backend/", "tests/simulated-driver/", "engines/", "cli/", "std/", "support/", "graph/", "plan/", "runtime/", "server/"), ()),
}
COUNTED = ("arity", "global", "intlemma", "strdispatch", "family")  # (f) is name presence: a new name, wherever it is
WHY = {
    "arity": "takes 8 or more parameters; group them in a struct (a config or a view) the callee reads",
    "global": "is global state; pass it as a parameter so it has one owner",
    "intlemma": "is a local integer lemma; state it once in support/math and call it",
    "strdispatch": "dispatches on a string literal; parse the string once at the edge into a typed value",
    "family": "finds an op's family by name (a retiring lookup); read the family the op's typed binding carries",
    "lemma_def": "is a definition pass-through; callers use the spec fn's own lemma interface (or reveal it)",
}


def in_scope(kind: str, path: str) -> bool:
    """Non-test code of `kind`'s scope: not a test file, and not in a test-only crate (a `<name>-tests` directory)."""
    roots, out = SCOPES[kind]
    return (path.endswith(".rs") and path.startswith(roots) and not path.startswith(out)
            and not rust_items.is_test_path(path) and not any(d.endswith("-tests") for d in path.split("/")[:-1]))


_LTOKEN = re.compile(r"""
    (?P<ws>\s+)
  | (?P<line>//[^\n]*)
  | (?P<block>/\*)
  | (?P<raw>b?r(?P<hashes>\#*)")
  | (?P<str>b?"(?:\\.|[^"\\])*")
  | (?P<char>b?'(?:\\(?:u\{[0-9a-fA-F]+\}|x[0-9a-fA-F]{2}|.)|[^'\\\n])')
  | (?P<life>'[A-Za-z_][A-Za-z0-9_]*)
  | (?P<ident>r\#[A-Za-z_][A-Za-z0-9_]*|[A-Za-z_][A-Za-z0-9_]*)
  | (?P<num>[0-9][A-Za-z0-9_.]*)
  | (?P<punct>->|=>|==|!=|::|[{}()\[\]<>;,:#!=&@.+\-*/%^|?~$])
  | (?P<other>.)
""", re.VERBOSE | re.DOTALL)

SPANS_LINES = frozenset({"ws", "block", "raw", "str", "char"})  # the kinds of token that can hold a line's end


def ltokens(src: str) -> tuple[list[str], list[int]]:
    """rust_items.tokens with each token's line, keeping string literals (as `"`+text) and `==`/`!=` whole."""
    toks: list[str] = []
    lines: list[int] = []
    i, n, ln = 0, len(src), 1
    while i < n:
        m = _LTOKEN.match(src, i)
        kind, start = m.lastgroup, i
        if kind == "block":
            depth, j = 1, m.end()
            while depth and j < n:
                if src.startswith("/*", j):
                    depth, j = depth + 1, j + 2
                elif src.startswith("*/", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            i = j
        elif kind == "raw":
            end = src.find('"' + m.group("hashes"), m.end())
            i = n if end < 0 else end + 1 + len(m.group("hashes"))
            toks.append('"' + src[m.end():max(m.end(), end)])
            lines.append(ln)
        else:
            i = m.end()
            if kind == "ident":
                toks.append(m.group()[2:] if m.group().startswith("r#") else m.group())
                lines.append(ln)
            elif kind in ("punct", "num"):
                toks.append(m.group())
                lines.append(ln)
            elif kind == "str":
                toks.append('"' + m.group()[m.group().index('"') + 1:-1])
                lines.append(ln)
        if kind in SPANS_LINES:
            ln += src.count("\n", start, i)
    return toks, lines


def test_spans(toks: list[str]) -> list[tuple[int, int]]:
    """Token spans of the `#[cfg(test)]` items (a test module, a test fn), skipped by every count."""
    out = []
    i = 0
    while i < len(toks):
        if toks[i] == "#":
            test, after = rust_items.is_cfg_test(toks, i)
            if test:
                j = rust_items.skip_attrs(toks, after, len(toks))
                end = rust_items.item_end(toks, j)
                out.append((i, end))
                i = end
                continue
        i += 1
    return out


@dataclass
class Fn:
    name: str
    line: int
    mode: str  # spec, proof or exec
    public: bool
    params: list[list[str]]  # each non-self parameter's tokens
    spec: list[str]  # the requires/ensures/recommends tokens
    requires: bool
    ensures: list[str]
    body: list[str] | None  # the tokens inside the body's braces; None: no body
    closed: bool
    span: tuple[int, int] = (0, 0)  # token indices of the body's braces (0, 0: no body)
    at: int = 0  # token index of the word `fn`
    method: bool = False  # it has a `self`, which `params` leaves out


SIG_KW = ("requires", "ensures", "recommends", "decreases", "returns", "opens_invariants", "no_unwind", "where",
          "via", "when")


def scan_fns(toks: list[str], lines: list[int], skip: list[tuple[int, int]]) -> list[Fn]:
    """Every fn item outside the `skip` spans (a fn pointer type `fn(..)` has no name and is not one)."""
    out = []
    k = 0
    for i, tok in enumerate(toks):
        while k < len(skip) and skip[k][1] <= i:
            k += 1
        if tok != "fn" or (k < len(skip) and skip[k][0] <= i < skip[k][1]):
            continue
        if i + 1 >= len(toks) or not re.match(r"[A-Za-z_]", toks[i + 1]):
            continue
        mods = []
        j = i - 1
        while j >= 0 and toks[j] not in (";", "{", "}", "]"):
            mods.append(toks[j])
            j -= 1
        j = rust_items.skip_generics(toks, i + 2)
        if j >= len(toks) or toks[j] != "(":
            continue
        close = rust_items.close_of(toks, j)
        params, method = [], False
        for a, b in rust_items.split_top(toks, j + 1, close):
            p = [t for t in toks[a:b] if t not in ("&", "mut", "tracked", "ghost")]
            p = p[rust_items.skip_attrs(p, 0, len(p)):]
            if p and p[0] == "self":
                method = True
            elif p:
                params.append(p)
        # The signature after the parameters: return type, clauses, then the body `{` or `;`.
        m = close + 1
        clause, spec, ensures, requires = "", [], [], False
        while m < len(toks) and toks[m] not in ("{", ";"):
            t = toks[m]
            if t in SIG_KW:
                clause = t
                requires = requires or t == "requires"
            elif t in ("(", "["):
                end = rust_items.close_of(toks, m)
                if clause in ("requires", "ensures", "recommends"):
                    spec += toks[m:end + 1]
                    if clause == "ensures":
                        ensures += toks[m:end + 1]
                m = end
            elif clause in ("requires", "ensures", "recommends"):
                spec.append(t)
                if clause == "ensures":
                    ensures.append(t)
            m += 1
        body, span = None, (0, 0)
        if m < len(toks) and toks[m] == "{":
            span = (m, rust_items.close_of(toks, m))
            body = toks[m + 1:span[1]]
        mode = "spec" if "spec" in mods else "proof" if "proof" in mods else "exec"
        out.append(Fn(toks[i + 1], lines[i + 1], mode, "pub" in mods, params, spec, requires, ensures, body,
                      "closed" in mods, span, i, method))
    return out


@functools.lru_cache(maxsize=None)
def scanned(text: str) -> tuple[list[str], list[int], list[tuple[int, int]], list[Fn]]:
    """One tokenization and fn scan of a file's text, shared by every category (a file is read once per side). Without
    a bound: the categories pass over the files one after another, so a bounded cache would scan all the files of a
    large change again in each pass. A change of many hundred files costs some hundred MB."""
    toks, lines = ltokens(text)
    skip = test_spans(toks)
    return toks, lines, skip, scan_fns(toks, lines, skip)


# The two attributes a kernel contract and its parts are written with, by the crate that has them: the rewriting of forms, and the macro whose last users it replaces.
CONTRACT_MACROS = {"coral_kernel_contract_forms": frozenset({"part", "kernel_contract"})}


def attrs_before(toks: list[str], i: int) -> list[list[str]]:
    """The tokens inside each `#[..]` right above the item whose keyword (`fn`, `use`) is token i, past its modifiers."""
    j = i - 1
    while j >= 0 and toks[j] not in (";", "{", "}", "]"):
        j -= 1
    out = []
    while j >= 0 and toks[j] == "]":
        depth, k = 1, j - 1
        while k >= 0 and depth:
            depth += {"]": 1, "[": -1}.get(toks[k], 0)
            k -= 1
        if depth or k < 0 or toks[k] != "#":  # k is the token before the `[`; `#![..]` is the module's, not the item's
            break
        out.append(toks[k + 2:j])
        j = k - 1
    return out


def block_of(toks: list[str], i: int) -> int:
    """The index of the innermost open bracket around token i, -1 at the file's top."""
    depth = 0
    for j in range(i - 1, -1, -1):
        if toks[j] in ("}", ")", "]"):
            depth += 1
        elif toks[j] in ("{", "(", "["):
            if not depth:
                return j
            depth -= 1
    return -1


def contract_item(toks: list[str], f: Fn) -> bool:
    """Whether the attribute of a contract or a part of one of our own crates stands on `f`: by the crate's path, or by a name
    (an alias too) that a plain `use` of f's own module binds to it. Whatever leaves a doubt counts as another macro of that
    name: a second `use` of the name there, a `use` under an attribute (a `cfg`), a glob, a file that gives the crate's name
    to something else, and a fn in an impl, a trait or a macro's brackets, in a module there too. Not seen: a crate whose
    manifest or root file gives our crate's name to another one, and a glob that brings something of that name. Passed over
    though the macro may never read it: a fn in a module that is compiled out, a spec fn, and a fn with another attribute
    above ours, which could take ours away."""
    heads = [a[:a.index("(")] if "(" in a else a for a in attrs_before(toks, f.at)]
    # Our crate's name begins a path of a `use` or an attribute, and is nothing else in the file: `mod X`, `as X`, `use other::X` rebind it.
    begins = [k - 1 if toks[k - 1] == "::" else k for k, t in enumerate(toks) if t in CONTRACT_MACROS and toks[k + 1:k + 2] == ["::"]]
    if not heads or len(begins) != sum(map(toks.count, CONTRACT_MACROS)) or any(toks[k - 1] not in ("use", "[") for k in begins):
        return False
    home = up = block_of(toks, f.at)
    while up >= 0:  # modules all the way out: a macro may do anything with a module in its brackets
        if toks[max(up - 2, 0)] != "mod":
            return False
        up = block_of(toks, up)
    bound: dict[str, bool] = {}  # each name a `use` of f's module binds -> whether every such `use` is ours
    for i, t in enumerate(toks):
        if t != "use" or block_of(toks, i) != home:
            continue
        plain = not attrs_before(toks, i)
        for path, alias in use_leaves(toks, i + 1, next((k for k in range(i, len(toks)) if toks[k] == ";"), len(toks)), ()):
            ours = plain and len(path) == 2 and path[1] in CONTRACT_MACROS.get(path[0], ())
            name = alias or (path[-1] if path else "")
            bound[name] = bound.get(name, True) and ours
    paths = [h[1:] if h[:1] == ["::"] else h for h in heads]
    return any(len(p) == 3 and p[1] == "::" and p[2] in CONTRACT_MACROS.get(p[0], ())
               or len(p) == 1 and bound.get(p[0], False) for p in paths)


def allow_sites(toks: list[str], lines: list[int], skip: list[tuple[int, int]]) -> list[tuple[int, str]]:
    """(line, key) of each `#[allow(..)]`/`#[expect(..)]` naming clippy::too_many_arguments; the key names the fn the
    attribute is on (`allow:<fn>`), or the module for an inner one."""
    out = []
    for i in range(len(toks) - 5):
        if toks[i] in ("allow", "expect") and toks[i + 1] == "(" and i >= 2 and toks[i - 1] == "[":
            if any(s <= i < e for s, e in skip):
                continue
            end = rust_items.close_of(toks, i + 1)
            inner = toks[i + 2:end]
            if any(inner[q:q + 3] == ["clippy", "::", "too_many_arguments"] for q in range(len(inner))):
                nxt = next((toks[q + 1] for q in range(end, min(end + 40, len(toks) - 1)) if toks[q] == "fn"), "")
                out.append((lines[i], f"allow:{nxt}"))
    return out


def int_param(p: list[str]) -> bool:
    """A parameter `x: <integer>` (also `Ghost(x): Ghost<int>`: its last type ident)."""
    if ":" not in p:
        return False
    ty = [t for t in p[p.index(":") + 1:] if re.match(r"[A-Za-z_]", t)]
    return bool(ty) and ty[-1] in INTS and all(t in INTS or t in ("Ghost", "Tracked") for t in ty)


def sites(kind: str, path: str, text: str | None) -> list[tuple[int, str, str]]:
    """(line, key, what) of each site of counted category `kind` in the file, [] out of scope or absent."""
    if text is None or not in_scope(kind, path):
        return []
    if kind == "global" and "static" not in text:
        return []
    if kind == "intlemma" and "proof" not in text:
        return []
    if kind == "strdispatch" and '"' not in text:
        return []
    if kind == "family" and not FAMILY_HINT.search(text):
        return []
    toks, lines, skip, fns = scanned(text)
    out: list[tuple[int, str, str]] = []
    if kind == "arity":
        for f in fns:
            if len(f.params) >= 8 and not contract_item(toks, f):
                out.append((f.line, f.name, f"`fn {f.name}` takes {len(f.params)} parameters"))
        if "too_many_arguments" in text:
            out += [(ln, key, f"`{key.replace(':', ' on fn ')}` allows clippy::too_many_arguments")
                    for ln, key in allow_sites(toks, lines, skip)]
    elif kind == "intlemma":
        for f in fns:
            if (f.mode == "proof" and f.params and not f.method and all(int_param(p) for p in f.params)
                    and any(t in ("*", "/", "%") for t in f.spec)):
                out.append((f.line, f.name, f"`proof fn {f.name}` is an integer arithmetic lemma"))
    elif kind == "global":
        for i in range(len(toks) - 3):
            if toks[i] != "static" or any(s <= i < e for s, e in skip):
                continue
            j = i + 1 + (toks[i + 1] == "mut")
            if j + 1 >= len(toks) or toks[j + 1] != ":":
                continue
            m = j + 2
            ty = []
            while m < len(toks) and toks[m] not in ("=", ";", "<"):
                ty.append(toks[m])
                m += 1
            idents = [t for t in ty if re.match(r"[A-Za-z_]", t)]
            if idents and GLOBAL_TYPE.match(idents[-1]) and (path, toks[j]) not in NUMBERS:
                out.append((lines[i], toks[j], f"`static {toks[j]}: {idents[-1]}`"))
    elif kind == "family":
        out += family_sites(path, text, toks, lines, skip, fns)
    elif kind == "strdispatch":
        k = 0
        for i, t in enumerate(toks):
            if not t.startswith('"'):
                continue
            while k < len(skip) and skip[k][1] <= i:
                k += 1
            if k < len(skip) and skip[k][0] <= i < skip[k][1]:
                continue
            nxt = toks[i + 1] if i + 1 < len(toks) else ""
            prv = toks[i - 1] if i else ""
            lit = t[1:]
            if nxt == "=>":
                out.append((lines[i], f"arm:{lit}", f'match arm `"{lit}" =>`'))
            elif prv in ("==", "!=") or nxt in ("==", "!="):
                out.append((lines[i], f"eq:{lit}", f'comparison with `"{lit}"`'))
    return out


def passes_through(e: list[str], closed: set[str]) -> bool:
    """Whether ensures tokens `e` are one clause `g(..) == ..` or `g(..) <==> ..` with g in `closed`."""
    if len(e) < 4 or e[0] not in closed or e[1] != "(":
        return False
    after = rust_items.close_of(e, 1) + 1
    # `==>` (an implication) tokenizes as `==` then `>`: not a comparison, so not a pass-through.
    if after >= len(e) or not ((e[after] == "==" and e[after + 1:after + 2] != [">"])
                               or e[after:after + 3] == ["<", "==", ">"]):
        return False
    return len(rust_items.split_top(e, 0, len(e))) == 1  # one clause, not a conjunction of several


# (j) family: the retiring lookups that find an op's family by its plugin name. family_of and schema_table are
# coral_kernel_contract::item's (other crates' fns of those names, such as lower's family_of(buckets), are not these):
# a call counts in the defining crate, in a file that imports the name from an `item` module, when qualified
# `item::<name>(`, or (family_of) when its argument names a `plugin`. Every import of one counts too (family_uses), so
# a rename cannot hide a new call, and a call through an alias counts as the call.
FAMILY_HINT = re.compile(r"\b(?:family_of|schema_table|NAMED|FAMILIES|plugin|SpecOp)\b|item::\*")
FAMILY_NAMES = ("family_of", "schema_table", "FAMILIES")
# The crate that defines the lookups (exempt there). No crate of the tree defines them, so any return of them counts.
FAMILY_HOME: tuple[str, ...] = ()
FAMILY_IMPORT = {n: re.compile(rf"item::(?:\{{[^}}]*\b{n}\b|{n}\b)")
                 for n in ("family_of", "schema_table", "FAMILIES")}
# The definitions themselves (their bodies scan FAMILIES) are exempt.
FAMILY_DEFS = frozenset({"family_of", "schema_table"})
VIEWS = ("as_ref", "as_str", "as_bytes")
STOP_WORDS = frozenset({"match", "if", "while", "return", "let", "in", "else", "mut"})


def family_sites(path: str, text: str, toks: list[str], lines: list[int], skip: list[tuple[int, int]],
                 fns: list[Fn]) -> list[tuple[int, str, str]]:
    """(line, key, what) of each retiring family lookup in non-test code; the key is the lookup and its enclosing fn,
    so a call moved with its fn to another file is a move."""
    home = path.startswith(FAMILY_HOME)
    imported = {n: home or bool(r.search(text)) for n, r in FAMILY_IMPORT.items()}
    defs = [f.span for f in fns if f.name in FAMILY_DEFS and home]
    bodies = sorted((f.span, f.name) for f in fns if f.span != (0, 0))

    def inside(i: int, spans) -> bool:
        return any(a <= i <= b for a, b in spans)

    def owner(i: int) -> str:
        best = ""
        for (a, b), name in bodies:
            if a <= i <= b:
                best = name  # sorted by start: the innermost enclosing fn comes last
        return best

    out, aliases = family_uses(home, toks, lines, skip, owner)
    n = len(toks)
    for i, tk in enumerate(toks):
        if tk in aliases and i + 1 < n and toks[i + 1] == "(" and (i == 0 or toks[i - 1] not in ("fn", ".", "as")):
            if not inside(i, skip):
                out.append((lines[i], f"{aliases[tk]}@{owner(i)}", f"`{aliases[tk]}(..)` through the alias `{tk}`"))
            continue
        if tk not in ("family_of", "schema_table", "NAMED", "FAMILIES", "plugin"):
            continue
        if inside(i, skip) or inside(i, defs):
            continue
        prv = toks[i - 1] if i else ""
        nxt = toks[i + 1] if i + 1 < n else ""
        what = ""
        if tk in ("family_of", "schema_table") and nxt == "(" and prv not in ("fn", "."):
            qual = prv == "::" and i >= 2 and toks[i - 2] == "item"
            arg = toks[i + 2:rust_items.close_of(toks, i + 1)]
            if imported[tk] or qual or (tk == "family_of" and "plugin" in arg):
                what = f"`{tk}(..)`"
        elif tk == "NAMED" and prv == "::" and i >= 2 and (toks[i - 2] == "SpecOp" or toks[i - 2] in aliases):
            what = "a scan of `SpecOp::NAMED` (the op name table)"
        elif tk == "FAMILIES" and imported["FAMILIES"] and prv not in ("static", "const") and (
                nxt == "." or prv == "in"):
            what = "a scan of `FAMILIES` by plugin name"
        elif tk == "plugin" and prv == ".":
            # `<op>.plugin` (through .as_ref()/.as_str()/.as_bytes()) compared, matched or looked up in a name list
            j = i + 1
            while j + 3 < n and toks[j] == "." and toks[j + 1] in VIEWS and toks[j + 2] == "(":
                j += 4
            after = toks[j] if j < n else ""
            k = i - 1  # back to the start of the receiver path (`ops[j]`, `self.c.ops`)
            while k > 0 and toks[k - 1] not in STOP_WORDS and (re.match(r"[A-Za-z_0-9]", toks[k - 1])
                                                                or toks[k - 1] in (".", "]")):
                if toks[k - 1] == "]":
                    depth, k = 0, k - 1
                    while k > 0:
                        depth += {"]": 1, "[": -1}.get(toks[k], 0)
                        if depth == 0:
                            break
                        k -= 1
                else:
                    k -= 1
            before = toks[k - 1] if k else ""
            if after in ("==", "!=") or before in ("==", "!=") or before == "match" or (
                    before == "&" and k >= 3 and toks[k - 2] == "(" and toks[k - 3] == "contains"):
                what = "a dispatch on `.plugin` by name"
        if what:
            out.append((lines[i], f"{tk}@{owner(i)}", what))
    return out


def use_leaves(toks: list[str], lo: int, hi: int, prefix: tuple[str, ...]) -> list[tuple[tuple[str, ...], str]]:
    """The (path, alias) leaves of the use tree toks[lo:hi] (`a::{b, c::d as e, *}`); alias "" when none."""
    out = []
    for a, b in rust_items.split_top(toks, lo, hi):
        part = [x for x in toks[a:b] if x != "::"]
        if not part:
            continue
        if part[-1] == "}" and "{" in part:
            k = a + toks[a:b].index("{")
            head = tuple(x for x in toks[a:k] if x != "::")
            out += use_leaves(toks, k + 1, rust_items.close_of(toks, k), prefix + head)
        elif len(part) >= 3 and part[-2] == "as":
            out.append((prefix + tuple(part[:-2]), part[-1]))
        else:
            out.append((prefix + tuple(part), ""))
    return out


def family_uses(home: bool, toks: list[str], lines: list[int], skip: list[tuple[int, int]],
                owner) -> tuple[list[tuple[int, str, str]], dict[str, str]]:
    """Each non-test `use` importing a retiring lookup: family_of, schema_table or FAMILIES from an `item` module (any
    import of them in the defining crate), a glob of an `item` module, any of them under an alias, and `SpecOp` under
    an alias (`S::NAMED` then scans the name table). Also {alias: the name it stands for}, so a call through it
    counts."""
    out: list[tuple[int, str, str]] = []
    aliases: dict[str, str] = {}
    i, n = 0, len(toks)
    while i < n:
        if toks[i] != "use" or (i and toks[i - 1] in (".", "::")):
            i += 1
            continue
        end = i + 1
        while end < n and toks[end] != ";":
            end = rust_items.close_of(toks, end) + 1 if toks[end] == "{" else end + 1
        if not any(a <= i <= b for a, b in skip):
            for path, alias in use_leaves(toks, i + 1, end, ()):
                name = path[-1] if path else ""
                via_item = home or "item" in path[:-1]
                what = ""
                if name in FAMILY_NAMES and (via_item or alias):
                    what = f"imports `{name}`" + (f" as `{alias}`" if alias else "")
                    if alias:
                        aliases[alias] = name
                elif name == "*" and path[-2:-1] == ("item",):
                    what = "imports every name of an `item` module (`item::*`)"
                elif name == "SpecOp" and alias:
                    what = f"imports `SpecOp` as `{alias}`"
                    aliases[alias] = "SpecOp"
                if what:
                    out.append((lines[i], f"use:{name}@{owner(i)}", what))
        i = end + 1
    return out, aliases


def def_lemma_sites(path: str, text: str | None) -> list[tuple[int, str]]:
    """(line, name) of each fn of category (f) in the file: `lemma_<x>_def`, or a pub proof fn with no requires and an
    empty body whose ensures is `g(..) == ..` or `g(..) <==> ..` for a closed spec fn g of the same file."""
    if text is None or not in_scope("lemma_def", path) or "proof" not in text:
        return []
    fns = scanned(text)[3]
    closed = {f.name for f in fns if f.mode == "spec" and f.closed}
    out = []
    for f in fns:
        if f.mode != "proof":
            continue
        e = f.ensures
        if e and e[-1] == ",":
            e = e[:-1]
        if LEMMA_DEF.match(f.name) or (f.public and not f.requires and f.body == [] and passes_through(e, closed)):
            out.append((f.line, f.name))
    return out


# Words of the language: a rename never puts one in another's place.
KEYWORDS = frozenset("""as assert assume async await bool break broadcast by char choose closed const continue crate decreases default dyn else ensures enum
    exec exists extern false fn for forall ghost global group i128 i16 i32 i64 i8 if implies impl in int invariant is isize let loop macro match matches
    mod move mut nat no_unwind open opens_invariants proof pub recommends ref requires return returns reveal self Self spec static str struct super
    tracked trait true type u128 u16 u32 u64 u8 union unsafe use usize via when where while with""".split())


def fn_text(toks: list[str], f: Fn) -> list[str]:
    """The tokens of a fn from the word `fn` to the end of its body (without one, of its signature), less the trailing
    commas: a formatter writes them by the length of a name."""
    end = f.span[1] if f.body is not None else next((i for i in range(f.at, len(toks)) if toks[i] == ";"), len(toks) - 1)
    t = toks[f.at:end + 1]
    return [x for i, x in enumerate(t) if not (x == "," and i + 1 < len(t) and t[i + 1] in (")", "]", "}", ">", "{"))]


def same_but_names(a: list[str], b: list[str]) -> bool:
    """Whether `b` is `a` with names changed one to one: a name of `a` always becomes the same name of `b`, and no two
    names become one."""
    if len(a) != len(b):
        return False
    to: dict[str, str] = {}
    back: dict[str, str] = {}
    for x, y in zip(a, b):
        if not (re.match(r"[A-Za-z_]", x) and re.match(r"[A-Za-z_]", y)) or x in KEYWORDS or y in KEYWORDS:
            if x != y:
                return False
        elif to.setdefault(x, y) != y or back.setdefault(y, x) != x:
            return False
    return True


def renamed_fns(btext: str | None, htext: str | None, lost: set[str], new: set[str]) -> dict[str, str]:
    """{new name: old name} of the fns that a file renames: one of `new` whose text is that of one of `lost` but for
    names. Each lost fn answers for one new one, so a fn deleted beside another new one pays for nothing."""
    if btext is None or htext is None or not lost or not new:
        return {}
    btoks, _, _, bfns = scanned(btext)
    htoks, _, _, hfns = scanned(htext)
    old = [(f.name, fn_text(btoks, f)) for f in bfns if f.name in lost]
    out: dict[str, str] = {}
    for f in hfns:
        if f.name in new and f.name not in out:
            t = fn_text(htoks, f)
            hit = next((i for i, (_, o) in enumerate(old) if same_but_names(o, t)), None)
            if hit is not None:
                out[f.name] = old.pop(hit)[0]
    return out


def day0_findings(c: Change, notes: list[str] | None = None) -> list[Hit]:
    """(e), (g), (h), (i): per changed file, head sites over the base's count of that file (through a rename) are new,
    less moves (a key whose count drops in another changed file); drops go to `notes`. (f): a fn of def_lemma_sites on
    the head of a changed file whose name no .rs file of the base names."""
    hits: list[Hit] = []
    pairs = []
    for e in c.entries:
        if not e.path.endswith(".rs") and not (e.old or "").endswith(".rs"):
            continue
        bp = None if e.status in "AC" else (e.old or e.path)
        hp = None if e.status == "D" else e.path
        pairs.append((bp, hp))
    gone = {k: collections.Counter() for k in COUNTED}
    fresh: list[tuple[str, str, int, str, str]] = []
    defs: dict[str, tuple[str, int]] = {}
    for bp, hp in pairs:  # files outer, categories inner: each side's text is scanned once (scanned()'s cache)
        btext = c.read("base", bp) if bp else None
        htext = c.read("head", hp) if hp else None
        for ln, name in def_lemma_sites(hp, htext) if hp else []:
            defs.setdefault(name, (hp, ln))
        for kind in COUNTED:
            b = sites(kind, bp, btext) if bp else []
            h = sites(kind, hp, htext) if hp else []
            left = collections.Counter(k for _l, k, _w in b)
            if kind == "arity":  # a fn that only got another name is the one that was there
                over = collections.Counter(k for _l, k, _w in h)
                lost, new = ({k.removeprefix("allow:") for k in x} for x in (left - over, over - left))
                was = renamed_fns(btext, htext, lost - {k.removeprefix("allow:") for k in over}, new - {k.removeprefix("allow:") for k in left})
                h = [(ln, k if (n := k.removeprefix("allow:")) not in was else k[:len(k) - len(n)] + was[n], what) for ln, k, what in h]
            for ln, key, what in h:
                if left[key] > 0:
                    left[key] -= 1
                else:
                    fresh.append((kind, hp, ln, key, what))
            gone[kind].update(left)
            if notes is not None and len(h) < len(b):
                notes.append(f"stop-list: ({kind}) {hp or bp}: {len(b)} -> {len(h)} (the count dropped)")
    for kind, hp, ln, key, what in fresh:
        if gone[kind][key] > 0:
            gone[kind][key] -= 1  # moved from another changed file
            continue
        hits.append(Hit(kind, f"{hp}:{ln}", f"{what}: {WHY[kind]}"))
    known = c.base_names(set(defs)) if defs else set()
    hits += [Hit("lemma_def", f"{p}:{ln}", f"`{name}` {WHY['lemma_def']}")
             for name, (p, ln) in sorted(defs.items()) if name not in known]
    return hits


def census(ws: Path) -> dict[str, tuple[int, int]]:
    """{category: (sites, files)} over the working tree's tracked .rs files."""
    files = subprocess.run(["git", "-C", str(ws), "ls-files", "--", "*.rs"], capture_output=True, text=True,
                           check=True).stdout.split()
    out = {k: [0, 0] for k in (*COUNTED, "lemma_def", "kind", "mark")}
    for rel in files:
        if not rel.startswith(("core/", "tests/block-diffusion-plugins/", "tests/simulated-backend/", "tests/simulated-driver/", "engines/", "cli/", "std/", "support/", "graph/", "plan/", "runtime/", "server/")):
            continue
        text = (ws / rel).read_text(encoding="utf-8", errors="replace")
        for kind in COUNTED:
            n = len(sites(kind, rel, text))
            out[kind][0] += n
            out[kind][1] += n > 0
        n = len(def_lemma_sites(rel, text))
        out["lemma_def"][0] += n
        out["lemma_def"][1] += n > 0
        if shared(rel):
            n = sum(x.closed() and not ERROR_NAME.search(x.name) for x in listings(text)
                    if not (x.what.startswith("the constants") and rel.startswith(BINDINGS)))
            out["kind"][0] += n
            out["kind"][1] += n > 0
            n = len(marks(text, negative_consts(text)))
            out["mark"][0] += n
            out["mark"][1] += n > 0
    return {k: (v[0], v[1]) for k, v in out.items()}


# --- (k) lists of model kinds and (l) group marks in shared code ------------------------------------------------------

SHARED = ("core/", "tests/simulated-driver/", "std/kernels/manifest/", "server/frontends/traits/", "std/drivers/", "std/memory/", "std/policies/prefix-cache/src/page_use.rs", "support/", "graph/", "plan/", "runtime/")
# The words of model kinds. Not here, since shared code uses them for its own things: input, output, weight, add, copy,
# slot, page, step, token, and a collective's gather and scatter.
KIND_WORDS = frozenset("""
    attention attn attend mla gqa mqa moe mlp ffn conv convolution gdn mamba ssm norm rmsnorm layernorm softmax silu gelu
    swiglu relu rope rotary rotate embed embedding matmul logits lmhead expert experts router gemm gemv lookup concat
    residual activation
    kv paged sliding window recurrent latent carried
    lora vision audio gated delta
    greedy argmax topk topp minp temperature sampling sampled sample speculative draft mtp diffusion unmask beam
    rwkv qwen gemma llama deepseek mistral mixtral gpt glm phi flux bge bert whisper
""".split())
ERROR_NAME = re.compile(r"(?:Error|Err|Fault|Refused|Refusal|Cause|Why|Miss|Mismatch|(?:Error|Fault|Unresolved)Kind)(?:Wire)?$")
NO_KIND_CONST = re.compile(r"(?:ERR|ERROR|FAULT|REFUSED|MISFIT|CAUSE|MAX)_")
KIND_NAME = re.compile(r"(?:Kind|Shape|Bank)s?(?:Wire|Data)?$")
MACRO_ENUM = r"enum[[:space:]]+[$]"
IDENT = re.compile(r"[A-Za-z_]\w*$")
LITERAL = re.compile(r"\d\w*$")  # 3, 3u8, 0x1f, 0b10
NUMBER = re.compile(r"(\d[\d_]*)(?:int|nat|[iu](?:\d+|size))?$")


@dataclass
class Listing:
    """One list of names in shared code: an enum, a macro's call or a file's constants of one type."""
    what: str  # how a message names it
    name: str  # the enum's, the macro's or the constants' type
    line: int
    entries: dict[str, bool]  # each entry -> whether it speaks of a model kind

    def said(self) -> bool:  # the entries tell
        n = sum(self.entries.values())
        return n >= 2 or (n == 1 and self.what.startswith("enum") and speaks(self.name))

    def closed(self) -> bool:
        return self.said() or (self.what.startswith("enum") and bool(KIND_NAME.search(self.name)))


def speaks(ident: str) -> bool:
    return bool(rust_items.words_hit(ident, KIND_WORDS))


def shared(path: str) -> bool:
    return (path.endswith(".rs") and path.startswith(SHARED) and not rust_items.is_test_path(path)
            and not any(d.endswith("-tests") for d in path.split("/")[:-1]))


def enum_macros_in(text: str | None) -> set[str]:
    """The macros of a file whose rules write an enum of a given name (`enum $name`)."""
    toks = scanned(text)[0] if text else []
    out = set()
    for i in range(len(toks) - 3):
        if toks[i] == "macro_rules" and toks[i + 1] == "!":
            body = toks[i + 3:rust_items.close_of(toks, i + 3)]
            if any(body[k:k + 2] == ["enum", "$"] for k in range(len(body))):
                out.add(toks[i + 2])
    return out


def listings(text: str | None, enum_macros: frozenset[str] = frozenset()) -> list[Listing]:
    """Every enum, call of an enum-writing macro and group of integer constants outside #[cfg(test)]."""
    if not text or not ("enum" in text or "const" in text or any(m in text for m in enum_macros)):
        return []
    toks, lines, skip, _ = scanned(text)
    out: list[Listing] = []
    consts: dict[str, Listing] = {}
    k = 0
    for i, t in enumerate(toks[:-2]):
        while k < len(skip) and skip[k][1] <= i:
            k += 1
        if k < len(skip) and skip[k][0] <= i:
            continue
        if t == "enum":
            at = i + 1 + (toks[i + 1] == "$")
            j = rust_items.skip_generics(toks, at + 1)
            while j < len(toks) and toks[j] not in ("{", ";", "}"):  # a where clause
                j += 1
            if not IDENT.match(toks[at]) or j >= len(toks) or toks[j] != "{":
                continue
            entries = {}
            for a, b in rust_items.split_top(toks, j + 1, rust_items.close_of(toks, j)):
                n = rust_items.first_name(toks, a, b)
                if n is not None:
                    entries[toks[n]] = any(speaks(x) for x in toks[n:b] if IDENT.match(x))
            out.append(Listing(f"enum `{toks[at]}`", toks[at], lines[i], entries))
        elif t in enum_macros and toks[i + 1] == "!" and toks[i + 2] in rust_items.OPEN:
            inside = toks[i + 3:rust_items.close_of(toks, i + 2)]
            out.append(Listing(f"the enum that `{t}!` writes", t, lines[i],
                               {x: speaks(x) for x in inside if IDENT.match(x)}))
        elif t == "const" and toks[i + 2] == ":" and IDENT.match(toks[i + 1]) and not NO_KIND_CONST.match(toks[i + 1]):
            j = i + 3
            while j < len(toks) and toks[j] not in ("=", ";", "{", ",", ">"):
                j += 1
            if j >= len(toks) or toks[j] != "=":
                continue
            value = toks[j + 1:next((e for e in range(j, len(toks)) if toks[e] == ";"), len(toks))]
            if len(value) >= 4 and IDENT.match(value[0]) and value[1] == "(" and value[-1] == ")":
                value = value[2:-1]
            value = value[1:] if value[:1] == ["-"] else value
            flag = len(value) == 4 and value[1:3] == ["<", "<"] and LITERAL.match(value[3])  # 1 << 3
            ty = "".join(toks[i + 3:j])
            if (len(value) == 1 or flag) and LITERAL.match(value[0]) and ty != "usize":
                consts.setdefault(ty, Listing(f"the constants of type `{ty}`", ty, lines[i], {})
                                  ).entries[toks[i + 1]] = speaks(toks[i + 1])
    return out + list(consts.values())


def kind_structs(text: str | None) -> dict[str, tuple[int, list[str]]]:
    """{name: (line, fields)} of each struct outside #[cfg(test)] with two fields whose names hold a word of KIND_WORDS."""
    if not text or "struct" not in text:
        return {}
    toks, lines, skip, _ = scanned(text)
    out = {}
    for i, t in enumerate(toks[:-2]):
        if t != "struct" or not IDENT.match(toks[i + 1]) or any(a <= i < b for a, b in skip):
            continue
        j = rust_items.skip_generics(toks, i + 2)
        while j < len(toks) and toks[j] not in ("{", "(", ";", "}"):  # a where clause
            j += 1
        if j >= len(toks) or toks[j] != "{":
            continue
        end = rust_items.close_of(toks, j)
        names = [toks[k] for a, b in rust_items.split_top(toks, j + 1, end)
                 if (k := rust_items.first_name(toks, a, b)) is not None and toks[k + 1:k + 2] == [":"]]
        said = [n for n in names if speaks(n)]
        if len(said) >= 2:
            out[toks[i + 1]] = (lines[i], said)
    return out


def kind_findings(c: Change, notes: list[str] | None = None) -> list[Hit]:
    """(k): each closed list on the head side of a changed shared file, less the entries that the base's lists have. A new
    public or private enum that is no such list, nor one of errors, goes to `notes`."""
    heads = [e.path for e in c.entries if e.status != "D" and shared(e.path)]
    if not heads:
        return []
    macros: dict[str, frozenset[str]] = {"base": frozenset(), "head": frozenset()}
    for side in ("head", "base"):  # a tree that has no such macro costs one search, not two
        macros[side] = frozenset(n for p in c.grep(side, MACRO_ENUM) for n in enum_macros_in(c.read(side, p)))
        if not macros[side]:
            break
    have = [(p, x) for p in heads for x in listings(c.read("head", p), macros["head"])]
    now = [(p, x) for p, x in have if x.closed() and not (x.what.startswith("the constants") and p.startswith(BINDINGS))]
    plain = [(p, x) for p, x in have if x.what.startswith("enum") and not x.closed() and not ERROR_NAME.search(x.name)]
    if notes is not None:
        old = {n for e in c.entries if e.status != "A" and shared(p := e.old or e.path) for n in kind_structs(c.read("base", p))}
        notes += [f"stop-list: note: {p}:{ln}: new struct `{n}` in shared code has a field a kind ({', '.join(said)}): is it a list "
                  "of model kinds?" for p in heads for n, (ln, said) in kind_structs(c.read("head", p)).items() if n not in old]
    if not now and not plain:
        return []
    watched = set(parse_list(c.read("head", LIST_REL))[0]) & set(parse_list(c.read("base", LIST_REL))[0])
    # The base's lists: those of the changed files, and every shared enum of a name that the head's lists have.
    was = {(p, i): x for e in c.entries if e.status != "A" and shared(p := e.old or e.path)
           for i, x in enumerate(listings(c.read("base", p), macros["base"]))}
    names = {x.name for _, x in now + plain if x.what.startswith("enum")}
    known: dict[str, set[str]] = {}
    places = {"base": collections.Counter(), "head": collections.Counter()}  # how many shared files define each name
    for name, defs in c.enum_defs("base", names).items():
        known[name] = {v for p, vs in defs.items() if shared(p) for v in vs}
        places["base"][name] = sum(shared(p) for p in defs)
    for name, defs in c.enum_defs("head", {x.name for _, x in now if x.what.startswith("enum")} & set(known)).items():
        places["head"][name] = sum(shared(p) for p in defs)
    for x in was.values():
        known.setdefault(x.name, set()).update(x.entries)
    left = {x.name for _, x in have}
    renamed = [set(x.entries) for x in was.values() if x.closed() and x.name not in left]
    if notes is not None:
        notes += [f"stop-list: note: {p}:{x.line}: new {x.what} in shared code ({', '.join(x.entries)}): is it a list of model kinds "
                  "in other words?" for p, x in plain if x.name not in known]
    stood = {(p, x.name) for (p, _), x in was.items()}  # the lists that were in this file before
    hits = []
    for p, x in now:
        if x.what.startswith("enum") and (ERROR_NAME.search(x.name) or x.name in watched):
            continue  # an enum of errors; or (a) judges it
        in_base = set(x.entries) <= known.get(x.name, set())
        if in_base and places["head"][x.name] > places["base"][x.name] and (p, x.name) not in stood:
            hits.append(Hit("kind", f"{p}:{x.line}", f"{x.what} is one more copy of a closed list of model kinds in shared code"))
            continue
        if in_base or any(set(x.entries) <= r for r in renamed):
            continue
        fresh = [n for n in x.entries if n not in known.get(x.name, set())]
        had = "adds to" if len(fresh) < len(x.entries) else "is"
        if not x.said():  # known by its name alone, which refuses a new list; an old one was read when it came
            if had == "adds to":
                if notes is not None:
                    notes.append(f"stop-list: note: {p}:{x.line}: {x.what} gains {', '.join(fresh)}: does it list model kinds?")
                continue
            had = "(by its name, in Kind, Shape or Bank) is"
        hits.append(Hit("kind", f"{p}:{x.line}", f"{x.what} {had} a closed list of model kinds in shared code "
                        f"({', '.join(fresh[:6])}{', ..' if len(fresh) > 6 else ''}); a library adds a kind as data (a "
                        "plugin, a declaration row), or keep the list in the crate of its own kind"))
    return hits


def negative(toks: list[str], i: int, consts: dict[str, int]) -> int | None:
    """N when toks[i:] starts with `-N` or with a constant that is -N."""
    if toks[i:i + 1] == ["-"] and i + 1 < len(toks) and (m := NUMBER.match(toks[i + 1])):
        return int(m.group(1).replace("_", "")) or None
    while toks[i + 1:i + 2] == ["::"]:
        i += 2
    return consts.get(toks[i]) if i < len(toks) else None


def negative_consts(text: str | None) -> dict[str, int]:
    if not text or "const" not in text:
        return {}
    toks = scanned(text)[0]
    out = {}
    for i in range(len(toks) - 5):
        if toks[i] == "const" and toks[i + 2] == ":" and toks[i + 4] == "=" and toks[i + 5] == "-":
            if (n := negative(toks, i + 5, {})) is not None:
                out[toks[i + 1]] = n
    return out


def marks(text: str | None, consts: dict[str, int]) -> dict[int, int]:
    """{N: the first line} of each group number -N outside #[cfg(test)]."""
    if not text or ("group" not in text and "key(" not in text):
        return {}
    toks, lines, skip, _ = scanned(text)
    n = len(toks)
    out: dict[int, int] = {}

    def add(i: int) -> None:
        v = negative(toks, i, consts)
        if v is not None and not any(a <= i < b for a, b in skip):
            out.setdefault(v, lines[i])

    for i, t in enumerate(toks):
        if t == "group" and i + 2 < n:
            if toks[i + 1] == ":":
                add(i + 2)
                j = i + 2
                while j < n and (IDENT.match(toks[j]) or toks[j] == "::"):
                    j += 1
                if j > i + 2 and j + 1 < n and toks[j] == "(":  # group: term(-2, ..)
                    add(j + 1)
                continue
            j = i + 1  # past `.linear.constant`, `.den()`
            while j + 1 < n and (toks[j] == "." or (IDENT.match(toks[j]) and toks[j - 1] == ".") or toks[j:j + 2] == ["(", ")"]
                                 or toks[j - 1:j + 1] == ["(", ")"]):
                j += 1
            if j + 1 < n and toks[j] in ("==", "!=", "="):
                add(j + 1)
            b = i  # -2 == k.group: back over the receiver
            while b >= 2 and toks[b - 1] == "." and IDENT.match(toks[b - 2]):
                b -= 2
            if b >= 3 and toks[b - 1] in ("==", "!=") and toks[b - 3] == "-":
                add(b - 3)
        elif t == "(" and i and IDENT.match(toks[i - 1]):
            end = rust_items.close_of(toks, i)
            if toks[i - 1] == "key" or "group" in toks[i:min(end, i + 60)]:
                for a, b in rust_items.split_top(toks, i + 1, end):
                    if b - a <= 2:
                        add(a)
    return out


def mark_findings(c: Change) -> list[Hit]:
    """(l): a group number on the head side of a changed shared file that no shared file of the base has."""
    heads = [e.path for e in c.entries if e.status != "D" and shared(e.path)]
    consts = {k: v for p in heads for k, v in negative_consts(c.read("head", p)).items()}
    new: dict[int, tuple[str, int]] = {}
    for p in heads:
        for v, ln in marks(c.read("head", p), consts).items():
            new.setdefault(v, (p, ln))
    for e in c.entries:
        if new and e.status != "A" and shared(p := e.old or e.path):
            text = c.read("base", p)
            for v in marks(text, negative_consts(text)):
                new.pop(v, None)
    if new:  # only a number that none of the changed files had asks for the rest of the base
        for p in c.grep("base", f"-[[:space:]]*({'|'.join(str(v) for v in sorted(new))})"):
            if shared(p):
                text = c.read("base", p)
                for v in marks(text, negative_consts(text)):
                    new.pop(v, None)
    return [Hit("mark", f"{p}:{ln}", f"group number -{v} is a new mark of what a value is; the marks of shared code are a "
                                     "closed list that only shrinks, so say it with a field of its own")
            for v, (p, ln) in sorted(new.items())]


# --- the verdict ------------------------------------------------------------------------------------------------------

def is_scope(c: Change, path: str, side: str) -> bool:
    if not path.endswith(".rs") or rust_items.is_test_path(path):
        return False
    text = c.read(side, path)
    return text is not None and "verus!" in text


def judge(c: Change, notes: list[str] | None = None) -> tuple[list[Hit], list[str]]:
    """Every stop-list hit of the change and every error no body line passes; the dropped counts go to `notes`."""
    rs_changed = sorted({e.path for e in c.entries if e.status != "D" and e.path.endswith(".rs")})
    pairs: list[tuple[str | None, str | None]] = []
    scope: set[str] = set()
    for e in c.entries:
        bp = None if e.status == "A" else (e.old or e.path)
        hp = None if e.status == "D" else e.path
        if e.status == "C":
            bp = None  # a copy's source stays on the head: its lines are new
        if (bp and is_scope(c, bp, "base")) or (hp and is_scope(c, hp, "head")):
            pairs.append((bp, hp))
            if hp:
                scope.add(hp)
    hits, errors = enum_findings(c)
    hits += new_name_findings(c, rs_changed, scope)
    hits += world_count_findings(c, pairs)
    hits += item_findings(c)
    hits += kind_findings(c, notes)
    hits += mark_findings(c)
    hits += day0_findings(c, notes)
    return hits, errors


def sign_lines(body: str) -> list[str]:
    out = []
    for line in body.splitlines():
        t = line.strip().strip("`").strip()
        if t.lower().startswith(SIGN_PREFIX):
            out.append(t)
    return out


def verdict(hits: list[Hit], errors: list[str], basis: str, read_body=cap_delta.read_pr_body,
            notes: list[str] = ()) -> tuple[bool, list[str]]:
    lines = [f"stop-list: {basis}", *notes]
    lines += [f"error[stop-list]: {e}" for e in errors]
    if not hits:
        return not errors, lines + ([] if errors else ["stop-list: nothing on the stop list added"])
    shown = [f"  ({h.kind}) {h.where + ': ' if h.where else ''}{h.what}" for h in hits]
    body, source = read_body()
    fix = (f"Take the generic route (unified-strategy stop list), or, when a lead accepts this hit, add one line to "
           f"the pull request body: `{SIGN_FORM}`.")
    if body is None:
        return False, lines + [f"error[stop-list]: {len(hits)} stop-list hit(s), and the pull request body cannot be "
                               f"read ({source}), so no `{SIGN_PREFIX}` line can pass them (fail closed). Run with "
                               "CORAL_PR=<number> and gh or GH_TOKEN, or CORAL_PR_BODY set to the body."] + shown
    got = sign_lines(body)
    good = [g for g in got if SIGN_LINE.match(g)]
    if not good:
        why = (f" The body's line(s) {', '.join(f'`{g}`' for g in got)} are not in the form `{SIGN_FORM}`."
               if got else "")
        return False, lines + [f"error[stop-list]: the pull request adds {len(hits)} stop-list form(s).{why} "
                               f"{fix}"] + shown
    closed = [h for h in hits if h.kind in CORE_SIGNS]
    if closed and not any(CORE_LINE.match(g) for g in good):
        return False, lines + [f"error[stop-list]: {len(closed)} of {len(hits)} hit(s) are closed lists ({', '.join(CORE_SIGNS)}), "
                               f"which only the Core lead's line passes: `{SIGN_PREFIX} Core lead, <reason>`"] + shown
    return not errors, lines + [f"stop-list: {len(hits)} hit(s) accepted by {', '.join(f'`{g}`' for g in good)} in "
                                f"{source}:"] + shown


# --- git --------------------------------------------------------------------------------------------------------------

class GitChange(Change):
    def __init__(self, top: Path, prefix: str, base_rev: str, head: str, env: dict | None):
        self.top, self.prefix, self.base_rev, self.head, self.env = top, prefix, base_rev, head, env
        self._blobs: dict[tuple[str, str], str | None] = {}
        out = self.git("-c", "diff.renameLimit=100000", "diff-tree", "-r", "-z", "--name-status", "-M", base_rev,
                       head, "--", prefix or ".")
        toks, i, self.entries = out.split("\0"), 0, []
        while i < len(toks) and toks[i]:
            letter = toks[i][0]
            if letter in "RC":
                old, new = self.rel(toks[i + 1]), self.rel(toks[i + 2])
                i += 3
            else:
                old, new = None, self.rel(toks[i + 1])
                i += 2
            if new is not None:
                self.entries.append(Entry(letter, new, old))
        # Every file judge() can read, in one `git cat-file --batch` (one process per file took 60 ms each): the two
        # lists and the changed .rs files on both sides (enum_defs fetches the files defining a listed enum).
        want = {(s, LIST_REL) for s in ("base", "head")}
        for e in self.entries:
            if e.path.endswith(".rs"):
                want |= {("base", e.old or e.path), ("head", e.path)}
        self.fetch(want)

    def rel(self, p: str) -> str | None:
        return p[len(self.prefix):] if p.startswith(self.prefix) else None

    def git(self, *args: str) -> str:
        p = subprocess.run(["git", "-C", str(self.top), *args], capture_output=True, text=True, env=self.env)
        if p.returncode != 0:
            raise RuntimeError(f"git {' '.join(args[:4])} failed (exit {p.returncode}): {p.stderr.strip()}")
        return p.stdout


    def fetch(self, keys: set[tuple[str, str]]) -> dict[tuple[str, str], str | None]:
        """Read `keys` (side, path) not read yet, in one `git cat-file --batch`."""
        todo = sorted(k for k in keys if k not in self._blobs)
        if todo:
            spec = "".join(f"{self.base_rev if s == 'base' else self.head}:{self.prefix}{p}\n" for s, p in todo)
            r = subprocess.run(["git", "-C", str(self.top), "cat-file", "--batch"], input=spec.encode(),
                               capture_output=True, env=self.env)
            if r.returncode != 0:
                raise RuntimeError(f"git cat-file --batch failed (exit {r.returncode}): {r.stderr.decode().strip()}")
            out, i = r.stdout, 0
            for k in todo:
                nl = out.index(b"\n", i)
                head = out[i:nl].split()
                i = nl + 1
                if len(head) == 3 and head[1] == b"blob":
                    n = int(head[2])
                    self._blobs[k] = out[i:i + n].decode("utf-8", "replace")
                    i += n + 1
                else:  # "<spec> missing", or a tree or submodule at that path: no file
                    self._blobs[k] = None
                    if len(head) == 3:
                        i += int(head[2]) + 1
        return {k: self._blobs[k] for k in keys}

    def read(self, side: str, path: str) -> str | None:
        return self.fetch({(side, path)})[(side, path)]

    def base_names(self, keys: set[str]) -> set[str]:
        if not keys:
            return set()
        args = ["grep", "-h", "-o", "-F"]
        for k in sorted(keys):
            args += ["-e", k]
        p = subprocess.run(["git", "-C", str(self.top), *args, self.base_rev, "--", f"{self.prefix}*.rs"],
                           capture_output=True, text=True, env=self.env)
        if p.returncode not in (0, 1):
            raise RuntimeError(f"git grep over {self.base_rev} failed (exit {p.returncode}): {p.stderr.strip()}")
        return {ln.strip() for ln in p.stdout.splitlines()} & keys

    def files(self, side: str, grep: list[str]) -> set[str]:
        """The .rs files of a side that `git grep -l` arguments `grep` name."""
        rev = self.base_rev if side == "base" else self.head
        p = subprocess.run(["git", "-C", str(self.top), *grep, rev, "--", f"{self.prefix}*.rs"],
                           capture_output=True, text=True, env=self.env)
        if p.returncode not in (0, 1):
            raise RuntimeError(f"git grep over {rev} failed (exit {p.returncode}): {p.stderr.strip()}")
        return {r for ln in p.stdout.splitlines() if (r := self.rel(ln.split(":", 1)[1]))}

    def grep(self, side: str, pattern: str) -> list[str]:
        paths = sorted(self.files(side, ["grep", "-l", "-I", "-E", "-e", pattern]))
        self.fetch({(side, q) for q in paths})
        return paths

    def enum_defs(self, side: str, names: set[str]) -> dict[str, dict[str, list[str]]]:
        if not names:
            return {}
        paths = self.files(side, enum_grep(names))
        got = self.fetch({(side, q) for q in paths})
        return defs_in({q: got[(side, q)] for q in paths}, names)

    def base_items(self) -> set[str]:
        out = self.git("ls-tree", "-r", "--name-only", self.base_rev, "--", f"{self.prefix}runtime/plugin/src/")
        return {m.group(1) for ln in out.splitlines() if (r := self.rel(ln)) and (m := ITEM.match(r))}


def list_only(ws: Path) -> list[str]:
    """Without a base: the list file's own errors and each listed enum's one definition in the working tree."""
    lst = ws / LIST_REL
    if not lst.is_file():
        return [f"{LIST_REL} is missing"]
    head, errors = parse_list(lst.read_text(encoding="utf-8"))
    if not head:
        return errors
    # tracked and untracked (not ignored) files of the working tree, so an uncommitted move is seen as it is
    p = subprocess.run(["git", "-C", str(ws), *enum_grep(set(head)), "--untracked", "--", "*.rs"],
                       capture_output=True, text=True)
    if p.returncode not in (0, 1):
        return errors + [f"git grep in {ws} failed (exit {p.returncode}): {p.stderr.strip()}"]
    texts = {r: (ws / r).read_text(encoding="utf-8", errors="replace") for r in p.stdout.splitlines()}
    defs = defs_in(texts, set(head))
    for name, hint in sorted(head.items()):
        _, why = pick(name, hint, defs.get(name, {}))
        if why:
            errors.append(why)
    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workspace", required=True, type=Path)
    ap.add_argument("--base", default="", help="base revision; empty: no pull request, only the list file is checked")
    ap.add_argument("--census", action="store_true", help="print each counted category's total over the working tree")
    a = ap.parse_args(argv)
    ws = a.workspace.resolve()
    if a.census:
        for kind, (n, files) in census(ws).items():
            print(f"stop-list census: ({kind}) {n} site(s) in {files} file(s)")
        return 0
    if not a.base:
        errors = list_only(ws)
        for e in errors:
            print(f"error[stop-list]: {e}")
        if not errors:
            print("stop-list: no base revision (not a pull request); the watched-enum list is current")
        return 1 if errors else 0
    git = ["git", "-C", str(ws), "rev-parse"]
    top = Path(subprocess.run([*git, "--show-toplevel"], capture_output=True, text=True, check=True).stdout.strip())
    prefix = subprocess.run([*git, "--show-prefix"], capture_output=True, text=True, check=True).stdout.strip()
    with tempfile.TemporaryDirectory(prefix="stop-list-objects-", dir=cap_delta.scratch_dir()) as objdir:
        try:
            tree, base_rev, basis, env = cap_delta.landing_tree(ws, a.base, objdir)
            c = GitChange(top, prefix, base_rev, tree or "HEAD", env)
            notes: list[str] = []
            hits, errors = judge(c, notes)
        except (cap_delta.LandingError, RuntimeError) as e:
            print(f"stop-list: cannot read the landing delta against {a.base}: {e}")
            return 2
    ok, lines = verdict(hits, errors, basis, notes=notes)
    for line in lines:
        print(line)
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # a crash is a tool error (2), never a refusal (1)
        import traceback
        traceback.print_exc()
        print(f"stop-list: tool error: {e!r}")
        sys.exit(2)
