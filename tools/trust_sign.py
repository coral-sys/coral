#!/usr/bin/env python3
"""The trust assumptions' signature check: a pull request that edits a trust assumption needs the Core lead's signature line.

The trust assumptions are the files under trust/assumptions/ (assumption `X` is the file `trust/assumptions/X.md`). A pull request that
changes any of them (added, edited or deleted, compared between the
merge base with `--base` and HEAD) passes only if its body has exactly one line

    Core lead: <name> <CLASS>[, <name> <CLASS>]..., signed at <40-hex sha>

where each CLASS is SAME, NARROWER, STRONGER, WEAKER (a broader premise on an existing assumption: more is trusted) or NEW
(several may share one: `a b NEW`), the assumptions named are
exactly those that the change touches, and the signed commit's own change to
each of them (its sentences removed and added against its merge base with `--base`; an assumption's text stands in long
table lines, so a sentence is the unit) is HEAD's own change. So a later push that edits a signed sentence fails, while a
merge of main (even one bringing another change's edit to another sentence of the same line) or an edit elsewhere
keeps the signature.

The Core lead's other signs are for people to read and stand on lines of their own (`RECORD_LINE`), which are not counted here:

    Core lead: premise <N>, signed at <40-hex sha>
    Core lead: claim text <of what>, signed at <40-hex sha>      (or `Core lead: spec signed at ...`)

The Velocity lander judges them from the Core lead's record, never from the body. A line that mixes one of them with a trust assumption,
or a premise line without its count, is refused. What follows a body's first `late-sign:` line signs another merge (`parts`).

One reading of the body, `signed_assumptions`, serves every caller: `verdict` (lint.sh's ast gate before the merge and
merged_signs.py after it) and needs_sign.py's block in the bar.

A trusted premise (a require_witness rule's `trusted` list, config/lint-rules/: a fact the witness may require without it
counting as an open hole, such as `exp_facts()`) must be a row of the trust ledger, so both are signed the same way:

- each row of the trust ledger the change adds, edits or deletes is the signed item `trust-premise <name>`, `<name>`
  the row's leading name (the first backticked span of its `Premise` cell, `()` dropped), exactly the name
  require_witness matches. A row's signed text leaves out its UNSIGNED_COLUMNS cells (`Who reads it`: which proofs
  read the premise, which changes as code moves);
- each require_witness instance whose `trusted` list or `trusted_ledger` the change adds, edits or removes is the signed
  item `witness-trusted <rule id>`.

The inputs are constrained so this check and verus-lint cannot read different things, and anything else fails closed
(an error, exit 2) instead of being emulated: the verus-lint config's root `include` is exactly `["config/lint-rules"]` and
config/lint-rules is a directory holding only plain files (no subdirectory, symlink or submodule; its direct `*.toml` files
are what verus-lint reads); no rule id is defined twice; the root, the rule files and the ledger are plain files with
no checkout attribute (`text`, `eol`, `working-tree-encoding`, `ident`, `filter`, `crlf`: git's own `check-attr` on
the commit decides, never an emulation of its matcher) and no symlink or file on their path; every `trusted_ledger`
is exactly `{ path = "docs/guarantee/50-trust.md", columns = ["Premise"] }` (ALLOWED_LEDGER: one regular file, so
no directory, `./` or other spelling); every file is read as bytes and decoded as UTF-8 (invalid UTF-8 is an error,
and a lone `\r` is not a line break); every git call's failure is an error. The ledger's rows are read by
`ledger_rows`, a port of verus-lint-ast's `ledger::logical_lines` and `tables` (lines split at `\n` only, a
deeper-indented line after a row continues it; no require_witness rule exists today, so this path waits
for the next witness rule, which also needs a control comparing it with verus-lint itself). A ledger table followed by a
non-blank line, or a name on two rows, is an error.

trust/README.md's own text is not an assumption: cap_delta.py's tcb-text gate already needs the Core lead's signed line
for a change to it outside its generated blocks, so one file has one signature gate.

The line is honor-system text, like the tcb-growth line (cap_delta.py): the check makes the set of names and the commit
mechanical. Without a base (main, the main watcher) there is nothing to compare and the check passes.

The change is measured from its merge base with `--base`, raised to the newest main HEAD already contains
(merge-base(origin/main, HEAD)) when that is newer (`change_base`): the pool bar runs on the head merged into the
current main, and a `--base` pinned at the PR's own older merge base would charge main's commits in between (another
PR's edit of an assumption) to this change. A base off main (a stacked PR's parent branch) is kept.

Where it judges: on main, after the merge (merged_signs.py in coral-main-quick), and nowhere before it. The bar (tools/bar.sh pre-merge) runs it through lint.sh's ast gate with
CORAL_LINT_TRUST_SIGN=advisory: each unsigned item prints one `DISCLOSE: trust-sign <name> ...` line and the gate
passes, and the Velocity lander appends every DISCLOSE line to its disclosure log when the pull request merges, so a
trust change is reported after the merge, never held for a sign. A local lint.sh run (the variable unset) enforces it.

Usage: trust_sign.py --workspace WS --base REV   (body: CORAL_PR with gh or GH_TOKEN, else CORAL_PR_BODY)
Exit status: 0 pass, 1 refused, 2 a tool error.
"""

from __future__ import annotations

import argparse
import difflib
import functools
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import claim_reach  # noqa: E402

ASSUMPTIONS_DIR = "trust/assumptions"
# A commit from before the assumptions' folder moved keeps them here, and its texts name the places of then. The change that moves them is compared, and so is a branch that
# began before it: the assumptions are read where each commit has them (assumptions_dir), and a path that moved is read as its place of today (as_today).
EARLIER_ASSUMPTIONS_DIRS = ("trust/rows", "core/tcb/TRUSTED.d")  # the newest first
# A whole path is replaced before its last part: each of EARLIER_ASSUMPTIONS_DIRS becomes ASSUMPTIONS_DIR, and the oldest one's bare last name the last part of that.
MOVED = (*((was, ASSUMPTIONS_DIR) for was in EARLIER_ASSUMPTIONS_DIRS[::-1]), ("TRUSTED.d", "assumptions"), ("core/tcb/TRUSTED.md", "trust/README.md"),
         ("docs/guarantee.d", "docs/guarantee"), ("docs/guarantee.md", "docs/guarantee/README.md"))
CLASSES = ("SAME", "NARROWER", "STRONGER", "WEAKER", "NEW")
LINT_ROOT = "verus-lint.toml"  # the verus-lint config's root file
LINT_DIR = "config/lint-rules"  # its one include: the rule-instance directory
EARLIER_LINT_DIR = "verus-lint.d"  # where a commit from before its move has it (lint_dir)
WITNESS_KIND = "require_witness"
# The one trust ledger a require_witness `trusted_ledger` may name, spelled exactly so: one regular file, one column.
# Any other value (another file or column, a directory, `./` or another case) is refused, so the ledger trust_sign
# signs is the ledger verus-lint reads.
ALLOWED_LEDGER = {"path": "docs/guarantee/50-trust.md", "columns": ["Premise"]}
BLOB_MODES = ("100644", "100755")  # git tree modes of a regular file; 120000 is a symlink, 040000 a directory
PREMISE_ITEM = "trust-premise"  # `trust-premise <name>`: a trust ledger row's signed item
TRUSTED_ITEM = "witness-trusted"  # `witness-trusted <rule id>`: a require_witness instance's `trusted` and ledger
ITEMS = (PREMISE_ITEM, TRUSTED_ITEM)  # the signed items written as two tokens: kind and name
UNSIGNED_COLUMNS = ("Who reads it",)  # trust ledger cells a row's signed text leaves out
# Rust's `char::is_whitespace` (the Unicode White_Space property), which verus-lint's `trim` uses; Python's
# `str.strip()` also strips U+001C..U+001F, which Rust keeps.
RUST_WS = "\t\n\x0b\x0c\r \x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a" \
          "\u2028\u2029\u202f\u205f\u3000"
MAIN_REF = "origin/main"  # change_base: the newest main HEAD contains
SIGN_LINE = re.compile(r"^Core lead:\s*(?P<names>.*?),?\s+signed at\s+(?P<sha>[0-9a-fA-F]+)\.?$")
# A `Core lead:` line that signs something other than trust assumptions: open premises, claim text, or a spec (the Core lead's record kinds that
# nothing reads from the body). Without this a premise line counts as a second trust line.
RECORD_LINE = re.compile(r"^core lead:\s*(?:(?P<premise>premises?)|(?:the\s+)?claim text|spec)(?![\w/-])", re.I)
PREMISE_COUNT = re.compile(r"(?:^core lead:\s*|[\s,])premises?:?\s+\+?\d+(?![\w./-])", re.I)  # `premise <N>`, anywhere on a line
CLASS_WORD = re.compile(rf"(?<![\w-])(?:{'|'.join(CLASSES)})(?![\w-])")  # whatever punctuation is beside it
PREMISE_FORM = "Core lead: premise <N>, signed at <sha>"
LATE = re.compile(r"^[\s`>*-]*late-sign:\s*([0-9a-f]{40})\b.*$", re.M | re.I)  # merged_signs.py: a refused merge's sign, given late


def git(ws: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(ws), *args], capture_output=True, text=True)


def git_bytes(ws: Path, *args: str) -> bytes:
    """`git args` run in `ws`, its standard output as bytes (no newline translation); a failure is an error (raised)."""
    p = subprocess.run(["git", "-C", str(ws), *args], capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {p.stderr.decode(errors='replace').strip()}")
    return p.stdout


def ls_tree(ws: Path, rev: str, spec: str, full_tree: bool = False, deep: bool = False) -> list[tuple[str, str, str]]:
    """`git ls-tree` of `spec` at `rev` (relative to the workspace, or to the repository root with `full_tree`): each
    entry's (path, mode, object), with `deep` each file below it. A path that is not valid UTF-8 is an error (raised)."""
    out = []
    args = ["ls-tree", "-z", *(["--full-tree"] if full_tree else []), *(["-r"] if deep else []), rev, "--", spec]
    for e in git_bytes(ws, *args).split(b"\0"):
        if not e:
            continue
        meta, name = e.split(b"\t", 1)
        mode, _, obj = decode(meta, f"a git tree entry at {rev[:12]}").split(" ")
        out.append((decode(name, f"a path under {spec} at {rev[:12]}"), mode, obj))
    return out


def tree_entry(ws: Path, rev: str, path: str, full_tree: bool = False) -> tuple[str, str] | None:
    """The (mode, object) of `path` (relative to the workspace, or to the repository root with `full_tree`) in `rev`'s
    tree, None when it has none. Each component on the way must be a directory, not a symlink or a file (git does not
    follow a symlink; verus-lint would): an error (raised)."""
    parts = path.split("/")
    for k in range(1, len(parts)):
        up = "/".join(parts[:k])
        mode = next((m for name, m, _ in ls_tree(ws, rev, up, full_tree) if name == up), None)
        if mode is None:
            return None
        if mode != "040000":
            raise RuntimeError(f"{up} at {rev[:12]} is not a directory (git mode {mode}): {path} must be a plain path")
    return next(((m, o) for name, m, o in ls_tree(ws, rev, path, full_tree) if name == path), None)


def cat_blobs(ws: Path, objs: list[str]) -> list[bytes]:
    """The contents of blobs `objs`, read by one `git cat-file --batch` (one process for a whole directory)."""
    if not objs:
        return []
    p = subprocess.run(["git", "-C", str(ws), "cat-file", "--batch"], input=b"".join(o.encode() + b"\n" for o in objs),
                       capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"git cat-file --batch failed: {p.stderr.decode(errors='replace').strip()}")
    out, data, at = [], p.stdout, 0
    for o in objs:
        nl = data.index(b"\n", at)
        head = data[at:nl].decode().split(" ")
        if len(head) != 3 or head[1] != "blob":
            raise RuntimeError(f"git cat-file --batch: {o} is not a blob ({' '.join(head)})")
        size = int(head[2])
        out.append(data[nl + 1:nl + 1 + size])
        at = nl + 1 + size + 1
    return out


def decode(data: bytes, where: str) -> str:
    """`data` decoded as UTF-8; invalid UTF-8 is an error (raised)."""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as e:
        raise RuntimeError(f"{where} is not valid UTF-8: {e}") from e


# Attributes that change a file between its blob and its checkout (line endings, encoding, keyword or filter
# expansion): on a file both this check and verus-lint read, either would read other bytes than the other.
CHECKOUT_ATTRS = ("text", "eol", "working-tree-encoding", "ident", "filter", "crlf")


@functools.lru_cache(maxsize=None)
def checkout_attributes(ws: Path, commit: str, paths: tuple[str, ...]) -> None:
    """Refuse when git gives any of `paths` (relative to the workspace) a CHECKOUT_ATTRS attribute at `commit` (a
    resolved commit), by any `.gitattributes` in the commit's tree, directly or through a macro: set, unset, or any
    value, the literal value `unspecified` included. Git itself decides, never an emulation of its patterns, escapes
    and macros: `git check-attr --cached --all` on a temporary index read from the commit (`read-tree`), so the
    attributes are the commit's own, never the working tree's or the real index's (git 2.39 has both;
    `check-attr --source` needs 2.40). `--all` lists only the attributes a line gives, so `eol=unspecified`, which a
    named query prints like no attribute, is listed and refused. Every git failure, or output naming a path not asked
    about, is an error (raised).

    `$GIT_DIR/info/attributes` (the highest precedence) and the user's and system attributes files also apply: they
    can add an attribute (a refusal) or turn an in-tree one off (`!eol` or `eol=unspecified` there hides a
    `.gitattributes` line), so the check relies on the runner's git configuration and `$GIT_DIR` not being controlled
    by the pull request. (cap_delta.py runs verus-lint on `git archive` output, where `export-subst` and
    `export-ignore` also change files: an enforcing run moved onto an archive must refuse those two as well.)"""
    if not paths:
        return
    with tempfile.TemporaryDirectory() as tmp:
        env = {**os.environ, "GIT_INDEX_FILE": str(Path(tmp) / "index")}

        def run(args: list[str], stdin: bytes | None = None) -> bytes:
            p = subprocess.run(["git", "-C", str(ws), *args], input=stdin, capture_output=True, env=env)
            if p.returncode != 0:
                raise RuntimeError(f"git {' '.join(args)} failed: {p.stderr.decode(errors='replace').strip()}")
            return p.stdout

        run(["read-tree", commit])
        got = run(["check-attr", "--cached", "-z", "--all", "--stdin"],
                  b"".join(path.encode() + b"\0" for path in paths))
    out = got.split(b"\0")
    if out[-1:] != [b""] or (len(out) - 1) % 3:
        raise RuntimeError(f"git check-attr at {commit[:12]}: unexpected output {got[:200]!r}")
    for k in range(0, len(out) - 1, 3):
        path, attr, info = (decode(f, f"git check-attr output at {commit[:12]}") for f in out[k:k + 3])
        if path not in paths:
            raise RuntimeError(f"git check-attr at {commit[:12]}: output names {path!r}, not a path asked about")
        if attr in CHECKOUT_ATTRS:
            raise RuntimeError(f"{path} at {commit[:12]} has the checkout attribute `{attr}` ({info}; git check-attr): "
                               "a .gitattributes gives it, so its checkout, which verus-lint reads, could differ from "
                               "the blob this check reads")


def show(ws: Path, rev: str, path: str) -> str | None:
    """`path` (relative to the workspace) at `rev`, read as bytes and decoded as UTF-8 (no newline translation, so a
    lone `\r` stays one); None when it does not exist there. A symlink, a directory or invalid UTF-8 is an error
    (raised): every file this check reads must be the plain file the other tools read."""
    entry = tree_entry(ws, rev, path)
    if entry is None:
        return None
    mode, obj = entry
    if mode not in BLOB_MODES:
        raise RuntimeError(f"{path} at {rev[:12]} is not a regular file (git mode {mode}; 120000 is a symlink)")
    return decode(git_bytes(ws, "cat-file", "blob", obj), f"{path} at {rev[:12]}")


def rust_lines(text: str) -> list[str]:
    """`text.lines()` in Rust: split at `\n` only (never U+2028, `\x0b` or the other line breaks `splitlines` takes),
    a trailing `\r` dropped from each line, no empty last line after a final `\n`."""
    parts = text.split("\n")
    if parts and parts[-1] == "":
        parts.pop()
    return [p[:-1] if p.endswith("\r") else p for p in parts]


def logical_lines(text: str) -> list[tuple[int, str]]:
    """verus-lint-ast's `ledger::logical_lines`: each line right after a table row (a line starting with `|` after its
    indentation) or after one of its continuations, that is not blank and is indented deeper (in bytes) than the row's
    first line, is joined to it with one space, its whitespace trimmed; `(1-based first line, text)`."""
    out: list[tuple[int, str]] = []
    row: int | None = None  # the indentation of the row the last line belongs to, while that line is a row's
    for i, line in enumerate(rust_lines(text)):
        ind = len(line.encode()) - len(line.lstrip(RUST_WS).encode())
        if row is not None and line.strip(RUST_WS) and ind > row and out:
            n, last = out[-1]
            out[-1] = (n, f"{last} {line.strip(RUST_WS)}")
            continue
        row = ind if line.lstrip(RUST_WS).startswith("|") else None
        out.append((i + 1, line))
    return out


def md_tables(text: str) -> list[tuple[list[str], list[tuple[int, list[str]]], str | None]]:
    """verus-lint-ast's `ledger::tables` over [`logical_lines`]: each table as (header cells, body rows as (line, cells),
    the line that ended it: None at the end of the text, else the non-table line right after it)."""
    def cells(line: str) -> list[str]:
        return [c.strip(RUST_WS) for c in line.strip(RUST_WS).strip("|").split("|")]
    out: list[tuple[list[str], list[tuple[int, list[str]]], str | None]] = []
    cur: tuple[list[str], list[tuple[int, list[str]]]] | None = None
    saw_sep = False
    for n, line in logical_lines(text):
        if not line.lstrip(RUST_WS).startswith("|"):
            if cur is not None:
                out.append((cur[0], cur[1], line))
                cur = None
            continue
        c = cells(line)
        if cur is None:
            cur, saw_sep = (c, []), False
        elif not saw_sep and all(x and all(ch in "-: " for ch in x) for x in c):
            saw_sep = True
        else:
            cur[1].append((n, c))
    if cur is not None:
        out.append((cur[0], cur[1], None))
    return out


def ledger_rows(text: str, columns: list[str], where: str) -> dict[str, str]:
    """The rows of a trust ledger's text, as require_witness reads them: for each table with one of `columns`, each
    body row's leading name (the first backticked span of its cell in that column, `()` and arguments dropped) and its
    signed text (its cells under their headers, UNSIGNED_COLUMNS left out). A ledger table ended by a non-blank line
    (which verus-lint would not join: a continuation is indented deeper than its row) or a name on two rows is an error
    (raised); `where` names the ledger in the message."""
    out: dict[str, str] = {}
    for header, rows, ended_by in md_tables(text):
        cols = [header.index(c) for c in columns if c in header]
        if not cols:
            continue
        if ended_by is not None and ended_by.strip(RUST_WS):
            raise RuntimeError(f"{where}: the trust ledger table is followed by the non-blank line {ended_by!r}: put a "
                               "blank line after it (a row's continuation is indented deeper than the row)")
        for n, cells in rows:
            for i in cols:
                spans = (cells[i] if i < len(cells) else "").split("`")[1::2]
                if not spans:
                    continue
                name = spans[0].split("(")[0].strip(RUST_WS)
                if name in out:
                    raise RuntimeError(f"{where}: trusted premise `{name}` has two rows (line {n})")
                out[name] = "".join(f"{h}: {cells[k] if k < len(cells) else ''}\n" for k, h in enumerate(header)
                                    if h not in UNSIGNED_COLUMNS)
    return out


def witness_trusted(ws: Path, rev: str) -> dict[str, str]:
    """[`config_trusted`] at `rev`, resolved to its commit first (so a cached result is never a moved ref's)."""
    return config_trusted(ws, git_bytes(ws, "rev-parse", "--verify", f"{rev}^{{commit}}").decode().strip())


def lint_dir(ws: Path, rev: str) -> str:
    """The folder in which `rev` keeps the rule instances: LINT_DIR, or its earlier place (claim_reach.home, which refuses files at both)."""
    at = claim_reach.homes(ws, rev, whole=False)[f"coral/{LINT_DIR}"]
    return EARLIER_LINT_DIR if at == f"coral/{EARLIER_LINT_DIR}" else LINT_DIR


@functools.lru_cache(maxsize=None)
def config_trusted(ws: Path, rev: str) -> dict[str, str]:
    """Each require_witness instance of the verus-lint config at `rev` that has a `trusted` list or a `trusted_ledger`,
    and the canonical text of the two (sorted JSON). The config must be what trust_sign reads whole: the root file's
    `include` is exactly that directory (lint_dir), no file under it (or the root) is a symlink, and every such instance's
    `trusted_ledger` is exactly ALLOWED_LEDGER. Anything else, or a file that does not parse, is an error (raised)."""
    root = show(ws, rev, LINT_ROOT)
    if root is None:
        return {}  # no config root: verus-lint reads no rule instance, so none trusts anything
    at = lint_dir(ws, rev)
    d = tree_entry(ws, rev, at)
    if d is None or d[0] != "040000":
        raise RuntimeError(f"{at} at {rev[:12]} must be the rule-instance directory, but its git mode is "
                           f"{d[0] if d else 'none'}: verus-lint would read a file of that name as one config file")
    # verus-lint reads the `*.toml` files directly in the directory (Rust's `extension() == "toml"`), nothing below it.
    entries = ls_tree(ws, rev, f"{at}/")
    for path, mode, _ in entries:
        if mode not in BLOB_MODES:
            raise RuntimeError(f"{path} at {rev[:12]} is not a regular file (git mode {mode}; 040000 is a directory, "
                               "120000 a symlink): only plain files may sit in the rule-instance directory")
    tomls = sorted((path, obj) for path, _, obj in entries
                   if path.rsplit("/", 1)[-1].endswith(".toml") and path.rsplit("/", 1)[-1] != ".toml")
    checkout_attributes(ws, rev, (LINT_ROOT, *(path for path, _ in tomls)))
    blobs = cat_blobs(ws, [obj for _, obj in tomls])
    files = [(LINT_ROOT, root)] + [(path, decode(b, f"{path} at {rev[:12]}")) for (path, _), b in zip(tomls, blobs)]
    out: dict[str, str] = {}
    seen: dict[str, str] = {}
    for path, text in files:
        try:
            doc = tomllib.loads(text)
        except tomllib.TOMLDecodeError as e:
            raise RuntimeError(f"{path} at {rev[:12]} does not parse: {e}") from e
        if path == LINT_ROOT and doc.get("include") != [at]:
            raise RuntimeError(f"{LINT_ROOT} at {rev[:12]}: `include` is {doc.get('include')!r}, not exactly "
                               f"[\"{at}\"]: a rule instance outside {at} would go unread by this check")
        for rid, r in doc.get("ast", {}).get("rules", {}).items():
            if rid in seen:
                raise RuntimeError(f"rule `{rid}` is defined in both {seen[rid]} and {path} at {rev[:12]}")
            seen[rid] = path
            if not (isinstance(r, dict) and r.get("kind", rid) == WITNESS_KIND
                    and ("trusted" in r or "trusted_ledger" in r)):
                continue
            if r.get("trusted_ledger") != ALLOWED_LEDGER:
                raise RuntimeError(f"{path} at {rev[:12]}: rule `{rid}` has `trusted_ledger` "
                                   f"{r.get('trusted_ledger')!r}; the only trust ledger is {ALLOWED_LEDGER!r}")
            out[rid] = json.dumps({"trusted": r.get("trusted"), "trusted_ledger": r.get("trusted_ledger")},
                                  sort_keys=True) + "\n"
    return out


def trust_ledgers(ws: Path, revs: list[str]) -> list[tuple[str, tuple[str, ...]]]:
    """The trust ledger, (path, columns), when a require_witness instance at any of `revs` trusts a premise; else none.
    [`witness_trusted`] refuses every other ledger, so this is ALLOWED_LEDGER or nothing."""
    if any(witness_trusted(ws, rev) for rev in revs):
        return [(ALLOWED_LEDGER["path"], tuple(ALLOWED_LEDGER["columns"]))]
    return []


def premise_rows(ws: Path, rev: str, ledgers: list[tuple[str, tuple[str, ...]]] | None = None) -> dict[str, str]:
    """Each trust ledger row at `rev` ([`ledger_rows`]) of `ledgers` (default: those declared at `rev`), by name. The
    ledger is read as a plain file ([`show`]); one missing at `rev` has no rows there, so every row of it reads as
    added or deleted. A name on two rows is an error (raised)."""
    out: dict[str, str] = {}
    commit = git_bytes(ws, "rev-parse", "--verify", f"{rev}^{{commit}}").decode().strip()
    for path, columns in (trust_ledgers(ws, [rev]) if ledgers is None else ledgers):
        text = show(ws, commit, path)
        if text is not None:
            checkout_attributes(ws, commit, (path,))
            out.update(ledger_rows(text, list(columns), f"{path} at {rev[:12]}"))
    return out


def assumption_text(ws: Path, rev: str, name: str, ledgers: list[tuple[str, tuple[str, ...]]] | None = None, moved: bool = False) -> str | None:
    """The text of `name` at `rev`: its file's text, as_today if `moved`; for `trust-premise <name>`, its signed text in `ledgers` ([`premise_rows`]); for `witness-trusted <rule>`, the
    instance's canonical `trusted` and ledger."""
    if name.startswith(PREMISE_ITEM + " "):
        return premise_rows(ws, rev, ledgers).get(name[len(PREMISE_ITEM) + 1:])
    if name.startswith(TRUSTED_ITEM + " "):
        return witness_trusted(ws, rev).get(name[len(TRUSTED_ITEM) + 1:])
    text = show(ws, rev, f"{assumptions_dir(ws, rev)}/{name}.md")
    return as_today(text) if moved and text is not None else text


def as_today(text: str) -> str:
    """`text` with each path of MOVED as the place that it has today, so that a text which only follows a move is the same text."""
    for was, now in MOVED:
        text = re.sub(rf"(?<![\w-]){re.escape(was)}(?![\w-])", now, text)
    return text


def assumptions_dir(ws: Path, rev: str) -> str:
    """The folder in which `rev` keeps the trust assumptions: the first of ASSUMPTIONS_DIR and its earlier places that it has; ASSUMPTIONS_DIR where it has none at all.
    A commit with a page under trust/ and none of these folders is an error (raised): read as empty, what it trusts would be held against nothing."""
    for at in (ASSUMPTIONS_DIR, *EARLIER_ASSUMPTIONS_DIRS):
        if tree_entry(ws, rev, at) is not None:
            return at
    stray = [path for path, *_ in ls_tree(ws, rev, "trust/", deep=True) if path.endswith(".md") and path != "trust/README.md"]
    if stray:
        raise RuntimeError(f"{rev[:12]}: {stray[0]} stands under trust/, and the trust assumptions in none of the places {', '.join((ASSUMPTIONS_DIR, *EARLIER_ASSUMPTIONS_DIRS))}")
    return ASSUMPTIONS_DIR


def crosses(ws: Path, *revs: str) -> bool:
    """Whether these commits keep the trust assumptions in different folders. Only a comparison that crosses the move takes a path that moved for the same text (as_today):
    once both sides have the assumptions at one place, each byte counts, and the old name written into one asks like any other word."""
    return len({assumptions_dir(ws, r) for r in revs}) > 1


def assumptions_at(ws: Path, rev: str, moved: bool) -> dict[str, tuple[str, str]]:
    """{each file of the trust assumptions at `rev`, by its path in their folder: its mode and its text (as_today if `moved`)}."""
    at = f"{assumptions_dir(ws, rev)}/"
    files = ls_tree(ws, rev, at, deep=True)
    return {path[len(at):]: (mode, as_today(text) if moved else text)
            for (path, mode, _), blob in zip(files, cat_blobs(ws, [obj for *_, obj in files])) for text in [decode(blob, f"{path} at {rev[:12]}")]}


def sentences(text: str) -> list[str]:
    """`text` split into sentences, line by line: an assumption's table lines are long, so a sentence (ending at `.` or `;`
    before whitespace) is the unit a change touches. Two changes that edit different sentences of one line do not
    touch each other's delta. A table row that goes on over indented lines has the sentences of the same row in one line."""
    out: list[str] = []
    for _, line in logical_lines(text):
        out.extend(part for part in re.split(r"(?<=[.;])\s+", line) if part)
    return out


def assumption_delta(ws: Path, base: str, rev: str, name: str,
              ledgers: list[tuple[str, tuple[str, ...]]] | None = None, moved: bool = False) -> list[str]:
    """What `rev` itself changes in `name`: the sorted removed and added sentences ([`sentences`]) of its text
    between the merge base of `base` and `rev`, and `rev`. A merge of main that brings another change's edit to the
    same one (another sentence, even of the same line) changes both sides of this diff alike, so the change's own
    delta is the same before and after it; an edit to one of the change's own sentences changes it."""
    mb = git(ws, "merge-base", base, rev)
    if mb.returncode != 0:
        raise RuntimeError(f"no merge base of {base} and {rev}: {mb.stderr.strip()}")
    moved = moved or crosses(ws, mb.stdout.strip(), rev)
    a = sentences(assumption_text(ws, mb.stdout.strip(), name, ledgers, moved) or "")
    b = sentences(assumption_text(ws, rev, name, ledgers, moved) or "")
    return sorted(ln for ln in difflib.unified_diff(a, b, lineterm="", n=0)
                  if ln[:1] in "+-" and not ln.startswith(("+++", "---")))


def touched_assumptions(ws: Path, base: str, head: str) -> list[str]:
    """The assumptions whose text differs between `base` and `head`; trust ledger rows over the ledgers either declares."""
    moved = crosses(ws, base, head)
    old_r, new_r = assumptions_at(ws, base, moved), assumptions_at(ws, head, moved)
    rows = {f.removesuffix(".md") for f in {*old_r, *new_r} if old_r.get(f) != new_r.get(f)}
    ledgers = trust_ledgers(ws, [base, head])
    old_p, new_p = premise_rows(ws, base, ledgers), premise_rows(ws, head, ledgers)
    rows |= {f"{PREMISE_ITEM} {n}" for n in set(old_p) | set(new_p) if old_p.get(n) != new_p.get(n)}
    old_w, new_w = witness_trusted(ws, base), witness_trusted(ws, head)
    rows |= {f"{TRUSTED_ITEM} {r}" for r in set(old_w) | set(new_w) if old_w.get(r) != new_w.get(r)}
    return sorted(rows)


def parse_signed(spec: str) -> tuple[dict[str, str] | None, str]:
    """`a NEW, b c SAME` -> {a: NEW, b: SAME, c: SAME}; None and why when malformed."""
    if "(" in spec or ")" in spec:
        # A note in parentheses split into tokens reads as names with no class.
        return None, "a note in parentheses is not part of the signed line; notes go on their own line below"
    named: dict[str, str] = {}
    pending: list[str] = []
    toks = [t.strip("`") for t in re.split(r"[\s,]+", spec.strip())]
    toks = [t for t in toks if t]
    i = 0
    while i < len(toks):
        tok = toks[i]
        i += 1
        if tok in ITEMS:  # `trust-premise <name>`, `witness-trusted <rule>`: one item each
            if i >= len(toks) or toks[i] in CLASSES:
                return None, f"{tok} names no entry"
            tok = f"{tok} {toks[i]}"
            i += 1
        if tok in CLASSES:
            if not pending:
                return None, f"class {tok} names no assumption"
            for r in pending:
                if r in named:
                    return None, f"{r} is named twice"
                named[r] = tok
            pending = []
        else:
            pending.append(tok)
    if pending:
        return None, f"name(s) {' '.join(pending)} carry no class ({'|'.join(CLASSES)})"
    if not named:
        return None, "the line names no assumption"
    return named, ""


def parts(body: str) -> tuple[str, dict[str, str]]:
    """(the body's own part, {refused merge: the signed lines below its `late-sign:` line})."""
    at = list(LATE.finditer(body))
    ends = [m.start() for m in at[1:]] + [len(body)]
    return body[:at[0].start()] if at else body, {m[1].lower(): body[m.end():e] for m, e in zip(at, ends)}


def record_line(line: str) -> tuple[bool, str]:
    """Whether a `Core lead:` line signs something other than trust assumptions (RECORD_LINE), and why it is refused, or "". A class
    word outside parentheses makes it a trust line too, and such a mix is refused, whichever comes first."""
    bare, before = line, ""
    while bare != before:  # notes in parentheses, the innermost first
        bare, before = re.sub(r"\([^()]*\)", " ", bare), bare
    m = RECORD_LINE.match(bare)
    if (m or PREMISE_COUNT.search(bare)) and CLASS_WORD.search(bare):
        return bool(m), (f"it mixes trust assumptions with another sign; write two lines, one with every trust assumption and its class, and "
                         f"one for the rest, for example `{PREMISE_FORM}`")
    if m and m["premise"] and not PREMISE_COUNT.match(bare):
        return True, f"a premise line gives the number of premises: `{PREMISE_FORM}`"
    return bool(m), ""


def lead_lines(body: str) -> list[str]:
    """Every `Core lead:` line of the body's own part (backticks and surrounding whitespace ignored)."""
    lines = (line.strip().strip("`").strip() for line in parts(body)[0].splitlines())
    return [t for t in lines if t.lower().startswith("core lead:")]


def sign_lines(body: str) -> list[str]:
    """The `Core lead:` lines that sign trust assumptions: all but the RECORD_LINE ones."""
    return [t for t in lead_lines(body) if not record_line(t)[0]]


def signed_assumptions(body: str) -> tuple[dict[str, str] | None, str, str]:
    """What the body signs: (the trust assumptions with their classes, the sha as written, ""), or (None, "", why it signs none). The
    one reading of the body for every caller; whether the names and the sha are this change's is [`verdict`]'s part."""
    for t in lead_lines(body):
        if why := record_line(t)[1]:
            return None, "", f"the body's line `{t}`: {why}"
    got = sign_lines(body)
    if len(got) != 1:
        return None, "", (f"the body has {len(got)} `Core lead:` lines for trust assumptions, not exactly one"
                          + (f" (one line names every one): {'; '.join(f'`{t}`' for t in got)}" if got else ""))
    m = SIGN_LINE.match(got[0])
    if not m:
        return None, "", f"the body's line `{got[0]}` is not in the form `Core lead: <name> <CLASS>[, ...], signed at <sha>`"
    named, why = parse_signed(m["names"])
    return (named, m["sha"].lower(), "") if named is not None else (None, "", f"the body's line `{got[0]}`: {why}")


def have_commit(ws: Path, sha: str) -> bool:
    if git(ws, "cat-file", "-e", f"{sha}^{{commit}}").returncode == 0:
        return True
    # A shallow CI checkout fetches the signed commit on demand.
    git(ws, "fetch", "--no-tags", "--depth=1", "origin", sha)
    return git(ws, "cat-file", "-e", f"{sha}^{{commit}}").returncode == 0


def have_history(ws: Path, base: str, sha: str) -> bool:
    """Whether `base` and the signed commit `sha` have a merge base here. A shallow CI checkout (depth 2: the PR's merge
    commit and its parents) lacks the signed commit's history, so it deepens both sides until one shows up."""
    for n in (0, 200, 1000, 5000):
        if n:
            git(ws, "fetch", "--no-tags", f"--deepen={n}", "origin", sha, base)
        if git(ws, "merge-base", base, sha).returncode == 0:
            return True
    return False


def change_base(ws: Path, base: str, head: str, main_ref: str = MAIN_REF) -> str:
    """The commit `head`'s own change is measured from: merge-base(base, head), or merge-base(main_ref, head) (the
    newest main `head` already contains) when the first is its ancestor. Main's commits that `head` contains are main's,
    never the change's: the pool bar's merge of the PR into a newer main, or a PR that merged main, with an older
    `base`. A base that is not an ancestor of that main (a stacked PR's parent branch) is kept."""
    mb = git(ws, "merge-base", base, head)
    if mb.returncode != 0:
        raise RuntimeError(f"no merge base of {base} and {head}: {mb.stderr.strip()}")
    mb_sha = mb.stdout.strip()
    newest = git(ws, "merge-base", main_ref, head)
    if newest.returncode == 0 and newest.stdout.strip() != mb_sha and \
            git(ws, "merge-base", "--is-ancestor", mb_sha, newest.stdout.strip()).returncode == 0:
        return newest.stdout.strip()
    return mb_sha


def verdict(ws: Path, base: str, head: str, read_body, landed: bool = False) -> tuple[bool, list[str]]:
    """Whether the change passes, and the lines to print. `read_body()` gives (body, source), body None when it cannot
    be read (source says why); it is called only when a signed item changed (reading it can need the network). `landed`: `head` is a
    commit of main and `base` its parent, the change itself (merged_signs.py); change_base would raise it to `head`."""
    base = base if landed else change_base(ws, base, head)
    names = touched_assumptions(ws, base, head)
    if not names:
        return True, ["trust-sign: no trust assumption changes (trust/assumptions/), no changed "
                      "trust ledger row and no changed require_witness `trusted` or `trusted_ledger`"]
    want = f"Core lead: {', '.join(f'{r} <{chr(124).join(CLASSES)}>' for r in names)}, signed at <head sha>"
    body, source = read_body()
    fix = f"Ask the Core lead to review the change; once they sign it, put this line in the body:\n  {want}"
    pre = f"error[trust-sign]: this change edits trust assumption(s) {', '.join(names)}"
    from cap_delta import NO_CREDENTIALS  # noqa: PLC0415 -- as main()'s read_pr_body import
    if body is None and source == NO_CREDENTIALS:  # a pool host has no credentials: not a failed read
        return False, [f"{pre}; {source}. {fix}"]
    if body is None:
        return False, [f"{pre} and the pull request body cannot be read ({source}). Run with CORAL_PR=<number> "
                       f"GH_TOKEN=$(gh auth token), or CORAL_PR_BODY. {fix}"]
    named, sha, why = signed_assumptions(body)
    if named is None:
        return False, [f"{pre}; {why} ({source}). {fix}"]
    if sorted(named) != names:
        missing, extra = sorted(set(names) - set(named)), sorted(set(named) - set(names))
        return False, [f"{pre}; the signed line names {', '.join(sorted(named))} (missing: {', '.join(missing) or '-'}"
                       f"; not touched: {', '.join(extra) or '-'}). {fix}"]
    if len(sha) != 40:
        return False, [f"{pre}; signed at `{sha}`: use the full 40-character commit sha"]
    if not have_commit(ws, sha):
        return False, [f"{pre}; signed at {sha}, a commit this repository does not have"]
    if not have_history(ws, base, sha):
        return False, [f"{pre}; signed at {sha}, which shares no history with the base {base[:12]} here (deepened "
                       f"5000 commits): sign a commit of this pull request"]
    # The signed commit's own change to each one must be the head's own change: a later push that edits a signed one
    # changes the head's delta; a merge of main (other assumptions' or paragraphs' edits landing) does not.
    ledgers = trust_ledgers(ws, [base, head])
    moved = crosses(ws, base, sha, head)  # signed before the move and judged behind it: the same change says today's places
    stale = [r for r in names if assumption_delta(ws, base, sha, r, ledgers, moved) != assumption_delta(ws, base, head, r, ledgers, moved)]
    if stale:
        return False, [f"{pre}; assumption(s) {', '.join(stale)} changed after the signed commit {sha[:12]} (a later push "
                       f"edited a signed one): the Core lead signs the new head. {fix}"]
    return True, [f"trust-sign: assumptions {', '.join(f'{r} {named[r]}' for r in names)} signed by the Core lead at "
                  f"{sha[:12]} ({source}); their own change is unchanged since"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workspace", required=True, type=Path)
    ap.add_argument("--base", default="", help="base revision; empty: nothing to compare, passes")
    ap.add_argument("--head", default="HEAD")
    a = ap.parse_args(argv)
    if not a.base:
        print("trust-sign: no base; nothing to compare")
        return 0
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from cap_delta import read_pr_body  # noqa: PLC0415
    try:
        ok, lines = verdict(a.workspace, a.base, a.head, read_pr_body)
        # CORAL_LINT_TRUST_SIGN=advisory (tools/bar.sh pre-merge): each unsigned item is
        # disclosed as one `DISCLOSE: trust-sign <name> ...` line (lint.sh does not fail the gate on it)
        if not ok and os.environ.get("CORAL_LINT_TRUST_SIGN", "") == "advisory":
            rows = touched_assumptions(a.workspace, a.base, a.head)
            lines += [f"DISCLOSE: trust-sign {r} trust assumption changed; no matching `Core lead: <row> <CLASS>, signed at "
                      f"<sha>` line" for r in rows]
    except RuntimeError as e:
        print(f"trust-sign: {e}")
        return 2
    for line in lines:
        print(line)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
