#!/usr/bin/env python3
"""bar.sh's main-drift judge: does main, which moved past the bar's base, add code that names an item this diff
redeclares? Prints one finding per line (bar.sh joins them), nothing when none.

Two rules, both over code only: a name inside a comment (`//`, `///`, `//!`, `/* */`, nested or spanning lines), a
string or a char literal is no reference. Each file is tokenized whole at the side the lines come from
(contract_items.tokens), so a block comment or raw string opened above a hunk still counts as one; a file that does
not tokenize falls back to a per-line strip of comments and strings.

- Shared files (`--overlap`, the .rs files both this diff and main edit): fails when main's added lines name an item
  whose declaration line this diff removes or rewrites there (`fn`, `struct`, `enum`, `const`, `static`, `type`,
  `trait`, `mod`, `macro_rules!` followed by the item's name on a removed line), as an identifier token.
- Edited crates (`--crate c=dir`, every .rs file main adds lines to under dir, edited by this diff or not): fails when
  main's added lines name a pub item whose shape the diff changes (`--shape-items`, affected.py's `crate:name` list),
  found the way contract_items.find finds a caller in a dependent: `T::f` as a path `T::f` (a `T::new` change is not
  `U::new`), `T.m` as `.m` or `::m` in a file that also names `T`, `.field` as `.field`, a free name as the token. A
  crate whose change the judge cannot read (`crate:*`) counts every added line, unless it is a leaf (`--leaf c`: no
  workspace crate depends on it, affected.py's leaf_crates=, so only its own files can name its items): then it fails
  only when main's added lines in it name an item the diff touches there (declared on a line the diff removes or adds,
  or the nearest item declared above such a line: the fn, struct or macro_rules! the edit is inside), or when main
  edits lines the diff also edits (overlapping hunks of a file both edit). Else a macro edit in a test
  crate fails on each unrelated test that main adds.
- Reach (`--reach`, affected.py's shape_reach=): a changed item counts only in its own crate and in the crates that
  depend on it, directly or through others, or whose Cargo.toml main edits; no other crate can name it: a dropped
  private field `kernel` says nothing of a new `kernel` in a crate that cannot see it.
- Added variants (`enum+ E`, contract_items: a pub enum whose only change is added variants): main's added lines
  count only where an added variant breaks them: a `match` whose arms name E's variants and none matches every value
  (`_` or a binding, unguarded), a `let` destructuring E with no `else`, a `use` importing E's variants. A
  new test on main that names existing variants is no such place.
- Added fields (`struct+ S`, contract_items: a struct whose only change is added fields): main's added lines count only
  at a literal or a pattern of S without `..` (`S { a, b }`, `Self { .. }` in an impl of S), not
  at another type's field of the same name.
- Removed fields (`struct- S` with `S.f` per removed field f, contract_items: a struct whose only change is removed
  fields): main's added lines count only at a literal or a pattern of S without `..` or naming a removed field at its
  top level (`S { a, f, .. }`), or at `.f` in a file that names S. A plain mention of the type (`Seq::<S>::empty()`)
  does not.
"""
from __future__ import annotations

import argparse
import functools
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import contract_items as ci  # noqa: E402

DECL = {"fn", "struct", "enum", "const", "static", "type", "trait", "mod", "union"}
KEYWORDS = DECL | {"pub", "unsafe", "async", "extern", "impl", "let", "mut", "ref", "self", "Self", "crate", "super",
                   "where", "for", "in", "as", "dyn", "use", "open", "closed", "spec", "proof", "exec", "ghost",
                   "tracked", "broadcast", "default", "axiom", "uninterp"}
# Fallback strip for a file that does not tokenize: a line comment, an inline block comment, a string or char literal.
STRIP = re.compile(r"//.*$|/\*.*?(?:\*/|$)|b?r#*\"[^\"]*\"#*|b?\"(?:\\.|[^\"\\])*\"?|b?'(?:\\.|[^'\\])'")
LITERAL = re.compile(r"b?r?#*\"|b?'")  # a string, raw string or char literal token
LIFETIME = re.compile(r"'[A-Za-z_]\w*")
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def git(ws: str, *args: str) -> str:
    return subprocess.run(["git", "-C", ws, *args], capture_output=True, text=True).stdout


def hunk_lines(ws: str, a: str, b: str, path: str, side: str) -> set[int]:
    """The line numbers (1-based) of the lines `git diff a b -- path` removes (side "-", in a's file) or adds ("+",
    in b's file)."""
    out: set[int] = set()
    for ln in git(ws, "diff", "-U0", "--no-renames", a, b, "--", f":(top){path}").splitlines():
        m = HUNK.match(ln)
        if m:
            start, count = (m.group(1), m.group(2)) if side == "-" else (m.group(3), m.group(4))
            n = 1 if count is None else int(count)
            out |= set(range(int(start), int(start) + n))
    return out


def code_lines(ws: str, rev: str, path: str, lines: set[int]) -> dict[int, list[str]]:
    """For each line in `lines` of `path` at `rev`: its code tokens (comments, strings and char literals dropped)."""
    if not lines:
        return {}
    src = git(ws, "show", f"{rev}:{path}")
    out: dict[int, list[str]] = {n: [] for n in lines}
    try:
        for text, n in ci.tokens(src):
            if n in out and (not LITERAL.match(text) or LIFETIME.fullmatch(text)):
                out[n].append(text)
    except (ci.ParseError, IndexError, RecursionError):
        rows = src.splitlines()
        for n in lines:
            row = STRIP.sub(" ", rows[n - 1]) if 0 < n <= len(rows) else ""
            out[n] = re.findall(r"[A-Za-z_]\w*|\S", row)
    return out


def joined(toks: list[str]) -> str:
    """One line's code tokens as text: a space only between two word tokens, so `alpha :: S` reads `alpha::S`."""
    out = ""
    for t in toks:
        out += (" " if out and re.match(r"\w", t) and re.search(r"\w$", out) else "") + t
    return out


def declared(toks: list[str]) -> set[str]:
    """The item names declared on one line's code tokens."""
    names = set()
    for i, t in enumerate(toks[:-1]):
        nxt = toks[i + 1]
        if t in DECL and re.fullmatch(r"[A-Za-z_]\w*", nxt) and nxt not in KEYWORDS:
            names.add(nxt)
        elif t == "macro_rules" and nxt == "!" and i + 2 < len(toks):
            names.add(toks[i + 2])
    return names


def touched(ws: str, a: str, b: str, path: str) -> set[str]:
    """The item names the change a..b touches in `path`, on both sides: each name declared on a line it removes (in a's
    file) or adds (in b's), and the nearest item declared at or above each such line (the item the edit is inside)."""
    names: set[str] = set()
    for rev, side in ((a, "-"), (b, "+")):
        lines = hunk_lines(ws, a, b, path, side)
        if not lines:
            continue
        src = git(ws, "show", f"{rev}:{path}")
        rows = code_lines(ws, rev, path, set(range(1, src.count("\n") + 2)))
        decl = {n: declared(t) for n, t in rows.items()}
        for n in lines:
            names |= decl.get(n, set())
            for k in range(n, 0, -1):
                if decl.get(k):
                    names |= decl[k]
                    break
    return names


def spans(ws: str, a: str, b: str, path: str) -> list[tuple[int, int]]:
    """The base-side line ranges [start, end] (1-based) of each hunk of `git diff a b -- path`; a pure insertion is the
    one-line range at its place, so two insertions at one place overlap."""
    out = []
    for ln in git(ws, "diff", "-U0", "--no-renames", a, b, "--", f":(top){path}").splitlines():
        m = HUNK.match(ln)
        if m:
            start, n = int(m.group(1)), 1 if m.group(2) is None else int(m.group(2))
            out.append((start, start + max(n, 1) - 1) if n else (start, start + 1))
    return out


def leaf_hits(ws: str, base: str, head: str, now: str, c: str, d: str, added: dict[str, set[int]]) -> list[str]:
    """--leaf crate `c` (directory `d`) whose change the shape judge cannot read: what main's added lines `added` hit."""
    mine = [p for p in git(ws, "diff", "--name-only", "--no-renames", base, head, "--", f"{d}/").split()
            if p.endswith(".rs")]
    names: set[str] = set()
    for p in mine:
        names |= touched(ws, base, head, p)
    out = []
    for p in sorted(set(mine) & set(added)):
        if any(s1 <= e2 and s2 <= e1 for s1, e1 in spans(ws, base, head, p) for s2, e2 in spans(ws, base, now, p)):
            out.append(f"main edits lines this diff also edits in {p}")
    got, named = [], set()
    for p, ls in sorted(added.items()):
        hit = names & {t for toks in code_lines(ws, now, p, ls).values() for t in toks}
        if hit:
            got.append(p)
            named |= hit
    if got:
        out.append(f"main adds lines in {c} naming items this diff touches ({' '.join(sorted(named))}): "
                   f"{' '.join(got)}")
    return out


@functools.lru_cache(maxsize=None)
def _tokens(ws: str, rev: str, path: str) -> list[tuple[str, int]] | None:
    """contract_items.tokens of `path` at `rev`, or None when it does not tokenize."""
    try:
        return ci.tokens(git(ws, "show", f"{rev}:{path}"))
    except (ci.ParseError, IndexError, RecursionError):
        return None


def _arms(toks: list[tuple[str, int]], i: int) -> list[list[tuple[str, int]]] | None:
    """The arm patterns (guards included) of the `match` at token `i`, or None when it does not parse as one."""
    j = i + 1
    while j < len(toks) and (toks[j][0] != "{" or toks[j - 1][0] == "unsafe"):  # `match unsafe { .. } { arms }`
        j = ci._match(toks, j) + 1 if toks[j][0] in ci._OPEN else j + 1
    if j >= len(toks):
        return None
    end, k, out = ci._match(toks, j), j + 1, []
    while k < end:
        arrow = k
        while arrow + 1 < end and (toks[arrow][0], toks[arrow + 1][0]) != ("=", ">"):  # `=>`, not a guard's `==`
            arrow = ci._match(toks, arrow) + 1 if toks[arrow][0] in ci._OPEN else arrow + 1
        if arrow + 1 >= end:
            return None
        out.append(toks[k:arrow])
        k = arrow + 2
        if k < end and toks[k][0] == "{":
            k = ci._match(toks, k) + 1
            k += k < end and toks[k][0] == ","
        else:  # up to a `,`, or past the block of a block-like body (`if .. { } else { }`, `match .. { }`)
            block = toks[k][0] in ("if", "match", "loop", "while", "for", "unsafe")
            while k < end and (toks[k][0] != "," or block):  # a block-like head's `,` (`f::<A, B>()`) is no end
                if toks[k][0] in ci._OPEN:
                    k = ci._match(toks, k) + 1
                    if block and toks[k - 1][0] == "}" and (k >= end or toks[k][0] not in ("else", ".", "?")):
                        break  # the body ends here; a comma may follow
                    if block and toks[k - 1][0] == "}" and toks[k][0] != "else":
                        block = False  # `if c { } .m()`: an expression again, up to its `,`
                else:
                    k += 1
            k += k < end and toks[k][0] == ","
    return out


def _catch_all(pat: list[str]) -> bool:
    """Whether an arm pattern matches every value: `_` or a lowercase binding (`x`, `ref mut x`), without a guard."""
    while pat and pat[0] in ("|", "ref", "mut"):
        pat = pat[1:]
    return len(pat) == 1 and (pat[0] == "_" or bool(re.fullmatch(r"[a-z_]\w*", pat[0]))) and pat[0] not in (
        "true", "false")


def exhaustive_uses(ws: str, rev: str, path: str, lines: set[int], enum: str) -> bool:
    """Whether lines `lines` of `path` at `rev` hold code that an added variant of enum `enum` breaks: a `match` (its
    keyword or an arm pattern on one of the lines) whose arms name a variant of it (`enum::V`, `Self::V` in a file
    naming the enum, a bare `V` in a file importing its variants) and none of which matches every value, a `let`
    destructuring it with no `else`, or a `use` importing its variants. A file that does not tokenize: any line naming
    the enum (fail closed)."""
    toks = _tokens(ws, rev, path)
    if toks is None:
        return any(enum in t for t in code_lines(ws, rev, path, lines).values())
    text = [t for t, _ in toks]
    names = enum in text

    def glob(ts: list[str]) -> bool:  # `E::*` or `E::{..}`: E's variants imported by their bare names
        return any(ts[k:k + 3] == [enum, ":", ":"] and ts[k + 3] in ("*", "{") for k in range(len(ts) - 3))

    imported = glob(text)

    def variant(pat: list[tuple[str, int]]) -> bool:
        ts = [t for t, _ in pat]
        return any(ts[k] in (enum, "Self" if names else enum) and ts[k + 1:k + 3] == [":", ":"]
                   for k in range(len(ts) - 2)) or (
            imported and any(re.fullmatch(r"[A-Z]\w*", t) and ts[k + 1:k + 2] != [":"] and ts[k - 1:k] != [":"]
                             for k, t in enumerate(ts)))

    try:
        for i, (t, n) in enumerate(toks):
            if t == "use" and any(n2 in lines for _, n2 in toks[i:ci._until(toks, i, len(toks), ";")]):
                if glob(text[i:ci._until(toks, i, len(toks), ";")]):
                    return True
            elif t == "let" and (i == 0 or text[i - 1] not in ("if", "while", "&&")):
                end = ci._until(toks, i, len(toks), ";")
                eq, depth = end, 0
                for k in range(i + 1, end):  # the first `=` outside brackets that is not `==` or `=>`
                    depth += 1 if text[k] in ci._OPEN else -1 if text[k] in ci._CLOSE else 0
                    if depth == 0 and text[k] == "=" and text[k + 1] not in ("=", ">"):
                        eq = k
                        break
                tail = toks[eq:end]
                pat = toks[i + 1:eq]
                if (any(n2 in lines for _, n2 in pat) and variant(pat)
                        and not any(x == "else" for x, _ in _depth0(tail))):
                    return True
            elif t == "match" and (i == 0 or text[i - 1] not in (".", ":")):
                arms = _arms(toks, i)
                if arms is None:
                    if n in lines:
                        return True  # fail closed
                    continue
                pats = [[x for x, _ in a] for a in arms]
                if not (n in lines or any(n2 in lines for a in arms for _, n2 in a)):
                    continue
                if any(variant(a) for a in arms) and not any(_catch_all(p) for p in pats if "if" not in p):
                    return True
    except (ci.ParseError, IndexError, RecursionError):
        return any(enum in t for t in code_lines(ws, rev, path, lines).values())
    return False


def literal_uses(ws: str, rev: str, path: str, lines: set[int], struct: str, removed: frozenset = frozenset()) -> bool:
    """Whether lines `lines` of `path` at `rev` hold code that an added field of struct `struct` breaks: a literal or a
    pattern of it without `..` (`S { a, b }`, `Self { .. }` inside an `impl` of it), its name or its `{` on one of the
    lines. A literal with `..base` and a pattern with `..` stay valid; a type position before a block (`impl S {`,
    `-> S {`) is no literal. `removed` (a struct that lost fields): a literal or pattern naming one of them at its top
    level counts even with `..`. A file that does not tokenize: any line naming the struct (fail closed)."""
    toks = _tokens(ws, rev, path)
    if toks is None:
        return any(struct in t for t in code_lines(ws, rev, path, lines).values())
    text = [t for t, _ in toks]
    try:
        for i, t in enumerate(text[:-1]):
            if text[i + 1] != "{" or t not in (struct, "Self"):
                continue
            if toks[i][1] not in lines and toks[i + 1][1] not in lines:
                continue
            if i and (text[i - 1] in ("impl", "for", "struct", "enum", "union", "trait", "dyn", "mod")
                      or text[i - 1] == ">" and i > 1 and text[i - 2] == "-"):
                continue
            if t == "Self" and _impl_self_at(toks, i) != struct:
                continue
            top = [x for x, _ in _depth0(toks[i + 2:ci._match(toks, i + 1)])]
            if not any(top[k:k + 2] == [".", "."] for k in range(len(top))) or removed & set(top):
                return True
    except (ci.ParseError, IndexError, RecursionError):
        return any(struct in t for t in code_lines(ws, rev, path, lines).values())
    return False


def _impl_self_at(toks: list[tuple[str, int]], i: int) -> str | None:
    """The self type of the innermost `impl` block holding token `i` (its last name before `{`, after `for` if any)."""
    depth = 0
    for k in range(i - 1, -1, -1):
        t = toks[k][0]
        if t in ci._CLOSE:
            depth += 1
        elif t in ci._OPEN:
            if depth:
                depth -= 1
                continue
            if t != "{":
                continue
            j = k - 1
            while j >= 0 and toks[j][0] not in (";", "{", "}"):
                j -= 1
            head = [x for x, _ in toks[j + 1:k]]
            if "impl" not in head:
                continue
            head = head[head.index("impl") + 1:]
            if head[:1] == ["<"]:  # impl<T, ..>
                d = 0
                for m, x in enumerate(head):
                    d += (x == "<") - (x == ">" and head[m - 1] != "-")
                    if d == 0:
                        break
                head = head[m + 1:]
            if "for" in head:
                head = head[head.index("for") + 1:]
            path = []
            for x in head:
                if x in ("<", "where"):
                    break
                path.append(x)
            names = [x for x in path if re.fullmatch(r"[A-Za-z_]\w*", x)]
            return names[-1] if names else None
    return None


def _depth0(toks: list[tuple[str, int]]) -> list[tuple[str, int]]:
    """The tokens of `toks` outside any bracket pair."""
    out, depth = [], 0
    for t, n in toks:
        if depth == 0 and t not in ci._OPEN and t not in ci._CLOSE:
            out.append((t, n))
        depth += 1 if t in ci._OPEN else -1 if t in ci._CLOSE else 0
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ws", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--head", required=True)
    ap.add_argument("--now", required=True)
    ap.add_argument("--overlap", nargs="*", default=[])
    ap.add_argument("--shape-items", default="")
    ap.add_argument("--crate", action="append", default=[], help="c=dir, an edited crate and its directory")
    ap.add_argument("--leaf", action="append", default=[], help="an edited crate no workspace crate depends on")
    ap.add_argument("--reach", default=None,
                    help="affected.py's shape_reach=: `c=r1,r2 ..`, the crates that can name crate c's items")
    a = ap.parse_args()
    ws = a.ws
    hits: list[str] = []
    for f in a.overlap:
        gone: set[str] = set()
        for toks in code_lines(ws, a.base, f, hunk_lines(ws, a.base, a.head, f, "-")).values():
            gone |= declared(toks)
        if not gone:
            continue
        named: set[str] = set()
        for toks in code_lines(ws, a.now, f, hunk_lines(ws, a.base, a.now, f, "+")).values():
            named |= gone & set(toks)
        if named:
            hits.append(f"main's commits add lines in {f} naming items this diff redeclares there "
                        f"({' '.join(sorted(named))})")
    # A changed item counts in its own crate and in the crates that can see it (--reach: depend on its crate, through
    # any path; without --reach, or for a crate --reach does not map, in every edited crate), and in a crate whose
    # Cargo.toml main edits (a new dependency is not in the head's graph); `crate:*` blinds only its own crate.
    by_crate: dict[str, set[str]] = {}
    blind = set()
    for e in (x.strip() for x in a.shape_items.split(",")):
        c, sep, n = e.partition(":")
        if sep and n:
            (blind.add(c) if n == "*" else by_crate.setdefault(c, set()).add(n))
    reach: dict[str, set[str]] | None = None
    if a.reach is not None:
        reach = {}
        for e in a.reach.split():
            c, _, rs = e.partition("=")
            reach[c] = set(rs.split(",")) | {c}
    for spec in a.crate:
        c, _, d = spec.partition("=")
        manifest = bool(git(ws, "diff", "--name-only", "--no-renames", a.base, a.now, "--", f":(top){d}/Cargo.toml"))
        names = {n for e, ns in by_crate.items()
                 if reach is None or manifest or e not in reach or c in reach[e] for n in ns}
        files = [p for p in git(ws, "diff", "--name-only", "--no-renames", a.base, a.now, "--", f"{d}/").split()
                 if p.endswith(".rs")]
        added = {p: hunk_lines(ws, a.base, a.now, p, "+") for p in files}
        added = {p: ls for p, ls in added.items() if ls}
        if not added:
            continue
        if c in blind and c in a.leaf:
            hits += leaf_hits(ws, a.base, a.head, a.now, c, d, added)
            continue
        if c in blind:
            hits.append(f"main adds code in {c}, whose change the shape judge cannot read: {' '.join(sorted(added))}")
            continue
        if not names:
            continue
        pats = ci.pattern(names)
        got, named = [], set()
        for p, ls in sorted(added.items()):
            text = "\n".join(joined(t) for t in code_lines(ws, a.now, p, ls).values())
            whole = None
            hit = False
            for (rx, also), n in zip(pats, sorted(names)):
                if n.startswith("enum+ "):  # only added variants: they break an exhaustive match, not a mention
                    if not exhaustive_uses(ws, a.now, p, ls, n[len("enum+ "):]):
                        continue
                elif n.startswith("struct+ "):  # only added fields: they break a literal or a full pattern
                    if not literal_uses(ws, a.now, p, ls, n[len("struct+ "):]):
                        continue
                elif n.startswith("struct- "):  # only removed fields: a literal, a full pattern or one naming them
                    s_ = n[len("struct- "):]  # (`.f` beside the type is its own `S.f` name)
                    gone = frozenset(m.split(".", 1)[1] for m in names if m.startswith(f"{s_}."))
                    if not literal_uses(ws, a.now, p, ls, s_, gone):
                        continue
                elif not re.search(rx, text):
                    continue
                if also is not None:
                    if whole is None:
                        nlines = git(ws, "show", f"{a.now}:{p}").count("\n") + 1
                        rows = code_lines(ws, a.now, p, set(range(1, nlines + 1)))
                        whole = "\n".join(joined(t) for t in rows.values())
                    if not re.search(rf"\b{re.escape(also)}\b", whole):
                        continue
                hit = True
                named.add(re.split(r"[ .:]", n)[-1])
            if hit:
                got.append(p)
        if got:
            hits.append(f"main adds lines in {c} naming a changed pub item ({' '.join(sorted(named))}): "
                        f"{' '.join(got)}")
    print("\n".join(hits))
    return 0


if __name__ == "__main__":
    sys.exit(main())
