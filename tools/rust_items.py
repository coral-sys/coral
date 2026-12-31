"""A small reader of Rust text for stop_list.py, which compares two commits and so cannot be a rule of verus-lint: the tokens of a source without its comments and
literals, and the items that it defines. Python's standard library alone. No gate of its own.

hygiene.py asks it one thing more, of the facade of the standard library alone (facade_findings): no rule of verus-lint says that a file holds re-exports and nothing else."""
from __future__ import annotations

import re
from pathlib import Path

TEST_DIRS = {"tests", "benches", "target"}
# Crates of tests/ that hold proofs or trusted code: their files are judged as those of std/ are.
JUDGED = ("tests/block-diffusion-plugins/", "tests/simulated-backend/", "tests/simulated-driver/")
TEST_NAMES = re.compile(r"^(tests?|.*_tests)\.rs$")

# --- tokenizer -------------------------------------------------------------------------------------------------------

_TOKEN = re.compile(r"""
    (?P<ws>\s+)
  | (?P<line>//[^\n]*)
  | (?P<block>/\*)
  | (?P<raw>b?r(?P<hashes>\#*)")
  | (?P<str>b?"(?:\\.|[^"\\])*")
  | (?P<char>b?'(?:\\(?:u\{[0-9a-fA-F]+\}|x[0-9a-fA-F]{2}|.)|[^'\\\n])')
  | (?P<life>'[A-Za-z_][A-Za-z0-9_]*)
  | (?P<ident>r\#[A-Za-z_][A-Za-z0-9_]*|[A-Za-z_][A-Za-z0-9_]*)
  | (?P<num>[0-9][A-Za-z0-9_.]*)
  | (?P<punct>->|=>|::|[{}()\[\]<>;,:#!=&@.+\-*/%^|?~$])
  | (?P<other>.)
""", re.VERBOSE | re.DOTALL)


def tokens(src: str) -> list[str]:
    """Identifiers and punctuation of Rust source; comments, literals and lifetimes dropped."""
    out: list[str] = []
    i, n = 0, len(src)
    while i < n:
        m = _TOKEN.match(src, i)
        kind = m.lastgroup
        if kind == "block":  # nested block comment
            depth, j = 1, m.end()
            while depth and j < n:
                if src.startswith("/*", j):
                    depth, j = depth + 1, j + 2
                elif src.startswith("*/", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            i = j
            continue
        if kind == "raw":
            end = src.find('"' + m.group("hashes"), m.end())
            i = n if end < 0 else end + 1 + len(m.group("hashes"))
            continue
        i = m.end()
        if kind == "ident":
            t = m.group()
            out.append(t[2:] if t.startswith("r#") else t)
        elif kind == "punct":
            out.append(m.group())
    return out


# --- item scanner ----------------------------------------------------------------------------------------------------

OPEN = {"{": "}", "(": ")", "[": "]"}
ITEM_KW = {"fn", "struct", "enum", "union", "trait", "type", "const", "static", "mod"}
NOT_NAMES = {"pub", "crate", "super", "self", "in", "ghost", "tracked", "open", "closed", "spec", "proof", "exec",
             "unsafe", "async", "extern", "default"}


def close_of(toks: list[str], i: int) -> int:
    """Index of the bracket closing the one at toks[i] (len(toks) if unbalanced)."""
    depth = 0
    for j in range(i, len(toks)):
        t = toks[j]
        if t in OPEN:
            depth += 1
        elif t in ("}", ")", "]"):
            depth -= 1
            if depth == 0:
                return j
    return len(toks)


def skip_generics(toks: list[str], i: int) -> int:
    """Index after a `<...>` starting at toks[i] (i itself when toks[i] is not `<`; i + 1 when that `<` compares two values,
    as in `requires a < b, { .. }`, so that a scan goes on right behind it). A list of generics is never cut by a brace, a
    semicolon, a bracket that closes around it, or a logical operator. (`a < b, c > d` reads as generics and is passed over
    whole: it holds no brace, so no definition is lost.)"""
    if i >= len(toks) or toks[i] != "<":
        return i
    depth, j, n = 0, i, len(toks)
    while j < n:
        t = toks[j]
        if t == "<":
            depth += 1
        elif t == ">":
            depth -= 1
            if depth == 0:
                return j + 1
        elif t in ("(", "["):
            j = close_of(toks, j)
        elif t in ("{", "}", ")", "]", ";", "=>", "==", "!=") or (t in ("&", "|", "=") and toks[j + 1:j + 2] == [t]) or (
                t == "=" and toks[j - 1] == "<"):
            break
        j += 1
    return i + 1


def item_end(toks: list[str], i: int) -> int:
    """Index after the item starting at toks[i]: its first top-level `;`, or its first top-level `{...}`."""
    j = i
    while j < len(toks):
        t = toks[j]
        if t == ";":
            return j + 1
        if t == "{":
            return close_of(toks, j) + 1
        if t in ("(", "["):
            j = close_of(toks, j)
        j += 1
    return len(toks)


def is_cfg_test(toks: list[str], i: int) -> tuple[bool, int]:
    """Whether toks[i:] starts with `#[cfg(test)]`; and the index after the attribute when toks[i] starts one."""
    if toks[i] != "#" or i + 1 >= len(toks):
        return False, i
    k = i + 1
    if toks[k] == "!":
        k += 1
    if k >= len(toks) or toks[k] != "[":
        return False, i
    end = close_of(toks, k)
    return toks[k + 1:end] == ["cfg", "(", "test", ")"], end + 1


def split_top(toks: list[str], lo: int, hi: int) -> list[tuple[int, int]]:
    """toks[lo:hi] split at top-level commas: (start, end) pairs."""
    parts, start, j = [], lo, lo
    while j < hi:
        t = toks[j]
        if t in OPEN:
            j = close_of(toks, j)
        elif t == "<":
            j = skip_generics(toks, j) - 1
        elif t == ",":
            parts.append((start, j))
            start = j + 1
        j += 1
    if start < hi:
        parts.append((start, hi))
    return parts


def skip_attrs(toks: list[str], j: int, hi: int) -> int:
    while j < hi and toks[j] == "#":
        k = j + 1
        if k < hi and toks[k] == "!":
            k += 1
        if k < hi and toks[k] == "[":
            j = close_of(toks, k) + 1
        else:
            break
    return j


def first_name(toks: list[str], j: int, hi: int) -> int | None:
    """Index of the first identifier in toks[j:hi] after attributes and visibility (`pub(crate)`, `ghost`, ...)."""
    j = skip_attrs(toks, j, hi)
    while j < hi:
        t = toks[j]
        if t in NOT_NAMES:
            j += 1
            if j < hi and toks[j] == "(" and t == "pub":
                j = close_of(toks, j) + 1
            continue
        return j if re.match(r"[A-Za-z_]", t) else None
    return None


class Scan:
    """The definitions of one file: (kind, item path, identifier), enum variant counts, `#[cfg(test)] mod x;` names."""

    def __init__(self, toks: list[str]):
        self.t = toks
        self.defs: list[tuple[str, str, str]] = []
        self.enums: dict[str, int] = {}
        self.test_mods: list[str] = []
        self.walk(0, len(toks), ())

    def define(self, kind: str, path: tuple[str, ...], name: str):
        self.defs.append((kind, "::".join(path), name))

    def fields(self, lo: int, hi: int, path: tuple[str, ...]):
        """Named fields `name: T` in a struct or variant body toks[lo:hi]."""
        for a, b in split_top(self.t, lo, hi):
            k = first_name(self.t, a, b)
            if k is not None and k + 1 < b and self.t[k + 1] == ":":
                self.define("field", path, self.t[k])

    def body_of(self, j: int) -> int:
        """Index of the `{`, `(` or `;` that opens or ends a struct/enum/union declared before toks[j]."""
        j = skip_generics(self.t, j)
        while j < len(self.t) and self.t[j] not in ("{", "(", ";"):
            j = skip_generics(self.t, j + 1) if self.t[j] == "<" else j + 1
        return j

    def walk(self, lo: int, hi: int, path: tuple[str, ...]):
        t = self.t
        i = lo
        while i < hi:
            tok = t[i]
            if tok == "#":
                test, after = is_cfg_test(t, i)
                if test:
                    j = skip_attrs(t, after, hi)
                    k = j
                    while k < hi and t[k] in NOT_NAMES | {"("} and t[k] != "mod":
                        k = close_of(t, k) + 1 if t[k] == "(" else k + 1
                    if k + 2 < hi and t[k] == "mod" and t[k + 2] == ";":
                        self.test_mods.append(t[k + 1])
                    i = item_end(t, j)
                    continue
                i = after if after > i else i + 1
                continue
            if tok == "macro_rules" and i + 2 < hi and t[i + 1] == "!":
                self.define("macro", path, t[i + 2])
                i = item_end(t, i + 3)
                continue
            if tok == "impl":
                j = i + 1
                head: list[str] = []
                while j < hi and t[j] not in ("{", ";"):
                    if t[j] == "<":
                        j = skip_generics(t, j)
                        continue
                    if t[j] in ("(", "["):
                        j = close_of(t, j) + 1
                        continue
                    if t[j] == "where":
                        while j < hi and t[j] != "{":
                            j = close_of(t, j) + 1 if t[j] in ("(", "[") else j + 1
                        break
                    head.append(t[j])
                    j += 1
                if "for" in head:
                    head = head[head.index("for") + 1:]
                # the type's own name: the last path segment of the first path (`a::b::Foo<T>` -> Foo)
                name = "?"
                for k, h in enumerate(head):
                    if re.match(r"[A-Za-z_]", h) and h not in ("dyn", "mut", "const"):
                        name = h
                        if k + 1 < len(head) and head[k + 1] == "::":
                            continue
                        break
                if j < hi and t[j] == "{":
                    end = close_of(t, j)
                    self.walk(j + 1, end, path + (f"impl {name}",))
                    i = end + 1
                else:
                    i = j + 1
                continue
            if tok in ITEM_KW and i + 1 < hi:
                nxt = t[i + 1]
                if tok == "const" and nxt in ("fn", "unsafe", "{", "async", "extern"):
                    i += 1
                    continue
                if tok in ("type", "const", "static") and nxt == "mut":
                    i += 1
                    nxt = t[i + 1] if i + 1 < hi else ""
                if not re.match(r"[A-Za-z_]", nxt) or nxt == "_" or (tok == "fn" and nxt == "("):
                    i += 1
                    continue
                name = nxt
                self.define(tok, path, name)
                j = i + 2
                if tok in ("struct", "union"):
                    b = self.body_of(j)
                    if b < hi and t[b] == "{":
                        end = close_of(t, b)
                        self.fields(b + 1, end, path + (name,))
                        i = end + 1
                    else:
                        i = item_end(t, b) if b < hi and t[b] == "(" else b + 1
                    continue
                if tok == "enum":
                    b = self.body_of(j)
                    if b < hi and t[b] == "{":
                        end = close_of(t, b)
                        count = 0
                        for a, z in split_top(t, b + 1, end):
                            k = first_name(t, a, z)
                            if k is None:
                                continue
                            count += 1
                            self.define("variant", path + (name,), t[k])
                            if k + 1 < z and t[k + 1] == "{":
                                self.fields(k + 2, close_of(t, k + 1), path + (name, t[k]))
                        self.enums[name] = count
                        i = end + 1
                    else:
                        i = b + 1
                    continue
                # fn, trait, mod, type, const, static: recurse into a body, if any
                k = j
                while k < hi and t[k] not in ("{", ";"):
                    if t[k] == "<":
                        k = skip_generics(t, k)
                        continue
                    if t[k] in ("(", "["):
                        k = close_of(t, k)
                    elif t[k] == "=" and tok in ("type", "const", "static"):
                        k = item_end(t, k) - 1  # an initializer: no definitions in it
                        break
                    k += 1
                if k < hi and t[k] == "{":
                    end = close_of(t, k)
                    self.walk(k + 1, end, path + (name,))
                    i = end + 1
                else:
                    i = k + 1
                continue
            if tok in OPEN:  # a block or a macro body (verus! { .. }): same path
                end = close_of(t, i)
                self.walk(i + 1, min(end, hi), path)
                i = end + 1
                continue
            i += 1


# --- names and files ------------------------------------------------------------------------------------------------------

def words_hit(ident: str, vocab) -> list[str]:
    """The words of `vocab` that `ident` contains, by word: it splits at `_`, at CamelCase humps and between letters and digits, and a word is one or more
    consecutive pieces of one `_`-part (so `DeepSeek`, `fa3_decode` and `Qwen9` match; `ship` and `chip` do not match `hip`)."""
    hits = []
    for part in ident.split("_"):
        pieces = [p.lower() for p in re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+", part)]
        for a in range(len(pieces)):
            acc = ""
            for b in range(a, len(pieces)):
                acc += pieces[b]
                if acc in vocab and acc not in hits:
                    hits.append(acc)
                if len(acc) >= 8:
                    break
    return hits


def is_test_path(rel: str) -> bool:
    parts = (rel.removeprefix("tests/") if rel.startswith(JUDGED) else rel).split("/")
    return any(p in TEST_DIRS for p in parts[:-1]) or bool(TEST_NAMES.match(parts[-1]))


def rust_files(ws: Path, roots) -> list[str]:
    out = []
    for r in roots:
        base = ws / r
        if base.is_dir():
            out += [p.relative_to(ws).as_posix() for p in base.rglob("*.rs")]
    return sorted(f for f in out if not is_test_path(f))


# --- the facade of the standard library ------------------------------------------------------------------------------

FACADE_LIB = "std/src/lib.rs"  # the one source file of coral-std


def is_source(rel: str) -> bool:
    return rel.endswith(".rs")


def not_a_reexport(text: str, crates: set[str]) -> str | None:
    """The first words of `text` that are neither an attribute, nor `pub mod x { .. }`, nor `pub use` of names of `crates`, each by its name. None: there are none."""
    t, i, depth = tokens(text), 0, 0
    while i < len(t):
        inner = i + 1 + (t[i + 1:i + 2] == ["!"])
        if t[i] == "#" and t[inner:inner + 1] == ["["]:
            i = close_of(t, inner)
        elif t[i:i + 2] == ["pub", "mod"] and t[i + 3:i + 4] == ["{"]:
            i, depth = i + 3, depth + 1
        elif t[i:i + 2] == ["pub", "use"] and ";" in t[i:] and t[i + 2] in crates and "*" not in t[i:t.index(";", i)]:
            i = t.index(";", i)
        elif t[i] == "}" and depth:
            depth -= 1
        else:
            return " ".join(t[i:i + 5])
        i += 1
    return None


def facade_findings(ws: Path, files: list[str], crates: set[str]) -> list[str]:
    """What is wrong with the sources of the facade: `files` are the files of its folder that are in no crate below it, `crates` the names of its dependencies in Rust."""
    out = [f"{f} is a source file of it; its one source file is {FACADE_LIB}" for f in files if is_source(f) and f != FACADE_LIB]
    lib = ws / FACADE_LIB
    held = not_a_reexport(lib.read_text(encoding="utf-8"), crates) if lib.is_file() else "no file"
    if held is not None:
        out.append(f"{FACADE_LIB} holds `{held}`; it may hold `pub mod x {{ .. }}` and `pub use` of names of its dependencies, and nothing else")
    return out
