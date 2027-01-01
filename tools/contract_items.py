#!/usr/bin/env python3
"""Which verification contracts a Rust/Verus source edit changes, for tools/affected.py (Python 3 standard library).

A caller in another crate sees an item's contract, not its proof: a fn's signature, attributes and its requires,
ensures, recommends, decreases or returns clauses; the body of a spec fn that is not `closed`; a struct, enum, trait,
type alias, const, static, `use` re-export or broadcast group whole; and a type invariant whatever its visibility.
A new free item has no caller yet, so it counts only as an
impl's or a trait's item (a new method can capture existing `x.name` calls; a new trait item binds implementors). The
body of an exec or proof fn is not part of its contract (Verus checks callers against the clauses alone), and an
item that is not plain `pub` (private, `pub(crate)`, `pub(super)`, `pub(in ..)`) is invisible to other crates, except a
method of a trait impl or a trait, which is as public as the trait.

changed_contracts(old, new) compares the two sides of one file item by item, on tokens (comments and layout do not
count), and returns how a caller names each changed contract item (`foo` for a free item, `Device.issue` for an
impl's method, `trait T::m` for a trait's item, `enum+ E` (`struct+ S`) for a pub enum (struct) that only gains
variants (fields), `struct- S` for a struct that only loses fields; see _caller_names), which find() looks for in a dependent's sources.
A caller is missed only when it reaches the item without writing its name: a method or field reached in a crate that
never names the type (or trait), or an item reached through a renaming alias; the post-merge bar still checks it. It returns None when a change cannot be judged: a side that does not
parse, a changed macro invocation or `macro_rules!` other than `verus!`, a changed Verus `global` item. None means
"every dependent": selection then fails closed. An impl header edit moves the impl's items to new keys, so each of its
caller-visible items counts as changed.
"""

from __future__ import annotations

import re

# Words after which a `{ .. }` group at the top level of a fn header is still part of the header (an ensures clause
# such as `r matches Ok(f) ==> { .. }`, `if c { a } else { b }`, a bodiless trait method ending in `match r { .. };`),
# not the body.
_CONTINUE = {"else", ",", ";", "{", "(", "[", ".", "?", "=", "<", ">", "&", "|", "+", "-", "*", "/", "%", "^", "!", ":",
             "as", "matches", "is", "requires", "ensures", "recommends", "decreases", "returns", "opens_invariants",
             "no_unwind", "via", "when", "invariant", "default_ensures", "with"}
_MODIFIERS = {"open", "closed", "spec", "proof", "exec", "broadcast", "uninterp", "axiom", "tracked", "ghost", "unsafe",
              "async", "default", "extern"}
_TOKEN = re.compile(r"""
    (?P<ws>\s+)
  | (?P<line>//[^\n]*)
  | (?P<raw>b?r(?P<h>\#*)"(?:.|\n)*?"(?P=h))
  | (?P<str>b?"(?:\\.|[^"\\])*")
  | (?P<chr>b?'(?:\\(?:u\{[0-9a-fA-F]+\}|x[0-9a-fA-F]{2}|.)|[^'\\\n])')
  | (?P<life>'[A-Za-z_][A-Za-z0-9_]*)
  | (?P<id>r\#[A-Za-z_][A-Za-z0-9_]*|[A-Za-z_][A-Za-z0-9_]*)
  | (?P<num>[0-9][A-Za-z0-9_.]*)
  | (?P<p>[^\sA-Za-z0-9_])
""", re.X | re.S)


class ParseError(Exception):
    pass


def tokens(src: str) -> list[tuple[str, int]]:
    """(token text, 1-based line) for `src`, without comments; nested block comments are skipped."""
    out: list[tuple[str, int]] = []
    i, line, n = 0, 1, len(src)
    while i < n:
        if src.startswith("/*", i):
            depth, j = 1, i + 2
            while j < n and depth:
                if src.startswith("/*", j):
                    depth, j = depth + 1, j + 2
                elif src.startswith("*/", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            if depth:
                raise ParseError(f"line {line}: unterminated block comment")
            line += src.count("\n", i, j)
            i = j
            continue
        m = _TOKEN.match(src, i)
        if m is None:
            raise ParseError(f"line {line}: cannot tokenize")
        kind, text = m.lastgroup, m.group(0)
        if kind == "h":
            kind = "raw"
        if kind not in ("ws", "line"):
            out.append((text, line))
        line += text.count("\n")
        i = m.end()
    return out


_OPEN, _CLOSE = {"(": ")", "[": "]", "{": "}"}, {")", "]", "}"}


def _match(toks: list[tuple[str, int]], i: int) -> int:
    """Index of the bracket closing the one at `i`."""
    stack = []
    for j in range(i, len(toks)):
        t = toks[j][0]
        if t in _OPEN:
            stack.append(_OPEN[t])
        elif t in _CLOSE:
            if not stack or stack.pop() != t:
                raise ParseError(f"line {toks[j][1]}: unbalanced {t}")
            if not stack:
                return j
    raise ParseError(f"line {toks[i][1]}: unclosed {toks[i][0]}")


def _until(toks, i: int, end: int, stop: str) -> int:
    """Index of the first `stop` at bracket depth 0 in toks[i:end] (brackets skipped whole)."""
    while i < end:
        t = toks[i][0]
        if t == stop:
            return i
        i = _match(toks, i) + 1 if t in _OPEN else i + 1
        if t in _CLOSE:
            raise ParseError(f"line {toks[i - 1][1]}: unbalanced {t}")
    raise ParseError(f"line {toks[end - 1][1] if end else 0}: no {stop!r}")


def _const_block(toks, i: int, end: int) -> int | None:
    """The last index of a Verus `exec const NAME: T ensures .. { value }`, which ends with its block and has no `;`; None for a plain one."""
    while i < end and toks[i][0] not in ("ensures", "=", ";"):
        i = _match(toks, i) + 1 if toks[i][0] in _OPEN else i + 1
    if i >= end or toks[i][0] != "ensures":
        return None
    while True:
        i = _until(toks, i, end, "{")
        k = _match(toks, i)
        if k + 1 >= end or toks[k + 1][0] not in _CONTINUE:
            return k
        i = k + 1


class Item:
    """One item: its key (container path, kind, name), whether callers can see it, its header and body token texts,
    the lines its header spans, and whether a change is judged at all (`opaque`: no, every dependent)."""

    def __init__(self, key, kind, name, public, header, body, lines, attrs, opaque=False, typeinv=False):
        self.key, self.kind, self.name, self.public = key, kind, name, public
        self.header, self.body, self.lines, self.attrs = header, body, lines, attrs
        self.opaque, self.typeinv = opaque, typeinv


def _text(toks) -> tuple[str, ...]:
    return tuple(t for t, _ in toks)


def _impl_self(header: list[str]) -> str | None:
    """The self type's name of an impl header (tokens after `impl`), or None."""
    i = 0
    if i < len(header) and header[i] == "<":
        depth = 0
        for i, t in enumerate(header):
            depth += (t == "<") - (t == ">")
            if depth == 0:
                break
        i += 1
    rest = header[i:]
    for k, t in enumerate(rest):
        if t == "for" and k + 1 < len(rest) and rest[k + 1] != "<":
            rest = rest[k + 1:]
            break
    name = None
    for t in rest:
        if t in ("<", "where", "{"):
            break
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", t) and t not in ("dyn", "mut", "const"):
            name = t
    return name


def items(toks, start: int = 0, end: int | None = None, path: tuple = (), public_inner: bool = False,
          out: list | None = None) -> list[Item]:
    """The items of toks[start:end] at item level, flattened (an impl's, trait's or module's items carry its path).
    `public_inner`: items here are as public as their container (a trait, a trait impl)."""
    out = [] if out is None else out
    end = len(toks) if end is None else end
    i = start
    while i < end:
        s = i
        t = toks[i][0]
        if t == ";":
            i += 1
            continue
        attrs: list[str] = []
        while i < end and toks[i][0] == "#":
            j = i + 1
            inner = j < end and toks[j][0] == "!"
            j += inner
            if j >= end or toks[j][0] != "[":
                raise ParseError(f"line {toks[i][1]}: bad attribute")
            k = _match(toks, j)
            if not inner:  # an inner attribute (#![..]) belongs to the enclosing block, not the next item
                attrs.append(" ".join(_text(toks[j + 1:k])))
            i = k + 1
            if inner and not attrs:
                s = i
        if i >= end:
            if not attrs:  # inner attributes alone at the end of a block
                break
            raise ParseError("attribute without an item")
        cfg_test = any(re.fullmatch(r"cfg \( test \)", a) for a in attrs)
        typeinv = any("type_invariant" in a for a in attrs)
        public = public_inner
        if toks[i][0] == "pub":
            if i + 1 < end and toks[i + 1][0] == "(":
                i = _match(toks, i + 1) + 1
            else:
                public = True
                i += 1
        mods: list[str] = []
        while i < end:
            t = toks[i][0]
            if t == "open" and i + 1 < end and toks[i + 1][0] == "(":  # open(crate): body hidden from other crates
                mods.append("closed")
                i = _match(toks, i + 1) + 1
            elif t in _MODIFIERS and not (t == "extern" and i + 1 < end and toks[i + 1][0] == "crate"):
                mods.append(t)
                i += 1
                if t == "extern" and i < end and toks[i][0].startswith('"'):
                    i += 1
            elif t == "const" and i + 1 < end and (toks[i + 1][0] in _MODIFIERS or toks[i + 1][0] == "fn"):
                mods.append(t)
                i += 1
            else:
                break
        if i >= end:
            raise ParseError(f"line {toks[s][1]}: item without a keyword")
        kw, line = toks[i][0], toks[i][1]

        def add(kind, name, hdr_end, body=(), opaque=False, pub=public):
            if not cfg_test:
                out.append(Item(path + (kind, name), kind, name, pub, _text(toks[s:hdr_end]), _text(body),
                                (toks[s][1], toks[hdr_end - 1][1] if hdr_end > s else line), attrs, opaque,
                                typeinv))

        if kw == "fn":
            name = toks[i + 1][0]
            j = i + 2
            body_at = None
            while j < end:
                t = toks[j][0]
                if t == ";":
                    break
                if t == "{":
                    k = _match(toks, j)
                    nxt = toks[k + 1][0] if k + 1 < end else None
                    if nxt is None or nxt not in _CONTINUE:
                        body_at = j
                        break
                    j = k + 1
                    continue
                j = _match(toks, j) + 1 if t in _OPEN else j + 1
                if t in _CLOSE:
                    raise ParseError(f"line {toks[j - 1][1]}: unbalanced {t}")
            if j >= end:
                raise ParseError(f"line {line}: fn {name} has no body or ';'")
            fkind = "spec" if "spec" in mods else "proof" if "proof" in mods else "exec"
            if fkind == "spec" and "closed" in mods:
                fkind = "closed-spec"
            if body_at is None:
                add(fkind, name, j + 1)
                i = j + 1
            else:
                k = _match(toks, body_at)
                add(fkind, name, body_at, toks[body_at + 1:k])
                i = k + 1
        elif kw in ("struct", "enum", "union"):
            name = toks[i + 1][0]
            j = i + 2
            while j < end and toks[j][0] not in (";", "{"):
                j = _match(toks, j) + 1 if toks[j][0] in ("(", "[") else j + 1
            if j >= end:
                raise ParseError(f"line {line}: {kw} {name} has no body")
            k = j if toks[j][0] == ";" else _match(toks, j)
            if toks[j][0] == "{" and k + 1 < end and toks[k + 1][0] == ";":
                k += 1
            add(kw, name, k + 1)
            i = k + 1
        elif kw in ("trait", "impl", "mod"):
            name = toks[i + 1][0] if kw != "impl" else None
            j = _until(toks, i + 1, end, "{") if kw != "mod" else i + 2
            if kw == "mod" and j < end and toks[j][0] == ";":
                i = j + 1  # a module declaration: its file's items are compared as that file
                continue
            if j >= end or toks[j][0] != "{":
                raise ParseError(f"line {line}: {kw} without a block")
            k = _match(toks, j)
            if cfg_test:
                i = k + 1
                continue
            if kw == "trait":
                add("trait-header", name, j)
                items(toks, j + 1, k, path + ("trait", name), public, out)
            elif kw == "impl":
                hdr = list(_text(toks[i + 1:j]))
                trait_impl = any(t == "for" and n != "<" for t, n in zip(hdr, hdr[1:] + [""]))
                # The impl's own key is its header: a header edit moves every item of the impl to a new key.
                items(toks, j + 1, k, path + ("impl", " ".join(hdr)), public_inner or trait_impl, out)
                out.append(Item(path + ("impl-header", " ".join(hdr)), "impl-header", _impl_self(hdr), False,
                                tuple(hdr), (), (line, line), attrs, typeinv=False))
            else:
                items(toks, j + 1, k, path + ("mod", name), False, out)
            i = k + 1
        elif kw == "{" and "extern" in mods:
            # `extern "C" { .. }`: functions of a library outside, whose names no reader here follows, so any change of it is not judged
            k = _match(toks, i)
            seen = sum(1 for x in out if x.key[:-1] == path + ("extern-block",))
            add("extern-block", f"extern{seen}", k + 1, opaque=True, pub=True)
            i = k + 1
        elif kw in ("use", "type", "const", "static", "global") or (kw == "extern" and toks[i + 1][0] == "crate"):
            j = _const_block(toks, i, end) if kw == "const" else None
            if j is None:
                j = _until(toks, i, end, ";")
            if kw == "use":
                u = _text(toks[i + 1:j]) + ("",)
                names = [t for k, t in enumerate(u[:-1]) if _IDENT.fullmatch(t) and u[k + 1] != ":"
                         and t not in ("self", "super", "crate", "as")]
                add("use", " ".join(names), j + 1)
            elif kw == "global":
                add("global", None, j + 1, opaque=True, pub=True)
            elif kw == "extern":
                add("extern-crate", toks[i + 2][0], j + 1)
            else:
                add(kw, toks[i + 1][0], j + 1)
            i = j + 1
        elif kw == "assume_specification":  # a Verus spec for an outside fn: named by its path's last segment
            j = _until(toks, i, end, ";")
            seg = [t for t, _ in toks[i + 1:j] if _IDENT.fullmatch(t)]
            b = _until(toks, i, end, "[")
            path_ids = [t for t, _ in toks[b + 1:_match(toks, b)] if _IDENT.fullmatch(t)]
            add("assume", path_ids[-1] if path_ids else (seg[-1] if seg else None), j + 1, pub=True)
            i = j + 1
        elif kw == "group" and "broadcast" in mods:
            name = toks[i + 1][0]
            j = _until(toks, i, end, "{")
            k = _match(toks, j)
            add("group", name, k + 1)
            i = k + 1
        elif _macro_bang(toks, i, end) is not None:
            j = _macro_bang(toks, i, end)
            kw = toks[j - 2][0]
            if kw == "macro_rules":
                j += 1
            if j >= end or toks[j][0] not in _OPEN:
                raise ParseError(f"line {line}: macro {kw}! without a group")
            k = _match(toks, j)
            if kw == "verus":
                items(toks, j + 1, k, path, public_inner, out)
            elif kw == "compile_error" and path == ():
                # a crate-root build guard (the planted-control guard: `compile_error!` under a cfg): it names no item
                # and no proof can depend on it, so it is judged like any unnamed item, not as an opaque macro
                seen = sum(1 for x in out if x.key[:-1] == path + ("macro",) and x.name.startswith(kw + "!"))
                add("macro", f"{kw}!{seen}", k + 1, pub=False)
            else:
                # keyed by its name and its rank among same-named invocations here, so an item added above it is
                # not read as a change of it
                seen = sum(1 for x in out if x.key[:-1] == path + ("macro",) and x.name.startswith(kw + "!"))
                add("macro", f"{kw}!{seen}", k + 1, opaque=True, pub=True)
            i = k + 1
        else:
            raise ParseError(f"line {line}: unexpected {kw!r} at item level")
    return out


def _macro_bang(toks, i: int, end: int) -> int | None:
    """For a macro invocation `path::name! ..` starting at `i`: the index after its `!`; else None."""
    j = i
    while j + 1 < end:
        if toks[j][0] == ":" and toks[j + 1][0] == ":":
            j += 2
        elif _IDENT.fullmatch(toks[j][0]) and toks[j + 1][0] == "!":
            return j + 2
        elif _IDENT.fullmatch(toks[j][0]) and toks[j + 1][0] == ":":
            j += 1
        else:
            return None
    return None


_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _fields(h: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    """A struct or union header's named fields (`name: Type` directly inside its braces) -> their declaration tokens
    (visibility, name and type; a field's attributes and doc comments are not part of it)."""
    split = _variants(h, angles=True) if "{" in h else None
    if split is None:
        return {}
    out: dict[str, tuple[str, ...]] = {}
    for seg in split[1]:
        while len(seg) > 1 and seg[0] == "#" and seg[1] == "[":  # an attribute
            depth = 0
            for k in range(1, len(seg)):
                depth += (seg[k] == "[") - (seg[k] == "]")
                if depth == 0:
                    break
            seg = seg[k + 1:]
        name = seg[seg.index("pub") + 1:] if seg[:1] == ("pub",) else seg
        if name[:1] == ("(",):  # pub(crate), pub(super), pub(in ..)
            name = name[name.index(")") + 1:] if ")" in name else ()
        if len(name) >= 2 and _IDENT.fullmatch(name[0]) and name[1] == ":":
            out[name[0]] = tuple(seg)
    return out


def _has_receiver(it: Item) -> bool:
    """A fn whose first parameter is `self` in some form (a method, called as `x.name()`)."""
    h = it.header
    if it.name not in h:
        return False
    k, angle = h.index(it.name) + 1, 0
    while k < len(h):
        angle += (h[k] == "<") - (h[k] == ">")
        if h[k] == "(" and angle <= 0:
            break
        k += 1
    first = []
    for t in h[k + 1:]:
        if t in (",", ")"):
            break
        first.append(t)
    return "self" in first


def _caller_names(it: Item, o: Item | None) -> set[str]:
    """How callers name the changed item `it` (`o`: its old side, or None when it is new), in pattern()'s forms:
    `name`, a free item, found as a word; `Type::name`, an impl's item without a receiver, found as `Type::name`
    (`Type::<..>::name` too); `Type.name`, an impl's method, found as `.name` or `::name` in a crate that names `Type`
    somewhere; `trait T::name`, a trait's item, found also as `fn name` (an implementor) in a crate naming `T`;
    `.field`, a field the old side declares that is gone or changed in a struct that stays, found as `.field` alone
    (a deleted struct's field is `Struct.field`, found as `.field` in a crate or file that names `Struct`); `enum+ Name`, a pub enum
    whose only change is added variants, found as `Name` (tools/main_drift.py counts only an exhaustive match of it);
    `struct+ Name`, a struct whose only change is added fields, found as `Name` (main_drift.py counts only a literal or
    a pattern of it without `..`); `struct- Name`, a struct whose only change is removed fields, found as `Name`
    (main_drift.py counts only a literal or a pattern of it without `..` or naming a removed field), with
    `Name.field` for each removed field (`.field` in a crate or file that names `Name`)."""
    impl = len(it.key) >= 4 and it.key[-4] == "impl"
    if impl or (len(it.key) >= 4 and it.key[-4] == "trait"):
        owner = _impl_self(it.key[-3].split()) if impl else it.key[-3]
        if owner is None:
            return {f"_.{it.name}"}
        if not impl:
            return {f"trait {owner}::{it.name}"}
        method = it.kind in ("exec", "proof", "spec", "closed-spec") and _has_receiver(it)
        return {f"{owner}.{it.name}" if method else f"{owner}::{it.name}"}
    if it.kind == "enum" and o is not None and o is not it and _variants_added(o.header, it.header):
        return {f"enum+ {it.name}"}
    if it.kind == "struct" and o is not None and o is not it and _variants_added(o.header, it.header, angles=True):
        return {f"struct+ {it.name}"}
    if it.kind == "struct" and o is not None and o is not it and _variants_added(it.header, o.header, angles=True):
        # only removed fields: a plain mention of the type (a parameter, `Seq::<S>::empty()`) still compiles.
        return {f"struct- {it.name}"} | {f"{it.name}.{f}" for f in _fields(o.header).keys() - _fields(it.header).keys()}
    out = {it.name}
    if it.kind in ("struct", "union") and o is not None:
        if it is o:
            # Deleted here: its fields are not items of their own. A use of one names the struct in the same file (a
            # literal, a pattern, a type), or reads a value from an item whose signature names it (changed itself
            # then). So a field counts as `Struct.field`, `.field` only in a file that names the struct, as an impl's
            # method does. Not dropped: a struct moved with an edit and re-exported under its old path reads as deleted
            # here while its old callers still compile.
            out |= {f"{it.name}.{f}" for f in _fields(o.header)}
        else:
            new = _fields(it.header)
            out |= {f".{f}" for f, d in _fields(o.header).items() if new.get(f) != d}
    return out


def _variants(h: tuple[str, ...], angles: bool = False) -> tuple[tuple[str, ...], list[tuple[str, ...]]] | None:
    """An enum's or struct's header split as (everything before its body's `{`, its members: each variant's or field's
    tokens, attributes and discriminant included), or None when the header does not end in a `{ .. }` body. `angles`
    (a struct's field types): a `,` inside `<..>` does not split (`->`'s `>` closes nothing)."""
    if not h or h[-1] != "}":
        return None
    depth = 0
    for i in range(len(h) - 1, -1, -1):
        depth += {"}": 1, ")": 1, "]": 1, "{": -1, "(": -1, "[": -1}.get(h[i], 0)
        if depth == 0:
            break
    else:
        return None
    out, cur, depth = [], [], 0
    body = h[i + 1:-1]
    for k, t in enumerate(body):
        depth += {"{": 1, "(": 1, "[": 1, "}": -1, ")": -1, "]": -1}.get(t, 0)
        if angles and (t == "<" or t == ">" and (k == 0 or body[k - 1] not in ("-", "="))):
            depth += 1 if t == "<" else -1
        if t == "," and depth == 0:
            out.append(tuple(cur))
            cur = []
        else:
            cur.append(t)
    if cur:
        out.append(tuple(cur))
    return h[:i], [v for v in out if v]


def _variants_added(old: tuple[str, ...], new: tuple[str, ...], angles: bool = False) -> bool:
    """Whether an enum's (a struct's, with `angles`) only change from header `old` to `new` is added variants (fields):
    the same generics, bounds and attributes, every old member kept unchanged and in order. Such a change breaks a
    caller only where it matches the enum exhaustively, or writes a literal or a pattern of the struct without `..`
    (tools/main_drift.py); a renamed, removed or re-shaped member breaks any caller naming it."""
    a, b = _variants(old, angles), _variants(new, angles)
    if a is None or b is None or a[0] != b[0] or len(b[1]) <= len(a[1]):
        return False
    rest = iter(b[1])
    return all(any(v == w for w in rest) for v in a[1])


def pattern(names) -> list[tuple[str, str | None]]:
    """For changed_contracts' names: (regex finding a caller, a word the same crate must also name, or None)."""
    out = []
    for n in sorted(names):
        n = n.split(" ", 1)[1] if n.startswith(("enum+ ", "struct+ ", "struct- ")) else n  # named as any changed type
        if n.startswith("."):
            out.append((rf"\.\s*{re.escape(n[1:])}\b", None))
        elif n.startswith("trait "):
            t, _, leaf = n[6:].partition("::")
            out.append((rf"(?:\.|::)\s*{re.escape(leaf)}\b|\bfn\s+{re.escape(leaf)}\b", t))
        elif "::" in n:
            t, _, leaf = n.partition("::")
            out.append((rf"\b{re.escape(t)}\s*(?:::\s*)?(?:<[^;{{}}]*?>\s*)?::\s*{re.escape(leaf)}\b", None))
        elif "." in n:
            t, _, leaf = n.partition(".")
            out.append((rf"(?:\.|::)\s*{re.escape(leaf)}\b", None if t == "_" else t))
        else:
            out.append((rf"\b{re.escape(n)}\b", None))
    return out


def find(names, text: str) -> str | None:
    """The first caller of any of `names` in `text` (a crate's sources), as the text that matched, or None."""
    for rx, also in pattern(names):
        m = re.search(rx, text)
        if m and (also is None or re.search(rf"\b{re.escape(also)}\b", text)):
            return m.group(0) if also is None else f"{also} .. {m.group(0)}"
    return None


def changed_contracts(old: str | None, new: str | None, moved=frozenset(), renames=frozenset(),
                      fresh=frozenset()) -> set[str] | None:
    """The names of the contract items that differ between `old` and `new` (one file's two sides; None for a side
    where the file does not exist), or None when the change cannot be judged (see the module docstring). `moved`: the
    identities of old items that moved unchanged to another crate (moves()), whose deletion here is no change, and of
    new items that arrived so (Moves.arrived), whose addition here is none;
    `renames`: Moves.renames, so a path repointed from a moved item's old crate to its new one is no change; `fresh`:
    (scope, name) pairs a new pub `use` binding of this file may add without counting (the re-export of a moved item
    at its old path, reexported())."""
    try:
        a = items(tokens(old)) if old is not None else []
        b = items(tokens(new)) if new is not None else []
    except (ParseError, IndexError, RecursionError):
        return None
    groups: dict[tuple, list[list[Item]]] = {}
    for side, its in ((0, a), (1, b)):
        for it in its:
            groups.setdefault(it.key, [[], []])[side].append(it)
    names: set[str] = set()
    use_changed = False
    for olds, news in groups.values():
        for k in range(max(len(olds), len(news))):
            o = olds[k] if k < len(olds) else None
            n = news[k] if k < len(news) else None
            it = n or o
            if o is not None and n is not None and (o.header == n.header and o.body == n.body or renames and (
                    respell(o.header, renames, 0) == respell(n.header, renames, 1)
                    and respell(o.body, renames, 0) == respell(n.body, renames, 1))):
                continue
            if n is None and identity(o) in moved:
                continue  # moved unchanged to another crate
            if o is None and identity(n) in moved:
                continue  # arrived unchanged from another crate (Moves.arrived): its callers already resolve to it
            if it.kind == "impl-header":
                continue  # its items moved to new keys and are judged one by one
            if it.opaque:
                return None
            if not (it.public or (o and o.public) or it.typeinv or (o and o.typeinv)):
                continue
            if o is None and not it.typeinv and not (len(it.key) >= 4 and it.key[-4] in ("impl", "trait")):
                continue  # a new free item: no caller names it yet (an impl's new method can capture `x.name` calls)
            header_same = o is not None and n is not None and (
                o.header == n.header or respell(o.header, renames, 0) == respell(n.header, renames, 1))
            if header_same and it.kind in ("exec", "proof", "closed-spec") and not it.typeinv:
                continue  # only the body changed, which callers do not see
            if it.typeinv or (o is not None and o.typeinv):
                # a type invariant binds every user of the type: named by the impl's self type
                impls = [it.key[k + 1] for k in range(0, len(it.key) - 2) if it.key[k] == "impl"]
                self_ty = _impl_self(impls[-1].split()) if impls else None
                if self_ty is None:
                    return None
                names.add(self_ty)
                continue
            if it.name is None:
                return None
            if it.kind == "use":
                use_changed = True  # judged below by the names whose binding changed, not the whole list
                continue
            names |= _caller_names(it, o)
    if use_changed:
        bound = _use_rebound(a, b, fresh)
        if bound is None:
            return None
        names |= bound
    return names


def _use_rebound(a: list[Item], b: list[Item], fresh=frozenset()) -> set[str] | None:
    """The names a file's public `use` items bind differently on the two sides (added, removed, or pointed at another
    path), per module; None when a public glob changed (its names cannot be listed). An edited import list keeps the
    names it still binds to the same path: else one name added to a `use` list makes every other name in the list
    a changed pub item, which main-drift refuses. A new binding of a
    (scope, name) in `fresh` does not count."""
    def binds(its: list[Item]) -> dict[tuple, tuple]:
        out: dict[tuple, tuple] = {}
        for it in its:
            if it.kind == "use" and it.public:
                scope = tuple(it.key[:-2])
                for path, name in _use_paths(it, "crate"):
                    out.setdefault((scope, name), path)
        return out
    old, new = binds(a), binds(b)
    changed = {k for k in old.keys() | new.keys() if old.get(k) != new.get(k) and not (k not in old and k in fresh)}
    if any(name == "*" for _, name in changed):
        return None
    return {name for _, name in changed}


# --- Narrowed visibility (spec_narrowings): a change other crates' proofs can depend on without naming the item.
#
# Verus lets another crate unfold a spec fn's body only when the fn is `pub` and `open` (not `open(crate)`,
# `open(super)`, `open(in ..)` or `closed`), not `#[verifier::opaque]` and not `uninterp`. A proof in a dependent
# crate can rely on that body without writing the fn's name: the fn appears in the ensures of a fn it
# calls, whose ensures the proof unfolds. A broadcast lemma and a broadcast
# group's members reach proofs the same way, through a group that names them. So when the diff narrows any of these,
# a search for callers by name (changed_contracts + find) cannot bound who breaks: every verified dependent is kept.

def _strip_angles(hdr: list[str]) -> str:
    """An impl header without its generic arguments and where clause (`<T: X> Foo<T> for Bar<T>` -> `Foo for Bar`), so
    an edit of its bounds does not read as a removal of its items."""
    out, depth = [], 0
    for t in hdr:
        if depth == 0 and t in ("where", "{"):
            break
        if t == "<":
            depth += 1
        elif t == ">" and depth:
            depth -= 1
        elif depth == 0:
            out.append(t)
    return " ".join(out)


def _vkey(it: Item) -> tuple:
    """`it`'s key without its kind (an `open` -> `closed` edit changes the kind) and with impl headers normalized."""
    k, out = list(it.key[:-2]), []
    for i in range(0, len(k) - 1, 2):
        out += [k[i], _strip_angles(k[i + 1].split()) if k[i] in ("impl", "impl-header") else k[i + 1]]
    return tuple(out) + (it.name,)


def _prefix(it: Item) -> str:
    """The header's words before `fn` or `group`, attributes left out (`pub open(crate) spec`)."""
    h, i, out = list(it.header), 0, []
    while i < len(h):
        if h[i] == "#":
            depth, i = 0, i + 1
            while i < len(h):
                depth += (h[i] == "[") - (h[i] == "]")
                i += 1
                if depth == 0:
                    break
            continue
        if h[i] in ("fn", "group"):
            break
        out.append(h[i])
        i += 1
    s = re.sub(r"\s*:\s*:\s*", "::", re.sub(r"\s*([()])\s*", r"\1", " ".join(out)))
    return s.replace(")", ") ").strip()


def _opaque(it: Item) -> bool:
    return any(re.search(r"\bverifier\b.*\bopaque\b", a) for a in it.attrs)


def _level(it: Item) -> int | None:
    """What another crate sees of a spec fn or broadcast lemma: 3, its body, unfolded wherever the fn appears (pub,
    open, not opaque, not uninterp); 2, its body after a `reveal` (pub, open, opaque); 1, its name only; 0, nothing.
    None for any other item."""
    pre = _prefix(it).split()
    if it.kind in ("spec", "closed-spec"):
        if not it.public:
            return 0
        if it.kind == "spec" and "uninterp" not in pre and it.body:
            return 2 if _opaque(it) else 3
        return 1
    if it.kind == "proof":  # a lemma that is not `broadcast` reaches no proof without its name
        return 1 if it.public and "broadcast" in pre else 0
    return None


def _shown(it: Item) -> str:
    return ("#[verifier::opaque] " if _opaque(it) else "") + _prefix(it)


def _members(it: Item) -> set[str]:
    """A broadcast group's members, as written (`a::lemma_x`)."""
    h = list(it.header)
    if "{" not in h:
        return set()
    out, seg = set(), []
    for t in h[h.index("{") + 1:]:
        if t in (",", "}"):
            if seg:
                out.add("".join(seg))
            seg = []
            if t == "}":
                break
            continue
        seg.append(t)
    return out


def _name(it: Item) -> str:
    """`Type::name` for an impl's or a trait's item, else `name`."""
    k = next((k for k in range(len(it.key) - 3, -1, -1) if it.key[k] in ("impl", "trait")), None)
    if k is None:
        return it.name
    return f"{_impl_self(it.key[k + 1].split()) if it.key[k] == 'impl' else it.key[k + 1]}::{it.name}"


def spec_narrowings(pairs, moved=frozenset()) -> list[str] | None:
    """For one crate's changed files, `pairs` of (old, new) texts (None for a side where the file does not exist): the
    spec fns, broadcast lemmas and broadcast groups the diff makes less visible to other crates, each as
    `name (old words -> new words)`; or None when a side does not parse (the caller then fails closed). A spec fn
    narrows when it loses `pub`, or its body stops being visible (`open` to `open(crate)`/`open(super)`/`closed`, a new
    `#[verifier::opaque]`, `uninterp`), or it is removed; a broadcast lemma when it loses `pub` or `broadcast` or is
    removed; a pub broadcast group when it loses a member, its `pub`, or is removed. The files of a crate are compared
    together, so an item moved between files of the crate is not a removal, and an old item whose identity is in
    `moved` (moved unchanged to another crate, moves()) is left out."""
    sides: list[dict[tuple, list[Item]]] = [{}, {}]
    groups: list[dict[tuple, list[Item]]] = [{}, {}]
    try:
        for old, new in pairs:
            for s, src in ((0, old), (1, new)):
                for it in items(tokens(src)) if src is not None else []:
                    if s == 0 and moved and identity(it) in moved:
                        continue
                    if it.kind == "group":
                        groups[s].setdefault(_vkey(it), []).append(it)
                    elif _level(it) is not None:
                        sides[s].setdefault(_vkey(it), []).append(it)
    except (ParseError, IndexError, RecursionError):
        return None
    out: list[str] = []
    for k, olds in sides[0].items():
        news = sides[1].get(k, [])
        for lv in (3, 2, 1):
            if sum(_level(o) >= lv for o in olds) > sum(_level(n) >= lv for n in news):
                o = max(olds, key=_level)
                now = " / ".join(sorted({_shown(n) for n in news})) or "removed"
                out.append(f"{_name(o)} ({_shown(o)} -> {now})")
                break
    for k, olds in groups[0].items():
        if not any(o.public for o in olds):
            continue
        news = [n for n in groups[1].get(k, []) if n.public]
        gone = set().union(*(_members(o) for o in olds if o.public)) - set().union(*(_members(n) for n in news))
        if not news:
            out.append(f"group {olds[0].name} (pub broadcast group -> {'removed' if k not in groups[1] else 'not pub'})")
        elif gone:
            out.append(f"group {olds[0].name} (members removed: {', '.join(sorted(gone))})")
    return sorted(out)


# --- Moves between crates (moves): an item deleted from crate A and added unchanged to crate B.
#
# Splitting a crate deletes its moved items from A, which reads as narrowed visibility (spec_narrowings: removed) and
# as a contract change of each name, so every verified dependent of A would be kept. A moved item that is unchanged
# breaks no caller: a caller still naming A's path fails to compile (the pull request's clippy builds the workspace),
# and a caller reaching it through B, or through an ensures that mentions it, sees the same contract. Such a caller
# edited its imports, so its crate is an edited crate and is verified anyway. "Unchanged" means: the same kind and
# name, a free item (not an impl's or a trait's), the same header tokens (attributes, visibility, signature,
# requires, ensures and the rest) and, for a spec fn that is not closed, the same body, after each side's `crate::`
# is spelled as its own crate's name (A's `crate::x` and B's `a::x` are the same path). Its names must also mean the
# same in B: no identifier of a moved item may name an item B's diff adds that is not itself a move, nor be bound by a
# `use` of B's changed files that A's changed files did not hold (with `crate::` spelled out) and that does not import
# a moved item; a new glob import in such a file blocks every move into it. A caller whose only edit repoints a path
# from a moved item's old crate to its new one (`a::m::x` to `b::x`, even inside a macro invocation) reads as
# unchanged (respell). What this misses (a path into B naming a different item that shares a moved item's name) the
# post-merge bar still checks.
#
# A moved type, struct, enum, union or trait takes its impls along: an item of an impl of the moved type (or of the
# moved trait's block), the impl header and each member, moves when B adds it with the same header tokens (and, for a
# spec fn that is not closed, body), after the same `crate::` spelling. A `use` binding a moved item's name does not
# hide its removal from A or its addition to B: a type that moves and is re-exported
# under its old path shares the re-export's key, and the move would not be seen.
#
# Re-exports (reexported): a dependent that still names a moved item by its old path, A's, keeps compiling only when A
# still resolves that path to the item, through a `pub use` (of the item, of its new module or a glob of it, followed
# through further `pub use` items and `pub mod` files of the crates). tools/bar.sh's dependents-check and main-drift
# drop only such moves from the changed pub items (affected.shape_dependents): main's new code naming the old path or
# the item's fields and methods still compiles.

MOVABLE = frozenset({"spec", "closed-spec", "proof", "exec", "struct", "enum", "union", "trait-header", "type",
                     "const", "static", "group", "use"})


class Moves:
    """moves()'s result: `by_crate`, {crate: identities of its old items that moved}; `renames`, {(old crate's path
    root, new crate's path root, name)} of the moved items, for respell(); `places`, {(crate, identity): (old module
    path, new crate, new module path, name, the old item)} for the moves whose files were given: the path under which
    the item (for an impl's item, its type or trait) was named, for reexported(); `arrived`, {(crate, identity of
    the old item): (new crate, identity of the new item)}."""

    def __init__(self, by_crate: dict[str, set[tuple]], renames: set[tuple[str, str, str]], places=None,
                 arrived=None):
        self.by_crate, self.renames, self.places, self.arrived = by_crate, renames, places or {}, arrived or {}

    def arrivals(self, crate: str) -> set[tuple]:
        """The identities of the new items of `crate` that are moves' targets."""
        return {n for (_, o), (b, n) in self.arrived.items() if b == crate}


def respell(toks: tuple[str, ...], renames, side: int) -> tuple[str, ...]:
    """`toks` with each path naming a moved item by its crate on this `side` (0: the old crate's root, 1: the new
    crate's; `root :: .. :: name`) spelled `<moved> :: name`, so a caller whose only edit repoints a path to the
    item's new crate reads as unchanged. Paths that do not start at a crate root are left alone."""
    if not renames:
        return toks
    want = {(r[side], r[2]) for r in renames}
    roots = {r for r, _ in want}
    out: list[str] = []
    i, n = 0, len(toks)
    while i < n:
        t = toks[i]
        if t in roots and not (i >= 2 and toks[i - 1] == ":" and toks[i - 2] == ":") and \
                not (i >= 1 and toks[i - 1] == "$"):
            j = i
            while j + 3 < n and toks[j + 1] == ":" and toks[j + 2] == ":" and _IDENT.fullmatch(toks[j + 3]):
                j += 3
            if j > i and (t, toks[j]) in want:
                out += ["<moved>", ":", ":", toks[j]]
                i = j + 1
                continue
        out.append(t)
        i += 1
    return tuple(out)


def _free(it: Item) -> bool:
    return not any(it.key[i] in ("impl", "trait") for i in range(0, len(it.key) - 2, 2))


def _spell(toks: tuple[str, ...], root: str) -> tuple[str, ...]:
    """`toks` with each path-leading `crate` (`crate ::`, not `$crate`) replaced by `root`."""
    out = list(toks)
    for i, t in enumerate(out):
        if t == "crate" and i + 2 < len(out) and out[i + 1] == ":" and out[i + 2] == ":" \
                and (i == 0 or out[i - 1] != "$"):
            out[i] = root
    return tuple(out)


def identity(it: Item) -> tuple:
    """An item's identity within one side of one crate, as moves() reports moved items."""
    return (_vkey(it), it.kind, it.header, it.body)


def _move_key(it: Item, root: str) -> tuple:
    body = it.body if it.kind == "spec" else ()
    return (it.kind, it.name, _spell(it.header, root), _spell(body, root))


def _use_paths(it: Item, root: str) -> list[tuple[tuple[str, ...], str]]:
    """A `use` item's leaves: (path segments with `crate` spelled as `root`, the name it binds; `*` for a glob)."""
    h = list(it.header)
    if "use" not in h:
        return []
    out: list[tuple[tuple[str, ...], str]] = []
    stack: list[list[str]] = [[]]
    cur: list[str] = []
    j = h.index("use") + 1
    while j < len(h):
        t = h[j]
        if t == "{":
            stack.append(stack[-1] + cur)
            cur = []
        elif t in (",", "}", ";"):
            if cur:
                out.append((tuple(stack[-1] + cur), cur[-1]))
            cur = []
            if t == "}":
                stack.pop()
        elif t == "*":
            out.append((tuple(stack[-1] + cur + ["*"]), "*"))
            cur = []
        elif t == "as" and j + 1 < len(h):
            out.append((tuple(stack[-1] + cur), h[j + 1]))
            cur = []
            j += 1
        elif _IDENT.fullmatch(t):
            cur.append(t)
        j += 1
    return [(tuple(root if (k == 0 and s == "crate") else s for k, s in enumerate(p)), b) for p, b in out]


def _inline_mods(key: tuple) -> tuple[str, ...] | None:
    """The inline `mod` names on an item's container path, outermost first; None when an impl or a trait contains it."""
    out = []
    for i in range(0, len(key) - 2, 2):
        if key[i] != "mod":
            return None
        out.append(key[i + 1])
    return tuple(out)


def _owner(it: Item) -> str | None:
    """The type an impl's item belongs to (an impl header: its self type), or the trait a trait's item belongs to; None
    for a free item."""
    if it.kind == "impl-header":
        return it.name
    for k in range(len(it.key) - 4, -1, -2):
        if it.key[k] == "impl":
            return _impl_self(it.key[k + 1].split())
        if it.key[k] == "trait":
            return it.key[k + 1]
    return None


def _member_key(it: Item, root: str) -> tuple:
    """_move_key for an impl's or a trait's item: its container path (impl headers with `crate::` spelled) too."""
    path = tuple(" ".join(_spell(tuple(x.split()), root)) if i % 2 else x for i, x in enumerate(it.key[:-2]))
    body = it.body if it.kind == "spec" else ()
    return (path, it.kind, it.name, _spell(it.header, root), _spell(body, root))


TYPES = frozenset({"struct", "enum", "union", "type", "trait-header"})


def moves(crates: dict[str, tuple[str, list]]) -> Moves | None:
    """For the edited crates `crates` ({crate: (its name as a path root, [(old, new) texts of its changed library
    files, or (old, new, the file's module path in the crate, None when it has none)])}): the items that moved unchanged from one of these crates to
    another (see the section comment, and Moves), each item matched to at most one addition. None when a side does not
    parse (no move is recognized)."""
    old: dict[str, list[Item]] = {}
    new: dict[str, list[Item]] = {}
    files_new: dict[str, list[list[Item]]] = {}
    where: dict[int, tuple[str, ...] | None] = {}  # id(item) -> its file's module path
    try:
        for c, (_, pairs) in crates.items():
            old[c], new[c], files_new[c] = [], [], []
            for pair in pairs:
                a, b = pair[0], pair[1]
                fmod = pair[2] if len(pair) > 2 else None
                na = items(tokens(a)) if a is not None else []
                nb = items(tokens(b)) if b is not None else []
                for it in na + nb:
                    where[id(it)] = fmod
                old[c] += na
                new[c] += nb
                files_new[c].append(nb)
    except (ParseError, IndexError, RecursionError):
        return None

    def vk(it: Item) -> tuple:  # a `use` binding the name is not the item
        return (_vkey(it), it.kind == "use")

    def delta(xs: list[Item], ys: list[Item]) -> list[Item]:
        """The items of xs whose key ys holds fewer times (by _vkey, so a move between files of a crate is not one)."""
        left: dict[tuple, int] = {}
        for y in ys:
            left[vk(y)] = left.get(vk(y), 0) + 1
        out = []
        for x in xs:
            if left.get(vk(x), 0):
                left[vk(x)] -= 1
            else:
                out.append(x)
        return out

    def movable(it: Item) -> bool:  # a private `use` binds no caller's name: not a move to report
        return (it.kind in MOVABLE and _free(it) and bool(it.name) and not it.typeinv and not it.opaque
                and (it.kind != "use" or it.public))

    def member(it: Item) -> bool:  # an impl's or a trait's item, or an impl header
        return (_owner(it) is not None and bool(it.name) and not it.typeinv and not it.opaque
                and it.kind not in ("use", "macro", "global"))

    gone = {c: delta(old[c], new[c]) for c in crates}
    removed = {c: [it for it in gone[c] if movable(it)] for c in crates}
    added = {c: delta(new[c], old[c]) for c in crates}
    offer: dict[tuple, list[tuple[str, Item]]] = {}
    for b, its in added.items():
        for it in its:
            if movable(it):
                offer.setdefault(_move_key(it, crates[b][0]), []).append((b, it))
    matched: list[tuple[str, Item, str, Item]] = []
    for a, its in removed.items():
        for it in its:
            cands = offer.get(_move_key(it, crates[a][0]), [])
            k = next((k for k, (b, _) in enumerate(cands) if b != a), None)
            if k is not None:
                b, n = cands.pop(k)
                matched.append((a, it, b, n))

    def members(pairs) -> list[tuple[str, Item, str, Item]]:
        """The impl and trait items that move with the moved types and traits of `pairs`."""
        types: dict[tuple[str, str], set[str]] = {}
        for a, o, b, _ in pairs:
            if o.kind in TYPES:
                types.setdefault((a, b), set()).add(o.name)
        out = []
        for (a, b), names in types.items():
            avail: dict[tuple, list[Item]] = {}
            for it in added[b]:
                if member(it) and _owner(it) in names:
                    avail.setdefault(_member_key(it, crates[b][0]), []).append(it)
            for it in gone[a]:
                if member(it) and _owner(it) in names:
                    cands = avail.get(_member_key(it, crates[a][0]))
                    if cands:
                        out.append((a, it, b, cands.pop(0)))
        return out

    def strays(a: str, n: Item, b: str, moved_new: set[int], moved_names: set[str], old_uses) -> set[str]:
        """The names `n` (moved to `b`) uses that may mean something else in B: an unmatched addition, a new import."""
        words = set(n.header) | set(n.body)
        out = {x.name for x in added[b] if id(x) not in moved_new and x.kind != "use" and x.name} & words
        here = next((f for f in files_new[b] if any(x is n for x in f)), [])
        for u in (x for x in here if x.kind == "use"):
            for p, bound in _use_paths(u, crates[b][0]):
                if p in old_uses[a] or (p and p[-1] in moved_names):
                    continue
                if bound == "*" or bound in words:
                    out.add(" :: ".join(p))
        return out

    # Names must mean the same in B: drop every move whose tokens name an unmatched addition of B or a new import.
    while True:
        tied = members(matched)
        moved_new = {id(n) for _, _, _, n in matched + tied}
        moved_names = {n.name for _, _, _, n in matched}
        old_uses: dict[str, set[tuple[str, ...]]] = {}
        for a in {a for a, _, _, _ in matched}:
            old_uses[a] = {p for it in old[a] if it.kind == "use" for p, _ in _use_paths(it, crates[a][0])}
        keep = [m for m in matched if not strays(m[0], m[3], m[2], moved_new, moved_names, old_uses)]
        if len(keep) == len(matched):
            break
        matched = keep
    tied = [m for m in tied if not strays(m[0], m[3], m[2], moved_new, moved_names, old_uses)]
    out: dict[str, set[tuple]] = {}
    renames: set[tuple[str, str, str]] = set()
    places: dict[tuple[str, tuple], tuple] = {}
    typed: dict[tuple[str, str, str], tuple] = {}
    arrived = {(a, identity(o)): (b, identity(n)) for a, o, b, n in matched + tied}
    for a, o, b, n in matched:
        out.setdefault(a, set()).add(identity(o))
        if o.kind != "use":
            renames.add((crates[a][0], crates[b][0], o.name))
        om, nm = where.get(id(o)), where.get(id(n))
        io, inn = _inline_mods(o.key), _inline_mods(n.key)
        if om is not None and nm is not None and io is not None and inn is not None and o.kind != "use":
            places[(a, identity(o))] = (om + io, b, nm + inn, o.name, o)
            if o.kind in TYPES:
                typed[(a, b, o.name)] = places[(a, identity(o))]
    for a, o, b, _ in tied:
        out.setdefault(a, set()).add(identity(o))
        if (a, b, _owner(o)) in typed:
            places[(a, identity(o))] = typed[(a, b, _owner(o))]
    return Moves(out, renames, places, arrived)


def _ghost_only(it: Item) -> bool:
    """An item plain cargo erases (a spec or proof fn), so a re-export under `cfg(verus_keep_ghost)` reaches every use
    of it. A ghost or tracked type is not erased: plain code names it, so a gated re-export of one does not count."""
    return it.kind in ("spec", "closed-spec", "proof")


def reexported(m: Moves, roots: dict[str, str], read) -> Moves:
    """The moves of `m` whose old path still names the moved item: the crate it left resolves the path (its old
    module, then its name; for an impl's or a trait's item, its type's or trait's) to the item's new place, through
    `pub use` items (a name, a module, a glob) and `pub mod` files, across the crates of `roots` ({crate: its name as a
    path root}). `read(crate, module)`: the head text of the file holding module `module` (a tuple of names; () the
    crate root) of a crate, or None when no file holds it. A
    re-export under a `cfg` other than `cfg(verus_keep_ghost)` (of a spec or proof item) does not count, nor does
    a move whose place is unknown (Moves.places) or a path the reader cannot follow (a `#[path]` module, a file that
    does not parse)."""
    crate_of = {r: c for c, r in roots.items()}
    parsed: dict[tuple[str, tuple], tuple | None] = {}

    def file(c: str, mod: tuple[str, ...]):
        if (c, mod) not in parsed:
            text = read(c, mod)
            try:
                parsed[(c, mod)] = None if text is None else (items(tokens(text)), [t for t, _ in tokens(text)])
            except (ParseError, IndexError, RecursionError):
                parsed[(c, mod)] = None
        return parsed[(c, mod)]

    def module(c: str, mod: tuple[str, ...]):
        """(the items of module `mod` of crate `c`, its file's tokens, its inline path) or None."""
        for j in range(len(mod), -1, -1):
            f = file(c, mod[:j])
            if f is None:
                continue
            inline = tuple(x for name in mod[j:] for x in ("mod", name))
            if inline and not any(it.key[:len(inline)] == inline for it in f[0]):
                return None  # no such inline module: the file for `mod[:j]` holds no `mod` block of it
            return [it for it in f[0] if it.key[:-2] == inline], f[1], inline
        return None

    def pub_mod(c: str, mod: tuple[str, ...], name: str) -> bool:
        here = module(c, mod)
        if here is None or module(c, mod + (name,)) is None:
            return False
        toks = here[1]
        return any(toks[i:i + 3] == ["pub", "mod", name] for i in range(len(toks) - 2))

    def binds(c: str, its, it_moved: Item):
        """The pub `use` leaves of a module's items that count: (path, bound name)."""
        out = []
        for u in its:
            if u.kind != "use" or not u.public:
                continue
            cfgs = [a for a in u.attrs if a.startswith("cfg")]
            if any(a != "cfg ( verus_keep_ghost )" and a not in it_moved.attrs for a in cfgs):
                continue
            if cfgs and "cfg ( verus_keep_ghost )" in cfgs and not _ghost_only(it_moved) \
                    and "cfg ( verus_keep_ghost )" not in it_moved.attrs:
                continue
            out += _use_paths(u, roots[c])
        return out

    def resolve(c: str, mod: tuple[str, ...], path: tuple[str, ...], it_moved: Item, depth: int = 0):
        """(crate, module, name) of the declared item `path` names from module `mod` of crate `c`, or None."""
        if depth > 16 or not path:
            return None
        rest = path
        if path[0] in crate_of:
            c, mod, rest = crate_of[path[0]], (), path[1:]
        elif path[0] == "self":
            rest = path[1:]
        elif path[0] == "super":
            if not mod:
                return None
            mod, rest = mod[:-1], path[1:]
        while rest and rest[0] == "super":
            if not mod:
                return None
            mod, rest = mod[:-1], rest[1:]
        if not rest:
            return None
        for i, seg in enumerate(rest):
            here = module(c, mod)
            if here is None:
                return None
            its = here[0]
            leaves = binds(c, its, it_moved)
            if i < len(rest) - 1:
                if pub_mod(c, mod, seg):
                    mod = mod + (seg,)
                    continue
                tgt = next((p for p, bound in leaves if bound == seg), None)
                return None if tgt is None else resolve(c, mod, tgt + rest[i + 1:], it_moved, depth + 1)
            if any(it.name == seg and it.kind not in ("use", "impl-header", "macro") for it in its):
                return (c, mod, seg)
            tgt = next((p for p, bound in leaves if bound == seg), None)
            if tgt is not None:
                return resolve(c, mod, tgt, it_moved, depth + 1)
            for p, bound in leaves:
                if bound == "*":
                    got = resolve(c, mod, p[:-1] + (seg,), it_moved, depth + 1)
                    if got is not None:
                        return got
        return None

    by: dict[str, set[tuple]] = {}
    names: set[tuple[str, str]] = set()
    places: dict[tuple[str, tuple], tuple] = {}
    for a, ids in m.by_crate.items():
        for ident in ids:
            pl = m.places.get((a, ident))
            if pl is None or a not in roots:
                continue
            old_mod, b, new_mod, name, it = pl
            if resolve(a, (), (roots[a],) + old_mod + (name,), it) == (b, new_mod, name):
                by.setdefault(a, set()).add(ident)
                places[(a, ident)] = pl
                names.add((roots[a], name))
    renames = {r for r in m.renames if (r[0], r[2]) in names}
    return Moves(by, renames, places, {k: v for k, v in m.arrived.items() if k in places})
