"""The premise ledger's rule: the rows of core/spec/premises/ and the conditions of the claim pair both ways (that directory's README.md says how),
and the two functions that give a caller the claim give it whole and ask for nothing. The claim is `release_claim`, in the core.

tools/hygiene.py runs it (`premises-ledger`) and tools/lint.sh runs that. It is a file of its own because the server's lock counts these rows: an edit
here asks the Core lead's sign (LOCK_PATHS of tools/needs_sign.py), and so does an edit of a line that runs it (LOCK_LINES). So it imports nothing of
ours: what it reads, it reads itself. The crates of the workspace and the names of the trust assumptions are here for that, and hygiene.py takes them from here.

It reads the CONDITIONS of the claim. It does not see a conclusion that is gone, weaker, or said of another thing, nor a premise changed in the same
way on every line: who signs an edit of the claim reads for these. So it passes the claim without its line `exists|w| run_of(t, w)`, and a `let` whose
one call is of another function. A function that the claim says is read open when CLAIM_GROUPS names it, and must be named there when the module
CLAIM_MODULE defines it. One of any other module is a conclusion by its name: a condition inside it is not seen.
"""

from __future__ import annotations

import functools
import itertools
import re
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple


def _load_toml(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def workspace_crates(ws: Path) -> list[tuple[str, str, str]]:
    """(path, name, description) of every member crate of the workspace at `ws`, sorted by path: the root
    Cargo.toml's `members` globs, minus `exclude`, keeping directories whose Cargo.toml has a `[package]`."""
    root = _load_toml(ws / "Cargo.toml").get("workspace", {})
    excluded = [e.rstrip("/") for e in root.get("exclude", [])]
    found: dict[str, tuple[str, str, str]] = {}
    for pattern in root.get("members", []):
        for d in sorted(ws.glob(pattern)):
            rel = d.relative_to(ws).as_posix()
            toml = d / "Cargo.toml"
            # Cargo's rule: an `exclude` entry drops itself and every path under it.
            if any(rel == e or rel.startswith(e + "/") for e in excluded) or not toml.is_file():
                continue
            pkg = _load_toml(toml).get("package")
            if pkg is not None:
                found[rel] = (rel, pkg.get("name", ""), " ".join(str(pkg.get("description", "")).split()))
    return [found[k] for k in sorted(found)]


def built_with(manifests: Mapping[str, dict]) -> dict[str, list[str]]:
    """The crates that each crate of `manifests` (its folder, its Cargo.toml) is built with, by their folders: its dependencies and build dependencies, on every system. What its tests alone
    use is in nothing that runs. Of two crates of one name both count."""
    folders: dict[str, set[str]] = {}
    for at, given in manifests.items():
        folders.setdefault((given.get("package") or {}).get("name"), set()).add(at)
    out = {}
    for at, given in manifests.items():
        tables = [t.get(k) or {} for t in (given, *(given.get("target") or {}).values()) for k in ("dependencies", "build-dependencies", "build_dependencies")]
        names = {d.get("package", n) if isinstance(d, dict) else n for t in tables for n, d in t.items()}
        out[at] = sorted({to for n in names for to in folders.get(n, ())})
    return out


def reached(tree: Mapping[str, list[str]], start: str) -> dict[str, str | None]:
    """The crates that `start` is built with in `tree` (built_with), itself among them, the nearest first, each with the one through which it came."""
    came: dict[str, str | None] = {start: None}
    todo = [start]
    for at in todo:
        for to in tree[at]:
            if to not in came:
                came[to] = at
                todo.append(to)
    return came


ASSUMPTIONS_DIR = "trust/assumptions"
ROW_RULE = "config/lint-rules/claim-premises.toml"


def trust_assumption_names(ws: Path) -> set[str]:
    """Every name that is a trust assumption: each trust/assumptions file's path without `.md`, and each premise the claim rule's
    `row_patterns` capture in an assumption's file."""
    rule = _load_toml(ws / ROW_RULE) if (ws / ROW_RULE).exists() else {}  # no claim rule: the files' names only
    pats = [re.compile(p) for p in rule.get("ast", {}).get("rules", {}).get("claim-premises", {}).get("row_patterns", [])]
    names: set[str] = set()
    home = ws / ASSUMPTIONS_DIR
    for f in sorted(home.rglob("*.md")):
        names.add(f.relative_to(home).as_posix()[: -len(".md")])
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            for p in pats:
                names.update(m.group(1) for m in p.finditer(line))
    return names


PREMISES_DIR = "core/spec/premises"
CLAIM_OWNER = "CheckedExecution"  # the type that a caller has of a session; its `serves` and `serves_stream` give the claim
CLAIM_CRATE = "coral-runtime-session"  # the crate of CLAIM_OWNER


class Statement(NamedTuple):
    """One statement whose conditions the ledger reads."""

    crates: tuple[str, ...]  # the first states it, the others define what it names; a condition may stand in any
    says: tuple[str, ...]  # the spec functions that are read open, the first is the statement
    # What says of which run, client or decode rule a line speaks, and is nothing to discharge: the call as it is written, letter for letter,
    # with `{}` for a variable that the line binds and that what it says speaks of. So the same call of anything else, or one of the same name in another place, is a condition.
    guards: tuple[str, ...]
    # The fact of the deployment behind which a set of conditions may be asked, as the statement says it on no condition. `fact ==> set` assumes less than the
    # set, so the ledger names every condition of the set as before; any other guard of a set is refused.
    guard: str
    # The types that a line may bind a variable of, as the statement has them: of a narrower one, or one more variable of an empty one, it says less.
    binds: tuple[str, ...]


CLAIM_MODULE = "claim"  # the module of the claim's crate in which the groups stand; what else it defines may be no part of the claim
# The groups that the two are written with. Each is read open too, so a condition in a line of one is a condition of the claim.
CLAIM_GROUPS = ("rewrites_preserve_exact_reference", "optimized_graph_explains_run", "submitted_work_follows_plans", "session_trace_consistent",
                "collectives_on_whole_joined_groups")
CLAIM = Statement(("coral-spec",), ("release_claim", "run_serves", *CLAIM_GROUPS), ("run_of(t, {})", "t.client_outputs.contains_key({})", "t.opened.rules.contains_key({})"),
                  "contracts_declared(t.opened.d, t.opened.declared)", ("Served", "ReqId", "int"))
CLAIM_HIDES = re.compile(r"<==|\|\||!(?!=)|\b(?:if|match|matches|choose|implies)\b")  # no other way to write a condition


@functools.lru_cache(maxsize=16)
def _strip_comments(text: str) -> str:
    text = re.sub(r"//[^\n]*", "", text)
    while (less := re.sub(r"/\*(?:(?!/\*|\*/).)*\*/", " ", text, flags=re.S)) != text:  # innermost first: they nest
        text = less
    return text


def _split_top(text: str, sep: str) -> list[str]:
    """`text` cut at each `sep` outside parentheses, brackets and braces; blank parts dropped."""
    out, depth, start, i = [], 0, 0, 0
    while i < len(text):
        depth += (text[i] in "([{") - (text[i] in ")]}")
        if depth == 0 and text.startswith(sep, i):
            out.append(text[start:i])
            start = i = i + len(sep)
        else:
            i += 1
    return [p for p in (" ".join(p.split()) for p in [*out, text[start:]]) if p]


def _called(clause: str) -> str | None:
    """The predicate `clause` calls (`L::ok(r, m)` gives `ok`), or None when it is not one plain call."""
    m = re.fullmatch(r"(?:\w+(?:::|\.|\(\)\.))*(\w+)(\(.*\))", re.sub(r"::<[^<>]*>", "", clause))
    if not m:
        return None
    depth = list(itertools.accumulate((c in "([{") - (c in ")]}") for c in m[2]))
    return m[1] if 0 in depth and depth.index(0) == len(depth) - 1 else None  # `a(x) == b(y)` is no call


def _crate_files(ws: Path, crate: str, crates: list[tuple[str, str, str]]) -> list[tuple[Path, str]]:
    """Each file of crate `crate` of the workspace's `crates`, by its path in `src`, without its comments."""
    dirs = [ws / d / "src" for d, name, _ in crates if name == crate]
    return [(p.relative_to(d), _strip_comments(p.read_text(encoding="utf-8", errors="replace"))) for d in dirs for p in sorted(d.rglob("*")) if p.is_file()]


def _crate_source(ws: Path, crate: str, crates: list[tuple[str, str, str]]) -> str:
    """The source of crate `crate` without its comments; empty when there is no such crate."""
    return "\n".join(text for _, text in _crate_files(ws, crate, crates))


@functools.lru_cache(maxsize=4096)  # the ledger asks for the same functions of one crate many times
def _fn_parts(src: str, name: str) -> tuple[str, str] | None:
    """(what follows the parameters up to the body, the body) of `spec fn name` in `src`, and of no other function of that name;
    the body of a trait's declaration is empty. None when `src` does not define it."""
    m = re.search(rf"spec fn {re.escape(name)}\b[^(]*", src)  # no \b in front: a plain prefix makes the search 20 times faster
    return _parts_from(src, m.end()) if m else None


def _parts_from(src: str, i: int) -> tuple[str, str] | None:
    """`_fn_parts` of the function whose parameters open at `i`."""
    depth, opened = 0, None
    after = None
    while i < len(src):
        c = src[i]
        if depth == 0 and after is not None and c in "{;" and not (c == "{" and src[after:i].rstrip().endswith("==>")):  # `==> {` opens no body
            opened = i
            if c == ";":
                return src[after:i], ""
        depth += (c in "([{") - (c in ")]}")
        i += 1
        if depth == 0 and after is None:
            after = i
        elif depth == 0 and opened is not None:
            return src[after:opened], src[opened + 1:i - 1]
    return None


def _unguarded(body: str, guard: str) -> str:
    """`body` without the one guard `guard ==>` in front of all that it says, as `&&&` lines behind its `let`s; `body` itself when it has another form. In the
    guard `d` is the opened plan's data only where the one `let` that binds a `d` says so, and `t` the claim's own only where no `let` binds one."""
    m = re.fullmatch(r"((?:\s*let [^;]*;)*)\s*(\w+\([^()]*\)) ==> (.*)", body.rstrip(), re.S)
    if not m:
        return body
    binds = [x for x in re.findall(r"\blet\s([^;]*);", m[1]) if re.search(r"\b[dt]\b", x.partition("=")[0])]
    if binds not in ([], ["d = t.opened.d"]):
        return body
    said = re.sub(r"\(d,", "(t.opened.d,", m[2]) if binds else m[2]
    rest = m[3].strip()
    block = rest.startswith("{") and rest.endswith("}")
    return f"{m[1]} {rest[1:-1] if block else '&&& ' + rest}" if said == guard and len(_split_top(rest, "==>")) == 1 else body


PLAIN = re.compile(r"[&*]*\w+(?:\.\w+)*")  # an argument that names a thing: a variable or a field of one
LETS = re.compile(r"(?:\s*let [^;]*;)*\s*")


def _odd_arg(call: str) -> str:
    """The first argument of `call` that is no plain name, else empty: `ok(d, other(r))` asks `ok` of another thing than `ok(d, r)`, under the same name."""
    inner = re.fullmatch(r"(?:\w+(?:::|\.|\(\)\.))*\w+\((.*)\)", re.sub(r"::<[^<>]*>", "", call))
    return next((a for a in _split_top(inner[1] if inner else call, ",") if not PLAIN.fullmatch(a)), "")


def _odd_let(lets: str, calls: int) -> str:
    """The first right side in `lets` that has more than plain names and, in all of `lets`, `calls` calls of plain names, else empty."""
    for right in re.findall(r"\blet\s[^;=]*=([^;]*);", lets):
        right = " ".join(right.split())
        for x in _split_top(right[1:-1] if right.startswith("(") and right.endswith(")") else right, ","):
            if not PLAIN.fullmatch(x):
                calls -= 1
                if calls < 0 or not _called(x) or _odd_arg(x):
                    return right
    return ""


def _odd_head(src: str, name: str) -> str:
    """What stands around the name of `spec fn name` beside `pub open`, `#[verifier::opaque]`, its parameters and `-> bool`, else empty: the body that is
    read has its meaning only under a `when`, or none, where a word more says so."""
    at = src.index(f"spec fn {name}")
    front = " ".join(re.split(r"[{};]", src[:at])[-1].split())
    if front not in ("pub open", "#[verifier::opaque] pub open"):
        return front or "no `pub open`"
    generics = src[at + len(f"spec fn {name}"):src.index("(", at)].strip()
    after = " ".join((_fn_parts(src, name) or ("", ""))[0].split())
    return generics or ("" if after == "-> bool" else after or "no `-> bool`")


def _bound_twice(src: str, name: str, lets: str, bound: list[str]) -> str:
    """The first name that is bound twice among the parameters of `spec fn name`, its `lets` and `bound`, else empty: what follows speaks of the last one."""
    head = re.search(rf"spec fn {re.escape(name)}\b[^(]*\(([^{{;]*)", src)
    names = re.findall(r"(\w+) ?:(?!:)", head[1]) if head else []
    for x in re.findall(r"\blet\s([^;=]*)=", lets):
        names += re.findall(r"\b[a-z_]\w*", re.sub(r"(?<!:):(?!:).*", "", x))
    names += bound
    return next((n for i, n in enumerate(names) if n != "_" and n in names[:i]), "")


def _conjuncts(src: str, name: str, guard: str) -> tuple[list[str], str]:
    """(the predicates spec function `name` is the conjunction of, behind any plain `let` and the one guard `guard`; what is wrong with it, by its own text).
    No predicates when a conjunct is anything but one call, or when the body has a form in which a condition could hide, an argument of a call too. That is
    wrong only of a body with an `&&&` or an arrow: any other is no set, but one condition by its own name."""
    whole = (_fn_parts(src, name) or ("", ""))[1]
    body = _unguarded(whole, guard)
    lets, _, rest = body.partition("&&&")
    parts = [x for c in _split_top(rest, "&&&") for x in _split_top(c, "&&")]
    calls = [_called(x) for x in parts]
    why = ""
    if m := CLAIM_HIDES.search(body):
        why = f"it has `{m[0]}`"
    elif "==>" in body:
        why = f"`{' '.join(re.split(r'[;{}]', body.partition('==>')[0])[-1].split())} ==>` in it is not the one fact that the claim says itself, letter for letter on a line `&&& ..`"
    elif "|" in body:
        why = "it has a closure or a quantifier"
    elif not LETS.fullmatch(lets):
        why = f"`{' '.join(lets.split())}` stands before its first `&&&`"
    elif not all(calls):
        why = f"`{parts[calls.index(None)]}` in it is not one named call"
    if why or not calls:
        return [], why if "&&&" in whole or "==>" in whole else ""
    if again := next((x for i, x in enumerate(parts) if calls[i] in calls[:i]), ""):
        why = f"`{again}` in it reads that condition twice"
    elif odd := next((x for x in parts if _odd_arg(x)), ""):
        why = f"`{odd}` in it speaks of `{_odd_arg(odd)}`, which is no plain name"
    elif again := _bound_twice(src, name, lets, []):
        why = f"it binds `{again}` twice"
    elif odd := _odd_let(lets, 0):
        why = f"a `let` in it gives `{odd}`, which is no plain name"
    elif odd := _odd_head(src, name):
        why = f"`{odd}` stands around its name, and only `pub open`, `#[verifier::opaque]` and `-> bool` may"
    return calls, why


def _claim_conditions(home: str, of: Statement, groups: str) -> tuple[list[str], list[str]]:
    """(the conditions of statement `of`, what is wrong with it), in the source `home` of its crates, whose module CLAIM_MODULE has the source `groups`.

    A condition is a call left of an implication of its functions, but for one of its `guards` on a variable that the
    line binds. A statement has one form, so that no condition hides: conjuncts `&&& ..`, each a named call,
    calls joined by `&&`, a block of such conjuncts, `calls joined by && ==>` one of these, or a `forall` or (without an
    arrow) an `exists` over one of these. No `exists` stands over a function that is read open: it would say of one run what is said of each.

    What cannot be read so is named as wrong, by its own text, and so is a set of conditions that cannot be read open. A row stands for a condition by its
    name alone. So every line asks a condition of the same things, by plain names, and nothing is read twice. A conclusion, too, is said of plain names."""
    found, odd, opened = [], [], []
    asked: dict[str, str] = {}  # each condition, as the first line that has it asks it
    seen: set[tuple[str, str, str]] = set()  # (function, all that stands in front, call)

    def read(fn: str) -> None:
        opened.append(fn)
        n = len(re.findall(rf"spec fn {fn}\b", home))
        if n != 1:
            odd.append(f"crate {of.crates[0]} defines `spec fn {fn}` {n} times, and the ledger follows one")
        else:
            if word := _odd_head(home, fn):
                odd.append(f"`{word}` stands around the name of `{fn}`, and only `pub open`, `#[verifier::opaque]` and `-> bool` may")
            block(fn, _fn_parts(home, fn)[1])

    def block(fn: str, text: str, front: str = "", above: str = "", outer: tuple[str, ...] = ()) -> None:
        text = re.sub(r"::<[^<>]*(?:<[^<>]*>[^<>]*)*>|#!?\[trigger[^\]]*\]", "", text)
        lets, _, rest = text.partition("&&&")
        if (m := CLAIM_HIDES.search(text)) or re.search(r"==>|\|", lets):
            odd.append(f"`{fn}` has `{m[0] if m else 'an arrow or a closure in a let'}`, in which a condition could hide")
            return
        if rest.strip() and not LETS.fullmatch(lets):
            odd.append(f"`{' '.join(lets.split())}` of `{fn}` stands before the first `&&&`, so it is not read")
        if twice := _bound_twice(home, fn, above + lets, list(outer)):
            odd.append(f"`{fn}` binds `{twice}` twice, in `{' '.join(lets.split())}`, so a line speaks of another one than it seems to")
        if right := _odd_let(above + lets, 1):
            odd.append(f"a `let` of `{fn}` gives `{right}`: only plain names and one call of plain names may stand there")
        for c in _split_top(rest, "&&&"):
            conjunct(fn, c, front, above + lets, outer)
        if not rest.strip():
            odd.append(f"`{fn}` has no line `&&& ..`")

    def plain(fn: str, text: str, call: str) -> None:
        if arg := _odd_arg(call):
            odd.append(f"`{call}` in `{text}` of `{fn}` speaks of `{arg}`, which is no plain name")

    def conjunct(fn: str, text: str, front: str, lets: str, outer: tuple[str, ...]) -> None:
        bound: set[str] = set()
        c, some = text, False
        while m := re.match(r"(forall|exists)\|([^|]*)\|", c):
            names = re.findall(r"(\w+) ?:(?!:)", m[2])
            for x in _split_top(m[2], ","):
                if x.partition(":")[2].strip() not in of.binds:
                    odd.append(f"`{text}` of `{fn}` binds `{x}`, and a line binds only variables of the types {', '.join(of.binds)}")
            bound |= set(names)
            outer += tuple(names)
            some, c = some or m[1] == "exists", c[m.end():].strip()
        sides = _split_top(c, "==>")
        left = _split_top(sides[0], "&&") if len(sides) == 2 else []
        right = sides[-1] if sides else ""
        named = [_called(x) for x in left]
        if "==>" in c and len(sides) != 2 or some and left or not all(named) or any("==>" in x for x in left):
            odd.append(f"`{text}` of `{fn}` is not `calls joined by && ==> ..`, so a condition could hide in it")
            return
        if some and (one := re.search(rf"\b(?:{'|'.join(of.says)})\b", right)):
            odd.append(f"`{text}` of `{fn}` says `{one[0]}` of one thing alone, and it is to hold of each")
            return
        if outer and (twice := _bound_twice(home, fn, lets, list(outer))):
            odd.append(f"`{text}` of `{fn}` binds `{twice}` a second time, so it speaks of another one than it seems to")
        guards = {g.format(v) for g in of.guards for v in bound & set(re.findall(r"\w+", right))}
        for i, (n, x) in enumerate(zip(named, left)):
            if x in left[:i]:
                odd.append(f"`{x}` in `{text}` of `{fn}` is read twice")
            if x not in guards:
                found.append(n)
                plain(fn, text, x)
                if asked.setdefault(n, x) != x:
                    odd.append(f"`{x}` in `{text}` of `{fn}` and `{asked[n]}` of another line are two conditions by one name")
        front += text.removesuffix(right)
        if right.startswith("{") and right.endswith("}"):
            block(fn, right[1:-1], front, lets, outer)
            return
        for x in _split_top(right, "&&"):
            called = _called(x)
            if not called or "==>" in x:
                odd.append(f"`{x}` of `{fn}` is not one named call, so a condition could hide in it")
                continue
            if (fn, front, x) in seen or called in opened:
                odd.append(f"`{x}` in `{text}` of `{fn}` is read twice")
            seen.add((fn, front, x))
            plain(fn, text, x)
            if called in of.says and called not in opened:
                read(called)
            elif called not in of.says and re.search(rf"\bfn {called}\b", groups):
                odd.append(f"`{x}` in `{text}` of `{fn}` is a group that CLAIM_GROUPS does not name, so a condition in it is not seen: "
                           f"name `{called}` in CLAIM_GROUPS of tools/claim_ledger.py, or define it outside the module `{CLAIM_MODULE}` if it is no group")

    read(of.says[0])
    odd += [f"`{of.says[0]}` does not say `{fn}`" for fn in of.says if fn not in opened]
    said = [" ".join(c.split()) for c in _split_top((_fn_parts(home, of.says[0]) or ("", ""))[1], "&&&")]
    guard = of.guard if of.guard in said else ""  # a fact that the statement does not say itself is no guard
    for x in (x for c in said for x in _split_top(c, "&&")):
        if x != of.guard and _called(x) == _called(of.guard):
            odd.append(f"`{x}` of `{of.says[0]}` is not `{of.guard}`, letter for letter: that is the one fact behind which a set of conditions may be asked")
    out: dict[str, str] = {}  # each condition, and the name that the statement has for it
    for name in dict.fromkeys(found):  # a set that the crate names stands for its conjuncts
        n = len(re.findall(rf"spec fn {re.escape(name)}\b", home))
        if n > 1:
            odd.append(f"crate {of.crates[0]} defines `spec fn {name}` {n} times, and the ledger follows one")
        inside, why = _conjuncts(home, name, guard) if n else ([], "")
        if why:
            odd.append(f"`{asked[name]}` cannot be read as a set of conditions: {why}")
        for x in dict.fromkeys(inside or [name]):
            if x in out:
                odd.append(f"condition `{x}` is read twice, in `{asked[out[x]]}` and in `{asked[name]}`")
            out.setdefault(x, name)
    return list(out), odd


def _claim_module(files: list[tuple[Path, str]]) -> tuple[str, list[str]]:
    """(the source of CLAIM_MODULE and of the modules in it, what is wrong with it), of the claim's crate given as (path, source without comments)."""
    text = "\n".join(t for f, t in files if f.with_suffix("").parts[0] == CLAIM_MODULE)
    if not text.strip():
        return "", [f"the module `{CLAIM_MODULE}` of crate {CLAIM.crates[0]} is not there, so a group that CLAIM_GROUPS does not name would not be seen: "
                    "name the module that has the groups in CLAIM_MODULE of tools/claim_ledger.py"]
    return text, [f"the group `{g}` does not stand in the module `{CLAIM_MODULE}`: all of them stand in one, so that one more is seen"
                  for g in CLAIM_GROUPS if not re.search(rf"\bspec fn {g}\b", text)]


def _is_test_file(rel: Path) -> bool:
    return any(re.fullmatch(r"tests?|.*_tests?|tests?_.*", x) for x in (*rel.parts[:-1], rel.stem))


# The two functions of CLAIM_OWNER that give the claim to a caller, each whole from its parameters to its body. `serves`: the release claim of what its own
# state's trace says, for any pins, and that this state's weights are those of its files. And `serves_stream`: of a stream `x` that this session made, on no
# other condition, that it was told the session's history. A word more or less could be a condition.
CLAIM_GIVERS = {
    "serves": """(&self) ensures forall|pins: PinnedFiles| release_claim(#[trigger] self.execution_state().trace(pins)),
        forall|pins: PinnedFiles| claimed_by_any(#[trigger] self.execution_state().trace(pins)), weights_of_files(self.execution_state()),""",
    "serves_stream": """(&self, x: &Stream<W>) ensures
        x.ident().session == self.execution_state().clients_at() ==> stream_reads_sent_chunks(*x, self.execution_state().submitted(), self.execution_state().history()),""",
}


def _is_marked(before: str) -> bool:
    """Whether an attribute or a word marks the item right after `before`: else that is the end of another item, or a block's or the file's start."""
    return before.rstrip()[-1:] not in ("{", "}", ";", "")


def _claim_givers(files: list[tuple[Path, str]]) -> list[str]:
    """What is wrong with CLAIM_GIVERS in the claim's crate, given as (path, source without comments). A condition of the claim could move
    into their `requires`, unseen by the statement, and a function that no one runs could say the claim in their place. So these two are
    read, and no other: each stands once in the crate, tests included (a second one of a type does not compile, so the one read is the one
    called), in an `impl` of the type itself (a trait's `requires` would not show), `pub`, run and verified: nothing marks it, its `impl`, the
    `verus!` around it or the `mod` lines that lead to its file, no module stands in that file, and the file is no test's."""
    found: dict[str, list[tuple[Path, str, str, str]]] = {name: [] for name in CLAIM_GIVERS}
    text_of = {tuple(x for x in f.with_suffix("").parts if x not in ("lib", "mod")): t for f, t in files}
    for rel, src in files:
        if CLAIM_OWNER not in src:
            continue
        for m in re.finditer(rf"\bimpl\b([^{{;]*\b{CLAIM_OWNER}\b[^{{;]*)\{{", src):
            own = m[1].strip()
            if own.startswith("<"):  # the generics of the `impl`, with an arrow in a bound left out
                depth = list(itertools.accumulate((c == "<") - (c == ">") for c in own.replace("->", "  ")))
                own = own[depth.index(0) + 1:].strip() if 0 in depth else ""
            trait, _, last = own.rpartition(" for ")
            if not re.match(rf"(?:\w+::)*{CLAIM_OWNER}\b", last):
                continue  # of another type, which only names the owner
            end, depth = m.end(), 1
            while end < len(src) and depth:
                depth += (src[end] == "{") - (src[end] == "}")
                end += 1
            block = src[m.end():end]
            for name, hits in found.items():
                for f in re.finditer(rf"([\w():]+(?: [\w():]+)* )?\bfn {name}\b[^(;{{]*", block):
                    marked = _is_marked(src[:m.start()]) or _is_marked("{" + block[:f.start()])
                    marks = "marked by an attribute or a word" if marked else "in the impl of a trait" if trait else ""
                    head = (_parts_from(block, f.end()) or ("", ""))[0]
                    hits.append((rel, marks, (f[1] or "").strip(), block[f.end():block.index(head, f.end())] + head))
    errs = []
    for name, hits in found.items():
        who = f"`{CLAIM_OWNER}::{name}`"
        if len(hits) != 1:
            errs.append(f"crate {CLAIM_CRATE} has {who} {len(hits)} times, and it is the one function that gives a caller the claim")
            continue
        rel, marks, kind, head = hits[0]
        src = next(t for f, t in files if f == rel)
        way = tuple(x for x in rel.with_suffix("").parts if x not in ("lib", "mod"))
        lines = [re.search(rf"(?:\bpub(?:\([^)]*\))? )?\bmod {way[i]};", text_of.get(way[:i], "")) for i in range(len(way))]
        off = not all(lines) or any(_is_marked(text_of[way[:i]][:x.start()]) for i, x in enumerate(lines))
        if (marks or off or _is_test_file(rel) or any(_is_marked(src[:x.start()]) for x in re.finditer(r"\bverus! *\{", src))
                or re.search(r"#!\[cfg\(|\bverifier(?:::|\()external|^\s*(?:pub(?:\([^)]*\))? )?mod \w+\s*\{", src, re.M)):
            errs.append(f"{who} is not plainly a function that runs and is verified ({marks or rel}): nothing marks it, its `impl`, the `verus!` around "
                        "it or the `mod` lines of its file, it is of the type itself, and its file is no test's and has no `external` code and no module in it")
        if kind != "pub":
            errs.append(f"{who} is `{kind} fn`, not a `pub fn` that runs")
        if _one_text(head) != _one_text(CLAIM_GIVERS[name]):
            errs.append(f"{who} does not give the claim of its own state and requires nothing, so what it rests on is not only its conditions")
    return errs


def _one_text(clause: str) -> str:
    """`clause` without what a formatter or a type argument changes: blanks, a last comma, `::<..>`."""
    return re.sub(r",(?=[)\]}]|$)", "", re.sub(r"\s+", "", re.sub(r"::<[^<>]*(?:<[^<>]*>[^<>]*)*>", "", clause)))


ROW_FIELDS = {"names", "kind", "crate", "status", "owner", "note", "not_a_premise", "gap", "trust_row", "rule"}


def check_premises_ledger(ws: Path) -> list[str]:
    """Rows of PREMISES_DIR and conditions of the claim pair both ways (that directory's README.md says how)."""
    errs: list[str] = []

    def bad(where: str, why: str) -> None:
        errs.append(f"premises-ledger: {where}: {why}")

    crates = workspace_crates(ws)
    source = functools.cache(lambda crate: _crate_source(ws, crate, crates))
    core = source(next((n for d, n, _ in crates if d == str(Path(PREMISES_DIR).parent)), ""))
    claim = CLAIM.says[0]
    groups, astray = _claim_module(_crate_files(ws, CLAIM.crates[0], crates))
    premises, odd = _claim_conditions("\n".join(source(c) for c in CLAIM.crates), CLAIM, groups)
    for why in astray + odd:
        bad(claim, why)
    for why in _claim_givers(_crate_files(ws, CLAIM_CRATE, crates)):
        bad(claim, why)

    trust_assumptions = trust_assumption_names(ws)
    rows: dict[str, list[str]] = {}
    for f in sorted((ws / PREMISES_DIR).glob("*.toml")):
        r, rel = _load_toml(f), f"{PREMISES_DIR}/{f.name}"
        names, kind, status = r.get("names", []), r.get("kind"), r.get("status")
        if len(names) != 1 or kind not in ("predicate", "gap"):
            bad(rel, "a row has one name and a `kind` of predicate or gap")
            continue
        for key in sorted(set(r) - ROW_FIELDS):
            bad(rel, f"a row has no field `{key}`")
        if "rule" in r and (names[0], kind) != ("reachable", "gap"):  # the lock passes over it for a target without that rule
            bad(rel, "only a gap row of `reachable` names a `rule`: any other row is about every target")
        name = names[0].split("::")[-1]
        if kind != "gap":  # a gap row stands for no premise
            rows.setdefault(name, []).append(rel)
        trust = r.get("trust_row", "")
        if status not in ("Unresolved", "Trusted"):
            bad(rel, f"status `{status}` is neither Unresolved nor Trusted")
        elif status == "Trusted" and trust not in trust_assumptions:  # `none yet` is no disclosure, and the server's lock lets a Trusted row by
            bad(rel, f"a Trusted row's `trust_row` names an assumption of {ASSUMPTIONS_DIR}/: until that one is on main it is Unresolved")
        elif status != "Trusted" and "trust_row" in r:
            bad(rel, "only a Trusted row has a `trust_row`")
        if kind == "gap":
            stem = f"{names[0]}.{r.get('gap')}"
            if not re.search(rf"fn {re.escape(names[0])}\b|struct {re.escape(names[0])}\b", core):
                bad(rel, f"the core defines no function or struct `{names[0]}`")
            elif status != "Unresolved" or not r.get("not_a_premise") or not r.get("gap"):
                bad(rel, "a gap row is Unresolved, names its `gap`, and says in `not_a_premise` why no premise states it")
        else:
            stem = names[0].replace("::", ".")
            src = source(r.get("crate", ""))
            owner = names[0].rpartition("::")[0]
            if not re.search(rf"spec fn {re.escape(name)}\b", src) or (owner and not re.search(rf"\b(trait|struct) {owner}\b", src)):
                bad(rel, f"crate {r.get('crate')} defines no spec predicate `{names[0]}`")
            elif name not in premises and not r.get("not_a_premise"):
                bad(rel, f"`{names[0]}` is no condition of {claim}; delete the row, or say in `not_a_premise` why it is kept")
            elif name in premises and "not_a_premise" in r:
                bad(rel, f"`{names[0]}` is a condition of {claim}, so `not_a_premise` is false")
        if f.stem != stem:
            bad(rel, f"the file of this row is named {stem}.toml")

    for name in premises:
        if name not in rows:
            bad(claim, f"condition `{name}` has no row in {PREMISES_DIR}/")
    return list(dict.fromkeys(errs))
