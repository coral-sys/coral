#!/usr/bin/env python3
"""What a change does to what the release claim ASSUMES: the one thing for which a landing waits for a person. One answer, for needs_sign.py's block in a request's check and for the lander, which loads this file from main.

Usage: assumed_changes.py BASE HEAD --git-dir DIR   (two commits of any git directory; prints one JSON object, {what changed: its digest})

What the claim assumes, read from the repository's own lists:
  - each statement under `premises` of claim_roots.toml, and the predicate of each row of core/spec/premises/;
  - what each theorem under `believed` of claim_roots.toml asks: its `requires`, for it speaks of a machine that no proof of ours reaches (the text that a TPU's compiler takes, the kernels that it calls, the chips). Never its `ensures`;
  - each definition that one of these reads, over any number of others, wherever it stands. A definition, never a file or a folder;
  - a new `requires` on one of the `contracts` of claim_roots.toml, what the server promises at the top: whoever stands on it assumes more. A changed `ensures` does not count;
  - the rows themselves, but for the fields that ask no sign (needs_sign.py UNASKED), and the list `premises`;
  - the programs under coral/tools/ that say what is trust and who signs it, of needs_sign.py's lock, and the four that say whether a proof, a contradiction or a planted fault counts (VERDICTS), when what they do changed and not
    their comments alone. What else decides which proofs run and what a check reads (JUDGES) runs on main at once and is undone in a minute: it is told behind the landing.
  - a row more, or one that excuses more, in a list of proofs that no vacuity probe has to judge (needs_sign.py EXCUSES): their assumptions are believed not to contradict each other.
  - a pin of coral/tools/lint-tools.env, for the version of a tool decides what that tool finds: verus-lint and its rules, verus-mutants, cargo-strata, the compiler's libraries that they are built with, and each tool that comes.
  - the text of a kernel's contract (coral/std/kernels/*/src/contracts/: what it asks, what it is launched with, the binary that it speaks of, what it computes), or of a part of one (coral/std/kernels/contract-parts/src/, which says what a kernel computes, once for every device), new or changed: that a kernel does what its contract says is trusted. One
    that moved with its text, and one that is gone, are none. Digests, pick lists and pins of binaries stand elsewhere and are none.
  - the code that says what a contract's words mean (WORDS_MEAN): the builders' files that their trust row believes, and the attributes that make their calls of a text. A contract's own text may stay as it is while a word of it says something else.
  - the code by which a kernel's numbers are judged right or wrong (coral/tools/coral-oracle/src/, its tables too): what it takes for right is what is trusted of a kernel. Of its tests (`*_tests.rs`) only an expectation that is taken out.
  - each trust assumption, changed, new or gone: a row of a table of the trust page or of the axioms (50-trust.md, 50e-*, by its first cell), a clause of what K says (`- **Name.** ..` of the pages 50b-*), and each file of coral/trust/assumptions/, whose whole text is the row. Layout alone, and a row that stands
    elsewhere with the same text, are none. New names count here: a row says who may call a trusted function, and another caller would look like a new name. Every other line of the page, and every other page, is told behind the landing.
It is a change when the text differs without its comments, and not when names alone changed: the same words in the same order, each old name for one new one. A word is a new name when no definition had it before and none has the old
one now; or when the old word named a definition that is gone, the new one names one that is new, both stand at one place and say the same (a word of that spelling elsewhere says nothing: a type may be renamed to
`Entry` while a backend has an `Entry` too). In a program of the list a string may name a folder or a file that got another name.

What needs_sign.py's `--premises` names beyond this (the lock's other files, the claim's conclusions) changes nothing that is assumed. It is read behind the landing."""

from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
import re
import subprocess
import sys
import tomllib
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOTS, ROWS = "coral/tools/claim_roots.toml", "coral/core/spec/premises/"
NAME = re.compile(r"[A-Za-z_]\w*")
WORD = re.compile(r"[A-Za-z_]\w*|\s+|.", re.S)
TRUST_PAGE = "coral/docs/guarantee/50-trust.md"
TRUST_ASSUMPTIONS = re.compile(r"^coral/(docs/guarantee/(50-trust|50[be]-[^/]+)\.md|trust/(?:assumptions|rows)/.+\.md)$")
# What says whether a proof, a contradiction or a planted fault counts: held for the sign like the tools of trust.
VERDICTS = {"ci/prove_crates.sh", "ci/vacuity_verdict.py", "ci/mutants_verdict.py", "ci/standing_faults.py"}
PINS = "coral/tools/lint-tools.env"
JUDGES = {"ci/main_verus_plan.py", "coral/tools/bar.sh", "coral/tools/lint.sh",
          ".github/workflows/coral-main-verus.yml", ".github/workflows/coral-main-whole.yml", ".github/workflows/coral-main-probes.yml"}


def words(text):
    return [x for x in WORD.findall(text) if not x.isspace()]


def mapped(old, new):
    """{old word: new word} of the words that differ between two texts of one shape, one to one; None when anything but names differs. So `true` for `false`, or one statement in the place of another, is no new name."""
    a, b = words(old), words(new)
    to, back = {}, {}
    if len(a) != len(b) or any(to.setdefault(x, y) != y or back.setdefault(y, x) != x for x, y in zip(a, b)):
        return None
    out = {x: y for x, y in to.items() if x != y}
    return None if any(not (x[0].isalpha() or x[0] == "_") for x in out) else out


def names_of(old, new):
    """`mapped` of two lists of words, where a string is one word: what stands inside it is no name."""
    to, back = {}, {}
    if len(old) != len(new) or any(to.setdefault(x, y) != y or back.setdefault(y, x) != x for x, y in zip(old, new)):
        return None
    out = {x: y for x, y in to.items() if x != y}
    return None if any(not (NAME.fullmatch(x) and NAME.fullmatch(y)) for x, y in out.items()) else out


def renamed(old, new, known0, known1, moved=()):
    """Whether `new` is `old` with names changed and nothing else. known0, known1: every word of all definitions before and after; moved: the pairs (old name, new name) that stand for one definition here."""
    names = mapped(old, new)
    return names is not None and all((x, y) in moved or y not in known0 and x not in known1 for x, y in names.items())


def reads(tree, key):
    if key not in tree.memo:
        tree.reach([key])
    return tree.memo[key][0]


def moved_of(t0, t1):
    """f(key before, key after): the pairs (old name, new name) that both texts mean as one definition: what the old one reads under the old name is gone, what the new one reads under the new name is new, and the two stand at one place
    and are of one text but for names that are such pairs."""
    last, at = (lambda k: k.rsplit("::", 1)[-1]), (lambda k: k.rsplit("::", 1)[0])
    gone, come = set(t0.defs) - set(t1.defs), set(t1.defs) - set(t0.defs)

    def one(tree, key, name, some):
        got = [k for k in reads(tree, key) if last(k) == name]
        return got[0] if len(got) == 1 and got[0] in some else None

    def pairs(a, b, depth=0):
        out = set()
        for x, y in (mapped(t0.defs[a], t1.defs[b]) or {}).items():
            d, e = one(t0, a, x, gone), one(t1, b, y, come)
            if d and e and depth < 9 and (at(d) == at(e) or (last(at(d)), last(at(e))) in out or one_place(at(d), at(e))):
                inner = mapped(t0.defs[d], t1.defs[e])
                if inner is not None and all((p, q) == (x, y) or (p, q) in out or (p, q) in pairs(d, e, depth + 1) for p, q in inner.items()):
                    out.add((x, y))
        return out

    def one_place(a, b):
        """A definition's own place got another name: a method of a type that did."""
        return a in gone and b in come and at(a) == at(b) and mapped(t0.defs[a], t1.defs[b]) is not None
    return pairs


KERNELS, CONTRACTS = "coral/std/kernels/", re.compile(r"^coral/std/kernels/(?:[^/]+/src/contracts|contract-parts/src)/.+\.rs$")


IS_CONTRACT = {"kernel_contract"}


def is_contract(said):
    """Whether the item with these words is a contract or a part of one: `part` is the attribute where it stands alone in its brackets, and any other name elsewhere."""
    return bool(IS_CONTRACT & set(said)) or any(said[i:i + 4] == ("#", "[", "part", "]") for i in range(len(said)))


def said_by(text):
    """[(name, its words, the names that it binds itself, in their order)] of each item of a Rust source but `use` and `mod`: attributes and all, without comments."""
    import contract_items as ci
    out = []
    for it in ci.items(ci.tokens(text)):
        if it.kind in ("use", "mod", "impl-header") or it.name is None:
            continue
        h = it.header  # with its attributes
        binds = [x for w, x, y, z in zip(("", *h), h, h[1:], (*h[2:], "")) if y == ":" and z != ":" and w != ":" and NAME.fullmatch(x)]  # `x: T`, and no part of a path
        out.append((it.name, (*h, *it.body), binds))
    return out


def contracts_changed(was, now, defs0, defs1):
    """{"contract of <crate>::<name>": digest} of each kernel's contract that is new or says something else. was, now: {path: source} of the contract files on both sides; defs0, defs1: {name: [its words]} of every item under
    coral/std/kernels, where a name that a contract uses is defined: a binary, a part of a contract."""
    crate = lambda p: p[len(KERNELS):].split("/", 1)[0]
    old, texts = {}, set()
    for p, text in was.items():
        for name, said, binds in said_by(text):
            old.setdefault(name, []).append((crate(p), said, binds))
            texts.add(said)

    def one_definition(x, y):
        """Whether y is the new name of what x named: x is defined nowhere now, y was nowhere, and they say the same but for the names of either."""
        return x in defs0 and y in defs1 and x not in defs1 and y not in defs0 and any([y if w == x else w for w in b] == list(a) for a in defs1[y] for b in defs0[x])
    out, items = {}, {p: said_by(text) for p, text in sorted(now.items())}
    asked = {w for its in items.values() for _, said, _ in its if is_contract(said) for w in said}  # a contract, or a list of sizes that one uses; a list of all contracts is none
    for p, its in items.items():
        for name, said, binds in its:
            if said in texts or not is_contract(said) and name not in asked:
                continue
            for _, before, bound in sorted(old.get(name, []), key=lambda x: x[0] != crate(p)) or [(c, b, d) for v in old.values() for c, b, d in v if one_definition(b[b.index("fn") + 1] if "fn" in b else "", name)]:
                names = names_of(before, said)
                if names is not None and all(x in bound and y in binds and bound.index(x) == binds.index(y) or one_definition(x, y) for x, y in names.items()):
                    break
            else:
                out[f"contract of {crate(p)}::{name}"] = hashlib.sha256(" ".join(said).encode()).hexdigest()
    return out


def kernels_at(git_dir, rev):
    """({path: source} of the contract files, {name: [its words]} of every item under coral/std/kernels) at rev."""
    import contract_items as ci
    paths = subprocess.run(["git", "-C", str(git_dir), "ls-tree", "-r", "--name-only", rev, "--", KERNELS], capture_output=True, text=True, check=True).stdout.split("\n")
    paths = [p for p in paths if p.endswith(".rs") and "/src/" in p and not p.endswith("tests.rs")]
    raw = subprocess.run(["git", "-C", str(git_dir), "cat-file", "--batch"], input="".join(f"{rev}:{p}\n" for p in paths).encode(), capture_output=True, check=True).stdout
    texts, defs, k = {}, {}, 0
    for p in paths:
        e = raw.index(b"\n", k)
        n = int(raw[k:e].split()[2])
        text = raw[e + 1:e + 1 + n].decode("utf-8", "replace")
        k = e + 2 + n
        if CONTRACTS.match(p):
            texts[p] = text
        try:
            for name, said, _ in said_by(text):
                defs.setdefault(name, []).append(list(said))
        except (ci.ParseError, IndexError, RecursionError):
            if CONTRACTS.match(p):
                raise RuntimeError(f"{p} at {rev[:12]} cannot be read as Rust") from None
    return texts, defs


ORACLE = "coral/tools/coral-oracle/src/"
# What a word of a contract's text says, by the trust rows coral/trust/assumptions/plan/contract-builders.md and coral/trust/assumptions/std/kernels/contract-forms.md. All else of the builders is proved.
WORDS_MEAN = (*(f"coral/plan/contract-builders/src/{x}.rs" for x in ("said", "build", "formats", "variant")), "coral/std/kernels/contract-forms/src/")


DEFINES = {"fn", "let", "mut", "struct", "enum", "trait", "type", "const", "static", "mod", "for", "ref"}


def bare(said):
    """The words of a Rust text without what a line break brings: the braces around the one expression of a match's arm, and a comma before a closing bracket."""
    ends, open_, keep = {}, [], [True] * len(said)
    for i, w in enumerate(said):
        if w in "([{":
            open_.append(i)
        elif w in ")]}" and open_:
            ends[open_.pop()] = i
    out = []
    for i, w in enumerate(said):
        if w == "{" and i > 1 and said[i - 2:i] == ["=", ">"] and i in ends:
            k, one = i + 1, ends[i] > i + 1
            while k < ends[i] and one:
                one, k = said[k] not in (";", "let"), ends.get(k, k) + 1
            if one:
                keep[i], said[ends[i]] = False, ","
    for i, w in enumerate(said):
        if not keep[i] or w == "," and out and out[-1] == ",":
            continue
        if w in ")]}" and out and out[-1] == ",":
            out.pop()
        out.append(w)
    return out


def bound_as(old, new):
    """{(old name, new name)} of the names that stand in one place of two texts where a name is defined: after `fn`, `let` and their like, before a `:`, or between bars."""
    out, at = set(), zip(range(len(old)), range(len(new)))
    if len(old) != len(new):
        same = difflib.SequenceMatcher(None, old, new, False).get_opcodes()
        at = [x for what, i, j, k, m in same if what == "replace" and j - i == m - k for x in zip(range(i, j), range(k, m))]
    for i, k in at:
        x, y, before, after = old[i], new[k], old[i - 1] if i else "", old[i + 1] if i + 1 < len(old) else ""
        if x != y and NAME.fullmatch(x) and NAME.fullmatch(y) and (before in DEFINES or before == "|" or after == "|" or after == ":" and before != ":" and old[i + 2:i + 3] != [":"]):
            out.add((x, y))
    return out


def named_anew(old, new, pairs):
    """Whether two texts are one but for names, each of `pairs` and new to its text: a name that the text had already may mean something else there. A field `rows` that is `cases: rows` now has a new name too."""
    had, i, k = set(old), 0, 0
    fits = lambda x, y: x == y or (x, y) in pairs and y not in had
    while i < len(old) and k < len(new):
        if new[k + 1:k + 3] == [":", old[i]] and new[k] != old[i] and old[i + 1:i + 2] in ([","], ["}"]) and fits(old[i], new[k]):
            k += 2
        elif not fits(old[i], new[k]):
            return False
        i, k = i + 1, k + 1
    return i == len(old) and k == len(new)


def judges_changed(git_dir, base, head, files, code_of, text_at):
    """{file: digest} of the files under ORACLE and WORDS_MEAN among `files` whose change can make another kernel pass or be refused, or a contract say something else: other code, but for new names alone, or a test's expectation less."""
    ours, out = [f for f in files if f.startswith((ORACLE, *WORDS_MEAN))], {}
    if not ours:
        return out
    said = lambda f, text: (bare(words(re.sub(r"(?m)^\s*(?:pub(?:\([^)]*\))? )?use [^;]*;|#\[path = [^\]]*\]", "", code_of(f, text)))) if f.endswith(".rs") else [text]) if text else []
    was, now = ({f: said(f, text_at(git_dir, rev, f) or "") for f in ours} for rev in (base, head))
    code, tests = ([f for f in ours if f.endswith(".rs") and f.endswith("_tests.rs") == x] for x in (False, True))
    for some in (code, tests):  # a file that has another name now
        for new in [f for f in some if not was[f]]:
            for old in [f for f in some if was[f] and not now[f]]:
                if named_anew(was[old], now[new], bound_as(was[old], now[new])):
                    was[new], was[old] = was[old], []
                    break
    pairs = {p for f in ours for p in bound_as(was[f], now[f])}
    first = {}
    for x, y in sorted(pairs):
        first.setdefault(y, x)

    def expected(side):
        out = Counter()
        for f in tests:
            text = " ".join(first.get(w, w) for w in side[f])
            out += Counter(re.findall(r"\b(?:debug_)?assert\w* ! \([^;]*;|# \[ test \]", text))
        return out
    lost = expected(was) - expected(now)
    for f in ours:
        if f in tests:
            mine = lost & Counter(re.findall(r"\b(?:debug_)?assert\w* ! \([^;]*;|# \[ test \]", " ".join(first.get(w, w) for w in was[f])))
            if mine and not named_anew(was[f], now[f], pairs):
                out[f] = hashlib.sha256("\0".join(sorted(mine.elements())).encode()).hexdigest()
        elif was[f] != now[f] and not named_anew(was[f], now[f], pairs):
            out[f] = hashlib.sha256("\0".join((*was[f], "", *now[f])).encode()).hexdigest()
    return out


def paths_alone(old, new, before, after):
    """Whether a program is the same but for strings that name a folder or a file with another name now. before, after: every path of the tree and its folders, on both sides."""
    try:
        a, b = ast.parse(old), ast.parse(new)
    except SyntaxError:
        return False
    x, y = ([n for n in ast.walk(t) if isinstance(n, ast.Constant) and isinstance(n.value, str)] for t in (a, b))
    docs = {id(n.body[0].value) for t in (a, b) for n in ast.walk(t) if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.body and isinstance(n.body[0], ast.Expr)}
    x, y = ([n for n in v if id(n) not in docs] for v in (x, y))
    ends = lambda some, s: any(p == s or p.endswith("/" + s) for p in some)
    was, now = before - after, after - before
    if len(x) != len(y) or not all(p.value == q.value or re.fullmatch(r"[\w./-]+", p.value) and re.fullmatch(r"[\w./-]+", q.value) and ends(was, p.value) and ends(now, q.value) for p, q in zip(x, y)):
        return False
    for n in (*x, *y):
        n.value = ""
    for t in (a, b):
        for n in ast.walk(t):
            if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant):
                n.body[0].value.value = ""
            if isinstance(n, ast.Set):  # its order says nothing
                n.elts.sort(key=ast.dump)
    return ast.dump(a) == ast.dump(b)


def table_rows(text):
    """{first cell: the rows that have it} of each table of a page, without the lines of its head."""
    out, lines = {}, text.split("\n")
    rule = lambda k: k < len(lines) and {"-", "|"} <= set(lines[k]) <= set("|:- \t\r")
    for i, ln in enumerate(lines):
        if ln.lstrip().startswith("|") and not rule(i) and not rule(i + 1):
            name = " ".join(re.split(r"(?<!\\)\|", ln.strip().strip("|"))[0].split())
            out[name] = "\n".join(filter(None, [out.get(name), " ".join(ln.split())]))
    return out


def clauses(text):
    """{name: its text} of each clause `- **Name.** ..` at a page's left edge, up to the next line there that is none of it."""
    out, name = {}, None
    for ln in text.split("\n"):
        if m := re.match(r"- \*\*(.+?)\*\*", ln):
            name = m[1]
        elif ln.strip() and not ln[0].isspace():
            name = None
        if name:
            out[name] = " ".join([*out.get(name, "").split(), *ln.split()])
    return out


def trust_assumptions(files, text_at):
    """{the name under which a trust assumption asks: its text} of these files. text_at(file): its text, or None where there is none."""
    out = {}
    for f in files:
        if (text := text_at(f)) is None:
            continue
        if "/guarantee/" in f:
            out |= {f"trust assumption {k} of {f}": x for k, x in (clauses if "/50b-" in f else table_rows)(text).items()}
        else:
            out[f"trust assumption {f}"] = "\n".join(filter(None, (" ".join(x.split()) for x in text.split("\n"))))
    return out


def rows_changed(was, now):
    """{name: digest} of each trust assumption whose text is another one, is new or is gone; one that stands under another name with the same text moved."""
    gone, come = ({k: a[k] for k in a if k not in b} for a, b in ((was, now), (now, was)))
    out = {k: (was[k], now[k]) for k in was if k in now and was[k] != now[k]}
    out |= {k: (x, "") for k, x in gone.items() if x not in come.values()} | {k: ("", x) for k, x in come.items() if x not in gone.values()}
    return {k: hashlib.sha256("\0".join(x).encode()).hexdigest() for k, x in out.items()}


def judge(path):
    """Whether a file that needs_sign.py names is a program that says what is trust or whether a proof counts, or a list that excuses a proof from one of these. The rest of the judges (JUDGES: bar.sh, main_verus_plan.py, the workflows ..) is told behind the landing."""
    from needs_sign import EXCUSES  # as in measure(): needs_sign.py imports nothing from here, for all that it imports is in its lock
    return path == PINS or path in VERDICTS or path in EXCUSES or path.startswith(WORDS_MEAN) or path.startswith("coral/tools/") and path.endswith((".py", ".sh")) and path not in JUDGES


def pins_changed(was, now):
    """{pin: digest} between two texts of PINS: each name whose value is another one, new or gone. A line that sets no name counts as its own name; a comment is none."""
    def pins(text):
        lines = [x for ln in text.splitlines() if (x := re.sub(r"(^|\s)#.*", "", ln).strip())]
        return {(m[1] if (m := re.fullmatch(r"(?:export\s+)?(\w+)=(.*)", x)) else x): x for x in lines}
    old, new = pins(was), pins(now)
    return {f"{k} of {PINS}": hashlib.sha256(f"{old.get(k, '')}\0{new.get(k, '')}".encode()).hexdigest() for k in sorted({*old, *new}) if old.get(k) != new.get(k)}


def asked_of(text):
    """The conditions of the `requires` of a contract's text as it is written (claim_reach's own form has no spaces, and `requiresself.x()` is no word), each without its spaces."""
    text = re.sub(r"//[^\n]*", "", text)
    m = re.search(r"\brequires\b(.*?)(?=\b(?:ensures|returns|decreases|opens_invariants|no_unwind)\b|\Z)", text, re.S)
    out, depth, at = [], 0, 0
    for i, c in enumerate(body := m[1] if m else ""):
        depth += (c in "([{") - (c in ")]}")
        if c == "," and depth == 0:
            out.append(body[at:i])
            at = i + 1
    return {x for c in (*out, body[at:]) if (x := "".join(c.split()))}


def new_requires(was, now, known):
    """{"requires of <contract>": digest} of each contract that asks for more than it did: a condition that it had not, but for new names alone. was, now: {contract: its text as it is written} on both sides."""
    out = {}
    last = lambda k: k.rsplit("::", 1)[-1]
    for k, new in sorted(now.items()):
        old = was.get(k) or next((x for y, x in was.items() if y not in now and last(y) == last(k)), None)
        if old is None or old == new or renamed(old, new, *known):
            continue  # one that is new promises something more: what it asks is asked of nobody who stood on it before
        if more := asked_of(new) - asked_of(old):
            out[f"requires of {k}"] = hashlib.sha256("\0".join(sorted(more)).encode()).hexdigest()
    return out


def compare(t0, t1, roots0, roots1, rows0, rows1):
    """{what changed: digest}. t0, t1: claim_reach.Tree of both sides, whose `defs` are {path: its text without comments} and `file` {path: file}; roots: the premises listed; rows: {file of a row: (what it says, [its predicate's paths])}."""
    out, last = {}, lambda k: k.rsplit("::", 1)[-1]
    known = [{x for text in t.defs.values() for x in words(text)} | {last(k) for k in t.defs} for t in (t0, t1)]
    digest = lambda *x: hashlib.sha256("\0".join(x).encode()).hexdigest()
    pairs, names = moved_of(t0, t1), set()
    for t, roots, rows in ((t0, roots0, rows0), (t1, roots1, rows1)):
        starts = {k for k in (*roots, *(k for _, keys in rows.values() for k in keys)) if k in t.defs}
        names |= starts | set(t.reach(sorted(starts)))
    for k in sorted(names):
        old, new = t0.defs.get(k), t1.defs.get(k)
        if old == new:
            continue
        if old is None:  # a new one is read only by one whose text changed, which is said; and one that moved says the same
            if k in roots1 or any(k in keys for _, keys in rows1.values()):
                if not any(t0.defs[x] == new for x in t0.defs if last(x) == last(k) and x not in t1.defs):
                    out[k] = digest("", new)
            continue
        if new is None:
            same = [x for x in t1.defs if x not in t0.defs and (last(x) == last(k) and t1.defs[x] == old or k.rsplit("::", 1)[0] == x.rsplit("::", 1)[0] and renamed(old, t1.defs[x], *known, {*pairs(k, x), (last(k), last(x))}))]
            if not same:
                out[k] = digest(old, "")
            continue
        if not renamed(old, new, *known, pairs(k, k)):
            out[k] = digest(old, new)
    gone = {last(x) for x in set(roots0) - set(roots1)} - {last(x) for x in roots1}
    come = {last(x) for x in set(roots1) - set(roots0)} - {last(x) for x in roots0}
    if gone or come:  # one that moved, or that is another's new name, says the same
        left = [x for x in set(roots0) - set(roots1) if last(x) in gone and not any(x in t0.defs and y in t1.defs and renamed(t0.defs[x], t1.defs[y], *known) for y in roots1)]
        if left or len(come) != len(gone):
            out[ROOTS] = digest("premises", *sorted(roots0), "", *sorted(roots1))
    for f in sorted({*rows0, *rows1}):
        a, b = (rows.get(f, (None, ()))[0] for rows in (rows0, rows1))
        if a != b and not (a is not None and b is not None and renamed(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True), *known)):
            out[f] = digest(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
    return out


def parse(text, unasked=()):
    """What a row says, without the fields `unasked`."""
    try:
        return {k: v for k, v in tomllib.loads(text).items() if k not in unasked}
    except tomllib.TOMLDecodeError:
        return {"not a row": text}


def measure(git_dir, base, head, seen=None):
    """{what changed: digest} between two commits. seen: a list that takes the files of the base where a definition stands that this reads."""
    import claim_reach
    import needs_sign
    trees, roots, rows, contracts = [], [], [], set()
    for rev in (base, head):
        t = claim_reach.Tree(Path(git_dir), rev)
        lists = needs_sign.roots_at(Path(git_dir), rev)
        contracts |= set(lists["contracts"])
        said = dict(t.rows)
        t.outside, t.rows = set(lists["outside"]), {f: x for f, x in said.items() if needs_sign.row_of(x)}
        keys = t.row_premises()
        if (lost := [r for r in lists["premises"] if r not in t.defs]) and len(lost) < len(lists["premises"]):  # a tree with none of them is none of Coral's: a tool's test
            raise RuntimeError(f"{lost[0]} of {ROOTS} is defined nowhere at {rev[:12]}")
        believed = {k for k in lists.get("believed", []) if t.add_requires(k)}
        if (lost := sorted(set(lists.get("believed", [])) - believed)) and any(r in t.defs for r in lists["premises"]):  # as for the premises: a tool's test has none of them
            raise RuntimeError(f"{lost[0]}, under `believed` of {ROOTS}, is defined nowhere at {rev[:12]}")
        if rev == head and (left := {x for crate in {k.split("::")[0] for k in believed} for x in t.claims(crate, "release_claim")} - believed):  # the list is kept by hand, so the tool looks
            raise RuntimeError(f"{min(left)} promises the release claim and is not under `believed` of {ROOTS}: nobody would be asked of what it takes for true")
        t.reach(sorted(believed))
        if believed and t.unknown:  # a name that is not followed is a belief that nobody is asked of
            name, by = min(t.unknown.items())
            raise RuntimeError(f"`{name}`, read by {min(by)} under a theorem of `believed`, is defined nowhere at {rev[:12]}")
        trees.append(t), roots.append({*lists["premises"], *believed})
        rows.append({f: (parse(x, needs_sign.UNASKED), [k for g, ks in keys.items() if g.split(" ")[0] == f.removeprefix(ROWS) for k in ks]) for f, x in said.items()})
    out = compare(*trees, *roots, *rows)  # before the contracts are added to the trees: they are no assumption
    at = trees[0].reach(sorted({k for k in (*roots[0], *(k for _, keys in rows[0].values() for k in keys)) if k in trees[0].defs}))
    known = [{x for text in t.defs.values() for x in words(text)} | {k.rsplit("::", 1)[-1] for k in t.defs} for t in trees]
    texts_of = [{k: t.reads[k][0][3] for k in contracts if t.add_contract(k)} for t in trees]
    if seen is not None:
        seen += sorted({trees[0].file[k] for k in {*at, *(k for k in contracts if k in trees[0].defs)}})
    asks = needs_sign.measure(Path(git_dir), base, head)[0] if any(judge(f) and f != PINS and not f.startswith(WORDS_MEAN) for f in needs_sign.changed_files(Path(git_dir), base, head)) else {}
    if judged := [f for f in asks if judge(f) and f != PINS and not f.startswith(WORDS_MEAN)]:  # those of WORDS_MEAN are judges_changed()'s
        paths = [paths_of(git_dir, rev) for rev in (base, head)]
        judged = [f for f in judged if not (f.endswith(".py") and paths_alone(*(needs_sign.text_at(Path(git_dir), rev, f) or "" for rev in (base, head)), *paths))]
    if any(CONTRACTS.match(f) for f in needs_sign.changed_files(Path(git_dir), base, head)):
        (was, defs0), (now, defs1) = (kernels_at(git_dir, rev) for rev in (base, head))
        out |= contracts_changed(was, now, defs0, defs1)
    if edited := [f for f in needs_sign.changed_files(Path(git_dir), base, head) if TRUST_ASSUMPTIONS.match(f)]:  # a row that moved stands in two of them
        out |= rows_changed(*(trust_assumptions(edited, lambda f, rev=rev: needs_sign.text_at(Path(git_dir), rev, f)) for rev in (base, head)))
    if PINS in needs_sign.changed_files(Path(git_dir), base, head):
        out |= pins_changed(*(needs_sign.text_at(Path(git_dir), rev, PINS) or "" for rev in (base, head)))
    out |= judges_changed(git_dir, base, head, needs_sign.changed_files(Path(git_dir), base, head), needs_sign.code_of, lambda d, rev, f: needs_sign.text_at(Path(d), rev, f))
    return {**out, **new_requires(*texts_of, known), **{f: asks[f] for f in judged}}


def paths_of(git_dir, rev):
    """Every file of `rev` and every folder, with a file's name without its ending too."""
    files = subprocess.run(["git", "-C", str(git_dir), "ls-tree", "-r", "--name-only", rev], capture_output=True, text=True, check=True).stdout.split("\n")
    out = {f for f in files if f} | {f.rsplit(".", 1)[0] for f in files if f}
    for f in files:
        while "/" in f:
            f = f.rsplit("/", 1)[0]
            out.add(f)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("base")
    ap.add_argument("head")
    ap.add_argument("--git-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    try:
        import claim_reach  # as in measure()
        with claim_reach.view(a.git_dir, a.base, a.head) as (git_dir, (base, head)):
            print(json.dumps(measure(git_dir, base, head), sort_keys=True))
    except Exception as e:  # noqa: BLE001  no answer is no yes
        print(f"assumed_changes.py: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
