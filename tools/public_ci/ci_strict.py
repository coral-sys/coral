#!/usr/bin/env python3
"""Strict warnings: no change adds a finding of these 18 lint rules, and none loosens them. What main has today stays allowed and only shrinks.

  ci_strict.py request                  a pull request: GitHub's merge of it (HEAD) against the main that it was merged into (HEAD^1)
  ci_strict.py main --plan FILE         a push to main, from the commit on that ci_stages.py's plan names; where it names none, from the commit that the push stands on (ci_base.py).
                                        By hand: from the last green commit of main before this one, and without one the whole tree, as `whole`
  ci_strict.py whole                    the nightly: no finding at all of the rules that are errors
  [--workspace DIR]                     the checkout to judge, for a copy of this file that stands elsewhere: the workflow runs the one of HEAD^1

The rules of the base judge both trees, so what the change does to a rule changes nothing for the change itself. A finding of the head that has no finding of the base is red, by its rule, file and line:
  - the same item in the same file is the same finding, whatever its lines are now. A file that git shows as renamed is the same file.
  - in another place or under another name it is the same when its text is: an item that moves with small edits and keeps its name is, too.
  - so one finding exchanged for another is red, though the sum stays.
  - an allow comment hides nothing from it: a new one is red with a reason or without, on a new finding and on an old one.
  - a proof block that grows and a file over the soft limit that grows are red. A crate over it may grow; one that crosses it is red.
Beside that the rules' files of both trees are compared (`loosened`). There is no word that lets a looser rule pass.

Exit status: 0 nothing new, 1 something new or looser, 2 it could not be judged (no base, no answer of the lint, ..). Only 0 is green."""
from __future__ import annotations

import argparse
import difflib
import fnmatch
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ci_base  # noqa: E402

MAIN = "main.yml"
RULES = ("closed-by-default", "closed-by-default-owed", "exec-proof-readability", "fn-ending-unexplained", "no-nested-ghost-seq", "no-nested-ghost-seq-theorems", "no-new-open-spec",
         "no-new-open-spec-runtime", "no-new-open-spec-theorems", "raw-id-param-ratchet", "size", "spinoff-prover-cap", "spinoff-prover-core", "tuple-as-data", "tuple-in-signature",
         "type-ending-unexplained", "wall-clock-asserts", "workspace-docs")
# Both look at core/: a finding there is told once, by the second.
ONCE = ("spinoff-prover-cap", "spinoff-prover-core")
# The lists of findings that a rule keeps out by itself. The trees are asked without them, so an old finding is one of both trees.
KEPT_OUT = ("allow", "counts")
ALIKE = 0.8  # how much of an item's text stays when it moves to another file under its own name
LEVELS = ("allow", "note", "warn", "deny")
# What a key of a rule does when it grows. A key that is in none of these and changes is not known to be stricter, so it is red.
WORDS = {"help", "reason"}
MORE_IS_LOOSER = {"exclude", "allow", "accept", "exempt_modules", "counts", "exempt", "ignore", "baseline", "pending", "absent"}
FEWER_IS_LOOSER = {"include", "patterns", "positions", "names", "fns", "locked_lints", "forbid", "root_lints", "forbid_item_names"}
HIGHER_IS_LOOSER = re.compile(r"max_\w+|repeats")
ON_IS_LOOSER = {"overridable", "public_only"}
OFF_IS_LOOSER = {"tests", "trait_signatures", "open_crate", "fields", "report_unused_exclude", "report_unused_allow"}


class NotJudged(Exception):
    """The comparison could not be made: red, never a note."""


def git(ws: Path, *args: str) -> str:
    p = subprocess.run(["git", "-C", str(ws), *args], capture_output=True, text=True)
    if p.returncode:
        raise NotJudged(f"git {' '.join(args)[:120]} ended with {p.returncode}: {p.stderr.strip()[-300:]}")
    return p.stdout


def stands_before(ws: Path, base: str, head: str) -> bool:
    p = subprocess.run(["git", "-C", str(ws), "merge-base", "--is-ancestor", base, head], capture_output=True, text=True)
    if p.returncode not in (0, 1):
        raise NotJudged(f"git merge-base ended with {p.returncode}: {p.stderr.strip()[-300:]}")
    return p.returncode == 0


def base_of_request(ws: Path, event: dict | None) -> str:
    """HEAD^1, once HEAD is what GitHub makes of a request: a merge of two commits, the first of them the main that it was merged into."""
    commits = git(ws, "rev-list", "--parents", "-n", "1", "HEAD").split()
    if len(commits) != 3:
        raise NotJudged(f"HEAD has {len(commits) - 1} parents that are known here, and GitHub's merge of a request has two: is the checkout's depth under 2?")
    head, base, asked = commits
    for c in (base, asked):
        if git(ws, "cat-file", "-t", c).strip() != "commit":
            raise NotJudged(f"{c} is no commit")
    if not stands_before(ws, base, head):
        raise NotJudged(f"{base} does not stand before HEAD")
    if event is not None and (said := event.get("pull_request", {}).get("head", {}).get("sha")) != asked:
        raise NotJudged(f"HEAD merges {asked}, and the event speaks of the request at {said}")
    return base


def base_on_main(ws: Path, plan: dict, name: str, event: dict) -> tuple[str | None, str]:
    """The commit from which on main is judged, and how it is known. None: a run by hand, and no green commit is known, so the whole tree is asked. A push whose beginning is not known is not judged."""
    m = re.match(r"([0-9a-f]{12})\.\.([0-9a-f]{12}): (.*)", plan["range"], re.S)
    head = git(ws, "rev-parse", "HEAD").strip()
    if plan["commit"] != head or m and not head.startswith(m[2]):
        raise NotJudged(f"the plan is of {plan['commit']}, and HEAD is {head}")
    if m:
        base, how = git(ws, "rev-parse", "--verify", m[1] + "^{commit}").strip(), m[3]
    elif name == "push":
        base, how = ci_base.pushed_from(event, head)
        if base is None:
            raise NotJudged(f"{how}, so it is not known from which commit on this push is to be judged. A run by hand asks the whole tree")
    elif name == "workflow_dispatch":
        branch = ci_base.branch_of(event)
        if branch is None:
            return None, "by hand, and the ref is not a branch"
        try:
            known = [g for g in ci_base.green_runs(MAIN, branch) if g != head and ci_base.ancestor(g, head)]
        except (OSError, KeyError, ValueError, TypeError) as e:
            return None, f"by hand, and the green runs of {branch} cannot be read ({type(e).__name__})"
        if not known:
            return None, f"by hand, and no green commit of {branch} is known before this one"
        base = min(known, key=lambda g: int(git(ws, "rev-list", "--count", f"{g}..{head}")))
        how = f"by hand, from the last green commit of {branch} on"
    else:
        raise NotJudged(f"the plan names no commit, and the event is {name or 'none'}")
    if not stands_before(ws, base, head):
        raise NotJudged(f"{base} does not stand before HEAD")
    return base, how


def tree_of(ws: Path, commit: str, into: Path) -> Path:
    """The Rust files, the manifests and the rules of COMMIT, each as git holds it. Not by `git archive`: that leaves out what the commit's own .gitattributes tell it to."""
    asked = []
    for row in filter(None, git(ws, "ls-tree", "-r", "-z", commit).split("\0")):
        (mode, _, blob), at = row.split("\t")[0].split(), row.split("\t", 1)[1]
        if at.endswith((".rs", ".toml")):
            if mode not in ("100644", "100755"):
                raise NotJudged(f"{at} is no plain file")
            asked.append((blob, at))
    p = subprocess.run(["git", "-C", str(ws), "cat-file", "--batch"], input="".join(f"{b}\n" for b, _ in asked).encode(), capture_output=True)
    said, i = p.stdout, 0
    for blob, at in asked:
        end = said.find(b"\n", i)
        head = said[i:end].decode(errors="replace").split()
        if p.returncode or len(head) != 3 or head[:2] != [blob, "blob"]:
            raise NotJudged(f"git does not give {at} of {commit}: {' '.join(head)[:200]} {p.stderr.decode(errors='replace').strip()[-200:]}")
        n = int(head[2])
        (into / at).parent.mkdir(parents=True, exist_ok=True)
        (into / at).write_bytes(said[end + 1:end + 1 + n])
        i = end + n + 2
    if not asked:
        raise NotJudged(f"{commit} holds no Rust file")
    return into


def renames(ws: Path, base: str, head: str) -> dict[str, str]:
    """{path at the base: path at the head} of each file that git shows as renamed."""
    said = git(ws, "diff", "--no-ext-diff", "-M", "-l0", "--name-status", "-z", "--diff-filter=R", base, head).split("\0")
    return {said[i + 1]: said[i + 2] for i in range(0, len(said) - 2, 3)}


def rules_of(tree: Path) -> tuple[dict, dict[str, dict]]:
    """The keys of [ast] beside its rules, and every rule by its name."""
    top = tomllib.loads((tree / "verus-lint.toml").read_text(encoding="utf-8"))
    ast = top.get("ast", {})
    rules = dict(ast.pop("rules", {}))
    for inc in top.get("include", []):
        at = tree / inc
        for f in sorted(at.glob("*.toml")) if at.is_dir() else [at]:
            for name, rule in tomllib.loads(f.read_text(encoding="utf-8")).get("ast", {}).get("rules", {}).items():
                if name in rules:
                    raise NotJudged(f"the rule {name} stands in two files")
                rules[name] = rule
    return ast, rules


def moved(value: object, now: dict[str, str]) -> object:
    """A rule of the base with each path of a renamed file as it is today."""
    if isinstance(value, dict):
        return {now.get(k, k): moved(v, now) for k, v in value.items()}
    return [moved(v, now) for v in value] if isinstance(value, list) else now.get(value, value) if isinstance(value, str) else value


def toml(v: object) -> str:
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{json.dumps(k)} = {toml(x)}" for k, x in v.items()) + " }"
    return "[" + ", ".join(map(toml, v)) + "]" if isinstance(v, list) else json.dumps(v)


def findings(lint: str, cache: Path | None, tree: Path, ast: dict, rules: dict[str, dict], at: Path) -> list[dict]:
    """What the RULES say of TREE, with what allow comments keep out (level `allow`)."""
    lines = [*(f"{k} = {toml(v)}" for k, v in ast.items() if k != "root"), f"root = {json.dumps(os.path.relpath(tree, at.parent))}"]
    text = "[ast]\n" + "\n".join(lines) + "\n"
    for name, rule in rules.items():
        text += f"\n[ast.rules.{json.dumps(name)}]\n" + "".join(f"{json.dumps(k)} = {toml(v)}\n" for k, v in rule.items() if k not in KEPT_OUT)
    at.write_text(text, encoding="utf-8")
    if cache is None:
        (cache := at.parent / "cache").mkdir(exist_ok=True)
    p = subprocess.run([lint, "--parse-cache", str(cache), "--config", str(at), "--workspace", str(tree), "--format", "json", "--allowed"], capture_output=True, text=True)
    # The lint ends with 1 for findings and for a fault of its own, and says nothing then: no list is no answer.
    try:
        got = json.loads(p.stdout)
    except ValueError:
        raise NotJudged(f"the lint gave no list ({p.returncode}): {p.stderr.strip()[-600:]}") from None
    ran = re.search(r"(\d+) files, (\d+) crates, (\d+) rule instances", p.stderr)
    if p.returncode not in (0, 1) or not isinstance(got, list) or not ran or int(ran[1]) == 0 or int(ran[3]) != len(rules):
        raise NotJudged(f"the lint did not read the tree with all {len(rules)} rules ({p.returncode}): {p.stderr.strip()[-600:]}")
    if bad := [d for d in got if d["rule"] not in rules]:
        raise NotJudged(f"{bad[0].get('file')}:{bad[0].get('line')}: {bad[0]['message']}"[:400])
    return got


NAMED = re.compile(r"\b(?:fn|struct|enum|union|trait|type|mod|const|static)\s+(\w+)")
ITEM = re.compile(r"in the signature of `([^`]+)`|in (?:field|type alias|const|static|struct|enum|module|file|trait|type|fn) `([^`]+)`|^(?:\S+\.rs::)?([\w:<>, ]+?): ")
NUMBER = {"exec-proof-readability": re.compile(r"proof block of (\d+) code lines|^\S+: (\d+) reveal calls"), "size": re.compile(r"has (\d+) lines")}


def bare(text: str) -> str:
    """Rust without its comments."""
    return re.sub(r"/\*.*?\*/", " ", re.sub(r"//[^\n]*", " ", text), flags=re.S)


def text_at(lines: list[str], line: int) -> str:
    """The item, block or attribute that begins at LINE, to the end of its first body or to its semicolon."""
    out, depth, seen = [], 0, 0
    for ln in lines[line - 1:line + 1500]:
        for c in bare(ln) + "\n":
            out.append(c)
            depth += (c in "([{") - (c in ")]}")
            depth = max(depth, 0)
            if depth == 0 and (c == "}" or c == ";"):
                return " ".join("".join(out).split())
        seen += 1
    return " ".join("".join(out).split())


class Finding:
    def __init__(self, d: dict, tree: Path, now: dict[str, str], lines: dict[str, list[str]]):
        self.rule, self.hidden, said = d["rule"], d["level"] == "allow", d["message"]
        said = re.sub(r" \(kept out by the allow comment on line \d+: .*\)$", "", said, flags=re.S)
        said = re.sub(r" \(\d+ such findings, its allow entry allows \d+\)$", "", said)
        self.crate = self.rule == "size" and not d.get("file")
        self.own = d.get("file") or said.split(": ", 1)[0]
        self.file, self.line, self.said = now.get(self.own, self.own), d.get("line") or 0, said
        n = NUMBER[self.rule].search(said) if self.rule in NUMBER else None
        self.n = next((int(x) for x in n.groups() if x), None) if n else None
        self.text = ""
        if d.get("file") and self.line:
            ls = lines.setdefault(self.own, (tree / self.own).read_text(encoding="utf-8", errors="replace").split("\n"))
            self.text = text_at(ls, self.line)
            before = "\n".join(ls[max(0, self.line - 400):self.line])
        m = ITEM.search(said)
        self.item = next((x for x in m.groups() if x), "") if m else ""
        if not self.item and self.text:
            m = NAMED.search(self.text)
            self.item = m[1] if m else (NAMED.findall(bare(before)) or [""])[-1]
        name = self.item.split("::")[-1]
        self.kind = re.sub(r"\d+", "N", re.sub(r"`[^`]*`", "`X`", said.replace(self.own, "").replace(self.item, ""))) if self.rule not in ("no-new-open-spec", "closed-by-default") else ""
        if "heavy open spec" in said:
            self.kind = "heavy open spec"
        self.blank = re.sub(rf"\b{re.escape(name)}\b", "@", self.text) if name else self.text

    def __str__(self) -> str:
        return f"error[{self.rule}]: {self.own}{f':{self.line}' if self.line else ''}: {self.said}"


def new_ones(base: list[Finding], head: list[Finding]) -> list[str]:
    """What of HEAD is not in BASE, each as a line."""
    red: list[str] = []

    def pair(key, left: list[Finding], right: list[Finding], order=lambda b, h: 0.0) -> tuple[list[Finding], list[Finding]]:
        """Takes one finding of the base for each of the head with the same key, the most alike first."""
        by = defaultdict(list)
        for b in left:
            if (k := key(b)) is not None:
                by[k].append(b)
        rest = []
        for h in right:
            k = key(h)
            if k is None or not by[k]:
                rest.append(h)
                continue
            b = min(by[k], key=lambda b: (b.text != h.text, b.hidden != h.hidden, order(b, h)))
            if order(b, h) > 1:
                rest.append(h)
                continue
            by[k].remove(b)
            used.add(id(b))
            if h.hidden and not b.hidden:
                red.append(f"{h}\n  an old finding, hidden by a new allow comment: no new one is taken, with a reason or without")
            elif h.n is not None and b.n is not None and h.n > b.n:
                if h.crate:
                    told.append(f"told, not refused: {h.said}; {b.n} at the base")
                else:
                    red.append(f"{h}\n  it was {b.n} at the base: what is over the limit may only shrink")
        return [b for b in left if id(b) not in used], rest

    used: set[int] = set()
    told: list[str] = []
    # Equal text first, so that of two findings of one item the unchanged one is not taken for the other.
    b, h = pair(lambda f: (f.rule, f.file, f.kind, f.item, f.text), base, head)
    b, h = pair(lambda f: (f.rule, f.file, f.kind, f.item), b, h, lambda x, y: abs((x.n or 0) - (y.n or 0)) / 1e6)
    b, h = pair(lambda f: (f.rule, f.kind, f.blank) if len(f.blank) > 20 else None, b, h)
    b, h = pair(lambda f: (f.rule, f.kind, f.item) if f.item and f.text else None, b, h,
                lambda x, y: 1 - r if (r := difflib.SequenceMatcher(None, x.text, y.text, autojunk=False).ratio()) >= ALIKE else 2)
    for f in h:
        why = "hidden by a new allow comment: no new one is taken, with a reason or without" if f.hidden else "a crate that crosses the soft limit is split" if f.crate else "the base has no such finding"
        red.append(f"{f}\n  {why}")
    for t in told:
        print(t)
    return red


def once(got: list[dict]) -> list[dict]:
    """Without what the first rule of ONCE says of a place that the second one names."""
    at = {(d["file"], d["line"]) for d in got if d["rule"] == ONCE[1]}
    return [d for d in got if d["rule"] != ONCE[0] or (d["file"], d["line"]) not in at]


def entries(v: object) -> Counter:
    """The entries of a list or a table, each as one text. The count of an entry stands apart."""
    if isinstance(v, dict):
        return Counter({k: n if isinstance(n, int) and not isinstance(n, bool) else 1 for k, n in v.items()})
    out: Counter = Counter()
    for x in v if isinstance(v, list) else []:
        out[json.dumps({k: y for k, y in x.items() if k not in ("count", "reason", "help")} if isinstance(x, dict) else x, sort_keys=True)] += x.get("count", 1) if isinstance(x, dict) else 1
    return out


def loosened(base: dict, head: dict, files: list[str], held: Counter) -> list[str]:
    """In what the rule HEAD is looser than the rule BASE. FILES: those of the head. HELD: how many findings each file has at the base."""
    out = []
    was, now = LEVELS.index(base.get("level", "deny")), LEVELS.index(head.get("level", "deny"))
    if now < was:
        out.append(f"its level falls from {LEVELS[was]} to {LEVELS[now]}")
    for k in sorted((base.keys() | head.keys()) - WORDS - {"level"}):
        b, h = base.get(k), head.get(k)
        if b == h:
            continue
        if k in MORE_IS_LOOSER:
            grew = entries(h) - entries(b)
            # A rule that turns into an error may name what the base has, no more.
            if k == "counts" and was < now == LEVELS.index("deny"):
                grew = Counter({f: n for f, n in grew.items() if entries(h)[f] > held[f]})
            out += [f"`{k}` gains {e}" for e in grew]
        elif k in FEWER_IS_LOOSER and (isinstance(b, (list, dict)) or b is None):
            if k == "include" and not b:
                out.append("`include` names files, and before it was every file")
            elif not (k == "include" and not h):
                lost = entries(b) - entries(h)
                out += [f"`{k}` loses {e}" for e in lost if not (k == "include" and not any(fnmatch.fnmatchcase(f, json.loads(e)) for f in files))]
        elif HIGHER_IS_LOOSER.fullmatch(k) and isinstance(h, int) and isinstance(b, int):
            out += [f"`{k}` rises from {b} to {h}"] if h > b else []
        elif k in ON_IS_LOOSER:
            out += [f"`{k}` is on"] if h else []
        elif k in OFF_IS_LOOSER:
            out += [f"`{k}` is off"] if not h and b else []
        else:
            out.append(f"`{k}` changes from {json.dumps(b)[:80]} to {json.dumps(h)[:80]}, and that is not known to be stricter")
    return out


def policy(base: tuple[dict, dict], head: tuple[dict, dict], now: dict[str, str], files: list[str], held: dict[str, Counter]) -> list[str]:
    """What of the rules is looser at the head: every rule by its name and level, the 18 by all that they say."""
    red = []
    for k in sorted(base[0].keys() | head[0].keys()):
        b, h = moved(base[0].get(k), now), head[0].get(k)
        if b != h and not (isinstance(b, list) and not entries(h) - entries(b)):
            red.append(f"error[verus-lint.toml]: `{k}` of [ast] changes, so files may leave the rules: {sorted(entries(h) - entries(b))[:4] or h}")
    for name, rule in sorted(base[1].items()):
        if name not in head[1]:
            red.append(f"error[{name}]: the rule is gone")
        elif name in RULES:
            red += [f"error[{name}]: the rule is looser: {w}" for w in loosened(moved(rule, now), head[1][name], files, held.get(name, Counter()))]
        elif LEVELS.index(head[1][name].get("level", "deny")) < LEVELS.index(rule.get("level", "deny")):
            red.append(f"error[{name}]: the rule is looser: its level falls to {head[1][name]['level']}")
    return red


def lint_of(tools: Path) -> tuple[str, Path | None]:
    """The lint program that TOOLS pins, installed where it is not yet, and the folder where lint.sh lets it keep what it read, while that is empty: an entry that an earlier step wrote is not believed."""
    p = subprocess.run(["bash", str(tools / "lint.sh"), "tools", "verus-lint-ast"], capture_output=True, text=True)
    if not (m := re.search(r"^VERUS_LINT_AST=(.+)$", p.stdout, re.M)):
        raise NotJudged(f"no program verus-lint-ast: {p.stderr.strip()[-400:]}")
    c = re.search(r"^VLA_CACHE=(.+)$", p.stdout, re.M)
    at = Path(c[1]) if c and c[1] != "off" else None
    return m[1], at if at and at.is_dir() and not any(x.is_dir() for x in at.iterdir()) else None


def compare(ws: Path, base: str, lint: str, cache: Path | None) -> list[str]:
    head = git(ws, "rev-parse", "HEAD").strip()
    now = renames(ws, base, head)
    with tempfile.TemporaryDirectory() as d:
        trees = [tree_of(ws, c, Path(d, n)) for c, n in ((base, "base"), (head, "head"))]
        old, new = map(rules_of, trees)
        if missing := [r for r in RULES if r not in old[1]]:
            raise NotJudged(f"the base has no rule {', '.join(missing)}")
        ast, judges = old[0], {r: old[1][r] for r in RULES}
        got = [once(findings(lint, cache, trees[0], ast, judges, Path(d, "base.toml"))),
               once(findings(lint, cache, trees[1], moved(ast, now), {r: moved(x, now) for r, x in judges.items()}, Path(d, "head.toml")))]
        texts: list[dict[str, list[str]]] = [{}, {}]
        was = [Finding(x, trees[0], now, texts[0]) for x in got[0]]
        has = [Finding(x, trees[1], {}, texts[1]) for x in got[1]]
        held: dict[str, Counter] = defaultdict(Counter)
        for f in was:
            held[f.rule][f.file] += 1
        files = [p.relative_to(trees[1]).as_posix() for p in trees[1].rglob("*") if p.is_file()]
        red = policy(old, new, now, files, held) + new_ones(was, has)
    count = lambda fs, r: f"{sum(f.rule == r for f in fs)} ({sum(f.rule == r and f.hidden for f in fs)} behind a comment)"  # noqa: E731
    print(f"strict warnings: {base[:12]} against {head[:12]}, {len(now)} files renamed, judged by the rules of the base")
    for r in RULES:
        print(f"  {r}: {count(was, r)} at the base, {count(has, r)} now")
    return red


def whole(ws: Path, lint: str, cache: Path | None) -> list[str]:
    head = git(ws, "rev-parse", "HEAD").strip()
    with tempfile.TemporaryDirectory() as d:
        tree = tree_of(ws, head, Path(d, "head"))
        ast, rules = rules_of(tree)
        if missing := [r for r in RULES if r not in rules]:
            raise NotJudged(f"no rule {', '.join(missing)}")
        got = once(findings(lint, cache, tree, ast, {r: rules[r] for r in RULES}, Path(d, "head.toml")))
    red = []
    for r in RULES:
        mine, kept = [x for x in got if x["rule"] == r and x["level"] != "allow"], Counter(rules[r].get("counts", {}))
        wrong = [x for x in mine if (kept[x["file"]] or 0) != sum(y["file"] == x["file"] for y in mine)] if rules[r].get("level") == "deny" else []
        print(f"  {r}: {rules[r].get('level')}, {len(mine)} on this tree, {sum(x['level'] == 'allow' for x in got if x['rule'] == r)} behind a comment")
        red += [f"error[{r}]: {x['file']}:{x['line']}: {x['message']}" for x in wrong]
    return red


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("what", choices=["request", "main", "whole"])
    ap.add_argument("--workspace", type=Path, default=HERE.parents[1])
    ap.add_argument("--plan", type=Path)
    ap.add_argument("--lint", help="the lint program (default: the one that the tools beside this file pin)")
    a = ap.parse_args(argv)
    ws = a.workspace.resolve()
    try:
        if Path(git(ws, "rev-parse", "--show-toplevel").strip()).resolve() != ws:
            raise NotJudged(f"{ws} is not the top of its checkout")
        lint, cache = (a.lint, None) if a.lint else lint_of(HERE.parent)
        if a.what == "whole":
            red = whole(ws, lint, cache)
        else:
            event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text()) if os.environ.get("GITHUB_EVENT_NAME") == "pull_request" else None
            if a.what == "request":
                base = base_of_request(ws, event)
            else:
                base, how = base_on_main(ws, json.loads(a.plan.read_text()), os.environ.get("GITHUB_EVENT_NAME", ""), json.loads(Path(p).read_text()) if (p := os.environ.get("GITHUB_EVENT_PATH")) else {})
                print(f"{how}: " + (f"from {base[:12]} on" if base else "the whole tree, by the rules that are errors"))
            red = compare(ws, base, lint, cache) if base else whole(ws, lint, cache)
    except (NotJudged, OSError, KeyError, ValueError, TypeError, AttributeError) as e:
        print(f"NOT JUDGED, and so red: {type(e).__name__ + ': ' if not isinstance(e, NotJudged) else ''}{e}")
        return 2
    print("\n".join([*red, f"{len(red)} new or looser" if red else "nothing new, and no rule is looser"]))
    return bool(red)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
