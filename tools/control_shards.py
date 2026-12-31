#!/usr/bin/env python3
"""Which tests shard K of N of lint_controls.sh's full list runs (coral-main-tests's lint-controls matrix).

Every suite is split by test id. Each (suite, test id) pair is one unit, weighted by the seconds it adds to its
shard's wall time, as recorded in control_shards.tsv. Units are dealt heaviest first (ties by suite, then id) to the
shard with the least load so far (ties to the lowest shard). The N shards partition the units, so together they run
every test exactly once, and no heavy suite lands whole in one shard.

A test the table does not know weighs its suite's median recorded weight (1 s for a suite with no rows), so new
tests keep the shards near even until the table is regenerated; rows for deleted tests are ignored. A suite whose
ids cannot be listed (missing file, import error) is one whole unit, so it still runs, and fails loudly, in exactly
one shard.

  control_shards.py --shard K/N SUITE...    shard K's plan: one line per suite with tests in it, "SUITE<TAB>ID<TAB>...";
                                            "SUITE" alone for a whole unlisted suite (lint_controls.sh runs each line)
  control_shards.py --estimate N SUITE...   each shard's estimated seconds and test count
  control_shards.py --record LOG...         rewrite control_shards.tsv from lint_controls.sh logs (all N shards' job
                                            logs of several coral-next runs, one file per job): test_lint.py's
                                            per-test "(x s)" lines, divided by its -j, and the other suites'
                                            "--durations 0" lines. A test's row is its median over the logs that
                                            time it, so one run on a loaded host does not skew the deal.
  control_shards.py --ids SUITE             the suite's test ids (used by the others, one subprocess per suite)
  control_shards.py --deal P < PLAN         lint_controls.sh's local run: the plan lines on stdin ("SUITE<TAB>ID..."
                                            or "SUITE" for the whole suite) dealt the same way into P parts, one
                                            line per suite and part, "K<TAB>SUITE<TAB>ID..." (K from 1); a part may
                                            be empty, and an unlisted whole suite stays one unit
  control_shards.py --within S --parts P --changed FILE [--not SUITE] [--ready R] < PLAN
                                            a check's part of the plan: what fits into S recorded seconds, for
                                            test_lint.py by itself (its row is divided by its -j already) and for the
                                            other suites over P parts. First, whatever they cost: the tests that the
                                            change adds or edits, and the guards of signs, rights and trust. Then, up
                                            to half of the room, the tests whose text has a name that the change's lines
                                            have, or the name of a shell function that they stand in, and then the cheapest.
                                            The rest is named on stderr and left to main, whose every run has the
                                            full list. SUITE stays as it is. R of test_lint.py's seconds go
                                            to what it makes ready before its first case. FILE has the changed paths; the
                                            merge base is in CORAL_PLAN_BASE
  control_shards.py --says-gone FILE        the Python tools that still say a name which the change took out of another
                                            one (a function, a class or a table of the first column); FILE and
                                            CORAL_PLAN_BASE as above. Such a name can stand in a list of texts, which no
                                            test's own reads show: the tests of the tool that says it have to be asked
  control_shards.py --also FILE --asked PLAN < CHOSEN
                                            CHOSEN (plan lines, or a line that begins with "none") with three kinds of tests that a
                                            check has to ask beside it, for FILE's paths. The tests whose module, or a tool that it
                                            imports, has an edited file (a tool, a workflow, a file of coral/config) in the value of
                                            a constant, however it is written (`f"{TOOLS}/a" + "_b.py"`; a choice by the text does not see it),
                                            first those that say a piece of a line which changed, then the cheapest, up to BY_VALUE_S
                                            recorded seconds. The suites that read an edited file which is neither source nor tool (a list below
                                            release/replays, a page), as test_lint.py's plan knows them, each as the plan has it, the cheapest first,
                                            up to DATA_S. And, for a .rs file or a crate's manifest, the tests that read the
                                            real tree whole, up to REAL_TREE_S. And, when a file of the workspace comes or goes, the tests that ask git for
                                            the files of this tree, up to LISTING_S. And, when a line with a folder of the workspace changes in a
                                            tool or a config of the guards, the tests that hold every list of theirs to a rule, up to LISTS_S. And the tests of this tree whose own text
                                            says the path of an edited file outside coral/tools, up to PATH_S. And those that copy an edited tool into a tree
                                            of their own by its name, up to COPY_S. And the lint controls of less than a second that read an edited file by the
                                            name of its crate (`crate_path(crate, "src/data.rs")`), up to CRATE_FILE_S. What PLAN names already stays as it was
                                            chosen, but for the last five kinds: such a test is tied to the edited file itself, and it
                                            is added though --within left it. What is added and what is left is said on stderr
"""

from __future__ import annotations

import ast
import collections
import concurrent.futures
import importlib.util
import os
import re
import statistics
import subprocess
import sys
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
TABLE = HERE / "control_shards.tsv"
HEADER = ("# Seconds each lint control adds to its gates-lint-controls shard (test_lint.py's divided by its -j 4).\n"
          "# Generated by control_shards.py --record from coral-next shard logs (each test's median over the logs\n"
          "# that time it); regenerate, never edit.\n")


def suite_ids(suite: str) -> list[str] | None:
    """SUITE's test ids (Class.test_name), or None when they cannot be listed."""
    out = subprocess.run([sys.executable, str(Path(__file__)), "--ids", suite], cwd=ROOT, capture_output=True,
                         text=True, timeout=120)
    return out.stdout.split() if out.returncode == 0 else None


def load_suite(suite: str):
    """The suite's module, or None when there is no such file."""
    path = ROOT / suite
    if not path.is_file():
        return None
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


def list_ids(suite: str) -> int:
    module = load_suite(suite)
    if module is None:
        return 1

    def flat(s):
        for t in s:
            yield from (flat(t) if isinstance(t, unittest.TestSuite) else [t])

    ids = [t.id().split(".", 1)[1] for t in flat(unittest.defaultTestLoader.loadTestsFromModule(module))]
    if not ids or any(i.startswith("unittest.loader") for i in ids):  # a load failure becomes a _FailedTest
        return 1
    print("\n".join(ids))
    return 0


def read_table(path: Path = TABLE) -> dict[tuple[str, str], float]:
    table = {}
    if path.exists():
        for ln in path.read_text().splitlines():
            if ln.strip() and not ln.startswith("#"):
                suite, tid, secs = ln.split("\t")
                table[(suite, tid)] = float(secs)
    return table


def units(suites: list[str], ids: dict[str, list[str] | None],
          table: dict[tuple[str, str], float]) -> list[tuple[float, str, str | None]]:
    """(weight, suite, test id or None for a whole unlisted suite) for every unit of the full list."""
    out = []
    for s in suites:
        known = [w for (ts, _), w in table.items() if ts == s]
        default = statistics.median(known) if known else 1.0
        if ids[s] is None:
            out.append((sum(known) or default, s, None))
        else:
            out += [(table.get((s, t), default), s, t) for t in ids[s]]
    return out


def assign(us: list[tuple[float, str, str | None]], n: int) -> list[list[tuple[float, str, str | None]]]:
    """The N shards of these units: heaviest first to the least-loaded shard."""
    shards: list[list] = [[] for _ in range(n)]
    load = [0.0] * n
    for u in sorted(us, key=lambda u: (-u[0], u[1], u[2] or "")):
        i = load.index(min(load))
        shards[i].append(u)
        load[i] += u[0]
    return shards


def plan_lines(shard: list[tuple[float, str, str | None]], suites: list[str]) -> list[str]:
    """One line per suite with units in this shard, in SUITES order, ids in listing order."""
    lines = []
    for s in suites:
        mine = [u for u in shard if u[1] == s]
        if any(u[2] is None for u in mine):
            lines.append(s)
        elif mine:
            lines.append("\t".join([s, *(u[2] for u in mine)]))
    return lines


def plan(n: int, suites: list[str], table: dict[tuple[str, str], float] | None = None):
    ids = {s: suite_ids(s) for s in suites}
    return assign(units(suites, ids, read_table() if table is None else table), n)


LINT_TEST = re.compile(r"^(?:\S+ )?([A-Za-z_]\w*\.\w+)(?: \[case \d+\])? \.\.\. (?:ok|FAIL) \(([0-9.]+) s\)$")
DURATION = re.compile(r"^(?:\S+ )?([0-9.]+)s\s+\w+ \((?:\w+\.)?(\w+\.\w+)\)$")
SUITE_RUN = re.compile(r"== lint-controls: python3 (\S+)(.*)$")
SUITE_END = re.compile(r"lint-controls: rc \d+ after \d+ s: python3 (\S+)")


def log_seconds(log: str) -> dict[tuple[str, str], float]:
    """One job log's seconds per (suite, test id). A suite's section runs from its "== lint-controls" line to its own
    "rc" line; a lint_controls.sh line its tests print (a suite that runs it in fixtures) neither opens nor
    closes one, so the suite's later durations are not credited to the fixture's suite."""
    out: dict[tuple[str, str], float] = {}
    suite, jobs = None, 1
    for ln in Path(log).read_text(errors="replace").splitlines():
        if suite is None and (m := SUITE_RUN.search(ln)):
            suite = m.group(1)
            j = re.search(r"-j (\d+)", m.group(2))
            jobs = int(j.group(1)) if j else 1
        elif suite and (m := SUITE_END.search(ln)) and m.group(1) == suite:
            suite = None
        elif suite and (m := LINT_TEST.match(ln)):
            key = (suite, m.group(1))
            out[key] = out.get(key, 0.0) + float(m.group(2)) / jobs  # a test's [case N] lines add up
        elif suite and (m := DURATION.match(ln)):
            key = (suite, m.group(2))
            out[key] = out.get(key, 0.0) + float(m.group(1))
    return out


def record(logs: list[str], suites: list[str]) -> dict[tuple[str, str], float]:
    """The new table: each timed test's median over the logs that time it, plus old rows the logs do not time (sub-ms
    tests), for tests that still exist."""
    seen: dict[tuple[str, str], list[float]] = {}
    for log in logs:
        for key, secs in log_seconds(log).items():
            seen.setdefault(key, []).append(secs)
    new = {k: statistics.median(v) for k, v in seen.items()}
    live = {s: set(suite_ids(s) or []) for s in suites}
    merged = {k: v for k, v in read_table().items() if k[0] in live and k[1] in live[k[0]]}
    merged.update({k: v for k, v in new.items() if k[0] in live and k[1] in live[k[0]]})
    return merged


def deal(lines: list[str], p: int, table: dict[tuple[str, str], float] | None = None) -> list[str]:
    """The --deal output for these plan lines: their units dealt into P parts as the shards are."""
    table = read_table() if table is None else table
    entries = [ln.split("\t") for ln in lines if ln.strip()]
    suites = list(dict.fromkeys(e[0] for e in entries))
    ids: dict[str, list[str] | None] = {s: [] for s in suites}
    for s, *tids in entries:
        if not tids:
            ids[s] = None
        elif ids[s] is not None:
            ids[s] = list(dict.fromkeys([*ids[s], *tids]))
    whole = [s for s in suites if ids[s] is None]
    listed = {s: suite_ids(s) for s in whole}
    ids.update(listed)
    out = []
    for k, part in enumerate(assign(units(suites, ids, table), p), 1):
        out += [f"{k}\t{ln}" for ln in plan_lines(part, suites)]
    return out


# The guards that say which change needs a person's sign, or moves a right, and those of what the sign reads: the server's lock and the reach of the claim. Selected, they run whatever they cost.
GUARDS = re.compile(r"/bar_tests/test_[a-z_]*(?:sign|rights|trust|rules_of_this_tree|lock|claim_reach)[a-z_]*\.py$")
# A name of the code: a word with an underscore, or one in capitals.
WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+|[A-Z][A-Z0-9]{3,}")
RARE = 25  # a name that more tests have says nothing about which of them the change concerns


def test_texts(text: str) -> dict[str, str]:
    """Each test function of a Python file with its source, by its name; two of one name are joined."""
    out: dict[str, str] = collections.defaultdict(str)
    rows = text.splitlines(keepends=True)
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test"):
            out[node.name] += "".join(rows[node.lineno - 1:node.end_lineno])
    return dict(out)


def suite_files(suite: str) -> list[Path]:
    """A suite's own file and those of its folder (`bar_tests/` beside test_bar.py)."""
    f = ROOT / suite
    return [f, *sorted((f.parent / f"{f.stem.removeprefix('test_')}_tests").glob("*.py"))]


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout


def changed_words(code: list[str], base: str, root: Path = ROOT) -> set[str]:
    """The names that the lines of these files have which a change from `base` adds or takes away, and those of the shell functions and lists that such a line stands in."""
    def changes(*files: str) -> str:
        return subprocess.run(["git", "-C", str(root), "diff", "-U0", "--no-renames", base, "--", *files], capture_output=True, text=True, check=True).stdout

    diff = changes(*code) if code else ""
    words = {w for ln in diff.splitlines() if ln[:1] in "+-" and ln[:3] not in ("+++", "---") for w in WORD.findall(ln)}
    for p in (p for p in code if p.endswith(".sh") and (root / p).is_file()):
        rows: set[int] = set()
        for at, n in re.findall(r"(?m)^@@ -\S+ \+(\d+)(?:,(\d+))? @@", changes(p)):
            rows |= set(range(int(at), int(at) + max(1, int(n or 1))))
        words |= functions_around((root / p).read_text(encoding="utf-8"), rows)
    return words


SHELL_FN = re.compile(r"^([A-Za-z_]\w*)\s*\(\)\s*\{")
SHELL_LIST = re.compile(r"^([A-Za-z_]\w*)=\((?!.*\))")  # one that does not end on its line


def functions_around(text: str, rows: set[int]) -> set[str]:
    """The functions of a shell script that hold one of these lines (from 1): from the line of `name() {` to the next `}` in the first column. And its lists over several lines, from `name=(` to `)`. A test names such a function when it runs it alone, though none of its changed lines says the name."""
    out, name, held = set(), None, None
    for n, line in enumerate(text.splitlines(), 1):
        if m := SHELL_FN.match(line):
            name = m[1]
        if m := SHELL_LIST.match(line):
            held = m[1]
        if n in rows:
            out |= {x for x in (name, held) if x}
        if line.startswith(")"):
            held = None
        if line.startswith("}") or name and re.search(r"\}\s*$", line) and SHELL_FN.match(line):
            name = None
    return out


def top_names(text: str) -> set[str]:
    """What a Python file defines in its first column, but for names of one short word, which other files say of other things."""
    out = set()
    for node in ast.parse(text).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            out.add(node.name)
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        out |= {x.id for t in targets for x in ast.walk(t) if isinstance(x, ast.Name)}
    return {n for n in out if "_" in n.strip("_") or len(n) > 8}


def says_gone(changed: list[str], base: str) -> list[str]:
    """As --says-gone says. A file that is gone whole took all its names with it."""
    gone: set[str] = set()
    for f in changed:
        if re.fullmatch(r"(?:coral/tools|ci)/[^/]+\.py", f):
            before = subprocess.run(["git", "-C", str(ROOT), "show", f"{base}:{f}"], capture_output=True, text=True)
            now = ROOT / f
            gone |= (top_names(before.stdout) if before.returncode == 0 else set()) - (top_names(now.read_text(encoding="utf-8")) if now.is_file() else set())
    if not gone:
        return []
    said = re.compile(rf"\b(?:{'|'.join(sorted(map(re.escape, gone)))})\b")
    files = git("ls-files", "--", "coral/tools/*.py", "ci/*.py").split("\n")[:-1]
    return [f for f in files if f not in changed and (ROOT / f).is_file() and said.search((ROOT / f).read_text(encoding="utf-8"))]


def within(lines: list[str], secs: float, parts: int, changed: list[str], base: str, keep: str = "", ready: float = 0,
           table: dict[tuple[str, str], float] | None = None) -> tuple[list[str], list[tuple[float, str, str]]]:
    """(the plan lines that run, what is left to main), as --within says."""
    table = read_table() if table is None else table
    entries = [ln.split("\t") for ln in lines if ln.strip()]
    suites = [e[0] for e in entries]
    with concurrent.futures.ThreadPoolExecutor() as ex:  # each listing is a process that loads the suite
        listed = ex.map(lambda e: e[1:] or suite_ids(e[0]), [e for e in entries if e[0] != keep])
        ids = dict(zip([s for s in suites if s != keep], listed))
    lint = "coral/tools/test_lint.py"
    texts: dict[tuple[str, str], str] = {}  # (suite, test's function) -> where it stands and its source
    edited: set[tuple[str, str]] = set()
    for s in ids:
        for f in suite_files(s):
            rel = f.relative_to(ROOT).as_posix()
            now = test_texts(f.read_text(encoding="utf-8")) if f.is_file() else {}
            for name, text in now.items():
                texts[s, name] = texts.get((s, name), "") + f"{rel}\n{text}\n"
            if rel in changed:
                old = subprocess.run(["git", "-C", str(ROOT), "show", f"{base}:{rel}"], capture_output=True, text=True)
                before = test_texts(old.stdout) if old.returncode == 0 else {}
                edited |= {(s, name) for name, text in now.items() if before.get(name) != text}
    tests = {str(f.relative_to(ROOT)) for s in ids for f in suite_files(s)}
    code = [p for p in changed if p not in tests and p.endswith((".py", ".sh", ".toml", ".env"))]
    words = changed_words(code, base)
    has = {k: words & set(WORD.findall(t)) for k, t in texts.items()}
    count = collections.Counter(w for ws in has.values() for w in ws)
    near = {k for k, ws in has.items() if any(count[w] <= RARE for w in ws)}
    run: dict[str, list[str] | None] = {keep: next((e[1:] for e in entries if e[0] == keep), [])}
    left = []
    for pool, room in (([s for s in ids if s == lint], secs - ready), ([s for s in ids if s != lint], secs * parts)):
        us = units(pool, ids, table)

        def rank(u):
            key = (u[1], (u[2] or "").rpartition(".")[2])
            always = u[2] is None or key in edited or key not in texts or GUARDS.search(texts[key].split("\n")[0])
            return (0 if always else 1 if key in near else 2, u[0], u[1], u[2] or "")

        def take(u) -> bool:
            nonlocal room
            if rank(u)[0] and u[0] > room:
                return False
            room -= u[0]
            run.setdefault(u[1], None if u[2] is None else [])
            if u[2] is not None:
                run[u[1]].append(u[2])
            return True

        us.sort(key=rank)
        always, named, others = ([u for u in us if rank(u)[0] == k] for k in range(3))
        for u in always:
            take(u)
        half, late = room / 2, []
        for u in named:
            if room - u[0] < half or not take(u):
                late.append(u)
        left += [u for u in sorted(others + late) if not take(u)]
    order = {(s, t): i for s in ids for i, t in enumerate(ids[s] or [])}
    out = []
    for s in suites:
        if s in run and (run[s] is None or run[s] or s == keep):
            out.append("\t".join([s, *sorted(run[s] or [], key=lambda t: order.get((s, t), 0))]))
    return out, left


BY_VALUE_S = 20
DATA_S = 20
REAL_TREE_S = 2
LISTS_S = 45
PATH_S = 45
COPY_S = 45
CRATE_FILE_S = 8
LINT_SUITE = "coral/tools/test_lint.py"
LISTING_S = 5


def paths_in(value, deep: int = 2):
    """The paths of this repository, as text, that a constant's value has: a string or a Path, alone or in a list or table. One with over 400 entries is a listing of the tree, not a choice of files."""
    if isinstance(value, (str, Path)):
        s = str(value).removeprefix(f"{ROOT}/")
        yield from (s, f"coral/{s}")
    elif deep and isinstance(value, (dict, list, tuple, set, frozenset)) and len(value) <= 400:
        for x in value:
            yield from paths_in(x, deep - 1)
            if isinstance(value, dict):
                yield from paths_in(value[x], deep - 1)


def value_readers(text: str, constants: dict, changed: set[str]) -> set[str]:
    """The test ids of a test file (its text, and the values of its names once loaded) that use a constant whose value has a changed path: in the test, in another method of its class, or in a function of the file. The
    constant is the file's own, or one of a module that it imports from this repository (`needs_sign.LOCK_LINES`)."""
    tree = ast.parse(text)
    own = {x.id for st in tree.body if isinstance(st, (ast.Assign, ast.AnnAssign))
           for t in (st.targets if isinstance(st, ast.Assign) else [st.target]) for x in ast.walk(t) if isinstance(x, ast.Name)}
    ours = {n: vars(m) for n, m in constants.items() if isinstance(m, types.ModuleType) and str(getattr(m, "__file__", None) or "").startswith(f"{ROOT}/")}
    says = {n for n in own if not changed.isdisjoint(paths_in(constants.get(n)))}
    says |= {f"{x.value.id}.{x.attr}" for x in ast.walk(tree) if isinstance(x, ast.Attribute) and isinstance(x.value, ast.Name) and x.attr.isupper()
             and not changed.isdisjoint(paths_in(ours.get(x.value.id, {}).get(x.attr)))}
    if not says:
        return set()
    names = lambda node: {x.id if isinstance(x, ast.Name) else f"{x.value.id}.{x.attr}" for x in ast.walk(node) if isinstance(x, ast.Name) or isinstance(x, ast.Attribute) and isinstance(x.value, ast.Name)}  # noqa: E731
    functions = [(f.name, names(f)) for f in tree.body if isinstance(f, ast.FunctionDef)]
    while more := {f for f, ns in functions if ns & says} - says:
        says |= more
    out = set()
    for c in (c for c in tree.body if isinstance(c, ast.ClassDef)):
        owner = part_of(c)
        reads = [f.name for f in c.body if isinstance(f, ast.FunctionDef) and names(f) & says]
        shared = any(not n.startswith("test") for n in reads)
        out |= {f"{owner}.{f.name}" for f in c.body if isinstance(f, ast.FunctionDef) and f.name.startswith("test") and (shared or f.name in reads)}
    return out


def list_value_readers(suite: str, changed: set[str]) -> int:
    """--value-readers: loads the suite, so it is a process of its own."""
    if load_suite(suite) is None:
        return 1
    files = {str(f): f for f in suite_files(suite)}
    for m in list(sys.modules.values()):
        if f := files.get(getattr(m, "__file__", None) or ""):
            print("".join(f"{i}\n" for i in sorted(value_readers(f.read_text(encoding="utf-8"), vars(m), changed))), end="")
    return 0


def by_value(suites: list[str], changed: list[str]) -> set[tuple[str, str]]:
    """(suite, test id) of the tests that value_readers names. A suite that does not load is said and has none."""
    def ask(s):
        return s, subprocess.run([sys.executable, str(Path(__file__)), "--value-readers", s, *changed], cwd=ROOT, capture_output=True, text=True, timeout=60)
    out = set()
    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        for s, r in ex.map(ask, suites):
            if r.returncode:
                print(f"{s} does not load, so which of its tests read an edited file is not known", file=sys.stderr)
            out |= {(s, i) for i in r.stdout.split() if r.returncode == 0}
    return out


def quoting(tests: set[tuple[str, str]], changed: list[str], base: str) -> set[tuple[str, str]]:
    """Those of `tests` whose text has a string that stands in a line which the change from `base` adds to these files or takes away: they are the likeliest to be red by it, so they go first."""
    if not tests or not base:
        return set()
    diff = subprocess.run(["git", "-C", str(ROOT), "diff", "-U0", "--no-renames", base, "--", *changed], capture_output=True, text=True).stdout
    lines = "\n".join(ln[1:] for ln in diff.splitlines() if ln[:1] in "+-" and ln[:3] not in ("+++", "---"))
    out = set()
    for suite in {s for s, _ in tests}:
        for f in suite_files(suite):
            for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))) if f.is_file() else ():
                if not isinstance(node, ast.FunctionDef) or not node.name.startswith("test"):
                    continue
                said = {n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) >= 6}
                if any(x in lines for x in said):
                    out |= {(s, i) for s, i in tests if s == suite and i.rpartition(".")[2] == node.name}
    return out


def said_by_tools(changed: list[str]) -> list[str]:
    """The workflows and the files of coral/config among `changed` whose name stands in a tool or its tests: those that a constant may have. Most requests have none, and by_value loads each suite."""
    asked = [p for p in changed if re.fullmatch(r"\.github/workflows/.*\.ya?ml|coral/config/.*", p)]
    if not asked:
        return []
    texts = "\n".join((ROOT / f).read_text(encoding="utf-8") for f in git("ls-files", "--", "coral/tools/*.py", "ci/*.py").split("\n")[:-1] if (ROOT / f).is_file())
    return [p for p in asked if re.search(rf"(?<![\w-]){re.escape(Path(p).name)}(?!\w)", texts)]


def part_of(c: ast.ClassDef) -> str:
    """The class that a suite runs the tests of `c` in."""
    return next((st.value.value for st in c.body if isinstance(st, ast.Assign) and isinstance(st.value, ast.Constant) and [getattr(t, "id", "") for t in st.targets] == ["PART_OF"]), c.name)


PLACE = re.compile(r"\b(?:core|graph|plan|runtime|std|server|engines|support|cli|tests)/[\w(|\[{*<]")


def guard_lists(suites: list[str], changed: list[str], base: str) -> set[tuple[str, str]]:
    """(suite, test id) of the tests that hold every list of the guards to a rule, when the change edits a line with a folder of the workspace in a tool or a config of theirs. They read the tools by a glob, so no constant of theirs
    names one: affected.py got a list of folders, and the test that wants each list to name a folder beside the one that it goes with was red on main."""
    asked = [p for p in changed if re.fullmatch(r"(?:coral/tools|ci)/(?!test_)[^/]+\.(?:py|toml)|coral/config/(?:lint-rules|consumers|layers)/.*\.toml|coral/[^/]+\.toml", p)]
    if not asked or not base:
        return set()
    diff = subprocess.run(["git", "-C", str(ROOT), "diff", "-U0", "--no-renames", base, "--", *asked], capture_output=True, text=True).stdout
    if not any(PLACE.search(ln) for ln in diff.splitlines() if ln[:1] in "+-" and ln[:3] not in ("+++", "---")):
        return set()
    out = set()
    for s in suites:
        for f in suite_files(s):
            tree = ast.parse(f.read_text(encoding="utf-8")) if f.is_file() else ast.Module([], [])
            calls = {ast.unparse(n.func) + "(" + ",".join(ast.unparse(a) for a in n.args if isinstance(a, ast.Constant)) + ")" for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
            if any(c.startswith("move_rights.lists(") for c in calls) and any(c.endswith(".glob('*.py')") for c in calls):
                for c in (c for c in tree.body if isinstance(c, ast.ClassDef)):
                    owner = part_of(c)
                    out |= {(s, f"{owner}.{t.name}") for t in c.body if isinstance(t, ast.FunctionDef) and t.name.startswith("test")}
    return out


def spelled(fn: ast.AST) -> set[str]:
    """The paths that a test's own text says, when it reads this repository (it names ROOT, HERE, REPO, CORAL or WS; another makes its own tree): whole, or built from a word of a list that stands beside it (`f"core/{x}.rs" for x in ("a", "b")`)."""
    words: dict[str, set[str]] = {}
    if not {"ROOT", "HERE", "REPO", "CORAL", "WS"} & {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}:
        return set()
    for n in ast.walk(fn):
        if isinstance(n, (ast.For, ast.comprehension)) and isinstance(n.target, ast.Name) and isinstance(n.iter, (ast.Tuple, ast.List, ast.Set)):
            words.setdefault(n.target.id, set()).update(e.value for e in n.iter.elts if isinstance(e, ast.Constant) and isinstance(e.value, str))
    out = {n.value for n in ast.walk(fn) if isinstance(n, ast.Constant) and isinstance(n.value, str) and "/" in n.value and len(n.value) < 200}
    for n in (n for n in ast.walk(fn) if isinstance(n, ast.JoinedStr)):
        names = {v.value.id for v in n.values if isinstance(v, ast.FormattedValue) and isinstance(v.value, ast.Name)}
        if len(names) == 1 and all(isinstance(v, ast.Constant) or isinstance(v.value, ast.Name) for v in n.values):
            out |= {"".join(v.value if isinstance(v, ast.Constant) else w for v in n.values) for w in words.get(*names, ())}
    return out


def by_path(suites: list[str], changed: list[str]) -> set[tuple[str, str]]:
    """(suite, test id) of the tests whose own text says the path of an edited file of the workspace that is no tool (by_value and the plan have those). A landing changed what a file of runtime/serving says, and the test that reads five files of it by `f"runtime/serving/src/{f}.rs"` was red on main."""
    asked = {q for p in changed if p.startswith("coral/") and not p.startswith("coral/tools/") and (ROOT / p).is_file() for q in (p, p.removeprefix("coral/"))}
    out = set()
    for s in suites if asked else ():
        for f in suite_files(s):
            for c in (c for c in ast.parse(f.read_text(encoding="utf-8")).body if isinstance(c, ast.ClassDef)) if f.is_file() else ():
                owner = part_of(c)
                out |= {(s, f"{owner}.{t.name}") for t in c.body if isinstance(t, ast.FunctionDef) and t.name.startswith("test") and not asked.isdisjoint(spelled(t))}
    return out


def listing(suites: list[str], changed: list[str], base: str) -> set[tuple[str, str]]:
    """(suite, test id) of the tests that ask git for the files of this repository, when the change adds a file to the workspace or takes one away: such a test can name none of them. A request added a list beside a source, the
    test that holds each file to the patterns of needs_sign.py was not asked, and main was red."""
    mine = [p for p in changed if p.startswith("coral/")]  # with none git would answer for the whole tree
    if not base or not mine or not git("diff", "--name-only", "--no-renames", "--diff-filter=AD", base, "--", *mine).strip():
        return set()
    out = set()
    for s in suites:
        for f in suite_files(s):
            for c in (c for c in ast.parse(f.read_text(encoding="utf-8")).body if isinstance(c, ast.ClassDef)) if f.is_file() else ():
                for t in (t for t in c.body if isinstance(t, ast.FunctionDef) and t.name.startswith("test")):
                    if any(isinstance(n, ast.Constant) and n.value == "ls-files" for n in ast.walk(t)) and {"ROOT", "HERE", "REPO", "CORAL", "WS"} & {n.id for n in ast.walk(t) if isinstance(n, ast.Name)}:
                        out.add((s, f"{part_of(c)}.{t.name}"))
    return out


def copied(suites: list[str], changed: list[str]) -> set[tuple[str, str]]:
    """(suite, test id) of the tests that copy an edited program of coral/tools or ci into a tree of their own and run it there: a method that calls `shutil.copy` says its name, with a folder before it or alone, and the test is that method or
    calls it; `setUp` and `setUpClass` run for each test of their class. `for f in ("py_suites.py", ..): shutil.copy(.. / "ci" / f, ..)` names no path, so nothing tied it: two such tests were red on main on one evening, by an edit of py_suites.py and by an import that hygiene.py got."""
    asked = {Path(p).name for p in changed if re.fullmatch(r"(?:coral/tools|ci)/(?!test_)[^/]+\.(?:py|sh)", p)}
    out = set()
    for f, s in {f: s for s in suites for f in suite_files(s)}.items() if asked else ():
        for c in (c for c in ast.parse(f.read_text(encoding="utf-8")).body if isinstance(c, ast.ClassDef)) if f.is_file() else ():
            fns = [t for t in c.body if isinstance(t, ast.FunctionDef)]
            hold = {t.name for t in fns if any(isinstance(n, ast.Attribute) and ast.unparse(n) in ("shutil.copy", "shutil.copyfile", "shutil.copy2") for n in ast.walk(t))
                    and any(isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.rpartition("/")[2] in asked for n in ast.walk(t))}
            calls = lambda t: {n.attr for n in ast.walk(t) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self"}  # noqa: E731
            out |= {(s, f"{part_of(c)}.{t.name}") for t in fns if t.name.startswith("test") and (t.name in hold or hold & (calls(t) | {"setUp", "setUpClass"}))}
    return out


def startable(tests: set[tuple[str, str]], no_lint: bool) -> set[tuple[str, str]]:
    """Those of `tests` that this check can start: with `no_lint` the lint controls that start a lint tool are main's (lint_controls.sh LINT_CONTROLS_NO_LINT), for making the tools takes 45 to 100 s."""
    lint = {i for s, i in tests if s == LINT_SUITE}
    if not no_lint or not lint:
        return tests
    import test_lint as t  # noqa: PLC0415
    return {(s, i) for s, i in tests if s != LINT_SUITE} | {(LINT_SUITE, i) for i in t.lint_free(sorted(lint))}


def of_crate_files(suites: list[str], changed: list[str], table: dict[tuple[str, str], float], no_lint: bool) -> set[tuple[str, str]]:
    """(suite, test id) of the lint controls that read an edited file of a crate which they name by the crate, each under a second, and that this check can start (test_lint.py readers_of_crate_files)."""
    if LINT_SUITE not in suites or not any(p.startswith("coral/") for p in changed):
        return set()
    import test_lint as t  # noqa: PLC0415
    return startable({(LINT_SUITE, i) for i in t.readers_of_crate_files(changed, ROOT) if table.get((LINT_SUITE, i), 0.0) < 1}, no_lint)


def real_tree(suites: list[str], changed: list[str]) -> set[tuple[str, str]]:
    """(suite, test id) of the tests that read the real tree whole and that an edit of these paths concerns, as test_lint.py's plan knows them. The one of the
    proc-macros is among them: the plan asks it for the crates it can name, and a `use` elsewhere turned it red."""
    import test_lint as t  # noqa: PLC0415
    got = {(s, i) for s, ids in t.whole_tree_tests(changed, suites, ROOT).items() for i in ids}
    return got | {(f"coral/{t.PROC_MACRO_CONTROL[0]}", t.PROC_MACRO_CONTROL[1])} if got else got


def of_data(suites: list[str], changed: list[str]) -> list[tuple[str, list[str]]]:
    """(suite, its tests) of what test_lint.py's plan selects for the edited files that are no Rust source, no manifest and no tool. When the plan would run every suite it names no reader, and none is asked."""
    import test_lint as t  # noqa: PLC0415
    data = t.data_files(changed)
    if not data:
        return []
    full, selected = t.plan(data, suites)
    if full:
        print(f"which suites read an edited data file is not known ({full}): they are left to main", file=sys.stderr)
        return []
    return [(s, ids or suite_ids(s) or []) for s, ids in selected.items() if s in suites]


def that_name(suite: str, ids: list[str], changed: list[str]) -> list[str]:
    """Those of a suite's tests whose own text says the name of an edited file: what a check asks of a suite that is too long to be asked whole."""
    names = [n for p in changed if len(n := Path(p).name) >= 12]
    if not names or not (ROOT / suite).is_file():
        return []
    text = (ROOT / suite).read_text(encoding="utf-8")
    lines = text.splitlines()
    own = {f"{c.name}.{f.name}": "\n".join(lines[f.lineno - 1:f.end_lineno]) for c in ast.parse(text).body if isinstance(c, ast.ClassDef) for f in c.body if isinstance(f, ast.FunctionDef)}
    return [i for i in ids if any(n in own.get(i, "") for n in names)]


def also(chosen: list[str], asked: list[str], changed: list[str], suites: list[str], table: dict[tuple[str, str], float], no_lint: bool = False) -> tuple[list[str], list[str]]:
    """(the plan lines, what to say), as --also says. `no_lint`: this check starts no lint tool."""
    known: dict[str, set[str]] = {e[0]: set(e[1:]) for e in (ln.split("\t") for ln in asked if ln.strip())}
    lint = LINT_SUITE  # its cases start lint tools: who asks them is chosen by its own plan, but for those that copy an edited program
    tools = [p for p in changed if re.fullmatch(r"(?:coral/tools|ci)/.*\.(?:py|sh|toml|tsv|env)", p)]
    plan: dict[str, list[str]] = {e[0]: e[1:] for e in (ln.split("\t") for ln in chosen if ln.strip()) if e[0] not in ("none", "full")}
    whole = {s for s, ids in plan.items() if not ids}
    say = []
    seconds = lambda s, ids: sum(table.get((s, i), 0.2) for i in ids)  # noqa: E731
    read, room = [(s, ids) for s, ids in of_data([s for s in suites if s != lint], changed) if s not in known and "full" not in known and ids], DATA_S
    for word, fits in (("ALSO ASKED", True), ("LEFT TO MAIN", False)):
        told = []
        for s, ids in sorted(read, key=lambda x: seconds(*x)):
            cost = seconds(s, ids)
            if fits and cost <= room:
                room, known[s], plan[s] = room - cost, set(ids), list(ids)
            elif fits or s in known:
                continue
            told.append(f"{Path(s).stem} ({len(ids)} tests, {cost:.0f} s)")
        if told:
            say.append(f"{word}, because they read an edited data file: {', '.join(told)}")
    # Of a suite that is too long for that, the tests that say an edited file's name are asked, in the room that is left.
    for cost, s, i in sorted((table.get((s, i), 0.2), s, i) for s, ids in read if s not in known for i in that_name(s, ids, changed)):
        if cost <= room:
            room -= cost
            plan.setdefault(s, []).append(i)
            known.setdefault(s, set()).add(i)
            say.append(f"ALSO ASKED: {Path(s).stem}:{i} ({cost:.0f} s), because it says the name of an edited file")
    copies = copied(suites, changed)
    if waits := copies - (copies := startable(copies, no_lint)):
        say.append(f"LEFT TO MAIN: {len(waits)} lint controls that copy an edited program into a tree of their own, for they start a lint tool and this check makes none: {' '.join(sorted(i for _, i in waits))}")
    # The five between the first and the last tie a test to the very file that is edited. Such a test runs too where the plan has its suite and --within left the test to main: that choice goes by words and seconds and does not see the tie.
    for what, room, got in (("a constant of theirs is an edited file", BY_VALUE_S, by_value([s for s in suites if s != lint], valued) if (valued := [*tools, *said_by_tools(changed)]) else set()),
                            ("they hold every list of the guards to a rule, and this change edits one", LISTS_S, guard_lists(suites, changed, os.environ.get("CORAL_PLAN_BASE", ""))),
                            ("they read this tree and their own text says the path of an edited file", PATH_S, by_path([s for s in suites if s != lint], changed)),
                            ("they copy an edited program into a tree of their own", COPY_S, copies),
                            ("they read an edited file of a crate that they name", CRATE_FILE_S, of_crate_files(suites, changed, table, no_lint)),
                            ("they list the files of this tree, and this change adds one or takes one away", LISTING_S, listing([s for s in suites if s != lint], changed, os.environ.get("CORAL_PLAN_BASE", ""))),
                            ("they read the real tree", REAL_TREE_S, real_tree(suites, changed))):
        first = quoting(got, valued, os.environ.get("CORAL_PLAN_BASE", "")) if room == BY_VALUE_S else set()
        cut = room not in (BY_VALUE_S, REAL_TREE_S)
        free = lambda s, i: s not in whole and i not in plan.get(s, ()) if cut else "full" not in known and (s not in known or known[s] and i not in known[s])  # noqa: B023, E731
        new = sorted(((table.get(k, 1.0), *k) for k in got if k[0] in suites and free(*k)), key=lambda u: (u[1:] not in first, u))
        took, left = [], []
        for u in new:
            took.append(u) if u[0] <= room else left.append(u)
            room -= u[0] if u[0] <= room else 0
        for _, s, i in took:
            plan.setdefault(s, []).append(i)
            known.setdefault(s, set()).add(i)
        for word, us in (("ALSO ASKED", took), ("LEFT TO MAIN", left if valued else [])):  # an edit of Rust alone would name the same seven each time
            if us:
                say.append(f"{word}: {len(us)} tests of {sum(u[0] for u in us):.0f} recorded seconds, because {what}: {' '.join(f'{Path(s).stem}:{i}' for _, s, i in us)}")
    return ["\t".join([s, *plan[s]]) for s in sorted(plan, key=lambda s: suites.index(s) if s in suites else -1)] or chosen, say


def parse_shard(arg: str) -> tuple[int, int]:
    m = re.fullmatch(r"([1-9][0-9]*)/([1-9][0-9]*)", arg)
    if not m or int(m.group(1)) > int(m.group(2)):
        raise ValueError(f"a shard is K/N with 1 <= K <= N, not '{arg}'")
    return int(m.group(1)), int(m.group(2))


def main(argv: list[str]) -> int:
    usage = (f"usage: {sys.argv[0]} --shard K/N SUITE... | --estimate N SUITE... | --record LOG... | --ids SUITE | "
             "--deal P < PLAN | --within S --parts P --changed FILE [--not SUITE] [--ready R] < PLAN | --says-gone FILE | "
             "--also FILE --asked PLAN < CHOSEN")
    if len(argv) < 2:
        print(usage, file=sys.stderr)
        return 2
    if argv[0] == "--ids":
        return list_ids(argv[1])
    if argv[0] == "--shard":
        try:
            k, n = parse_shard(argv[1])
        except ValueError as e:
            print(f"control_shards.py: {e}", file=sys.stderr)
            return 2
        print("\n".join(plan_lines(plan(n, argv[2:])[k - 1], argv[2:])))
        return 0
    if argv[0] == "--deal" and argv[1].isdigit() and int(argv[1]) > 0:
        print("\n".join(deal(sys.stdin.read().splitlines(), int(argv[1]))))
        return 0
    if argv[0] == "--says-gone":
        print("".join(f"{f}\n" for f in says_gone(Path(argv[1]).read_text().split(), os.environ["CORAL_PLAN_BASE"])), end="")
        return 0
    if argv[0] == "--value-readers":
        return list_value_readers(argv[1], set(argv[2:]))
    if argv[0] == "--also":
        opt = dict(zip(argv[::2], argv[1::2]))
        out, say = also(sys.stdin.read().splitlines(), Path(opt["--asked"]).read_text().splitlines(), Path(opt["--also"]).read_text().split(), suites_of_lint_controls(), read_table(),
                        os.environ.get("LINT_CONTROLS_NO_LINT") == "1")
        print("\n".join(out))
        print("".join(f"{x}\n" for x in say), end="", file=sys.stderr)
        return 0
    if argv[0] == "--within":
        opt = dict(zip(argv[::2], argv[1::2]))
        got = sys.stdin.read().splitlines()
        out, left = within(got, float(opt["--within"]), int(opt["--parts"]), Path(opt["--changed"]).read_text().split(),
                           os.environ["CORAL_PLAN_BASE"], opt.get("--not", ""), float(opt.get("--ready", 0)))
        print("\n".join(out))
        if left:
            print(f"{len(left)} tests of {sum(u[0] for u in left):.0f} recorded seconds are left to main's run of the full "
                  f"list: {' '.join(sorted(f'{Path(u[1]).stem}:{u[2]}' for u in left))}", file=sys.stderr)
        return 0
    if argv[0] == "--estimate" and argv[1].isdigit() and int(argv[1]) > 0:
        shards = plan(int(argv[1]), argv[2:])
        mean = sum(u[0] for s in shards for u in s) / len(shards)
        for k, s in enumerate(shards, 1):
            secs = sum(u[0] for u in s)
            print(f"shard {k}/{len(shards)}: {secs:.0f} s estimated ({secs / mean - 1:+.0%} of the mean), "
                  f"{len(s)} tests")
        return 0
    if argv[0] == "--record":
        suites = suites_of_lint_controls()
        table = record(argv[1:], suites)
        TABLE.write_text(HEADER + "".join(f"{s}\t{t}\t{w:.2f}\n" for (s, t), w in sorted(table.items())))
        print(f"control_shards.py: {len(table)} rows written to {TABLE.name}")
        return 0
    print(usage, file=sys.stderr)
    return 2


def suites_of_lint_controls() -> list[str]:
    """lint_controls.sh's SUITES array (the one list)."""
    src = (HERE / "lint_controls.sh").read_text()
    m = re.search(r"^SUITES=\((.*?)\)$", src, re.M | re.S)
    return m.group(1).split()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
