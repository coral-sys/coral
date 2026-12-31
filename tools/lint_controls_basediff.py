#!/usr/bin/env python3
"""Judge lint-tests' failures pre-merge by what the change adds: tools/bar.sh's lint-tests step.

  lint_controls_basediff.py --log LOG --repo ROOT --base-rev MB [--jobs N]

LOG is the output of tools/lint_controls.sh or of ci/py_suites.py (the test lane's Python suites) on the head (the checkout at ROOT). Many controls lint the whole tree and
expect only their planted finding, so a finding main already has fails them on every pull request that runs them.
For each suite that failed:

  * A suite that failed with no FAIL/ERROR block, or whose blocks are fewer than its FAILED counts, or that never
    printed its end line (a crash, an import error, a killed part) is judged; so is one where test_lint.py -j marked a
    test `... FAIL` with no block after it (a worker that died: no block and no FAILED line).
  * A failed test the change reaches (Reach) is run on the base like the rest and judged unless main fails it
    identically (an added or renamed test is not on the base, so it is always judged; a test main already fails the
    same way is main's even when the change edits it or its helpers). Reach: the change adds or renames it, edits its
    own function (its `def` lines in the head or the base: a moved test is edited), or edits something it uses. "Uses"
    is read from the source, by name: a changed helper, fixture, constant or import of its file or of a module it
    imports (from the repository, transitively) taints its name, a definition that names a tainted name is tainted in
    turn, and a test that names one, or whose class or a base class is tainted (a changed setUp, class attribute or
    class line), is reached. A changed statement no test can be told apart from (a module-level call, `if`, `*`
    import; not an `if __name__ == "__main__":` block, which an import never runs) reaches every test of that file; so
    does an edit to the suite runner that is not the test's own file, to
    a file in its traceback that it does not import, or a file that does not parse. Comments and blank lines outside
    a function are no edit. When its function cannot be found, the old rule holds: an edit to the suite or a test_*.py
    file of its traceback reaches it.
  * Every failed test is run again, only the failed ids, with the merge base's own suite on `git archive MB` of
    the repository (the base's tree and tools), made a repository at that commit (extract). The failure is main's only when the base run fails the same test (the
    same id and subtest) and every line of the head's failure message is also in the base's: the traceback's frames
    are dropped; the two roots and temp directories, bar log directories (<hex12>-<YYYYMMDDTHHMMSSZ>-<pid>), commit
    shas (7 to 40 hex digits), `:line:col` and standalone numbers are normalized; unittest's
    truncated diff lines (`[N chars]`, `First extra element N:` and the element after it) are skipped, and a line is
    compared in its ` : `-separated pieces (unittest's longMessage glue). A test that
    passes on the base, fails there for another reason, or whose base run printed nothing for it is judged.

Prints one NOTE per excused test, one line per judged one, and last a `lint_controls_basediff: cost ...` line with
the archive's and each base run's seconds (bar.sh copies it into its summary). Exit 0 when every failure is main's,
1 when one is judged, 2 on a usage error.
"""
from __future__ import annotations

import argparse
import ast
import collections
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lint_basediff  # noqa: E402

SUITE_START = re.compile(r"^(?:== lint-controls: python3 |::group::(?=[^ ,]+(?:, a part$| \(rc )))(?P<suite>[^\s,]+)")  # and as ci/py_suites.py says it; one that it stopped has no end and is no red
SUITE_END = re.compile(r"^(?:lint-controls|py-suites): rc (?P<rc>-?\d+) (?:after|in) \d+ s: python3 (?P<suite>\S+)")
EQ, DASH = "=" * 70, "-" * 70
HEADER = re.compile(r"^(?P<kind>FAIL|ERROR): (?P<method>\S+) \((?P<where>[^)]*)\)(?: (?P<sub>.+))?$")
# No end anchor: under test_lint.py -j another worker's stderr can be glued onto the end of this line.
FAILED = re.compile(r"^FAILED \((?P<counts>[^)]*)\)")
# test_lint.py -j: one line per test (or looped case) before its output, and a last line after every test.
LABEL = re.compile(r"^(?P<label>[A-Za-z_]\w*(?:\.\w+)?(?: \[case \d+\])?) \.\.\. (?P<st>ok|FAIL) \(\d+(?:\.\d+)? s\)$")
JOBS_END = re.compile(r"^Ran \d+ tests? in \S+ s with \d+ jobs: ")
FRAME = re.compile(r'^\s*File "(?P<path>[^"]+)", line \d+, in \S+')
CARET = re.compile(r"^\s*[\^~]+\s*$")
ELEMENT = re.compile(r"^First (?:extra|differing) element N:$")
# Run-specific text a failure message may quote (a bar log directory, a commit sha): placeholders before comparing, so
# the same failure on the head and the base reads the same. A bar log dir is <head12>-<UTC time>-<pid>; a sha is 7 to
# 40 hex digits with at least one digit, so a word like "defaced" stays. An all-digit short sha (about 2% of 8-digit
# ones) is a sha too, and so a long number reads <sha> on both sides. One in 2,550 shas of 8 digits has letters only:
# after "head " or "base ", as bar.sh prints them, a word needs no digit.
RUN_DIR = re.compile(r"\b[0-9a-f]{12}-\d{8}T\d{6}Z-\d+\b")
SHA = re.compile(r"\b(?:(?<=\bhead )|(?<=\bbase )|(?=[0-9a-f]*[0-9]))[0-9a-f]{7,40}\b")
# Environment the bar sets for the head's run only: the base is judged as main, with its own absolute rules.
HEAD_ONLY_ENV = ("CORAL_CONTROLS_BASE", "CORAL_PLAN_BASE", "BAR_TOOLS_FROM_MAIN_APPLIED")


@dataclass
class Block:
    """One unittest failure: its key (`Class.test` plus the subtest's parameters), the id to run it again by, its
    message lines and the files of its traceback frames."""
    key: str
    rerun: str
    body: list[str]
    frames: list[str] = field(default_factory=list)


@dataclass
class Suite:
    path: str
    rc: int | None = None  # None: no end line
    blocks: list[Block] = field(default_factory=list)
    failed_count: int = 0  # the sum of its `FAILED (failures=F, errors=E)` lines
    bare: list[str] = field(default_factory=list)  # -j labels marked FAIL whose output has no block (a dead worker)


def block_of(m: re.Match, body: list[str]) -> Block:
    method, parts = m["method"], m["where"].split(".")
    cls = parts[-2] if len(parts) >= 2 and parts[-1] == method else parts[-1]
    test = f"{cls}.{method}"
    # A class fixture's error names the fixture, not a test: run the class again.
    rerun = cls if method.startswith(("setUp", "tearDown")) else test
    frames = [f["path"] for f in map(FRAME.match, body) if f]
    return Block(f"{test} {m['sub']}" if m["sub"] else test, rerun, body, frames)


def parse(text: str, suite: str | None = None) -> list[Suite]:
    """The suites of a lint_controls.sh log, in order; with `suite`, the whole text is that one suite's output (a
    base run), ended."""
    suites: list[Suite] = []
    cur = Suite(suite, rc=0) if suite else None
    lines = text.splitlines()
    label: list = [None, 0]  # the last -j FAIL label of `cur` and its block count when printed

    def close_label() -> None:
        if label[0] is not None and cur is not None and len(cur.blocks) == label[1]:
            cur.bare.append(label[0])
        label[0] = None

    i = 0
    while i < len(lines):
        line = lines[i].rstrip("\n")
        m = LABEL.match(line)
        if m or JOBS_END.match(line):
            close_label()
            if m and m["st"] == "FAIL" and cur is not None:
                label[:] = [m["label"], len(cur.blocks)]
            i += 1
            continue
        if suite is None:
            m = SUITE_START.match(line)
            if m:
                close_label()
                if cur is not None:
                    suites.append(cur)  # a suite with no end line: judged
                cur = Suite(m["suite"])
                i += 1
                continue
            m = SUITE_END.match(line)
            if m and cur is not None:
                close_label()
                cur.rc = int(m["rc"])
                suites.append(cur)
                cur = None
                i += 1
                continue
        m = FAILED.match(line)
        if m and cur is not None:
            cur.failed_count += sum(int(n) for k, n in re.findall(r"(\w+)=(\d+)", m["counts"])
                                    if k in ("failures", "errors"))
        # The dashes end a block's header. unittest prints a description between them (a docstring's first line, or a
        # test's own multi-line description), which is part of its message: a block is a header, any lines up to the
        # dashes, then the body up to the next `=====` or dashes.
        if line == EQ and i + 1 < len(lines) and HEADER.match(lines[i + 1]):
            k = i + 2
            while k < len(lines) and lines[k] not in (EQ, DASH):
                k += 1
            if k < len(lines) and lines[k] == DASH:
                h, desc = HEADER.match(lines[i + 1]), lines[i + 2:k]
                j, body = k + 1, list(desc)
                while j < len(lines) and lines[j] not in (EQ, DASH):
                    body.append(lines[j])
                    j += 1
                if cur is not None:
                    cur.blocks.append(block_of(h, body))
                i = j
                continue
        i += 1
    close_label()
    if cur is not None:
        suites.append(cur)
    return suites


def message(body: list[str], roots: list[str], tmps: tuple[str, ...] = ()) -> collections.Counter:
    """The comparable lines of a failure: no traceback frames or their code lines, roots and what is in the temp
    directories `tmps` as placeholders (the roots first: the base's tree is in a temp directory itself), lint_basediff.normalize'd, unittest's truncated diff lines left out."""
    out: collections.Counter = collections.Counter()
    in_frame = skip_next = False
    for raw in body:
        if FRAME.match(raw):
            in_frame = True
            continue
        if in_frame and raw.startswith("    "):
            continue
        in_frame = False
        if not raw.strip() or raw.startswith("Traceback (most recent call last)") or CARET.match(raw):
            continue
        line = raw
        for r in roots:
            line = line.replace(r, "<root>")
        for t in tmps:
            line = tmp_names(line, t)
        line = lint_basediff.normalize(SHA.sub("<sha>", RUN_DIR.sub("<run>", line)))
        if skip_next:
            skip_next = False
            continue
        if ELEMENT.match(line):
            skip_next = True
            continue
        if "[N chars]" in line or line.startswith("Diff is N characters long"):
            continue
        # unittest's longMessage glues the custom message to the standard one's last line with " : ", and that line
        # depends on the order a set prints in (a hash seed per process): compare the pieces.
        for piece in line.split(" : "):
            if piece.strip():
                out[piece.strip()] += 1
    return out


def roots_of(*dirs: Path) -> list[str]:
    """Path prefixes to replace in a message, longest first (a resolved path and the path as given)."""
    out = set()
    for d in dirs:
        out.add(str(d))
        out.add(str(d.resolve()))
    return sorted(out, key=len, reverse=True)


def tmp_names(text: str, tmp: str) -> str:
    """`tmp/<name>` as <tmp>: a temp directory's own name is random per run."""
    return re.sub(re.escape(tmp.rstrip("/")) + r"/[^/\s'\"]+", "<tmp>", text)


def changed_paths(repo: Path, base: str) -> set[str] | None:
    p = subprocess.run(["git", "-C", str(repo), "diff", "--name-only", "--no-renames", base, "HEAD"],
                       capture_output=True, text=True)
    return set(p.stdout.split("\n")) - {""} if p.returncode == 0 else None


def rel(repo: Path, path: str) -> str | None:
    try:
        return str(Path(path).resolve().relative_to(repo.resolve()))
    except ValueError:
        return None


def extract(repo: Path, rev: str, into: Path) -> None:
    """REV's files in INTO, as a repository of its own at that commit: a suite that asks git what is tracked fails on bare files for want of a repository, and main's own red is laid on the change. The objects are
    REPO's, read alone; what a suite commits there stays there. HEAD and origin/main are REV."""
    lint_basediff.extract(repo, rev, into)
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}

    def git(at: Path, *args: str) -> str:
        p = subprocess.run(["git", "-C", str(at), *args], capture_output=True, text=True, env=env)
        if p.returncode != 0:
            raise RuntimeError(f"git {args[0]}: {p.stderr.strip()}")
        return p.stdout.strip()

    sha = git(repo, "rev-parse", "--verify", f"{rev}^{{commit}}")
    common = Path(git(repo, "rev-parse", "--path-format=absolute", "--git-common-dir"))
    git(into, "init", "-q")
    (into / ".git/objects/info/alternates").write_text(f"{common / 'objects'}\n")
    if (common / "shallow").is_file():  # else git looks for parents that the repository does not have
        shutil.copy(common / "shallow", into / ".git/shallow")
    for ref in ("HEAD", "refs/remotes/origin/main"):
        git(into, "update-ref", ref, sha)
    git(into, "read-tree", sha)


# --- Reach: which failed tests the change itself reaches (judged without a base run). See the module docstring.

FRAME_FN = re.compile(r'^\s*File "(?P<path>[^"]+)", line \d+, in (?P<fn>\S+)')
HUNK = re.compile(r"^@@ -(?P<a>\d+)(?:,(?P<b>\d+))? \+(?P<c>\d+)(?:,(?P<d>\d+))? @@")
# Methods unittest or Python call without the test naming them: a change to one reaches every test of its class.
IMPLICIT = frozenset({"setUp", "tearDown", "setUpClass", "tearDownClass", "__init__", "__init_subclass__", "__new__",
                      "run", "debug", "__call__", "__getattr__", "__getattribute__", "__post_init__"})
ALL = "*"  # a changed statement no test can be told apart from
DEFS = (ast.FunctionDef, ast.AsyncFunctionDef)


def start_of(node: ast.AST) -> int:
    """A statement's first line, its decorators included."""
    return min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])


def idents(nodes) -> set[str]:
    """Every name and attribute name the nodes mention (what a definition can use, by name)."""
    out: set[str] = set()
    for top in nodes:
        for n in ast.walk(top):
            if isinstance(n, ast.Name):
                out.add(n.id)
            elif isinstance(n, ast.Attribute):
                out.add(n.attr)
            elif isinstance(n, ast.alias):
                out.add((n.asname or n.name).split(".")[0])
    return out


def bound(st: ast.stmt) -> set[str] | None:
    """The names an assignment or import binds; None when it binds something else (an attribute, a `*` import)."""
    if isinstance(st, (ast.Import, ast.ImportFrom)):
        if any(a.name == "*" for a in st.names):
            return None
        return {(a.asname or a.name).split(".")[0] for a in st.names}
    targets = st.targets if isinstance(st, ast.Assign) else [st.target]
    out: set[str] = set()
    for t in targets:
        for n in ast.walk(t):
            if isinstance(n, (ast.Attribute, ast.Subscript)):
                return None
            if isinstance(n, ast.Name):
                out.add(n.id)
    return out


def is_doc(st: ast.stmt) -> bool:
    return isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) or isinstance(st, ast.Pass)


def taint_at(body: list[ast.stmt], line: int, cls: str | None = None) -> set[str]:
    """The names a change on `line` taints: a function's name (a method's, or its class's when unittest calls it
    implicitly), a class's when its class line, a class attribute or a decorator changed, the names an assignment or
    import binds; ALL for a statement no test can be told apart from; nothing outside every statement (a comment or
    blank line) and for a docstring."""
    for st in body:
        if not start_of(st) <= line <= st.end_lineno:
            continue
        if isinstance(st, DEFS):
            return {cls} if cls and st.name in IMPLICIT else {st.name}
        if isinstance(st, ast.ClassDef):
            if st.body and line >= start_of(st.body[0]):
                return taint_at(st.body, line, st.name)
            return {st.name}
        if is_doc(st):
            return set()
        if cls:
            return {cls}
        if isinstance(st, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Import, ast.ImportFrom)):
            names = bound(st)
            return names if names is not None else {ALL}
        if is_main_guard(st):  # runs only when the file is executed, never when a test imports it
            return set()
        return {ALL}
    return set()


def is_main_guard(st: ast.stmt) -> bool:
    """`if __name__ == "__main__":` with no `else`."""
    t = st.test if isinstance(st, ast.If) else None
    return (t is not None and not st.orelse and isinstance(t, ast.Compare) and len(t.ops) == 1
            and isinstance(t.ops[0], ast.Eq) and isinstance(t.left, ast.Name) and t.left.id == "__name__"
            and isinstance(t.comparators[0], ast.Constant) and t.comparators[0].value == "__main__")


def definitions(tree: ast.Module) -> list[tuple[str, set[str]]]:
    """Each definition of a module as (the name a change to it taints, what it names): functions, methods (IMPLICIT
    ones under their class's name), classes (their class line, decorators and attributes), assignments."""
    out: list[tuple[str, set[str]]] = []

    def walk(body, cls):
        for st in body:
            if isinstance(st, DEFS):
                out.append((cls if cls and st.name in IMPLICIT else st.name, idents([st])))
            elif isinstance(st, ast.ClassDef):
                out.append((st.name, idents(st.bases + st.keywords + st.decorator_list
                                            + [x for x in st.body if not isinstance(x, (ast.ClassDef, *DEFS))])))
                walk(st.body, st.name)
            elif isinstance(st, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and not cls:
                for name in bound(st) or ():
                    out.append((name, idents([st.value] if st.value is not None else [])))
    walk(tree.body, None)
    return out


class Reach:
    """Why the change reaches a failed test (`why`), read once per file: the diff base..HEAD of each Python file the
    test's file imports, as the names each change taints."""

    def __init__(self, repo: Path, base: str, changed: set[str]):
        self.repo, self.base, self.changed = repo, base, changed
        self._trees: dict[tuple[str, str], ast.Module | None | bool] = {}
        self._lines: dict[str, tuple[set[int], set[int]]] = {}
        self._taint: dict[str, set[str] | None] = {}
        self._files: dict[str, set[str]] = {}
        self._mods: dict[tuple[str, tuple[str, ...]], list[str]] = {}
        self._closure: dict[tuple[str, ...], dict[str, list[str]] | str] = {}
        self._cat: subprocess.Popen | None = None

    def exists(self, rev: str, path: str) -> bool:
        if rev not in self._files:
            p = subprocess.run(["git", "-C", str(self.repo), "ls-tree", "-r", "--name-only", rev], capture_output=True,
                               text=True)
            self._files[rev] = set(p.stdout.splitlines())
        return path in self._files[rev]

    def tree(self, rev: str, path: str) -> ast.Module | None | bool:
        """`path` at `rev` parsed; None when it does not exist there, False when it does not parse."""
        key = (rev, path)
        if key not in self._trees and not self.exists(rev, path):
            self._trees[key] = None
        if key not in self._trees:
            text = self.blob(rev, path)
            if text is None:
                self._trees[key] = None
            else:
                try:
                    self._trees[key] = ast.parse(text)
                except (SyntaxError, ValueError):
                    self._trees[key] = False
        return self._trees[key]

    def blob(self, rev: str, path: str) -> str | None:
        """`path`'s text at `rev` through one `git cat-file --batch` (a git process per file costs 0.1 s on a large
        repository); None when it is not there."""
        if self._cat is None:
            self._cat = subprocess.Popen(["git", "-C", str(self.repo), "cat-file", "--batch"], stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE)
        self._cat.stdin.write(f"{rev}:{path}\n".encode())
        self._cat.stdin.flush()
        head = self._cat.stdout.readline().decode().split()
        if len(head) != 3:
            return None
        data = self._cat.stdout.read(int(head[2]) + 1)[:-1]
        return data.decode("utf-8", errors="replace") if head[1] == "blob" else None

    def close(self) -> None:
        if self._cat is not None:
            self._cat.stdin.close()
            self._cat.wait()
            self._cat = None

    def lines(self, path: str) -> tuple[set[int], set[int]]:
        """(the head's added lines, the base's removed lines) of `path`."""
        if path not in self._lines:
            head, base = set(), set()
            if path in self.changed:
                p = subprocess.run(["git", "-C", str(self.repo), "diff", "-U0", "--no-renames", "--no-color",
                                    "--no-ext-diff", self.base, "HEAD", "--", path], capture_output=True, text=True)
                for m in map(HUNK.match, p.stdout.splitlines()):
                    if m:
                        a, b = int(m["a"]), int(m["b"] if m["b"] is not None else 1)
                        c, d = int(m["c"]), int(m["d"] if m["d"] is not None else 1)
                        base.update(range(a, a + b))
                        head.update(range(c, c + d))
            self._lines[path] = (head, base)
        return self._lines[path]

    def taint(self, path: str) -> set[str] | None:
        """The names the change to `path` taints (empty when it is unchanged); None when a side does not parse."""
        if path not in self._taint:
            out: set[str] | None = set()
            if path in self.changed:
                head_lines, base_lines = self.lines(path)
                for rev, lines in (("HEAD", head_lines), (self.base, base_lines)):
                    t = self.tree(rev, path)
                    if t is False:
                        out = None
                        break
                    for line in sorted(lines) if t is not None else ():
                        out |= taint_at(t.body, line)
            self._taint[path] = out
        return self._taint[path]

    def resolve(self, name: str, dirs: list[str]) -> list[str]:
        rel_name = name.replace(".", "/")
        out = []
        for d in dirs:
            for cand in (os.path.join(d, f"{rel_name}.py"), os.path.join(d, rel_name, "__init__.py")):
                cand = os.path.normpath(cand)
                if self.exists("HEAD", cand) or self.exists(self.base, cand):
                    out.append(cand)
                    break
            if out:
                break
        return out

    def modules(self, path: str, dirs: list[str]) -> list[str]:
        """`path` and every repository Python file it imports, transitively, on either side (a module resolves in its
        own directory first, then in `dirs`)."""
        key = (path, tuple(dirs))
        if key in self._mods:
            return self._mods[key]
        seen, todo = [], [path]
        while todo:
            f = todo.pop()
            if f in seen:
                continue
            seen.append(f)
            for rev in ("HEAD", self.base):
                t = self.tree(rev, f)
                if not t:
                    continue
                here = [os.path.dirname(f)] + dirs
                for n in ast.walk(t):
                    names = []
                    if isinstance(n, ast.Import):
                        names = [a.name for a in n.names]
                    elif isinstance(n, ast.ImportFrom):
                        base_dir = os.path.dirname(f)
                        for _ in range(max(n.level - 1, 0)):
                            base_dir = os.path.dirname(base_dir)
                        mod = n.module or ""
                        if n.level:
                            todo += self.resolve(mod, [base_dir]) if mod else []
                            todo += [r for a in n.names for r in self.resolve(f"{mod}.{a.name}".strip("."), [base_dir])]
                            continue
                        names = [mod] + [f"{mod}.{a.name}" for a in n.names]
                    for name in names:
                        todo += self.resolve(name, here)
        self._mods[key] = seen
        return seen

    def locate(self, suite: str, cls: str, method: str | None, frames: list[tuple[str, str]]) -> str | None:
        """The file defining class `cls` with `method` (any class `cls` when None) in the head: the traceback's frame
        in `method` first, else the suite, the traceback's files or the Python files of their directories; None when
        not found or not one."""
        def defines(path: str) -> bool:
            t = self.tree("HEAD", path)
            return bool(t) and any(isinstance(c, ast.ClassDef) and c.name == cls and (
                method is None or any(isinstance(x, DEFS) and x.name == method for x in c.body)) for c in t.body)

        for path, fn in frames:
            if method and fn == method and path.endswith(".py") and defines(path):
                return path
        cands = list(dict.fromkeys([suite] + [p for p, _ in frames if p.endswith(".py")]))
        found = [p for p in cands if defines(p)]
        if not found:
            self.exists("HEAD", suite)
            dirs = set(os.path.dirname(p) for p in cands)
            found = [p for p in sorted(self._files["HEAD"]) if p.endswith(".py") and os.path.dirname(p) in dirs
                     and p not in cands and defines(p)]
        return found[0] if len(found) == 1 else None

    def closure(self, mods: tuple[str, ...]) -> dict[str, list[str]] | str:
        """Each name the change taints over `mods` (a file and what it imports) and the files whose change taints
        it: the names the changes themselves taint, then every definition that names a tainted name, to a fixpoint.
        A string (why every test is judged) for a file that does not parse or a statement no test can be told apart
        from."""
        if mods in self._closure:
            return self._closure[mods]
        tainted: dict[str, list[str]] | str = {}
        for m in mods:
            t = self.taint(m)
            if t is None:
                tainted = f"failed and {m}, which its file imports, does not parse on one side"
                break
            if ALL in t:
                tainted = f"failed and the change edits a statement of {m} no test can be told apart from"
                break
            for name in t:
                tainted.setdefault(name, []).append(m)
        if isinstance(tainted, dict) and tainted:
            defs = [d for m in mods for t in [self.tree("HEAD", m)] if t for d in definitions(t)]
            grew = True
            while grew:
                grew = False
                for name, uses in defs:
                    if name not in tainted and uses & set(tainted):
                        tainted[name] = sorted({f for u in uses & set(tainted) for f in tainted[u]})
                        grew = True
        self._closure[mods] = tainted
        return tainted

    def why(self, suite: str, b: Block) -> str | None:
        """Why the change reaches the failed test `b` of `suite` (judged without a base run), or None (run it on the
        base)."""
        test = b.key.split(" ", 1)[0]
        cls, _, method = test.partition(".")
        frames = [(r, m["fn"]) for m in map(FRAME_FN.match, b.body) if m
                  for r in [rel(self.repo, m["path"])] if r]
        fixture = method.startswith(("setUp", "tearDown")) or not method
        path = self.locate(suite, cls, None if fixture else method, frames)
        if path is None:
            own = {suite} | {p for p, _ in frames if Path(p).name.startswith("test_")}
            if own & self.changed:
                return (f"failed, its test function was not found, and the change edits its file "
                        f"({', '.join(sorted(own & self.changed))})")
            return None
        if suite != path and suite in self.changed:
            return f"failed and the change edits its suite runner {suite}"
        dirs = list(dict.fromkeys([os.path.dirname(suite)] + [os.path.dirname(p) for p, _ in frames]))
        mods = self.modules(path, dirs)
        stray = sorted({p for p, _ in frames if p in self.changed and p not in mods})
        if stray:
            return f"failed and the change edits {', '.join(stray)}, a file of its traceback it does not import"
        head = self.tree("HEAD", path)
        if not fixture:
            base = self.tree(self.base, path)
            if base is False or head is False:
                return f"failed and {path} does not parse on {'the base' if base is False else 'the head'}"

            def fn_range(t):
                for c in t.body if t else ():
                    if isinstance(c, ast.ClassDef) and c.name == cls:
                        for x in c.body:
                            if isinstance(x, DEFS) and x.name == method:
                                return start_of(x), x.end_lineno, x
                return None
            h, bs = fn_range(head), fn_range(base)
            if bs is None:
                return f"is new or renamed in this change ({path})"
            added, removed = self.lines(path)
            if any(h[0] <= n <= h[1] for n in added) or any(bs[0] <= n <= bs[1] for n in removed):
                return f"failed and the change edits its test function {cls}.{method} ({path})"
        tainted = self.closure(tuple(mods))
        if isinstance(tainted, str):
            return tainted
        if not tainted:
            return None
        uses: set[str] = {cls}
        for c in head.body if head else ():
            if isinstance(c, ast.ClassDef) and c.name == cls and not fixture:
                uses |= idents([x for x in c.body if isinstance(x, DEFS) and x.name == method])
        hit = sorted(uses & set(tainted))
        if hit:
            shown = "; ".join(f"{n} in {', '.join(tainted[n])}" for n in hit[:4])
            return f"failed and uses what the change edits ({shown})"
        return None


def judge(log: str, repo: Path, base_rev: str, jobs: int, out=print) -> tuple[bool, list[str]]:
    """(every failure is main's, the cost items)."""
    suites = [s for s in parse(log) if s.rc != 0]
    if not suites:
        out("lint_controls_basediff: no failed suite found in the log; nothing to excuse")
        return False, []
    ok, costs = True, []
    changed = changed_paths(repo, base_rev) if base_rev else None
    reach = Reach(repo, base_rev, changed) if changed is not None else None
    todo: dict[str, list[Block]] = {}
    reached: dict[int, str | None] = {}  # id(block): why the change reaches its test (None: it does not)
    for s in suites:
        if s.rc is None:
            ok = False
            out(f"lint_controls_basediff: {s.path} never printed its end line (killed or crashed): judged")
            continue
        if not s.blocks or len(s.blocks) < s.failed_count:
            ok = False
            out(f"lint_controls_basediff: {s.path} failed (rc {s.rc}) with {len(s.blocks)} FAIL/ERROR block(s) for "
                f"{s.failed_count} counted failure(s): judged")
            continue
        if s.bare:
            ok = False
            out(f"lint_controls_basediff: {s.path} printed {len(s.bare)} failed test(s) with no FAIL/ERROR block "
                f"({', '.join(s.bare[:5])}): judged")
            continue
        for b in s.blocks:
            try:
                why = reach.why(s.path, b) if reach is not None else None
            except (OSError, ValueError, RecursionError) as err:  # never excuse a test whose reach was not read
                why = f"failed and what it reaches could not be read ({err})"
            if changed is None:
                ok = False
                out(f"lint_controls_basediff: {s.path}::{b.key}: no merge base to compare with: judged")
            else:  # a test the change reaches runs on the base too: main failing it identically makes it main's
                reached[id(b)] = why
                todo.setdefault(s.path, []).append(b)
    if reach is not None:
        reach.close()
    if not todo:
        return ok, costs
    work = Path(tempfile.mkdtemp(prefix="lint-controls-basediff-"))
    try:
        t0 = time.monotonic()
        tree = work / "repo"
        tree.mkdir()
        try:
            extract(repo, base_rev, tree)
        except (RuntimeError, OSError) as err:
            for path, blocks in todo.items():
                for b in blocks:
                    out(f"lint_controls_basediff: {path}::{b.key}: could not extract the merge base ({err}): judged")
            return False, costs
        costs.append(f"archive {time.monotonic() - t0:.0f} s")
        tmp = work / "tmp"
        tmp.mkdir()
        env = {k: v for k, v in os.environ.items() if k not in HEAD_ONLY_ENV}
        env["TMPDIR"] = str(tmp)
        head_tmp = tempfile.gettempdir()
        for path, blocks in todo.items():
            if not (tree / path).is_file():
                for b in blocks:
                    ok = False
                    out(f"lint_controls_basediff: {path}::{b.key}: the suite is not on the merge base: judged")
                continue
            ids = list(dict.fromkeys(b.rerun for b in blocks))
            argv = [sys.executable, path] + (["-j", str(jobs)] if Path(path).name == "test_lint.py" else []) + ids
            t0 = time.monotonic()
            p = subprocess.run(argv, cwd=tree, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               errors="replace")
            costs.append(f"{Path(path).name} {time.monotonic() - t0:.0f} s ({len(ids)} id(s), rc {p.returncode})")
            base = {}
            for b in (parse(tmp_names(p.stdout, str(tmp)), suite=path)[0].blocks):
                base.setdefault(b.key, []).append(b)
            for b in blocks:
                head_msg = message(b.body, roots_of(repo), (head_tmp,))
                found = base.get(b.key)
                why = reached.get(id(b))
                if not found:
                    ok = False
                    out(f"lint_controls_basediff: {path}::{b.key} {why + ': judged; it ' if why else ''}fails here and "
                        f"not on the merge base (its run there printed no failure for it, rc {p.returncode}): judged")
                    continue
                base_msg = message(found[0].body, roots_of(tree), (head_tmp,))  # a message may name a path under either
                new = head_msg - base_msg
                if new:
                    ok = False
                    shown = "; ".join(sorted(new)[:5])
                    out(f"lint_controls_basediff: {path}::{b.key} {why + ': judged; it ' if why else ''}fails on the "
                        f"merge base too, but for another reason ({sum(new.values())} message line(s) not in the "
                        f"base's: {shown}): judged")
                elif why:
                    out(f"NOTE: {path}::{b.key} {why}, but fails identically on the merge base {base_rev[:12]}: "
                        "main's, not judged here")
                else:
                    out(f"NOTE: {path}::{b.key} fails identically on the merge base {base_rev[:12]}: main's, not "
                        "judged here")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return ok, costs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--log", required=True, type=Path)
    ap.add_argument("--repo", required=True, type=Path, help="the head's repository root (lint_controls.sh's cwd)")
    ap.add_argument("--base-rev", default="", help="the merge base (empty: none, every failure is judged)")
    ap.add_argument("--jobs", type=int, default=4, help="test_lint.py's -j on the base (lint_controls.sh's default)")
    a = ap.parse_args(argv)
    log = a.log.read_text(encoding="utf-8", errors="replace")
    ok, costs = judge(log, a.repo, a.base_rev, a.jobs)
    print(f"lint_controls_basediff: cost {', '.join(costs) if costs else 'no base run'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
