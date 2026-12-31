#!/usr/bin/env python3
"""Negative controls for coral's layering and source gates (tools/lint.sh: cargo-strata with strata.toml and the
layer files it includes from config/layers/, verus-lint ast with verus-lint.toml and the rule files in config/lint-rules/).

Each test copies the real coral tree, plants exactly one violation, and checks that the gate rejects it for the
intended reason: the expected rule instance (verus-lint) and no other instance of its rule kind (lint_harness.siblings:
a control runs only that kind, the instances that differ from it in config alone), or the expected layer pair
(cargo-strata) and nothing else. The unchanged copy must pass every rule (class Clean). The rules' generic behavior
is tested in the tools' own repositories; these controls test that Coral's configuration wires each rule to the
right files.

Layout: this file is the runner and holds no test. Each control class is in its own file, lint_tests/test_<name>.py,
found by glob (no list to edit): a new lint's controls are a new file there. lint_tests/lint_harness.py holds the
shared harness (the tools, the pristine copy, `Tree`, `Base`) and the helpers more than one control file uses; a
control file imports nothing from another one. layout_problems() in the harness enforces this on every run. A test's
id stays `Class.test_name`, whatever file holds it.

Run: python3 coral/tools/test_lint.py [-j N] [--list] [--lint-free [--promote F]] [Class[.test_name] ...] (needs cargo;
tools/lint.sh installs the pinned tools on first use; STRATA=<cargo-strata> and VERUS_LINT_AST=<verus-lint-ast>
override them; --lint-free keeps only the tests that start no lint tool, see lint_free(), and installs none; with
--promote CHANGED_FILE also the tests promoted() names for those paths, with their tools)
     python3 coral/tools/test_lint.py --anchors   the workspace files these controls are anchored on (see anchors();
     tools/bar.sh runs this suite before merge only when a change touches one)
     python3 coral/tools/test_lint.py --lint-sh-gates BASE   the lint.sh gates an edit since BASE changes
     (`gates<TAB>NAME ...`, or `all<TAB>reason` when it cannot tell; see lint_sh_change(); tools/bar.sh reads it)

Speed: each run makes one read-only pristine copy of the coral tree as hard links into a persistent store that
holds the last run's copy (lint_harness.frozen_copy: only files changed since then are copied again, and the
Cargo.lock refresh runs offline and is cached by the manifests' hash); each test gets a hardlink copy of it
(`cp -al`), and Tree's writers replace a file instead of writing through the link, so a write that bypasses them
fails loudly instead of changing other tests' trees. Tests run in parallel, up to `-j` worker processes (run_tasks(): a test whose process dies fails by name, one over 60 s is
cut; run_all(): a cut test is asked once more, alone, after the others) (default:
visible_cpus(), the cores the run may use: its affinity capped by the cgroup CPU quota). Every verus-lint-ast run shares
one content-keyed cache (lint_harness.parse_cache(): lint.sh's persistent one, so a run starts warm from earlier runs),
which the runner tops up once with the whole thread budget before it forks (lint_harness.warm_cache()), so no worker
parses the unchanged tree itself.
A control's verus-lint run covers only the part of the tree its plant can reach (lint_harness.Tree.part: the planted
crates, and for a rule that reads the workspace the crates they depend on), because loading the whole tree costs more than
the rules do. Class Clean runs every rule on the whole tree.
"""

from __future__ import annotations

import bisect
import collections
import contextlib
import faulthandler
import functools
import importlib.util
import inspect
import io
import multiprocessing
import multiprocessing.connection
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import tokenize
import traceback
import types
import typing
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parent
sys.path.insert(0, str(HERE / "lint_tests"))
import lint_harness  # noqa: E402  (the shared harness: lint_tests/lint_harness.py)
sys.path.insert(1, str(WS.parent / "ci"))
import named_paths  # noqa: E402  (ci/named_paths.py: the tests that name a path that is gone)


def sources() -> list[Path]:
    """This suite's source files: this runner, the harness and every control file."""
    return [Path(__file__).resolve(), *lint_harness.suite_files()]


_CASES: dict[str, type] = {}


def cases() -> dict[str, type]:
    """Every control class by name, imported from lint_tests/test_*.py (each under its own module name), after the
    layout check. Exits 2 on a layout problem."""
    if not _CASES:
        runner = Path(__file__).resolve()
        files = [runner, *sorted(lint_harness.LINT_TESTS.glob("*.py"))]
        problems = _plan_cached("layout", b"".join(str(f).encode() + b"\0" + f.read_bytes() + b"\0" for f in files),
                                lambda: lint_harness.layout_problems(runner))
        if problems:
            sys.exit("test_lint: the suite's layout is broken:\n  " + "\n  ".join(problems))
        for path in lint_harness.control_files():
            name = f"coral_lint_{path.stem}"
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
            for v in vars(mod).values():
                if isinstance(v, type) and issubclass(v, unittest.TestCase) and v.__module__ == name:
                    _CASES[v.__name__] = v
    return _CASES


def case_module() -> types.ModuleType:
    """One namespace holding every control class, for unittest's loader (names resolve as `Class[.test_name]`)."""
    m = types.ModuleType("coral_lint_controls")
    for n, c in cases().items():
        setattr(m, n, c)
    return m


def load_tests(loader: unittest.TestLoader, tests, pattern) -> unittest.TestSuite:
    """unittest's load protocol, for a loader given this module (tools/control_shards.py lists the ids so): its
    tests are the control classes'."""
    return loader.loadTestsFromModule(case_module())


def case_id(t: unittest.TestCase) -> str:
    return f"{type(t).__name__}.{t._testMethodName}"


SAID: typing.TextIO | None = None  # in a worker: where a failure is written at once (Worker.said)


class Said(unittest.TextTestResult):
    """unittest prints a test's failures when the test has ended. This says each at once too, so that one which failed
    and was stopped by the clock after it counts as failed (run_tasks())."""

    def _say(self, test, err) -> None:
        if SAID is not None:
            SAID.write(f"failed before it was stopped: {test}\n{''.join(traceback.format_exception(*err))}")
            SAID.flush()

    def addError(self, test, err):
        self._say(test, err)
        super().addError(test, err)

    def addFailure(self, test, err):
        self._say(test, err)
        super().addFailure(test, err)

    def addSubTest(self, test, subtest, err):
        if err is not None:
            self._say(subtest, err)
        super().addSubTest(test, subtest, err)


def _run_one(task: tuple[str, int]) -> tuple[str, int, bool, str, float, int]:
    """Run case `shard` of one test in this (forked) process; return the task, success, captured output, seconds
    and the test's case count."""
    name, shard = task
    lint_harness.CASE_SHARD, lint_harness.CASE_COUNT = shard, 0
    buf = io.StringIO()
    start = time.monotonic()
    with contextlib.redirect_stdout(buf):
        try:
            suite = unittest.defaultTestLoader.loadTestsFromName(name, case_module())
            ok = unittest.TextTestRunner(stream=buf, verbosity=0, resultclass=Said).run(suite).wasSuccessful()
        except (Exception, SystemExit):  # noqa: BLE001 - reported as this test's failure
            traceback.print_exc(file=buf)
            ok = False
    return name, shard, ok, buf.getvalue(), time.monotonic() - start, lint_harness.CASE_COUNT


TEST_LIMIT_S = 60  # one case of a test; a class whose tests build crates sets its own `limit_s`
STACK_S = 30  # for a worker to say its stack; only one that the kernel holds, or that somebody stopped, takes so long


class Worker:
    """One forked process that runs one task at a time for run_tasks(). In a process group of its own, so that stopping it
    stops the lint tools and builds its test started. It has a temp directory of its own, which the runner removes: a
    worker always ends by SIGKILL, so nothing it registered with atexit (its Tree.shared()) runs."""

    def __init__(self, run) -> None:
        self.trace = tempfile.TemporaryFile("w+")
        self.said = tempfile.TemporaryFile("w+")  # what its test failed with so far
        self.tmp = tempfile.mkdtemp(prefix="coral-worker-")
        self.conn, theirs = multiprocessing.Pipe()
        self.proc = multiprocessing.get_context("fork").Process(target=self._serve, args=(run, theirs, os.getpid()))
        self.proc.start()
        theirs.close()
        self.task, self.since, self.limit = None, 0.0, 0.0

    def _serve(self, run, conn, runner: int) -> None:
        os.setpgid(0, 0)
        tempfile.tempdir = os.environ["TMPDIR"] = self.tmp
        global SAID
        SAID = self.said
        faulthandler.register(signal.SIGUSR1, file=self.trace, all_threads=True)
        with contextlib.suppress(EOFError, KeyboardInterrupt):
            while os.getppid() == runner:  # a killed runner leaves no worker behind
                if conn.poll(5):
                    task = conn.recv()
                    self.said.seek(0)
                    self.said.truncate()
                    conn.send(run(task))

    def give(self, task, limit: float) -> None:
        self.task, self.since, self.limit = task, time.monotonic(), limit
        self.conn.send(task)

    def _to_say(self) -> bool:
        """Whether the worker has still to write its stack, or is at it: nothing is written, or one of its threads has the signal
        before it (pending) or in hand (blocked while the handler runs), as the kernel says. (No fixed time is given for it:
        a runner whose CPU quota is used up lets the worker run late, and a hung test would be named without its stack.)"""
        if not os.fstat(self.trace.fileno()).st_size:
            return True
        for f in Path(f"/proc/{self.proc.pid}/task").glob("*/status"):
            with contextlib.suppress(OSError):  # the thread ended
                if any(int(m, 16) >> (signal.SIGUSR1 - 1) & 1 for m in re.findall(r"^(?:SigPnd|ShdPnd|SigBlk):\s*(\w+)$", f.read_text(), re.M)):
                    return True
        return False

    def stop(self) -> tuple[str, str]:
        """Kill the worker and everything it started; the Python stack it was at, and what its test had failed with."""
        if self.proc.is_alive():
            with contextlib.suppress(ProcessLookupError):
                os.kill(self.proc.pid, signal.SIGUSR1)
            end = time.monotonic() + STACK_S
            while self._to_say() and self.proc.is_alive() and time.monotonic() < end:
                self.proc.join(0.01)
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self.proc.pid, signal.SIGKILL)
        self.proc.join()
        shutil.rmtree(self.tmp, ignore_errors=True)
        self.conn.close()
        with self.trace, self.said:
            self.trace.seek(0)
            self.said.seek(0)
            return self.trace.read(), self.said.read()


def run_tasks(run, tasks, jobs: int, limit_of):
    """Yield run(task) for each of `tasks` ((name, shard); the caller may append more while it reads), `jobs` at a time.
    One whose process ends without an answer is a failure of that name. One over limit_of(task) seconds is stopped: `ok` is
    None (cut: no verdict), or False if it had failed by then. Both come with the stack, and a new worker takes the next one. (A multiprocessing.Pool waits for ever for a task whose worker
    died, and bounds no test.)"""
    workers: list[Worker] = []

    def lost(w: Worker, why: str, ok: bool | None):
        name, shard = w.task
        secs = time.monotonic() - w.since
        workers.remove(w)
        stack, said = w.stop()
        return name, shard, False if said else ok, f"{why}\n{stack}{said}", secs, 0

    try:
        while tasks or any(w.task for w in workers):
            for w in workers:
                if w.task is None and tasks:
                    t = tasks.popleft()
                    w.give(t, limit_of(t))
            while tasks and len(workers) < jobs:
                workers.append(Worker(run))
                t = tasks.popleft()
                workers[-1].give(t, limit_of(t))
            busy = {w.conn: w for w in workers if w.task}
            left = min(w.since + w.limit for w in busy.values()) - time.monotonic()
            for c in multiprocessing.connection.wait(list(busy), max(0.0, left)):
                w = busy.pop(c)
                try:
                    got = c.recv()
                except (EOFError, ConnectionResetError):
                    w.proc.join()
                    yield lost(w, f"the test's process ended without a result (exit code {w.proc.exitcode})", False)
                    continue
                w.task = None
                yield got
            now = time.monotonic()
            for w in busy.values():
                if now >= w.since + w.limit:
                    yield lost(w, f"stopped after {w.limit:.0f} s, the limit of one test; its stack:", None)
    finally:
        for w in workers:
            w.stop()


AGAIN = "again"  # run_all()'s `ok` of a cut test that is asked once more


def run_all(run, ids: list[str], jobs: int, limit_of, alone=lambda: None, last: bool = False):
    """Yield (label, ok, output, seconds) for each case of the tests `ids`, `jobs` at a time. A cut one (ok None) says nothing of the tree:
    a busy host cuts a sound test. So it is asked once more, alone, when all others have ended, and the second answer counts; `alone` is
    called before that. A second None is final: cut twice. A test that failed is never asked again. With `last` the first None is final."""
    cut: set[tuple[str, int]] = set()
    tasks = collections.deque((name, 0) for name in ids)
    for second in (False, True):
        again: list[tuple[str, int]] = []
        for name, shard, ok, out, secs, count in run_tasks(run, tasks, 1 if second else jobs, limit_of):
            if shard == 0:  # case 0 ran first and counted the cases; run the rest
                tasks.extend((name, k) for k in range(1, count))
            if ok is None and not last and (name, shard) not in cut:
                cut.add((name, shard))
                (tasks if second else again).append((name, shard))
                out += "\ncut, no verdict: it is asked once more, alone, after the others"
                yield f"{name} [case {shard}]" if shard else name, AGAIN, out, secs
                continue
            yield f"{name} [case {shard}]" if count > 1 or shard else name, ok, out, secs
        if not again:
            return
        tasks.extend(again)
        alone()


def verdict(ran: int, secs: float, jobs: int, failed: list[str], cut: list[str]) -> str:
    """The suite's last line: `failed:` names the tests that failed, `cut:` those that the clock stopped twice."""
    said = [f"{what}: {', '.join(sorted(names))}" for what, names in (("failed", failed), ("cut", cut)) if names]
    return f"Ran {ran} tests in {secs:.1f} s with {jobs} jobs: " + (f"FAILED {len(failed) + len(cut)}: {'; '.join(said)}" if said else "OK")


def limit_of(task: tuple[str, int]) -> float:
    return getattr(cases().get(task[0].split(".")[0]), "limit_s", TEST_LIMIT_S)


def anchors(ws: Path = WS) -> list[str]:
    """The workspace files these controls are anchored on, read from this file's own source, for tools/bar.sh: the
    pre-merge bar runs this suite only when a change touches one of them (or the lint configuration and tools, which
    bar.sh lists). Workspace-relative; a trailing "/" means every file under that directory. See anchor_sites()."""
    return sorted(anchor_sites(ws))


def anchor_sites(ws: Path = WS) -> dict[str, list[tuple[str, int]]]:
    """Each anchor (see anchors()) with the sites (source file, line) of the literals or chains it was read from.

    Read from every path-like string literal (an f-string up to its first placeholder) and every `WS / "a" / "b"`
    chain. A file literal is an anchor unless every use of it is the first argument of `.append(` or `.write(` (a
    control that adds text works whatever the file holds); a crate directory (one with a Cargo.toml), or a path
    inside a crate that does not exist (a file a control plants), anchors the crate's Cargo.toml (the controls edit
    its dependencies); any other existing directory, and every `WS / ...` chain (a tree a test copies whole), is the
    whole subtree. Every source file of the suite (sources()) is read as one: a literal is add-only when all its
    uses in all of them are. A path a control finds instead of naming it (lint_harness.crate_path, module_of, ...) counts
    as a literal of the path found (found_sites())."""
    texts = [(str(f), f.read_text(encoding="utf-8")) for f in sources()]
    found = found_sites() if ws == WS else []
    lit_re = re.compile(r"""["']([A-Za-z0-9_.{}-]+/[A-Za-z0-9_./*{}-]*)["']""")
    adds: dict[str, bool] = {}  # literal -> every use is `.append("lit"` or `.write("lit"`
    at: dict[str, list[tuple[str, int]]] = {}
    for f, src in texts:
        for m in lit_re.finditer(src):
            add = re.search(r"\.(append|write)\(\s*f?$", src[max(0, m.start() - 40):m.start()]) is not None
            adds[m.group(1)] = adds.get(m.group(1), True) and add
            at.setdefault(m.group(1), []).append((f, src.count("\n", 0, m.start()) + 1))
    for raw, site, add in found:
        if not raw.startswith(lint_harness.GONE):
            adds[raw] = adds.get(raw, True) and bool(add)
            at.setdefault(raw, []).append(site)
    out: dict[str, list[tuple[str, int]]] = {}
    for raw, add_only in adds.items():
        rel = re.split(r"[{*]", raw, maxsplit=1)[0].rstrip("/")
        if "/" not in rel or rel.startswith((".", "/")) and not rel.startswith(".verus-mutants"):
            continue
        p = ws / rel
        key = None
        if p.is_file():
            if not add_only:
                key = rel
        elif (p / "Cargo.toml").is_file():
            key = f"{rel}/Cargo.toml"
        elif p.is_dir():
            if rel == raw.rstrip("/"):  # a glob or f-string prefix ("std/backends/*") is a pattern, not a tree
                key = rel + "/"
        else:  # a file a control plants: the crate that would hold it
            for d in p.parents:
                if d == ws or ws not in d.parents:
                    break
                if (d / "Cargo.toml").is_file():
                    key = f"{d.relative_to(ws).as_posix()}/Cargo.toml"
                    break
        if key is not None:
            out.setdefault(key, []).extend(at[raw])
    for f, src in texts:
        for m in re.finditer(r'\bWS((?:\s*/\s*"[^"]+")+)', src):
            rel = "/".join(re.findall(r'"([^"]+)"', m.group(1)))
            p = ws / rel
            if p.exists():
                out.setdefault(rel + "/" if p.is_dir() else rel, []).append((f, src.count("\n", 0, m.start()) + 1))
    return out


def found_sites() -> list[tuple[str, tuple[str, int], str]]:
    """What each finder call in the suite finds in this tree: (the path, or a text starting with lint_harness.GONE; its
    site; "append" or "write" when the call is the first argument of that method, else ""). A finder is a function of the harness whose
    result plan() must know (FINDERS); a call with an argument that is not a constant is left out, as an f-string's rest is."""
    import ast
    out = []
    for f in sources():
        tree = ast.parse(f.read_text(encoding="utf-8"))
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
        added = {id(n.args[0]): n.func.attr for n in calls
                 if isinstance(n.func, ast.Attribute) and n.func.attr in ("append", "write") and n.args}
        for n in calls:
            if isinstance(n.func, ast.Name) and n.func.id in FINDERS and not n.keywords and all(
                    isinstance(a, ast.Constant) for a in n.args):
                out.append((getattr(lint_harness, n.func.id)(*(a.value for a in n.args)), (str(f), n.lineno), added.get(id(n), "")))
    return out


def crate_file_sites() -> list[tuple[str, tuple[str, int]]]:
    """(a file or folder of a crate, the site) of each `crate_path(CRATE, FILE)` in the control files whose answer a control reads, not one that it only adds text to. An argument that is a name can be each text of what binds it where the
    call stands: the loop, the comprehension or the assignment around it, or the module's or the class's own. (`for crate, name in (("coral-plan-schema", "LaunchWire"), ..)`: no choice saw the file, and main was red by a test of 0.03 s.)"""
    import ast
    crates, out = lint_harness.crates_by_name(), []
    texts = lambda n: [c.value for c in ast.walk(n) if isinstance(c, ast.Constant) and isinstance(c.value, str)]  # noqa: E731
    for f in lint_harness.control_files():
        tree = ast.parse(f.read_text(encoding="utf-8"))
        above = {id(c): n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
        bound: dict[str, list[tuple[ast.AST, ast.AST]]] = {}  # name -> (the scope that binds it, what it is bound to)
        for n in ast.walk(tree):
            to = [(t, n.value) for t in n.targets] if isinstance(n, ast.Assign) else [(n.target, n.iter)] if isinstance(n, (ast.For, ast.comprehension)) else []
            up = n
            while to and not isinstance(up, (ast.FunctionDef, ast.ClassDef, ast.Module)):
                up = above[id(up)]
            for t, value in to:
                for x in (x for x in ast.walk(t) if isinstance(x, ast.Name)):
                    bound.setdefault(x.id, []).append((up, value))

        def can_be(arg: ast.expr, call: ast.AST, deep: int = 2, bound=bound, above=above) -> list[str]:
            if isinstance(arg, ast.Constant):
                return [arg.value] if isinstance(arg.value, str) else []
            name = arg.id if isinstance(arg, ast.Name) else arg.attr if isinstance(arg, ast.Attribute) and ast.unparse(arg.value) == "self" else ""
            around, up = [], call
            while up is not None:
                around.append(up)
                up = above.get(id(up))
            for scope in around:
                if values := [v for at, v in bound.get(name, ()) if at is scope]:
                    more = [x for v in values for n in ast.walk(v) if deep and isinstance(n, ast.Name) and n.id != name for x in can_be(n, scope, deep - 1)]
                    return [*(x for v in values for x in texts(v)), *more]
            return []

        added = {id(n.args[0]) for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("append", "write", "new_module") and n.args}
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "crate_path" and len(n.args) == 2 and id(n) not in added:
                out += [(f"{crates[c]}/{file}", (str(f), n.lineno)) for c in dict.fromkeys(can_be(n.args[0], n)) if c in crates for file in dict.fromkeys(can_be(n.args[1], n))]
    return out


def readers_of_crate_files(paths: list[str], root: Path = WS.parent) -> set[str]:
    """The tests here that read one of `paths` (repo-relative, edited or gone) as a file of a crate that they name (crate_file_sites), or a folder of a crate with it. Of a site only the tests of the file that has it."""
    wsp = WS.relative_to(root).as_posix() + "/"
    mine = [p[len(wsp):] for p in paths if p.startswith(wsp)]
    at = {site for path, site in crate_file_sites() if any(p == path or p.startswith(f"{path}/") for p in mine)} if mine else set()
    if not at:
        return set()
    src = _Source()
    return {t for site in at for t in (src.tests_for_lines({site}) or set()) & src.tests_in_file(site[0])}


def lost_sites(found: list[tuple[str, tuple[str, int], str]] | None = None) -> list[tuple[str, int]]:
    """The sites whose finder finds nothing in this tree: the crate, file or row they plant in was renamed or deleted.
    `found`: found_sites()'s answer, for a caller that has it (it parses the whole suite)."""
    return [site for path, site, _ in (found_sites() if found is None else found) if path.startswith(lint_harness.GONE)]


def crate_name_sites(paths: list[str], root: Path = WS.parent) -> set[tuple[str, int]]:
    """The sites in the control files that say the name of a crate which `paths` (repo-relative) took from the tree: a crate's manifest gave it another one, or is gone. A name put together from pieces counts by what stands around them:
    f"coral-plan-{part}" can be each coral-plan-*. No search for the old name finds that, crate_path answers it with GONE only once the control runs, and main was the first to run it (`PlanVerifierLayer`, after three crates of plan/ got the
    names of their folders)."""
    import ast
    base = os.environ.get(PLAN_BASE_ENV, "") or "HEAD"
    named = lambda text: next(iter(re.findall(r'(?m)^name\s*=\s*"([^"]+)"', text)), None)
    was = {named(p.stdout) for f in paths if f.startswith("coral/") and f.endswith("/Cargo.toml")
           if (p := subprocess.run(["git", "-C", str(root), "show", f"{base}:{f}"], capture_output=True, text=True)).returncode == 0}
    gone = was - {None} - set(lint_harness.crates_by_name())
    out: set[tuple[str, int]] = set()
    for f in lint_harness.control_files() if gone else ():
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(n, ast.Constant) and n.value in gone:
                out.add((str(f), n.lineno))
            elif isinstance(n, ast.JoinedStr) and n.values and isinstance(n.values[0], ast.Constant):  # one that begins with a piece could be any word
                said = "".join(re.escape(v.value) if isinstance(v, ast.Constant) else r"[\w-]+" for v in n.values)
                if any(re.fullmatch(said, g) for g in gone):
                    out.add((str(f), n.lineno))
    return out


# The harness's finders of the real files a control plants in.
FINDERS = {"crate_path", "module_of", "listed_file", "ledger_dir", "ledger_text", "crate_row", "trust_row"}

# File names many crates have: the end of an f-string (`f"{SRC}/lib.rs"`) says nothing of which file it names.
COMMON_FILES = {"lib.rs", "main.rs", "mod.rs", "tests.rs", "build.rs", "Cargo.toml", "README.md"}


class SuiteNames(typing.NamedTuple):
    """What the suite's source names, read once (suite_names()) for any number of deleted files: a diff that moves 300
    files asks deleted_sites() 300 times (0.4 s each, and the bar's plan ran past its 60 s)."""
    literals: list[tuple[str, tuple[str, int]]]  # (a path-like literal but one passed to `.write(`, its site)
    chains: list[tuple[str, tuple[str, int]]]  # (the path of a `WS / "a" / "b"` chain, its site)
    found: list[tuple[str, tuple[str, int], str]]  # found_sites()


def suite_names() -> SuiteNames:
    literals, chains = [], []
    for f in sources():
        src = f.read_text(encoding="utf-8")
        starts = [m.end() for m in re.finditer("\n", src)]
        at = lambda m: (str(f), bisect.bisect_right(starts, m.start()) + 1)  # noqa: B023  used in this pass only
        literals += [(m.group(1), at(m)) for m in re.finditer(r"""["']([A-Za-z0-9_.{}/-]*[A-Za-z0-9_-]\.[A-Za-z0-9]+)["']""", src)
                     if not re.search(r"\.write\(\s*f?$", src[max(0, m.start() - 40):m.start()])]
        chains += [("/".join(re.findall(r'"([^"]+)"', m.group(1))), at(m)) for m in re.finditer(r'\bWS((?:\s*/\s*"[^"]+")+)', src)]
    return SuiteNames(literals, chains, found_sites())


def deleted_sites(rel: str, suite: SuiteNames | None = None) -> list[tuple[str, int]]:
    """The sites (source file, line) naming `rel` (workspace-relative), a file the tree no longer has: the literals and
    `WS / ...` chains anchor_sites() would anchor on it if it were there, and an f-string whose text after its last
    placeholder ends `rel` (`f"{SRC}/view_census_tests.rs"`), unless its file name is one of COMMON_FILES. A literal
    passed to `.write(` is left out, as there: it makes the file. One passed to `.append(` counts, unlike there: append
    reads the file first, so the control fails once it is gone.
    `suite`: suite_names()'s answer, for a caller that asks for many files."""
    suite = suite_names() if suite is None else suite

    def names_it(lit: str) -> bool:
        tail = lit.rsplit("}", 1)[-1].lstrip("/") if "{" in lit else None
        return lit == rel or bool(tail) and Path(tail).name not in COMMON_FILES and f"/{rel}".endswith(f"/{tail}")

    name = Path(rel).name
    return [*(site for lit, site in suite.literals if ("{" in lit or name in lit) and names_it(lit)),
            *(site for path, site in suite.chains if path == rel),
            *(site for path, site, how in suite.found if path == rel and how != "write")]


# A path joined to the real tree's root, which a constant holds (`WS / "a" / "b.rs"`, `ROOT / "coral/a.rs"`,
# `HERE.parent / ".github/x.yml"`) or `Path(__file__).resolve().parent`. A scratch tree's root is a variable (`ws / "a"`).
_ROOTED = re.compile(r"""(?:(?<!\w)[A-Z][A-Z_]*|resolve\(\))(?:\.parent|\.parents\[\d\])*((?:\s*/\s*["'][^"'\n]+["'])+)""")


def _code(src: str) -> list[str]:
    """The lines of Python source `src` with every comment and docstring blanked: they name nothing."""
    lines, fresh = [ln + "\n" for ln in src.split("\n")], True  # fresh: at the start of a statement, where a string is a docstring or a note
    with contextlib.suppress(tokenize.TokenError, IndentationError, SyntaxError):
        for t in list(tokenize.generate_tokens(io.StringIO(src).readline)):
            if t.type == tokenize.COMMENT or t.type == tokenize.STRING and fresh:
                for n in range(t.start[0], t.end[0] + 1):
                    ln, a = lines[n - 1], t.start[1] if n == t.start[0] else 0
                    b = t.end[1] if n == t.end[0] else len(ln)
                    lines[n - 1] = ln[:a] + " " * (b - a) + ln[b:]
            if t.type not in (tokenize.NL, tokenize.COMMENT):
                fresh = t.type in (tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT)
    return lines


def dead_names(gone: list[str], root: Path = WS.parent) -> list[tuple[str, str, int]]:
    """(deleted file, source file, line) for each of `gone`, repository paths of files this tree no longer has, that a
    lint control names (deleted_sites()) or a Python test of the tools or of ci/ does, by a path joined to the real
    tree's root: a plain literal there is a scratch tree's file as often as a real one. A comment or a docstring names
    nothing. The lander's train calls it on a tree that joins changes no bar saw together (one moves a file
    that a control of another names)."""
    suite = {str(f): f.read_text(encoding="utf-8") for f in sources()}
    read = suite_names()
    text, found = "\n".join(suite.values()), {(p, site) for p, site, _ in read.found}
    rooted = lambda src: [("/".join(re.findall(r"""["']([^"']+)["']""", m.group(1))), src.count("\n", 0, m.start()) + 1)  # noqa: E731
                          for m in _ROOTED.finditer(src)]
    paths = {p for p, _ in found} | {p for p, _ in rooted(text)}
    hits: list[tuple[str, str, int]] = []
    for g in gone:
        rel, name = g.removeprefix(f"{WS.name}/"), Path(g).name
        if rel in paths or rel in text or name not in COMMON_FILES and name in text:  # deleted_sites() reads every control
            hits += [(g, f, n) for f, n in deleted_sites(rel, read) if (rel, (f, n)) in found or name in _code(suite[f])[n - 1]]
    for d in ("coral/tools", "ci"):
        for f in sorted((root / d).rglob("*.py")):
            if not (f.name.startswith("test_") or f.parent.name.endswith("_tests")) or str(f.resolve()) in suite:
                continue
            src = f.read_text(encoding="utf-8")
            named = {p for p, _ in rooted(src)}
            if mine := [g for g in gone if g in named or g.removeprefix(f"{WS.name}/") in named]:
                hits += [(g, str(f), n) for p, n in rooted("".join(_code(src))) for g in mine if p in (g, g.removeprefix(f"{WS.name}/"))]
    return hits


def tests_of_gone(paths: list[str], root: Path = WS.parent) -> dict[str, list[str]]:
    """{suite: its tests} of the tools and of ci/, the lint controls left out, that name one of `paths` which this tree no longer has, by a path joined to the real tree's root (dead_names()). A name in a constant of the
    file stands for the tests that say the constant; where none does, for all of that file."""
    suites = [f.relative_to(root).as_posix() for d in ("coral/tools", "ci") for f in sorted((root / d).glob("test_*.py"))]
    controls, out = {str(f) for f in sources()}, {}
    for f, n in sorted({(f, n) for _, f, n in dead_names([p for p in paths if not (root / p).exists()], root) if f not in controls}):
        rel = Path(f).relative_to(root).as_posix()
        text = Path(f).read_text(encoding="utf-8")
        lines, ids = text.split("\n"), _text_ids(text, n)
        if not ids and (m := re.match(r"(\w+)\b.*?=", lines[n - 1])):
            ids = [i for i, a, b in _text_tests(text) if re.search(rf"\b{m[1]}\b", "\n".join(lines[a - 1:b]))]
        out.setdefault((_split_suite(rel, suites) or (rel,))[0], set()).update(ids or _text_ids(text))
    return {s: sorted(ids) for s, ids in sorted(out.items())}


RULES_AT = "/".join(("config", "lint-rules"))  # from parts, as in ITEM_DIRS
RULE_READERS_S = 20  # recorded seconds (control_shards.tsv) that these tests may take together


def readers_of_rules(paths: list[str], root: Path = WS.parent) -> dict[str, list[str]]:
    """{suite: its tests} of the tools, the lint controls left out, that read the real rules, when one of `paths` is a rule's file: a test whose own text takes the folder from the real workspace (`WS / <folder>`) or says that file's
    name, and all tests of a file that has the folder in a constant. The cheapest first, up to RULE_READERS_S. (A rule with a new key: the sign guard's test of the real rules was not asked, and main was red by it.)"""
    import ast
    import control_shards  # noqa: PLC0415 (it imports this module)
    rules = [Path(p).name for p in paths if p.startswith(f"coral/{RULES_AT}/") and p.endswith(".toml")]
    if not rules:
        return {}
    suites = [f.relative_to(root).as_posix() for f in sorted((root / "coral/tools").glob("test_*.py"))]
    controls, table, found = {str(f) for f in sources()}, control_shards.read_table(), []
    named = [r"(?<![\w-])" + re.escape(r) for r in rules]
    takes = re.compile("|".join([r"\bWS\s*/\s*f?[\"']" + RULES_AT + r"[\"'/]", *named]))
    for f in [*(root / "coral/tools").glob("test_*.py"), *(root / "coral/tools").glob("*_tests/test_*.py")]:
        text = f.read_text(encoding="utf-8")
        if str(f) in controls or RULES_AT not in text and not takes.search(text):
            continue
        rel = f.relative_to(root).as_posix()
        suite = (_split_suite(rel, suites) or (rel,))[0]
        whole = any(isinstance(n, ast.Constant) and n.value == RULES_AT for st in ast.parse(text).body if isinstance(st, ast.Assign) for n in ast.walk(st.value))
        lines = text.split("\n")
        found += [(table.get((suite, i), 1.0), suite, i) for i, a, b in _text_tests(text) if whole or takes.search("\n".join(lines[a - 1:b]))]
    out, room = {}, RULE_READERS_S
    for secs, suite, i in sorted(found):
        if i.startswith("ControlSelection.") or secs > room:  # that class holds paths as the input of plan() and reads none
            continue
        room -= secs
        out.setdefault(suite, []).append(i)
    return out


def asked_by(paths: list[str], root: Path = WS.parent) -> dict[str, list[str]] | str:
    """{suite: its tests} that ask what a request did to `paths`, for tools/bar.sh: rules that it edits, files that it removes or moves, crates that lose their name. The lint controls that say it or plant in it (promoted()), the
    other tool tests that read the real rules (readers_of_rules()) and those that name a file which is gone (tests_of_gone()). A text says why it is not known."""
    planted = promoted(paths, root)
    if isinstance(planted, str):
        return planted
    out = {"coral/tools/test_lint.py": sorted(planted)} if planted else {}
    for more in (readers_of_rules(paths, root), tests_of_gone(paths, root)):
        for suite, ids in more.items():
            out[suite] = sorted({*out.get(suite, ()), *ids})
    return out


def is_deleted(rel: str) -> bool:
    """Whether a changed path (workspace-relative) is gone from this tree: deleted, or moved away."""
    return not (WS / rel).exists()


# --- selection: which controls a change can affect (tools/lint_controls.sh --changed, from tools/bar.sh) ----------

def lost_paths(paths: list[str], root: Path) -> set[str]:
    """Those of `paths` (repo-relative) that the merge base (PLAN_BASE_ENV) has and this tree has not, with their directories."""
    return named_paths.gone(paths, root, os.environ.get(PLAN_BASE_ENV, "") or "HEAD")


def stale_sites(lost: set[str]) -> list[tuple[str, int]]:
    """The sites of the control files that name one of lost_paths(), in any spelling named_paths reads (a glued one too;
    deleted_sites() reads whole strings)."""
    return [(str(f), n) for f in lint_harness.control_files() if lost
            for _, n in named_paths.sites(f.read_text(encoding="utf-8"), lost)]


# Every control rests on the unchanged copy passing both gates, so a narrowed run always includes this class.
BASELINE = "Clean"

# Tools lint.sh runs whose behavior no control here exercises: the controls plant into a copied tree and read
# cargo-strata and verus-lint findings, never these scripts' output. A change to one is attributed like any tool with
# its own suite (that suite, the tests here naming the file or the lint.sh gate that runs it, the suites naming it).
# bar.sh: named in lint.sh's comments only; test_bar.py and ci/test_premerge_minimal.py test it.
# Any other tool lint.sh runs (cap_delta.py, publish.py, the kernel-evidence scripts) is attributed as a plain tools/
# file; lint.sh itself by the gates its edit changes (lint_sh_change).
LINT_SH_TOOLS_OUTSIDE_THE_CONTROLS = {"affected.py", "hygiene.py", "bar.sh"}

# The suites with a test over the real workspace that reads every crate manifest (test_hygiene's
# test_real_workspace_passes runs hygiene.py's manifest checks; test_feature_check lists the real crates' features), so
# a crate's Cargo.toml edit selects them whole. Workspace-relative.
# The suite whose real-workspace test reads every Markdown file (hygiene.py: doc paths, trust assumptions, crate READMEs).
MARKDOWN_SUITE = "tools/test_hygiene.py"
MANIFEST_SUITES = ("tools/test_hygiene.py", "tools/test_feature_check.py")

# The controls that plant a crate into the real dependency graph and judge the whole answer: any crate's changed
# dependency line can change it, also of a crate they do not name, so each such edit runs them, in seconds.
# The one test of another class reads all that the server then reaches: a new crate below an application can turn it red.
DEPENDENCY_CONTROLS = ("BoundaryLayers", "Boundaries.test_a_shipped_crate_never_depends_on_the_test_plans")

# The control that no crate with Verus code can take the output of a proc-macro crate, and the suite it is in (0.3 s). What it answers can
# change with any source or manifest of a proc-macro crate or of a crate that depends on one, however far up (proc_macro_dirs), and with a
# crate renamed in the workspace's manifest. A `macro_rules!` in a proc-macro crate changes it too.
PROC_MACRO_CONTROL = ("tools/test_contract_items.py", "Live.test_no_crate_with_verus_code_can_invoke_a_proc_macro")

# The tests of the other suites that read the real tree whole, known by their code: every tracked .rs file, or every crate. No test names
# the file that breaks it, so the kind of the changed file picks them (a new file can have a form that the contract reader does
# not know). Seconds each: a slow one is made parallel, not left out.
READS_EVERY_SOURCE = re.compile(r"""["']ls-files["'], ["']\*\.rs["']|\brust_files\(WS\b""")
READS_EVERY_CRATE = re.compile(r"""\bcrates\((?:Path\(affected\.__file__\)|HERE\.parent|ws\))""")


def real_tree_tests(suite: Path, reads: re.Pattern) -> set[str]:
    """The tests of a suite, or of its split files, whose own code matches `reads`."""
    out: set[str] = set()
    for f in [suite, *_split_files(suite)]:
        text = f.read_text(encoding="utf-8") if f.is_file() else ""
        for m in reads.finditer(text):
            out |= set(_text_ids(text, text.count("\n", 0, m.start()) + 1))
    return out


def data_files(changed: list[str]) -> list[str]:
    """Those of `changed` (from the repository's root) that are no Rust source, no manifest and no tool: a list, a table, a page."""
    return [p for p in changed if not p.endswith((".rs", "/Cargo.toml", "/Cargo.lock")) and not re.match(r"(?:coral/tools|ci|tools|\.github)/", p)]


def whole_tree_tests(changed: list[str], suites: list[str], root: Path) -> dict[str, set[str]]:
    """suite -> its tests that read every .rs file, or every crate, of the real tree, when `changed` has a .rs file, or a crate's manifest, of the workspace."""
    wsp = f"{HERE.parent.name}/"
    out: dict[str, set[str]] = {}
    for reads, end in ((READS_EVERY_SOURCE, ".rs"), (READS_EVERY_CRATE, "/Cargo.toml")):
        for s in suites if any(p.startswith(wsp) and p.endswith(end) for p in changed) else ():
            if not s.endswith("/test_lint.py") and (ids := real_tree_tests(root / s, reads)):
                out.setdefault(s, set()).update(ids)
    return out


# The merge base a workspace-root Cargo.toml edit is read against (tools/bar.sh sets it for lint_controls.sh). Unset,
# a root manifest edit selects the full list.
PLAN_BASE_ENV = "CORAL_PLAN_BASE"

# The planted-control configuration and its item directory (workspace-relative). An edit of the configuration that
# only adds, changes or removes per-control entries (affected.py's mutants_config_change) is attributed per entry.
MUTANTS_CONFIG = ".verus-mutants.toml"
MUTANTS_DIR = "config/planted-faults"
# The folders of items, one a file: a layer, a lint rule or a planted control.
ITEM_DIRS = ("/".join(("config", "layers")), "/".join(("config", "lint-rules")), MUTANTS_DIR)  # from parts: a name written whole reads as a test that reads the folder

# cargo-strata's configuration (workspace-relative): read by cargo-strata alone, so an edit runs only what runs it.
STRATA_CONFIG = "strata.toml"

# verus-lint's root configuration (workspace-relative; each rule is a file of its own in config/lint-rules/): read by
# verus-lint and by the suites that name it.
LINT_CONFIG = "-".join(("verus", "lint.toml"))  # built from parts: a literal naming it reads as a test that edits it

# cargo-deny's configuration (workspace-relative): read by the supply-chain report alone (tools/deny_check.sh, run by
# coral-main-quick), which no lint gate and no control starts.
DENY_CONFIG = ".".join(("deny", "toml"))  # built from parts: a literal naming it reads as a test of it
DENY_REPORT = "_".join(("deny", "check.sh"))


# The suite that reads every control file (a rule's last control may be gone) and every rule file.
RULE_CONTROLS = "tools/test_rule_controls.py"


def lint_config_change(old: str | None, new: str | None) -> bool | str:
    """Whether an edit of LINT_CONFIG changes a value (False: comments and layout only); or why that cannot be told."""
    import tomllib
    if old is None or new is None:
        return "it is added or deleted"
    try:
        return tomllib.loads(old) != tomllib.loads(new)
    except tomllib.TOMLDecodeError as e:
        return f"a side does not parse ({e})"


def _affected() -> types.ModuleType | str:
    """affected.py as a module, or why it did not load."""
    import importlib.util
    try:
        spec = importlib.util.spec_from_file_location("affected_for_plan", HERE / "affected.py")
        affected = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(affected)
    except (OSError, ImportError, SyntaxError) as e:
        return f"affected.py did not load ({e})"
    return affected


def _base_and_head(root: Path, path: str):
    """(affected.py as a module, repo-relative `path` at the merge base in PLAN_BASE_ENV, `path` in this tree), a side
    None where the file does not exist; or the reason it cannot be read (no base, affected.py does not load)."""
    base = os.environ.get(PLAN_BASE_ENV, "")
    if not base:
        return f"no merge base ({PLAN_BASE_ENV} unset) to read the edit against"
    affected = _affected()
    if isinstance(affected, str):
        return affected
    old = subprocess.run(["git", "-C", str(root), "show", f"{base}:{path}"], capture_output=True, text=True)
    new = root / path
    return affected, old.stdout if old.returncode == 0 else None, new.read_text(encoding="utf-8") if new.is_file() else None


def _manifest_change(root: Path, path: str, read) -> bool:
    """Whether the edit of crate manifest `path` (repo-relative) changes what `read` takes of it, against the merge base in
    PLAN_BASE_ENV. A new or deleted manifest, one that does not parse and an unset base count as a change (fail closed)."""
    import tomllib
    base = os.environ.get(PLAN_BASE_ENV, "")
    old = subprocess.run(["git", "-C", str(root), "show", f"{base}:{path}"], capture_output=True, text=True)
    if not base or old.returncode != 0 or not (root / path).is_file():
        return True
    try:
        return read(tomllib.loads(old.stdout)) != read(tomllib.loads((root / path).read_text(encoding="utf-8")))
    except tomllib.TOMLDecodeError:
        return True


def dependencies_change(root: Path, path: str) -> bool:
    """_manifest_change of the dependency tables (`dependencies`, `dev-` and `build-`, also under `[target.*]`)."""
    def tables(doc: dict) -> dict:
        kinds = ("dependencies", "dev-dependencies", "build-dependencies")
        return {(where, k): d[k] for where, d in (("", doc), *doc.get("target", {}).items()) for k in kinds if d.get(k)}
    return _manifest_change(root, path, tables)


def features_change(root: Path, path: str) -> bool:
    """_manifest_change of the features' names (what each turns on is cargo's matter)."""
    return _manifest_change(root, path, lambda doc: set(doc.get("features", {})))


def renames_a_crate(manifest: Path) -> bool:
    """Whether the workspace's manifest gives a dependency another name: a macro can then be named by a word that its crate does not have."""
    return re.search(r"\bpackage\s*=", manifest.read_text(encoding="utf-8")) is not None


def proc_macro_dirs(ws: Path) -> set[str] | None:
    """The directories (workspace-relative) of the proc-macro crates and of every crate that depends on one, however far up; None when the
    crates cannot be read."""
    affected = _affected()
    if isinstance(affected, str):
        return None
    try:
        crates = affected.crates(ws)
        reach = {c["name"] for c in crates if affected.PROC_MACRO.search((c["dir"] / "Cargo.toml").read_text(encoding="utf-8"))}
    except (OSError, ValueError, KeyError, SystemExit):  # SystemExit: affected.py stops where cargo refuses a manifest
        return None
    while more := {c["name"] for c in crates if reach & set(c["deps"])} - reach:
        reach |= more
    return {c["rel"] for c in crates if c["name"] in reach}


def _classes_change(root: Path, path: str) -> bool:
    """Whether the edit of control file `path` (repo-relative) adds or removes a class against the merge base in
    PLAN_BASE_ENV, or against HEAD when that is unset (a local run, these suites' own selection tests): a new file adds
    its classes. A side that does not parse counts as a change (fail closed)."""
    import ast
    base = os.environ.get(PLAN_BASE_ENV, "") or "HEAD"
    old = subprocess.run(["git", "-C", str(root), "show", f"{base}:{path}"], capture_output=True, text=True)
    new = root / path

    def classes(text: str | None) -> set[str] | None:
        if text is None:
            return set()
        try:
            return {c.name for c in ast.parse(text).body if isinstance(c, ast.ClassDef)}
        except SyntaxError:
            return None
    was = classes(old.stdout if old.returncode == 0 else None)
    now = classes(new.read_text(encoding="utf-8") if new.is_file() else None)
    return was is None or now is None or was != now


def _added_or_removed(root: Path, path: str) -> bool:
    """Whether `path` (repo-relative) exists on one side only: this tree, or the merge base in PLAN_BASE_ENV (or HEAD)."""
    base = os.environ.get(PLAN_BASE_ENV, "") or "HEAD"
    was = subprocess.run(["git", "-C", str(root), "cat-file", "-e", f"{base}:{path}"], capture_output=True).returncode == 0
    return was != (root / path).is_file()


def folder_readers(root: Path, paths: list[str], sites: dict[str, list[tuple[str, int]]]) -> dict[str, set[tuple[str, int]]]:
    """Each crate's manifest among `paths` (repo-relative) that comes or goes below a folder that a control reads, with the places that name the folder: `WS / "tests" / "external"`, whose crates two classes read one and all.
    No control names a new crate, so without this it would be read for the first time on main. An edit of a manifest that is there is none of them."""
    wsp = WS.relative_to(root).as_posix() + "/"
    out = {}
    for p in paths:
        if p.startswith(wsp) and p.endswith("/Cargo.toml") and p != f"{wsp}Cargo.toml":
            rel = p[len(wsp):]
            at = {site for k in sites if k.endswith("/") and rel.startswith(k) and rel != f"{k}Cargo.toml" for site in sites[k]}
            if at and _added_or_removed(root, p):
                out[p] = at
    return out


# A test that lists the manifests of a folder of the real tree, by a glob on the workspace or on a folder of it. (No example: this file's own text counts as one that reads the folder.)
LISTS_CRATES = re.compile(r"""\bWS((?: / "[\w./-]+")*)\)?\.(r?)glob\("([^"]*Cargo\.toml)"\)""")


def crate_listers(root: Path, paths: list[str], suites: list[str]) -> dict[str, dict[str, set[str]]]:
    """Each crate's manifest among `paths` (repo-relative) that comes or goes where a test of another suite than this one lists the crates (LISTS_CRATES): suite -> its tests that do, by manifest.
    No test names a new crate, so main would be the first to read it."""
    wsp = WS.relative_to(root).as_posix() + "/"
    here = [p for p in paths if p.startswith(wsp) and p.endswith("/Cargo.toml") and p != f"{wsp}Cargo.toml"]
    out: dict[str, dict[str, set[str]]] = {}
    for s in suites if here else ():
        for f in [root / s, *_split_files(root / s)] if s != f"{wsp}tools/{Path(__file__).name}" else ():
            text = f.read_text(encoding="utf-8") if f.is_file() else ""
            for m in LISTS_CRATES.finditer(text):
                whole = "/".join([*re.findall(r'"([^"]+)"', m[1]), *(["**"] if m[2] else []), m[3]])
                shape = "".join({"**/": "(?:.*/)?", "*": "[^/]*"}.get(x, re.escape(x)) for x in re.split(r"(\*\*/|\*)", whole))
                for p in here:
                    if re.fullmatch(shape, p[len(wsp):]) and _added_or_removed(root, p):
                        out.setdefault(p, {}).setdefault(s, set()).update(_text_ids(text, text.count("\n", 0, m.start()) + 1) or _text_ids(text))
    return out


def _files_named_change(root: Path, path: str) -> set[str]:
    """The files of this repository that Python file `path` (repo-relative) starts or stops naming (_names: a string
    ending in a file's name, an imported module) against the merge base in PLAN_BASE_ENV or HEAD (as _classes_change).
    plan() reads who names a file, so such an edit changes what an edit of that file selects (a suite that
    comes to read a workflow breaks the selection test that pins that workflow's readers)."""
    base = os.environ.get(PLAN_BASE_ENV, "") or "HEAD"
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True)
    old = git("show", f"{base}:{path}")
    changed = (_names_of(old.stdout) if old.returncode == 0 else set()) ^ _names(root / path)
    if not changed:
        return set()
    tracked = {Path(f).name for f in git("ls-files").stdout.decode("utf-8", "replace").splitlines()} - COMMON_FILES
    stems = {f[:-3] for f in tracked if f.endswith(".py")}
    return {n for n in changed if "\n" not in n and ("." in Path(n).name and Path(n).name in tracked or n in stems)}


def mutants_change(root: Path, path: str) -> tuple[set[str], set[str]] | str:
    """A .verus-mutants.toml edit (repo-relative `path`, against the merge base in PLAN_BASE_ENV) as read by
    affected.py's mutants_config_change, the one classifier of this file's edits: (the entries it adds or changes, the
    entries it removes, each `expect:<id>` or `manual:<id>`), or the reason it reaches every control (no base, a side
    that does not parse, a shared setting)."""
    sides = _base_and_head(root, path)
    if isinstance(sides, str):
        return sides
    affected, old, new = sides
    if not hasattr(affected, "mutants_config_change"):
        return "affected.py has no mutants_config_change"
    return affected.mutants_config_change(old, new)


def root_manifest_change(root: Path, path: str) \
        -> tuple[set[str], set[str], dict[str, set[str]], set[str]] | str:
    """A workspace-root Cargo.toml edit (repo-relative `path`, against the merge base in PLAN_BASE_ENV), read with
    affected.py's root_manifest_changed (the one diff of root manifest edits): (the added or removed literal `members`
    entries, the directories of the added, removed or re-pathed `[workspace.dependencies]` path entries, the edit's
    workspace-wide parts by kind: ROOT_WIDE_KINDS's "members" (a `members` glob, an `exclude` entry), "profile" (a
    `[profile.*]` table), "dependencies" (an external `[workspace.dependencies]` entry, by name), and the directories
    of the added globs over a new directory (_new_dir_glob; their crates in this tree join the literal entries)), or
    the reason nothing narrower than the full list reads it: a line in any other table (workspace.package, lints,
    [patch], resolver, metadata), a dependency line that is not one `name = ...` entry, or a crate under tools/ that is a lint tool (_plain_tools_crate)."""
    import tomllib
    sides = _base_and_head(root, path)
    if isinstance(sides, str):
        return sides
    affected, old, new = sides
    if not hasattr(affected, "root_manifest_changed"):
        return "affected.py has no root_manifest_changed"
    changed = affected.root_manifest_changed(old, new)
    if changed is None:
        return "it cannot be read line by line (a side missing or a multi-line string)"
    members: set[str] = set()
    dirs: set[str] = set()
    wide: dict[str, set[str]] = {}
    fresh: set[str] = set()
    # Entries both sides list: a repeat added or dropped (two pull requests that add one glob merge to two lines of it)
    # or a moved line changes no member.
    try:
        lists = [tomllib.loads(t).get("workspace", {}) for t in (old, new)]
    except tomllib.TOMLDecodeError as e:
        return f"a side does not parse ({e})"
    kept = {k: set.intersection(*({e.rstrip("/") for e in x.get(k, [])} for x in lists)) for k in ("members", "exclude")}
    for side, ctx, ln in changed:
        if ctx in ("workspace.members", "workspace.exclude"):
            m = affected._MEMBER.match(ln)
            if m is None:
                return f"it changes a [workspace] {ctx.split('.')[1]} line that is not one entry"
            entry = m.group(1).rstrip("/")
            if entry in kept[ctx.split(".")[1]]:
                continue
            if ctx == "workspace.members" and not any(c in entry for c in "*?["):
                members.add(entry)
            elif ctx == "workspace.members" and side == 1 and (new_glob := _new_dir_glob(root, path, entry)):
                fresh.add(new_glob[0])
                members |= new_glob[1]
            else:  # a glob or an exclude: which directories are crates, planted ones included
                wide.setdefault("members", set()).add(entry)
        elif ctx == "profile" or ctx.startswith("profile."):
            wide.setdefault("profile", set()).add(ctx)
        elif ctx == "workspace.dependencies":
            d = affected._dep_fields(ln)
            name = re.match(r"\s*([A-Za-z0-9_-]+)\s*=", ln)
            if d is not None and "path" in d[1]:
                if d[1]["path"].startswith(("/", "..")):
                    return "it adds or removes a dependency path outside the workspace"
                dirs.add(d[1]["path"].rstrip("/"))
            elif name is not None:
                wide.setdefault("dependencies", set()).add(name.group(1))
            else:
                return "it changes a [workspace.dependencies] line that is not one entry"
        else:
            return f"it changes [{ctx}]" if ctx else "it changes a line above every table"
    entries = members | dirs | wide.get("members", set()) | fresh
    if any((e == "tools" or e.startswith("tools/")) and not _plain_tools_crate(e + "/Cargo.toml") for e in entries):
        return "it names a crate under tools/ (a lint tool)"
    return members, dirs, wide, fresh


def _new_dir_glob(root: Path, path: str, entry: str) -> tuple[str, set[str]] | None:
    """For an added `members` glob (workspace-relative `entry`) whose literal directory (its parts before the first
    one with a wildcard) does not exist at the merge base in PLAN_BASE_ENV: (that directory, the crate directories the
    glob matches in this tree). At the merge base the glob matched nothing, so in the real tree it adds exactly those
    crates, as literal entries would; a control tree differs only where a control plants a crate under the directory,
    and plan() selects the code naming it. None (a glob over an existing directory, whose crates and planted crates
    it changes) when the directory exists at the base, the glob starts with a wildcard, or the base cannot be read."""
    parts = entry.split("/")
    i = next((k for k, x in enumerate(parts) if any(c in x for c in "*?[")), 0)
    base = os.environ.get(PLAN_BASE_ENV, "")
    if i == 0 or not base:
        return None
    wsp, d = path[: -len("Cargo.toml")], "/".join(parts[:i])
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True)
    if git("rev-parse", "--verify", "--quiet", f"{base}^{{tree}}").returncode != 0:
        return None
    at_base = git("ls-tree", "--name-only", base, "--", f"{wsp}{d}")
    if at_base.returncode != 0 or at_base.stdout.strip():
        return None
    ws = root / wsp
    return d, {c.relative_to(ws).as_posix() for c in ws.glob(entry) if (c / "Cargo.toml").is_file()}


# The text a control adds a planted crate's `members` entry after (lint_harness.py's member).
MEMBERS_OPEN = "members = [\n"

# The workspace-wide parts of a root Cargo.toml edit plan() narrows (see root_manifest_change), and the strings a code
# site or suite must hold to read that part: the member list (every control's tree is a copy of the workspace, and
# controls plant crates under its globs, so test_lint.py runs whole), the profiles, the external dependencies (their
# names are added per edit). Clean always runs: every control rests on the edited manifest still loading.
ROOT_WIDE_KINDS = {"members": ("members", "exclude"), "profile": ("profile",),
                   "dependencies": ("workspace.dependencies",)}
# "profile" as a manifest names one: a `[profile...]` header, a dotted key or the bare key. bar_harness.py's cargo
# stand-in prints `"profile":{"test":true}`, and that alone selected all of test_bar.py (76-80 s).
PROFILE_KEY = re.compile(r"(?:^|\[)profile(?:[.\]]|$)")


def _names_key(key: str, text: str) -> bool:
    """Whether string literal `text` names root-manifest key `key` (ROOT_WIDE_KINDS, a dependency or a directory)."""
    return bool(PROFILE_KEY.search(text)) if key == "profile" else key in text


# The offline tools' crates (litmus, kernel-verifiers, the compile and import pipelines): lint.sh runs none of them
# and no control reads their output, so a file there is attributed like any crate's (its anchors, a manifest's
# BASELINE and MANIFEST_SUITES), not as lint tooling. Workspace-relative.
OFFLINE_TOOLS = "/".join(("tools", "offline", ""))  # built from parts: a path literal here is an anchor


def _plain_tools_crate(rel: str) -> bool:
    """Whether `rel` (workspace-relative) is in a crate under tools/ that is no lint tool, so it is attributed like any
    crate's file: an offline tool's, or one with its own `tools/<name>/Cargo.toml` in this tree (the oracle, the
    plan command). Not cargo-coral, which lint.sh runs. A directory without a manifest (a deleted crate) is none."""
    r = Path(rel).parts
    return rel.startswith(OFFLINE_TOOLS) or (len(r) > 2 and r[0] == "tools" and r[1] != "cli"
                                             and (WS / r[0] / r[1] / "Cargo.toml").is_file())


# cargo-coral's Rust sources (tools/cli/src/). Its own unit tests run in bar.sh's test step whenever it is edited; the
# controls here that build or run the binary (PlantedScoped) or lint its sources name it
# as "cargo-coral" or "tools/cli", and CLI_SUITES run it through bar.sh (the cost and controls steps). Workspace-relative.
CLI_SOURCE = "/".join(("tools", "cli", "src", ""))  # built from parts: a path literal here is an anchor
CLI_NAMES = ("cargo-coral", "tools/cli")
CLI_SUITES = ("tools/test_bar.py",)

# A suite whose tests run its tools in a repository each test builds, mapped to its one class whose tests read this
# checkout instead. tools/test_bar.py: bar_harness.py's BarCase writes a temporary repository holding only the files a
# test writes or copies by name; ControlSelection runs this file's plan() and lint_controls.sh on the real tree, and
# plan() reads each CI script's code for its reader edges (_ci_readers). So a file in ci/ reaches the suite only through
# a test file that names it (take_named), or, when it is a CI script, through that class: never through what an edit of
# a gate tool that runs or reads it selects whole (bar.sh reads ci/main_test_costs.tsv, and an edit of bar.sh
# selects every test of test_bar.py: about 490 tests, 200 to 450 s of the bar's lint-tests step, though no test
# there reads the real table). Workspace-relative.
FIXTURE_SUITES = {"tools/test_bar.py": "ControlSelection"}

# Data a lint control reads from a directory under tools/ (tools/old-name-rules/<id>.toml and <id>.control.toml):
# attributed like an item file of a `X.d/` directory. Code under tools/ (scripts, crates) runs the full list.
TOOLS_DATA_SUFFIXES = {".toml", ".json", ".txt"}
# The folders at the workspace's root that hold the tools and their data.
TOOL_ROOTS = ("tools", "config")
# Docs in such a directory (its README): attributed to the suites that read the directory only.
TOOLS_DOC_SUFFIXES = {".md"}


def _own_job_dir(root: Path, p: str, suites: list[str]) -> bool:
    """Whether repository path p is in a directory below tools/ (not tools/ itself, not a split control suite's
    *_tests/) that holds test suites (test_*.py) none of which is a control suite here: that directory's suites run in
    their own job (tools/trace/'s suites, for example)."""
    d = Path(p).parent
    if "tools" not in d.parts[:-1] or d.name.endswith("_tests"):  # tools/ itself holds the lint tools
        return False
    own = sorted((root / d).glob("test_*.py"))
    return bool(own) and not any((d / f.name).as_posix() in suites for f in own)


def _tools_data_dir(rel: str, suffixes: set[str] = TOOLS_DATA_SUFFIXES) -> Path | None:
    """The directory (workspace-relative) of `rel` when it is a data file in a directory under one of TOOL_ROOTS that is not
    inside a crate: `tools/<dir>[/...]/<file>` with a suffix in `suffixes` (TOOLS_DATA_SUFFIXES), not a cargo file,
    its directory present in this tree, and no Cargo.toml in it or any directory between it and that root. Else None."""
    r = Path(rel)
    if (len(r.parts) < 3 or r.parts[0] not in TOOL_ROOTS or r.suffix not in suffixes
            or r.name in ("Cargo.toml", "Cargo.lock") or not (WS / r.parent).is_dir()):
        return None
    d = r.parent
    while d != Path(r.parts[0]):
        if (WS / d / "Cargo.toml").exists():
            return None
        d = d.parent
    return r.parent



def _folder_names(d: Path) -> list[str]:
    """What names the data folder `d` in code: its path, and under tools/ its own name too, the shortest last. One under config/ has a word of any text as its
    name (`retired`), which says nothing."""
    return [d.as_posix(), d.name] if d.parts[0] == "tools" else [d.as_posix()]


def _tools_subdir_file(rel: str) -> bool:
    """Whether `rel` (workspace-relative) is a file in a directory under tools/ that is neither Rust nor a cargo file
    (tools/hardware/lease-kit/models.tsv, tools/cli/policy/verus-lint.toml): what reads it names it."""
    r = Path(rel)
    return len(r.parts) > 2 and r.parts[0] in TOOL_ROOTS and r.suffix != ".rs" and r.name not in ("Cargo.toml", "Cargo.lock")


# The control list's own runner: a change to one is checked by running the whole list with it.
CONTROL_RUNNER = {"lint_controls.sh", "control_shards.py"}

# The workflow files (repo-relative). No control runs one; a suite that reads one names it.
WORKFLOWS = ".github/workflows/"


def _lint_sh_setup() -> set[str] | None:
    """The tools/ files lint.sh reads before its `tools` branch returns (lint.sh itself, the pins it sources): every
    control reads them, through the harness's `lint.sh tools`. None when that branch cannot be found."""
    out = {"lint.sh"}
    for ln in (HERE / "lint.sh").read_text().splitlines():
        if re.match(r'\s*if \[ "\$\{1:-\}" = tools \]', ln):
            return out
        if not ln.lstrip().startswith("#"):
            out.update(re.findall(r"\$here/([\w.-]+)", ln))
    return None


def _plain_input(p: str, wsp: str) -> bool | str | None:
    """For a workflow file or a file directly in the workspace's tools/ that no rule above attributed: whether lint.sh
    runs it after its `tools` branch (True/False), or why it selects the full list (a file every control reads through
    `lint.sh tools`, the control list's own runner). None for any other path."""
    if p.startswith(WORKFLOWS) and "/" not in p[len(WORKFLOWS):]:
        return False
    if not p.startswith(wsp) or Path(p[len(wsp):]).parent != Path("tools"):
        return None
    name = Path(p).name
    setup = _lint_sh_setup()
    if setup is None:
        return "tools/lint.sh has no `tools` branch to read its setup from"
    if name in setup:
        return "every control runs it (the harness's `lint.sh tools`)"
    if name in CONTROL_RUNNER:
        return "it runs the control list itself"
    lint_sh = [ln for ln in (HERE / "lint.sh").read_text().splitlines() if not ln.lstrip().startswith("#")]
    return any(name in ln for ln in lint_sh)


# --- lint.sh by gate: which of its gates an edit of tools/lint.sh can change (plan(); tools/bar.sh's mutate and doc) --

LINT_SH = ".".join(("lint", "sh"))  # built from parts: a literal naming lint.sh reads as a test site that runs it
_LINT_SH_SECTION = re.compile(r'echo "== ')  # at column 0: the line that opens a gate's section
_LINT_SH_STEP = re.compile(r"\s*step\s+([A-Za-z0-9_-]+)\s")
_LINT_SH_STEPS = re.compile(r'steps="([A-Za-z0-9_ -]*)"\s*$')
_LINT_SH_CLOSER = re.compile(r"\s*(fi|done|esac|\}|;;)\s*$")
_LINT_SH_FUNC = re.compile(r"([A-Za-z_]\w*)\(\)\s*\{\s*$")
_LINT_SH_FILE = re.compile(r"[\w.-]+\.(?:py|sh|env|toml|json|txt|rs|md)\b")


class LintSh:
    """tools/lint.sh cut into regions, to attribute an edit to the gates it can change.

    The file is: setup (everything before the first `echo "== ` line at column 0: tool installs, argument parsing, the
    `step` helper), then one section per `echo "== ` line, then a trailer (after the last section's last `step` line
    and the `fi`/`done` lines closing it: the summary and the exit). A section's gates are the names its `step NAME`
    lines run. A code line in setup or the trailer can change every gate. A section that defines a function or a global
    variable some other region names (it is shared) also counts as every gate. Blank and comment lines run nothing
    (bash skips them, and plan() and _lint_sh_setup() read code lines only), so they select no gate.

    Raises ValueError (the reason) for a file this cannot cut with confidence: unbalanced quotes, a heredoc, no
    section, a `step` in setup, a step name missing from `steps="..."` (or a listed gate no step runs), or a region
    whose if/fi, case/esac, for/while/done or function braces do not balance inside it."""

    def __init__(self, text: str):
        self.lines = text.splitlines()
        self.code, bare = self._lex()
        n = len(self.lines)
        starts = [i for i in sorted(self.code) if _LINT_SH_SECTION.match(self.lines[i])]
        if not starts:
            raise ValueError('no `echo "== ` section')
        steps_at = [i for i in self.code if _LINT_SH_STEPS.match(self.lines[i])]
        if len(steps_at) != 1 or steps_at[0] >= starts[0]:
            raise ValueError('not one `steps="..."` line in setup')
        self.steps_line = steps_at[0]
        self.steps = _LINT_SH_STEPS.match(self.lines[self.steps_line]).group(1).split()
        step_lines = [i for i in sorted(self.code) if _LINT_SH_STEP.match(self.lines[i])]
        if not step_lines or step_lines[0] < starts[0]:
            raise ValueError("a `step` line in setup")
        end = step_lines[-1] + 1
        while end < n and _LINT_SH_CLOSER.match(self.lines[end]):
            end += 1
        if end <= starts[-1]:
            raise ValueError("the last section runs no step")
        bounds = [(0, starts[0])] + list(zip(starts, starts[1:] + [end])) + [(end, n)]
        self.region = [0] * n  # 0 setup, k >= 1 section k, len(bounds) - 1 the trailer
        for k, (lo, hi) in enumerate(bounds):
            for i in range(lo, hi):
                self.region[i] = k
            self._balanced(bare, lo, hi, "setup" if k == 0 else "the trailer" if k == len(bounds) - 1 else
                           f"section at line {lo + 1}")
        self.trailer = len(bounds) - 1
        self.gates: dict[int, set[str]] = {k: set() for k in range(1, self.trailer)}
        for i in step_lines:
            name = _LINT_SH_STEP.match(self.lines[i]).group(1)
            if name not in self.steps:
                raise ValueError(f"step {name} is not in steps=")
            self.gates[self.region[i]].add(name)
        if set(self.steps) - set().union(*self.gates.values()):
            raise ValueError(f"no step runs {sorted(set(self.steps) - set().union(*self.gates.values()))}")
        self.shared = {k: self._shared(k, bare) for k in self.gates}
        # what plan() and _lint_sh_setup() read: every line that does not start with "#"
        self.read = [ln for ln in self.lines if not ln.lstrip().startswith("#")]
        self.files = {t for ln in self.read for t in _LINT_SH_FILE.findall(ln)}

    def _lex(self) -> tuple[set[int], dict[int, str]]:
        """The code lines (bash runs them: not blank, not a comment, or inside a quoted string) and each one with its
        quoted text and trailing comment removed."""
        code: set[int] = set()
        bare: dict[int, str] = {}
        q = None  # the open quote
        for i, ln in enumerate(self.lines):
            s = ln.lstrip()
            if q is None and (not s or s.startswith("#") and not s.startswith("# shellcheck")):
                continue
            code.add(i)
            out, k = [], 0
            while k < len(ln):
                c = ln[k]
                if q == "'":
                    q = None if c == "'" else q
                elif c == "\\":
                    k += 1
                elif q == '"':
                    q = None if c == '"' else q
                elif c in "'\"":
                    q = c
                elif c == "#" and (k == 0 or ln[k - 1].isspace()):
                    break
                else:
                    out.append(c)
                k += 1
            bare[i] = "".join(out)
            if q is None and re.search(r"<<(?!<)", bare[i]):
                raise ValueError(f"a heredoc at line {i + 1}")
        if q is not None:
            raise ValueError("unbalanced quotes")
        return code, bare

    def _balanced(self, bare: dict[int, str], lo: int, hi: int, what: str) -> None:
        depth = {"if": 0, "case": 0, "loop": 0, "func": 0}
        pair = {"if": "if", "fi": "if", "case": "case", "esac": "case", "for": "loop", "while": "loop",
                "until": "loop", "done": "loop"}
        for i in range(lo, hi):
            if i not in bare:
                continue
            for w in re.findall(r"(?<![\w$-])(if|fi|case|esac|for|while|until|done)(?![\w-])", bare[i]):
                depth[pair[w]] += 1 if w in ("if", "case", "for", "while", "until") else -1
            if _LINT_SH_FUNC.match(self.lines[i]):
                depth["func"] += 1
            elif re.match(r"\}\s*$", self.lines[i]):
                depth["func"] -= 1
            if min(depth.values()) < 0:
                raise ValueError(f"{what} closes a block it did not open (line {i + 1})")
        if any(depth.values()):
            raise ValueError(f"{what} leaves a block open")

    def _shared(self, k: int, bare: dict[int, str]) -> str | None:
        """Why section k is shared (it defines a function or global variable another region names), or None."""
        defs: set[str] = set()
        in_func = False
        for i in sorted(j for j in bare if self.region[j] == k):
            ln = self.lines[i]
            if m := _LINT_SH_FUNC.match(ln):
                defs.add(m.group(1))
                in_func = True
            elif in_func:
                in_func = not re.match(r"\}\s*$", ln)
            else:  # a global assignment (a loop variable is set by its own loop before each use)
                defs.update(re.findall(r"(?:^|[\s;])([A-Za-z_]\w*)\+?=", bare[i]))
        for name in sorted(defs):
            w = re.compile(rf"(?<![\w-]){re.escape(name)}(?![\w-])")
            for i, b in bare.items():
                if self.region[i] != k and w.search(b):
                    return f"its section at line {min(j for j in bare if self.region[j] == k) + 1} defines {name}, " \
                           f"which line {i + 1} uses"
        return None

    def tools(self, k: int) -> set[str]:
        """The files directly in tools/ that section k's code names (the scripts its gates run), lint.sh aside."""
        return {t for i in self.code if self.region[i] == k for t in _LINT_SH_FILE.findall(self.lines[i])
                if t != LINT_SH and (HERE / t).is_file()}


def lint_sh_change(old: str | None, new: str | None) -> tuple[set[str], set[str], set[str]] | str:
    """An edit of tools/lint.sh from `old` to `new`, by gate: (the gates whose sections it changes, the tools/ scripts
    those sections run, the file names whose presence in lint.sh's code lines it changes: plan() and _lint_sh_setup()
    read them), or the reason it can change every gate (fail closed): a side missing or not cut by LintSh, a code line
    of setup or the trailer, a shared section, or a change of `steps="..."` other than adding gates (an added gate
    counts as changed). A comment-only edit changes no gate."""
    import difflib
    if old is None or new is None:
        return "lint.sh is added or deleted"
    try:
        a, b = LintSh(old), LintSh(new)
    except ValueError as e:
        return f"lint.sh cannot be cut into gate sections ({e})"
    gates: set[str] = set()
    tools: set[str] = set()
    steps_changed = False
    ops = difflib.SequenceMatcher(None, a.lines, b.lines, autojunk=False).get_opcodes()
    for side, lo, hi in [(a, i1, i2) for t, i1, i2, _, _ in ops if t != "equal"] + \
                        [(b, j1, j2) for t, _, _, j1, j2 in ops if t != "equal"]:
        for i in range(lo, hi):
            if i not in side.code:
                continue
            k = side.region[i]
            if i == side.steps_line:
                steps_changed = True
            elif k == 0:
                return f"line {i + 1} of setup changed (it runs before every gate)"
            elif k == side.trailer:
                return f"line {i + 1} of the trailer changed (it runs after every gate)"
            elif side.shared[k]:
                return f"line {i + 1} changed, and {side.shared[k]}"
            else:
                gates |= side.gates[k]
                tools |= side.tools(k)
    if steps_changed and a.steps != b.steps:
        it = iter(b.steps)
        if not all(g in it for g in a.steps):  # not a subsequence: a gate removed, renamed or moved
            return "the gate list steps= changed other than by adding gates"
        gates |= set(b.steps) - set(a.steps)
    return gates, tools, a.files ^ b.files


# The repository's CI scripts (repo-relative). No control runs one directly: a suite that reads one names or imports it,
# and a gate tool that runs one names it (see _ci_readers).
CI_DIR = "ci/"


# The CI image every control runs in: image.sh picks it from the Dockerfile and the toolchain, so an edit can change
# every tool a control runs. An edit selects the full list.
CI_ENVIRONMENT = {"image.sh"}

# The CI image's entry, in-image.sh (the container's mounts, environment and CPU limit, and the pinned tools on PATH).
# An edit is read as any CI script (the suites and gate tools that run or read it) plus BASELINE, the controls that run
# both lint tools on the unchanged tree: they run inside the edited entry, as every other step of the bar does (lint,
# lint-rest, the selected suites), so an entry that breaks the tools or their environment fails there. The full list
# took 15 minutes of the bar for a 4-line CPU-limit edit; coral-main-tests runs it on main after the merge.
CI_ENTRY = {"in-image.sh"}
# The git hooks (ci/hooks/): no lint gate and no control runs them; these suites do, so a hook edit selects them and
# nothing else (it selected the full list: 337 s).
CI_HOOKS_DIR = CI_DIR + "hooks/"
CI_HOOK_SUITES = ("ci/test_hooks_size_freeze.py", "ci/test_pre_push_fmt.py")


def _code_of(path: Path) -> tuple[list[str], set[str]] | None:
    """What a script names in code, docs aside: (its code strings, the modules it imports). A .py file: its string
    literals (docstrings aside) and imports; a shell script: its lines with comments cut (`#` at a line start or after
    a blank); an unreadable or unparsable script: every line. None for any other file (prose, data)."""
    if path.suffix not in (".py", ".sh"):
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    return _code_text(path.suffix, text)


@functools.lru_cache(maxsize=None)  # by the text: _ci_readers() reads every script of ci/ and tools/ for each edited one
def _code_text(suffix: str, text: str) -> tuple[list[str], set[str]]:
    return _plan_cached("code", f"{suffix}\0{text}".encode(), lambda: _code_text_of(suffix, text))


def _code_text_of(suffix: str, text: str) -> tuple[list[str], set[str]]:
    import ast

    def embedded(strings: list[str]) -> set[str]:  # `python3 -c '...import x'` in a shell line or a string
        return {m.group(1) or m.group(2) for v in strings
                for m in re.finditer(r"\bimport\s+([\w.]+)|\bfrom\s+([\w.]+)\s+import\b", v)}

    if suffix == ".sh":
        lines = [re.sub(r"(^|\s)#.*$", "", ln) for ln in text.splitlines()]
        return lines, embedded(lines)
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return text.splitlines(), embedded(text.splitlines())
    nodes = list(ast.walk(tree))  # once: a walk for each line below was 70 % of plan()
    docs = {id(n.value) for n in nodes if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)}
    strings = [n.value for n in nodes if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs]
    mods = {a.name for n in nodes if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module for n in nodes if isinstance(n, ast.ImportFrom) and n.module}
    return strings, mods | embedded(strings)


def _ci_readers(p: str, root: Path, wsp: str) -> set[str]:
    """For a file directly in ci/ (repo-relative `p`): the scripts that run or read it, transitively. A reader is a .py
    or .sh file directly in ci/ or in the workspace's tools/ (not a test_*.py: the suites are matched by _names) whose
    code (see _code_of) names the file as a word or, for a .py file, imports its module."""
    code = {}
    for d in (root / CI_DIR, root / f"{wsp}tools"):
        for f in sorted(d.iterdir()) if d.is_dir() else []:
            if f.is_file() and not (f.name.startswith("test_") and f.suffix == ".py"):
                c = _code_of(f)
                if c is not None:
                    code[f.relative_to(root).as_posix()] = c
    out, todo = set(), [p]
    while todo:
        name = Path(todo.pop()).name
        rx = re.compile(rf"(?<![\w.-]){re.escape(name)}(?![\w-])")
        for r, (strings, mods) in code.items():
            if r != p and r not in out and (any(rx.search(v) for v in strings)
                                             or name.endswith(".py") and name[:-3] in mods):
                out.add(r)
                if r.startswith(CI_DIR):
                    todo.append(r)
    return out


def _names_file(names: set[str], p: str) -> bool:
    """Whether a suite's names (see _names) name file `p`: its file name, a path ending in it, or (a .py file) the
    module it imports."""
    name = Path(p).name
    return any(n == name or n.endswith("/" + name) for n in names) or (name.endswith(".py") and Path(p).stem in names)


def _toml_ids(path: Path) -> set[str]:
    """The ids one item file of a `X.d/` directory defines: the keys of its second-level tables (`[ast.rules.<id>]`,
    `[planted_features.expect] "<id>" = ...`) and every `name` of an array of tables (`[[layer]] name = ...`)."""
    import tomllib
    try:
        doc = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    return _doc_ids(doc)


def _doc_ids(doc: dict) -> set[str]:
    """The ids of one parsed item file (see _toml_ids)."""
    ids: set[str] = set()
    for v in doc.values():
        if isinstance(v, dict):
            for w in v.values():
                if isinstance(w, dict):
                    ids.update(w)
        elif isinstance(v, list):
            ids.update(t["name"] for t in v if isinstance(t, dict) and isinstance(t.get("name"), str))
    return ids


def _item_file_ids(root: Path, path: str, here: Path) -> set[str] | str:
    """The ids item file `path` (repo-relative; `here` is its copy in this tree) of a `X.d/` directory names on either
    side of the edit: its stem, the ids it defines here (_doc_ids), and, when PLAN_BASE_ENV names a merge base, the ids
    it defined there, so a test that exercises a renamed or removed rule id still runs. Without a base only this
    tree's side is read (coral-next's shard 0 runs the selection without one). A side that does not parse returns the
    reason the full list runs: its ids are unknown."""
    import tomllib
    texts: list[tuple[str, bytes]] = []
    if here.is_file():
        texts.append(("this tree", here.read_bytes()))
    base = os.environ.get(PLAN_BASE_ENV, "")
    if base:
        old = subprocess.run(["git", "-C", str(root), "show", f"{base}:{path}"], capture_output=True)
        if old.returncode == 0:
            texts.append(("the merge base", old.stdout))
    ids = {Path(path).stem}
    for side, raw in texts:
        try:
            ids |= _doc_ids(tomllib.loads(raw.decode("utf-8")))
        except ValueError as e:  # UnicodeDecodeError and TOMLDecodeError
            return f"it does not parse at {side} ({e})"
    return lint_harness.with_family(ids)


# plan()'s parse results (_names per file, _Source over the suite's files), kept on disk keyed by the files' bytes and
# this file's own (the code computing them), so the many plan() runs of one control run (test_bar.py's ControlSelection
# runs lint_controls.sh --dry-run about 300 times, each a fresh process) parse each unchanged file once: without it plan()
# takes about 1 s, two thirds of it these AST walks, and ControlSelection 402 s of a 450 s lint-tests step.
# CORAL_PLAN_CACHE names the directory ("" turns the cache off); a cache that cannot be read or written computes.
def _plan_cache_dir() -> Path | None:
    d = os.environ.get("CORAL_PLAN_CACHE")
    if d is None:
        d = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "coral-test-lint-plan")
    return Path(d) if d else None


_PLAN_READ: dict[Path, bytes] = {}  # what this process read or wrote of the cache, pickled: each caller gets a value of its own


@functools.lru_cache(maxsize=None)
def _this_file():
    """SHA-256 with this file's bytes in it, once a process: a plan makes a thousand keys that start with them."""
    import hashlib
    me = Path(__file__).resolve().read_bytes()
    return hashlib.sha256(len(me).to_bytes(8, "little") + me)


def _plan_cached(kind: str, key: bytes, compute):
    """compute(), or its pickled result from an earlier run with the same `kind` and `key` (plus this file's bytes)."""
    import pickle
    d = _plan_cache_dir()
    if d is None:
        return compute()
    h = _this_file().copy()
    for part in (kind.encode(), key):
        h.update(len(part).to_bytes(8, "little") + part)
    f = d / f"{kind}-{h.hexdigest()}.pickle"
    try:
        raw = _PLAN_READ.get(f) or f.read_bytes()
        value = pickle.loads(raw)
        _PLAN_READ[f] = raw
        return value
    except Exception:  # absent, truncated by a crash, or written by another Python: compute it again
        pass
    value = compute()
    _PLAN_READ[f] = pickle.dumps(value)
    try:
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f".{f.name}.{os.getpid()}"
        tmp.write_bytes(_PLAN_READ[f])
        os.replace(tmp, f)
    except OSError:
        pass
    return value


def _names(path: Path) -> set[str]:
    """What a suite names as an input: its string literals (docstrings aside) and the modules it imports."""
    try:
        raw = path.read_bytes()
    except OSError:
        return set()
    return _plan_cached("names", raw, lambda: _names_of(raw))


def _names_of(raw: bytes) -> set[str]:
    import ast
    try:
        tree = ast.parse(raw.decode("utf-8"))
    except (SyntaxError, ValueError):
        return set()
    docs = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)}
    out = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
           and id(n) not in docs}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out.update(a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.module:
            out.add(n.module)
    return out


def _pinned_readers_change(root: Path, path: str, pins: set[str]) -> set[str]:
    """The files among `pins` (file names) that other tests of Python file `path` (repo-relative) name than at the merge
    base (as _files_named_change reads it). plan() picks tests, not files, for an edit of a named file, so one more test
    naming a file the suite already named changes what a selection test pins."""
    base = os.environ.get(PLAN_BASE_ENV, "") or "HEAD"
    old = subprocess.run(["git", "-C", str(root), "show", f"{base}:{path}"], capture_output=True)
    new = root / path
    was = _test_file_names(old.stdout, pins) if old.returncode == 0 else set()
    now = _test_file_names(new.read_bytes(), pins) if new.is_file() else set()
    return {f for _, f in was ^ now}


def _test_file_names(raw: bytes, pins: set[str]) -> set[tuple[str, str]]:
    """(test, or the class for its shared code; a file of `pins`) for every file a test names in a string, itself or
    through this file's own helpers and constants (found by name, as _Source does; docstrings aside)."""
    import ast
    try:
        tree = ast.parse(raw.decode("utf-8"))
    except (SyntaxError, ValueError):
        return set()
    docs = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)}
    units: list[tuple[str, bool, set[str], set[str]]] = []  # (name, a test or shared code, the files, the names used)
    for owner, n in [("", n) for n in tree.body if not isinstance(n, ast.ClassDef)] + \
            [(c.name, n) for c in tree.body if isinstance(c, ast.ClassDef) for n in c.body]:
        used = {x.id if isinstance(x, ast.Name) else x.attr for x in ast.walk(n) if isinstance(x, (ast.Name, ast.Attribute))}
        files = {Path(x.value).name for x in ast.walk(n) if isinstance(x, ast.Constant) and isinstance(x.value, str)
                 and id(x) not in docs and "\n" not in x.value} & pins
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            shared = bool(owner) and n.name.startswith(("__", "setUp", "tearDown"))
            top = shared or n.name.startswith("test")
            units.append((f"{owner}.{n.name}" if top and not shared else owner if shared else n.name, top, files, used))
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            units += [(t.id, False, files, used) for x in targets for t in ast.walk(x) if isinstance(t, ast.Name)]
    helpers: dict[str, list[tuple[set[str], set[str]]]] = {}
    for name, top, files, used in units:
        if not top:
            helpers.setdefault(name, []).append((files, used))
    out = set()
    for name, top, files, used in units:
        if top:
            seen, todo, got = set(), list(used), set(files)
            while todo:
                u = todo.pop()
                if u not in seen:
                    seen.add(u)
                    for f, more in helpers.get(u, ()):
                        got |= f
                        todo += more
            out |= {(name, f) for f in got}
    return out


def _suite_names(path: Path) -> set[str]:
    """What a suite names (_names), over its split files too: tools/test_<name>.py and every .py file in
    tools/<name>_tests/ (a runner holds no test; its files do)."""
    out = _names(path)
    d = path.parent / f"{path.stem[len('test_'):]}_tests"
    if path.stem.startswith("test_") and d.is_dir():
        for f in sorted(d.glob("*.py")):
            out |= _names(f)
    return out


def _suite_parts(path: Path) -> list[tuple[set[str], list[str] | None]]:
    """A suite's files with what each names (_names) and the test ids it alone selects: the runner
    (tools/test_<name>.py) and every shared file of tools/<name>_tests/ (its harness, or a test_*.py file defining no
    test) with None, the whole suite; each other test_*.py file there with the ids it defines (_split_file_ids). A suite
    not split this way is one part, None."""
    out: list[tuple[set[str], list[str] | None]] = [(_names(path), None)]
    d = path.parent / f"{path.stem[len('test_'):]}_tests"
    if path.stem.startswith("test_") and d.is_dir():
        for f in sorted(d.glob("*.py")):
            ids = _split_file_ids(f) if f.name.startswith("test_") else []
            out.append((_names(f), ids or None))
    return out


# The harness's names for the whole suite (lint_harness.py: the glob over lint_tests/test_*.py and what reads every
# file it finds). A control that uses one reads every control file, so an added or edited control file selects it
# (PlantedNames, which scans every control file, refuses one that plants a real type name).
SUITE_SCAN_NAMES = {"control_files", "suite_files", "layout_problems", "LINT_TESTS"}


class _Source:
    """The suite's code units (every file of sources(), read as one program), for attributing a source site to the
    tests that run it. A site is (file, line). A unit is a test method, or a named helper (a module-level def or
    assignment, a non-test method) whose users are found by name in any of the files, or a class's shared code
    (class-level statements, setUp and the like) that every test of the class and its subclasses runs. A site in any
    other module-level code cannot be attributed."""

    def __init__(self):
        key = b"".join(str(p).encode() + b"\0" + p.read_bytes() + b"\0" for p in sources())
        self.__dict__.update(_plan_cached("source", key, lambda: vars(_Source._parsed(object.__new__(_Source)))))
        self._mros: dict[str, frozenset[str]] = {}
        # The live classes (never cached: they are this process's objects).
        loader = unittest.defaultTestLoader
        self.classes = {**{n: getattr(lint_harness, n) for n in self.bases if isinstance(getattr(lint_harness, n, None), type)},
                        **cases()}
        self.cases = {c for c in self.bases if self._is_case(c) and c in self.classes
                      and loader.getTestCaseNames(self.classes[c])}

    def _parsed(self) -> "_Source":
        import ast
        self.docs: set[tuple[str, int]] = set()  # docstrings and other bare string statements: not code
        self.idents: dict[tuple[str, int], set[str]] = {}  # site -> the names and attributes its code uses
        self.strings: list[tuple[tuple[str, int], str]] = []
        self.bases: dict[str, list[str]] = {}
        self.file_of: dict[str, str] = {}  # class -> the file defining it
        self.units: list[tuple[str, int, int, str, str]] = []  # (file, first, last, kind, name); kind test|name|class
        self.manifest_edits: set[tuple[str, int]] = set()
        self.member_plants: set[tuple[str, int]] = set()  # of those, the ones that only add a `members` entry
        self.text: dict[str, list[str]] = {}  # file -> its lines
        for path in sources():
            f = str(path)
            self.text[f] = path.read_text(encoding="utf-8").splitlines()
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for n in ast.walk(tree):
                if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
                    self.docs.update((f, ln) for ln in range(n.lineno, n.end_lineno + 1))
            for n in ast.walk(tree):
                if isinstance(n, (ast.Name, ast.Attribute)):
                    self.idents.setdefault((f, n.lineno), set()).add(n.id if isinstance(n, ast.Name) else n.attr)
                elif isinstance(n, ast.Import):  # `import cap_delta` inside a test: it runs that tool's code
                    self.idents.setdefault((f, n.lineno), set()).update(a.name.split(".")[0] for a in n.names)
                # a call `X.edit("Cargo.toml", ...)` (also write, append, remove) changes a copied tree's root manifest
                if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                        and n.func.attr in ("edit", "write", "append", "remove")
                        and n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == "Cargo.toml"):
                    self.manifest_edits.add((f, n.lineno))
                    if n.func.attr == "edit" and len(n.args) > 1 and isinstance(n.args[1], ast.Constant) \
                            and n.args[1].value == MEMBERS_OPEN:
                        self.member_plants.add((f, n.lineno))
            self.strings += [((f, n.lineno), n.value) for n in ast.walk(tree)
                             if isinstance(n, ast.Constant) and isinstance(n.value, str) and (f, n.lineno) not in self.docs]
            for top in tree.body:
                if isinstance(top, ast.ClassDef):
                    self.file_of[top.name] = f
                    self.bases[top.name] = [b.id for b in top.bases if isinstance(b, ast.Name)] + \
                        [b.attr for b in top.bases if isinstance(b, ast.Attribute)]
                    for st in top.body:
                        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            if st.name.startswith("test"):
                                self.units.append((f, st.lineno, st.end_lineno, "test", f"{top.name}.{st.name}"))
                            elif st.name.startswith("__") or st.name.startswith(("setUp", "tearDown")):
                                self.units.append((f, st.lineno, st.end_lineno, "class", top.name))
                            else:
                                self.units.append((f, st.lineno, st.end_lineno, "name", st.name))
                        else:
                            self.units.append((f, st.lineno, st.end_lineno, "class", top.name))
                    self.units.append((f, top.lineno, top.lineno, "class", top.name))  # decorators, bases
                elif isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self.units.append((f, top.lineno, top.end_lineno, "name", top.name))
                elif isinstance(top, (ast.Assign, ast.AnnAssign)):
                    targets = top.targets if isinstance(top, ast.Assign) else [top.target]
                    # `A, (B, C) = ...` names each of A, B and C (their users are found by name, as for `A = ...`)
                    for t in [n for t in targets for n in ast.walk(t)]:
                        if isinstance(t, ast.Name):
                            self.units.append((f, top.lineno, top.end_lineno, "name", t.id))
        return self

    def _is_case(self, c: str) -> bool:
        return c == "TestCase" or any(self._is_case(b) for b in self.bases.get(c, []))

    def _mro(self, c: str) -> frozenset[str]:
        if c not in self._mros:
            self._mros[c] = frozenset({c}).union(*(self._mro(b) for b in self.bases.get(c, [])))
        return self._mros[c]

    def tests_of(self, cls: str) -> set[str]:
        """Every test id run for a class: its own and inherited tests, in it and in every concrete subclass."""
        return {f"{c}.{t}" for c in self.cases if cls in self._mro(c)
                for t in unittest.defaultTestLoader.getTestCaseNames(self.classes[c])}

    def dependency_controls(self) -> set[str]:
        """The test ids of DEPENDENCY_CONTROLS: a class's all, or the one named; a name that no test has is an error, not an empty choice."""
        got = set()
        for name in DEPENDENCY_CONTROLS:
            cls, _, test = name.partition(".")
            ids = {i for i in self.tests_of(cls) if not test or i == name}
            assert ids, f"DEPENDENCY_CONTROLS names {name}, and no test is called so"
            got |= ids
        return got

    def tests_in_file(self, f: str) -> set[str]:
        """Every test id a control file's classes run (a control file imports no other, so no class elsewhere
        derives from one of them)."""
        return set().union(*(self.tests_of(c) for c, cf in self.file_of.items() if cf == f))

    def all_tests(self) -> set[str]:
        return set().union(*(self.tests_of(c) for c in self.cases))

    def suite_scans(self) -> set[str]:
        """The tests that read every control file (PlantedNames' scan for real type names, SuiteLayout's checks): the
        tests of the control files whose code uses one of SUITE_SCAN_NAMES, the harness's globs over lint_tests/, or a
        string naming that directory or its `test_*.py` glob."""
        controls = {str(f) for f in lint_harness.control_files()}
        lines = {site for site, ids in self.idents.items() if site[0] in controls and SUITE_SCAN_NAMES & ids}
        lines |= {site for site, v in self.strings if site[0] in controls and ("lint_tests" in v or v == "test_*.py")}
        return self.tests_for_lines(lines) or set()

    def unit_at(self, site: tuple[str, int]) -> tuple[str, str] | None:
        f, line = site
        best = None
        for uf, first, last, kind, name in self.units:
            if uf == f and first <= line <= last and (best is None or last - first < best[0]):
                best = (last - first, kind, name)
        return best and best[1:]

    def tests_for_lines(self, lines: set[tuple[str, int]]) -> set[str] | None:
        """The tests that run code at these sites (docstring lines ignored), or None when one is in unattributable
        module-level code."""
        out: set[str] = set()
        controls = {str(f) for f in lint_harness.control_files()}
        names: list[tuple[str, str]] = []  # (a helper or constant, the file that defines it)
        for site in lines - self.docs:
            u = self.unit_at(site)
            if u is None and site[0] in controls and re.fullmatch(r"import \w+", self.text[site[0]][site[1] - 1]):
                out |= self.tests_in_file(site[0])  # a tool that a control file imports at its head: no other file sees it by that line
                continue
            if u is None:
                return None
            kind, name = u
            if kind == "test":
                c, t = name.split(".")
                out |= {i for i in self.tests_of(c) if i.endswith("." + t)}
            elif kind == "class":
                out |= self.tests_of(name)
            else:
                names.append((name, site[0]))
        seen: set[tuple[str, str]] = set()
        while names:  # helpers: every unit that names one runs it (transitively)
            n, home = names.pop()
            if (n, home) in seen:
                continue
            seen.add((n, home))
            for f, first, last, kind, name in self.units:
                if home in controls and f in controls and f != home:
                    continue  # no control file imports another (layout_problems()): the same name there is another thing
                if name == n or not any(n in self.idents.get((f, ln), ()) for ln in range(first, last + 1)):
                    continue
                if home in controls and f != home:  # the harness or the runner names it: a method that a class of
                    out |= self.tests_in_file(home)  # `home` overrides at most, so only that file's tests run it
                elif kind == "test":
                    c, t = name.split(".")
                    out |= {i for i in self.tests_of(c) if i.endswith("." + t)}
                elif kind == "class":
                    out |= self.tests_of(name)
                else:
                    names.append((name, f))
            if n in self.bases:
                out |= self.tests_of(n)
        return out

    def readers_of(self, name: str) -> set[tuple[str, int]]:
        """Sites that name file `name` (a string that is the name or a path ending in it) or, for a .py file, use the
        module it is imported as."""
        out = {site for site, v in self.strings if v == name or v.endswith("/" + name)}
        if name.endswith(".py"):
            out |= {site for site, ids in self.idents.items() if name[:-3] in ids}
        return out

    def feature_readers(self) -> set[str]:
        """The tests that read the feature table of every manifest: a new feature that no list classifies turns main red,
        so a bar of a manifest edit runs the control that says so."""
        own = {str(f) for f in lint_harness.control_files()}
        return self.tests_for_lines({site for site in self.string_lines("features", exact=True) if site[0] in own}) or set()

    def lint_sh_gate_runs(self) -> set[tuple[str, int]]:
        """Sites that run lint.sh past its `tools` branch (so its gates run the tools/ scripts it calls): every site
        naming lint.sh whose line does not pass `"tools"`."""
        return {(f, ln) for (f, ln) in self.readers_of("lint.sh") if '"tools"' not in self.text[f][ln - 1]}

    def tools_dir_readers(self) -> set[tuple[str, int]]:
        """Sites in a control file that use the tools/ directory (`HERE`) or their own location (`__file__`) without
        naming one file there on the same line (`HERE / "fmt_check.sh"` names one; `rust_readers(HERE)` reads them
        all): any tools/ file may be read there. The runner's and the harness's uses are setup (`lint.sh tools`, WS)."""
        controls = {str(f) for f in lint_harness.control_files()}
        one_file = re.compile(r"[\w.-]+\.\w+")
        named = {site for site, v in self.strings if one_file.fullmatch(v)}
        return {site for site, ids in self.idents.items()
                if site[0] in controls and {"HERE", "__file__"} & ids and site not in named and site not in self.docs}

    def root_manifest_edit_lines(self) -> set[tuple[str, int]]:
        """The sites that change the workspace-root manifest of a copied tree: a call `X.edit("Cargo.toml", ...)`
        (also write, append, remove) whose first argument is that one file name."""
        return set(self.manifest_edits)

    def string_lines(self, key: str, exact: bool) -> set[tuple[str, int]]:
        return {site for site, v in self.strings if (v == key if exact else key in v)}

    def dir_lines(self, d: str, rel: str) -> set[tuple[str, int]]:
        """Sites whose strings name directory `d` or its file `rel`. A string that is the path of one file in `d`
        (`d/x.toml`) names only that file, not the directory: a helper that reads one rule file is not run again
        for every edit to the others."""
        one_file = re.compile(rf"(?:^|/){re.escape(d)}/([^/{{}}*]+)$")
        return {site for site, v in self.strings
                if d in v and ((m := one_file.search(v)) is None or m.group(1) == Path(rel).name)}


# What starts a lint tool, in the harness: the pinned tools (`lint.sh tools`), verus-lint's command and parse cache, the
# cargo-coral build and the rule-kind and warm-cache runs that use them.
LINT_TOOL_NAMES = frozenset({"tools", "vla_cmd", "parse_cache", "cargo_coral", "kinds", "warm_cache"})


def lint_free(ids: list[str]) -> list[str]:
    """The tests among `ids` that start no lint tool: no code they run (lint_harness's setup aside) uses a name of
    LINT_TOOL_NAMES in the harness, starts a process in a control file (`subprocess`, beyond its import) or runs
    lint.sh past its `tools` branch. They read the configuration and the tree as files (a rule list against its
    witnesses, the suite's layout), take seconds and need no installed tool, so tools/bar.sh runs the selected ones
    before merge (LINT_CONTROLS_NO_LINT=1 in lint_controls.sh) and leaves the rest to coral-main-tests. Derived from
    the source (_Source), so a new check needs no list. Fail closed: when such a site is in code no test can be
    attributed to, none is lint-free."""
    src = _Source()
    harness = str(lint_harness.LINT_TESTS / "lint_harness.py")
    controls = {str(f) for f in lint_harness.control_files()}
    seeds = {site for site, idents in src.idents.items() if site[0] == harness and LINT_TOOL_NAMES & idents}
    seeds |= {(f, ln) for (f, ln), idents in src.idents.items() if f in controls and "subprocess" in idents
              and not src.text[f][ln - 1].lstrip().startswith(("import ", "from "))}
    seeds |= src.lint_sh_gate_runs()
    runs_lint = src.tests_for_lines(seeds)
    if runs_lint is None:
        return []
    return [i for i in ids if i not in runs_lint]


def promoted(paths: list[str], root: Path = WS.parent) -> set[str] | str:
    """The tests the pre-merge bar runs with their lint tool although they start one (beside lint_free()'s, tools/bar.sh
    LINT_CONTROLS_NO_LINT=1): those whose code holds an exact file anchor (anchor_sites(): a file a control reads, edits
    or plants into by its path) that `paths` (repo-relative) edits outside tools/, those naming a file `paths` deletes
    (deleted_sites()), and those naming an id that an edited config/lint-rules/ rule file defines here or at the merge base
    (_item_file_ids); a control file's own sites only (a path or
id in the harness reaches every control). Such a control plants against the edited
    file or rule, so the edit can break it, and it takes seconds. And DEPENDENCY_CONTROLS, when a crate's manifest in `paths` changes a dependency table
    (dependencies_change); those that say the name of a crate that is gone, put together from pieces too (crate_name_sites); and those that read a folder to which such a manifest comes, or from which it goes (folder_readers). Not BASELINE (bar.sh's lint step lints the tree itself), not a directory or manifest
    anchor (a tree a control copies whole: every such control). Derived from the source, so a new control needs no
    list. The reason when a site cannot be attributed or a rule file does not parse (then none is promoted)."""
    src = _Source()
    sites = anchor_sites()
    wsp = WS.relative_to(root).as_posix() + "/"
    lines: set[tuple[str, int]] = set()
    linked = False  # a crate's dependency line changed
    read: SuiteNames | None = None
    if any(p.startswith(wsp) and Path(p[len(wsp):]).parts[0] not in TOOL_ROOTS for p in paths):
        read = suite_names()
        lines |= set(lost_sites(read.found))  # what a control plants in is gone: this diff renamed, moved or rewrote it
    for p in paths:
        if not p.startswith(wsp):
            continue
        rel = p[len(wsp):]
        if rel.startswith("config/lint-rules/") and rel.endswith(".toml"):
            ids = _item_file_ids(root, p, root / p)
            if isinstance(ids, str):
                return f"{p}: {ids}"
            for i in ids:
                lines |= src.string_lines(i, exact=True)
        elif rel.endswith("/Cargo.toml"):
            linked = linked or dependencies_change(root, p)
        elif Path(rel).parts[0] not in TOOL_ROOTS and not rel.endswith(("/", "Cargo.toml")):
            # a deleted or moved file too: a control that plants into it fails once it is gone
            lines |= set(sites.get(rel, ())) | (set(deleted_sites(rel, read)) if is_deleted(rel) else set())
    # Only a control file's own sites, and of each site only the tests of the classes that file defines: a path or
    # rule id in the harness (a list every control runs through) is no evidence that a control plants against it, and
    # a module constant (`RULE`, `TOP`) is found by name in every file that has one of its own.
    lines |= {site for at in folder_readers(root, paths, sites).values() for site in at}
    lines |= crate_name_sites(paths, root)
    lines |= set(stale_sites(lost_paths([p for p in paths if not p.startswith(f"{wsp}tools/lint_tests/")], root)))
    own = {str(f): src.tests_in_file(str(f)) for f in lint_harness.control_files()}
    tests: set[str] = src.dependency_controls() if linked else set()
    for f, ln in lines - src.docs:
        if f not in own:
            continue
        t = src.tests_for_lines({(f, ln)})
        if t is None:
            return f"{f}:{ln} is module-level code no test can be attributed to"
        tests |= t & own[f]
    return tests - src.tests_of(BASELINE)


def _split_suite(p: str, suites: list[str]) -> tuple[str, Path] | None:
    """(suite, path) when repo-relative `p` is a file of a split suite other than this one: `<dir>/<name>_tests/<file>`
    with `<dir>/test_<name>.py` in `suites` (tools/test_bar.py's bar_tests/, for one). Else None."""
    path = Path(p)
    d = path.parent
    if not d.name.endswith("_tests") or d.name == "lint_tests":
        return None
    suite = (d.parent / f"test_{d.name[:-len('_tests')]}.py").as_posix()
    return (suite, path) if suite in suites else None


def _split_file_ids(path: Path) -> list[str]:
    """The test ids one split-suite file defines, read from its source (_text_ids)."""
    return _text_ids(path.read_text(encoding="utf-8"))


def _split_files(path: Path) -> list[Path]:
    """The files of a suite split as tools/<name>_tests/ beside its runner tools/test_<name>.py."""
    return sorted((path.parent / f"{path.stem[len('test_'):]}_tests").glob("*.py")) if path.stem.startswith("test_") else []


def _text_ids(text: str, line: int | None = None) -> list[str]:
    """The test ids a test file's text defines: `<PART_OF>.test_x` for a part of a split class (a class holding
    `PART_OF = "<Class>"`), `<Class>.test_x` for a test case class (one with a base). With `line`, only the test whose
    code holds it, if one does."""
    return [i for i, first, last in _plan_cached("ids", text.encode(), lambda: _text_tests(text)) if line is None or first <= line <= last]


def _text_tests(text: str) -> list[tuple[str, int, int]]:
    """Each test id of _text_ids with the first and last line of its code."""
    import ast
    out = []
    for c in ast.parse(text).body:
        if not isinstance(c, ast.ClassDef):
            continue
        part = next((st.value.value for st in c.body if isinstance(st, ast.Assign) and len(st.targets) == 1
                     and isinstance(st.targets[0], ast.Name) and st.targets[0].id == "PART_OF"
                     and isinstance(st.value, ast.Constant)), None)
        owner = part or (c.name if c.bases else None)
        if owner:
            out += [(f"{owner}.{n.name}", n.lineno, n.end_lineno) for n in c.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test")]
    return out


def _gone_ids(root: Path, path: str) -> set[str]:
    """The test ids, and the classes with no test left, that the edit of test file `path` (repo-relative) renames or
    removes, against the merge base in PLAN_BASE_ENV or HEAD (as _classes_change). A side that does not parse gives
    none: the file's own suite fails on it."""
    base = os.environ.get(PLAN_BASE_ENV, "") or "HEAD"
    old = subprocess.run(["git", "-C", str(root), "show", f"{base}:{path}"], capture_output=True, text=True)
    try:
        was = set(_text_ids(old.stdout)) if old.returncode == 0 else set()
        now = set(_split_file_ids(root / path)) if (root / path).is_file() else set()
    except SyntaxError:
        return set()
    return (was - now) | ({i.split(".")[0] for i in was} - {i.split(".")[0] for i in now})


# The tool pins (lint.sh sources them before its `tools` branch), read against the merge base: a changed pin selects the
# full list, a comment edit BASELINE.
TOOL_PINS = "lint-tools.env"

# The known-red list (known_red.py): an edit selects the tests its added, changed or removed entries name, read against
# the merge base (the entry's id is `<suite>::<Class.test>`). known_red.py's own check runs on every list run.
KNOWN_RED = "tools/lint_tests/known_red.toml"


# A pinned tool that judges no crate's code, so another version of it changes no lint rule's verdict: its name in
# lint-tools.env (`<NAME>_GIT`, `<NAME>_REV`, and what `lint.sh tools` prints) -> the lint.sh gates that run it.
# verus-lint and cargo-strata are not here: the controls read their findings.
NARROW_PINS = {"VERUS_MUTANTS": ("sites", "mutate", "manual")}
# The two that judge code -> the words by which a suite, or the script that it tests, starts one.
JUDGING_PINS = {"VERUS_LINT": ("verus-lint" + "-ast", "VERUS_LINT" + "_AST"), "CARGO_STRATA": ("cargo-" + "strata", "CARGO_" + "STRATA")}


def starts_tool(suite: Path, words: tuple[str, ...]) -> bool:
    """Whether a suite, a file of its folder `<name>_tests/` or the script that it tests has one of these words."""
    name = suite.stem.removeprefix("test_")
    files = [suite, suite.with_name(f"{name}.py"), *sorted((suite.parent / f"{name}_tests").glob("*.py"))]
    return any(w in f.read_text(errors="replace") for f in files if f.is_file() for w in words)


def rules_judged_anew(old: str, new: str, rules: Path) -> set[str] | str:
    """The rule instances (the ids in the files of `rules`) whose kind the versions of verus-lint that the two texts of the pins
    name judge by other code; or why it can be all."""
    import tomllib

    import lint_tool_kinds
    (url, was), (now_url, now) = (tuple((re.findall(rf"(?m)^VERUS_LINT_{k}=(\S+)", t) or [""])[0] for k in ("GIT", "REV")) for t in (old, new))
    if not url or url != now_url or not was or not now:
        return "another repository of the tool"
    kinds = lint_tool_kinds.changed(url, was, now)
    if isinstance(kinds, str):
        return kinds
    found = {(i, r.get("kind")) for f in sorted(rules.glob("*.toml")) for i, r in tomllib.loads(f.read_text()).get("ast", {}).get("rules", {}).items()}
    return {i for i, kind in found if kind in kinds}


def pins_change(old: str | None, new: str | None) -> set[str] | str:
    """The pinned tools (`<NAME>` of `<NAME>_GIT` and `<NAME>_REV`; any other line whole) whose lines change in
    lint-tools.env, comments aside; or why that cannot be told (a side missing)."""
    if old is None or new is None:
        return "lint-tools.env is missing on one side"
    lines = lambda text: {s for ln in text.splitlines() if (s := re.sub(r"(^|\s)#.*$", "", ln).strip())}
    return {re.sub(r"_(?:GIT|REV)$", "", ln.split("=", 1)[0]) if "=" in ln else ln for ln in lines(old) ^ lines(new)}


def known_red_change(old: str | None, new: str | None) -> set[str] | str:
    """The ids (`<suite>::<Class.test>`) of the known_red.toml entries added, changed or removed between two texts, or
    why they cannot be read."""
    import tomllib

    def entries(text: str | None) -> dict[str, dict]:
        if text is None:
            return {}
        return {str(r.get("id")): r for r in tomllib.loads(text).get("red", [])}
    try:
        a, b = entries(old), entries(new)
    except (tomllib.TOMLDecodeError, AttributeError, TypeError) as e:
        return f"known_red.toml does not parse ({e})"
    return {i for i in set(a) | set(b) if a.get(i) != b.get(i)}


def plan(paths: list[str], suites: list[str], root: Path = WS.parent,
         unread: list[str] | None = None) -> tuple[str | None, dict[str, list[str]]]:
    """Which entries of the control list (`suites`, repo-relative test files, this one among them) a change to
    `paths` (repo-relative) can affect. Returns (reason, {}) when the full list must run, else (None, selection):
    suite -> test ids to run, [] meaning the whole suite.

    A path that is gone (deleted, or the old name of a move) selects, whatever it was, every test whose code names it or a
    directory that went with it, in this suite and in the others (ci/named_paths.py: glued pieces too, comments not): the
    one test that holds the name, or every test of the file when its shared code does.

    A .rs file or a crate's Cargo.toml also selects the tests that read every .rs file, or every crate, of the real tree
    (READS_EVERY_SOURCE, READS_EVERY_CRATE), whatever else it selects.

    A path is attributed when it is
      - a suite's own file: that suite;
      - a control file of this suite (lint_tests/test_*.py): the tests of the classes it defines (nothing when it is
        deleted or defines none); any other file under lint_tests/ (the shared harness): this whole suite;
      - a file of another split suite (`<dir>/<name>_tests/` beside a listed `<dir>/test_<name>.py`, such as
        tools/bar_tests/): a test_*.py file selects that suite's tests it defines (_split_file_ids), any other file
        there (its harness) the whole suite;
      - for each of these, when the edit renames or removes a test id or a class (_gone_ids): also every test here and
        in the other suites that names it;
      - for each of these, when the edit makes the file name other files of the repository than before
        (_files_named_change), or other tests of it name a file that class names (_pinned_readers_change), and for a
        workflow file added or removed: also the FIXTURE_SUITES real-tree class;
      - for the last two, when the edit adds or removes a class (a new file adds its own; _classes_change): also the
        FIXTURE_SUITES real-tree class (test_bar.py's ControlSelection), which pins what this function picks;
      - an item file of one of ITEM_DIRS (config/lint-rules/, config/planted-faults/,
        config/layers/: one rule, control or layer per file): the tests here whose code names the directory or one of
        the ids the file defines in this tree or at the merge base in PLAN_BASE_ENV (see _item_file_ids: a renamed or
        removed id still selects its tests), plus BASELINE, and every other suite that names the directory; a side
        that does not parse selects the full list;
      - a doc (TOOLS_DOC_SUFFIXES) in a directory under tools/ (_tools_data_dir): only every other suite that names
        the directory; when none does, nothing (no control reads it; `unread`);
      - a data file in a directory under tools/ (see _tools_data_dir): the tests here whose code names the directory
        or one of the ids the file defines (_toml_ids, its stem, its name up to the first "."), plus BASELINE, and
        every other suite that names the directory; when nothing names the directory, the full list;
      - a tool `<dir>/<stem>.<ext>` with a `<dir>/test_<stem>.py` in the list that lint.sh does not run, or one in
        LINT_SH_TOOLS_OUTSIDE_THE_CONTROLS: that suite, the tests here whose code names the tool or the lint.sh gate
        that runs it, and every other suite that names it;
      - a Rust file of cargo-coral (under CLI_SOURCE): the tests here whose code names one of CLI_NAMES, plus BASELINE,
        CLI_SUITES and every other suite that names the file;
      - a control anchor (see anchors()): the tests here whose code holds that anchor, plus BASELINE (the anchored file
        is part of the tree Clean lints, so a selection is never empty); a file the diff deletes is one when a control
        names it (deleted_sites()); and, for any file in a crate, the controls whose finder finds nothing in this tree
        (lost_sites()): what they plant in was renamed, moved out of its crate or rewritten; and, for a crate's manifest, those that say a crate's name which it took away, put together from pieces too (crate_name_sites());
      - a crate's Cargo.toml (not the workspace root's, not a lint tool's: _plain_tools_crate): the tests anchored on
        it (a test names a crate by its directory, see anchor_sites()), plus BASELINE and MANIFEST_SUITES, and
        DEPENDENCY_CONTROLS when a dependency table changes (dependencies_change), and the tests that read every
        manifest's features when a feature comes or goes (features_change);
      - a source or manifest of a proc-macro crate or of a crate that depends on one, and the workspace's manifest when it renames a
        crate: PROC_MACRO_CONTROL, beside what the rules here select;
      - a Cargo.lock outside the workspace root (cargo writes it for a crate outside the workspace, such as the SDK
        consumer test; no lint gate reads it): the tests anchored on it and the suites that name it, possibly none;
      - .verus-mutants.toml, when its edit (against the merge base in PLAN_BASE_ENV) adds, changes or removes only
        per-control entries (affected.py's mutants_config_change): BASELINE, the tests here naming the file, and for
        each such entry what its own item file config/planted-faults/<id>.toml would select (with the other suites that
        name that directory). A shared setting selects the tests here that use verus-mutants, this file or that
        directory, and the suites that name them; a side that does not parse, or no merge base, the full list.
        A suite that names only the file (test_bar.py: a path bar.sh routes, in fixture configs of its own) reads no
        entry of the real one, so it is not selected;
      - strata.toml (STRATA_CONFIG): BASELINE, the tests here that run cargo-strata on the tree's configuration, and
        the suites that name the file;
      - verus-lint.toml (LINT_CONFIG), read against the merge base in PLAN_BASE_ENV (lint_config_change): BASELINE when
        only comments change; when a value does (which files are test code, which rule files load), this suite whole
        and the suites that name the file. A side that does not parse or no base selects the full list;
      - deny.toml (DENY_CONFIG): the tests here and the suites that name it, possibly none (`unread`); the full list once
        lint.sh reads it or runs the report that does (DENY_REPORT);
      - the workspace-root Cargo.toml, when its edit touches only `members` and `exclude` entries, `[profile.*]`
        tables and `[workspace.dependencies]` entries (root_manifest_change): BASELINE, MANIFEST_SUITES (test_hygiene
        checks the generated dependency block), the tests here that edit the root manifest
        (other than to add a `members` entry, while the text they add it after is there), each named crate's
        manifest as above, and for each workspace-wide part (ROOT_WIDE_KINDS) the tests here and the suites holding a
        string that names it ("profile", "members"/"exclude", "workspace.dependencies" or the external dependency's
        name); a `members` glob or an `exclude` entry runs this suite whole (controls plant crates under the globs),
        except an added glob over a directory the merge base does not have (_new_dir_glob): its crates in this tree
        count as literal entries, plus the tests here naming the directory or its last part and the suites naming
        the directory.
        Any other root edit (workspace.package, lints, [patch], resolver, a lint tool's crate)
        selects the full list.
      - tools/lint.sh, read against the merge base in PLAN_BASE_ENV by gate (lint_sh_change): BASELINE, the tests
        here that run lint.sh's gates, the tests here naming an edited gate, the tests and suites naming a file whose
        presence in lint.sh's code it changes, and what an edit of each tools/ script the edited gates run selects. An
        edit it cannot pin to gates (setup, the trailer, a shared section, an unparsable side, no base) selects the
        full list;
      - tools/lint-tools.env (TOOL_PINS), read against the merge base in PLAN_BASE_ENV (pins_change), by the tool whose
        pin changes; always BASELINE, the tests here that read the file and the tests of the suites that say the tool's name
        (lint_controls.sh then runs the controls that start a tool before the merge too):
        verus-lint: the tests of each rule of a kind that the two versions judge by other code (lint_tool_kinds.py), as an
        edit of the rule's file selects them, and the suites that run the tool whole; this whole suite when the change
        is under every rule or cannot be read;
        cargo-strata: the tests here that run it on the tree's configuration, and the suites that run it whole;
        a tool that judges no code (NARROW_PINS: verus-mutants): the tests here that run it or lint.sh's gates, or name
        one of its gates;
        any other pin: every suite, but of a FIXTURE_SUITES suite, which no lint tool runs in, only the test files
        naming the file. A missing side or no base selects the full list;
      - tools/lint_tests/known_red.toml (KNOWN_RED), read against the merge base (known_red_change): the tests its
        added, changed or removed entries name, nothing else; an entry naming no listed suite, a side that does not
        parse or no base selects the full list;
      - a workflow file (.github/workflows/<name>; no control runs one): the suites and tests here that name it,
        possibly none;
      - a file directly in ci/ (no control runs one; bar.sh's py-tests runs a script's own ci/test_<stem>.py): for it
        and each CI script that runs or reads it (_ci_readers), the suites naming it or importing it, its own
        ci/test_<stem>.py when listed, and the tests here that name it; plus, for each gate tool in tools/ that runs or
        reads one, what an edit of that tool selects (the full list when that does), except a FIXTURE_SUITES suite
        that edit selects whole: of it only its real-tree class, and only when the path is a CI script. CI_ENVIRONMENT (the CI image
        every control runs in) selects the full list; CI_ENTRY (in-image.sh) adds BASELINE;
      - any other script or data file in a directory below tools/ (_tools_subdir_file: tools/cli/policy/verus-lint.toml,
        tools/hardware/lease-kit/models.tsv): the tests here and the suites naming its directory, a path to it or
        its own name, and what an edit of each gate tool in tools/ that names it selects; none naming it, nothing
        (`unread`). A script lint.sh names, or one in a directory a control names (code beside data the controls
        read), selects the full list;
      - any other file directly in tools/ (bar.sh, publish.py, consumers.toml, ...): BASELINE, the suites and tests
        here that name it (or import it), the tests that read tools/ by pattern (tools_dir_readers), and, when lint.sh
        runs it, the tests that run lint.sh's gates; except what lint.sh reads before its `tools` branch returns
        (every control runs that) and the control list's runner (CONTROL_RUNNER), which select the full list.
    Any file below the workspace root also selects the suites naming it or a directory of three or more parts above it.
    One (in a directory other than tools/, or an offline tool's crate) that no control anchors
    selects the suites naming it or its directory (a data folder that one test of another suite reads). A path no control reads selects nothing
    and is listed in `unread`: such a file no suite names either, such as a doc or a design note; a doc under tools/ no
    suite's directory
    names; a file outside the workspace none of the above takes. The bar runs only what a diff's files select; the full
    list (coral-next gates-lint-controls, coral-main-tests) runs every control whatever the diff (a design
    doc's edit must not: that takes minutes of a bar). Anything else (a configuration root, a file directly in coral/, a
    ci/ subdirectory, a shared harness file), and any path whose
    attributed tests reach code this file cannot attribute, selects the full list (fail closed). A selection may be
    empty: `--plan` then prints "none"."""
    here = Path(__file__).resolve()
    me = here.relative_to(root.resolve()).as_posix() if root.resolve() in here.parents else None
    wsp = WS.relative_to(root.resolve()).as_posix() + "/" if root.resolve() in WS.parents else ""
    lint_sh = [ln for ln in (HERE / "lint.sh").read_text().splitlines() if not ln.lstrip().startswith("#")]
    sel: dict[str, set[str] | None] = {}  # None: the whole suite
    src = _Source()
    sites = None
    read: SuiteNames | None = None  # what the controls name: it parses the whole suite, so once, whatever the paths
    names = {s: _suite_names(root / s) for s in suites}
    parts = {s: _suite_parts(root / s) for s in suites}

    def take(suite: str, tests: set[str] | None) -> None:
        if sel.get(suite, set()) is None or tests is None:
            sel[suite] = None
        else:
            sel[suite] = sel.get(suite, set()) | tests

    def take_named(suite: str, names_it) -> None:
        # Another suite that names an input (`names_it(names)`): whole when its runner or a shared file names it, else
        # the tests of the split files naming it (tools/bar_tests/: release_build.py is named by one file of 42).
        tests: set[str] = set()
        for nm, ids in parts[suite]:
            if names_it(nm):
                if ids is None:
                    take(suite, None)
                    return
                tests |= set(ids)
        if tests:
            take(suite, tests)

    def take_readers(reads_it) -> None:
        # The tests of the other suites whose names read a path, less FIXTURE_SUITES' real-tree class: it holds paths as
        # this function's inputs and reads none of them.
        for s in suites:
            if s == me:
                continue
            cls = next((c for q, c in FIXTURE_SUITES.items() if wsp + q == s), None)
            hits = [ids for nm, ids in parts[s] if reads_it(nm)]
            ids = {i for part in hits for i in part or () if cls is None or not i.startswith(cls + ".")}
            if any(part is None for part in hits) or ids:
                take(s, None if any(part is None for part in hits) else ids)

    def tool_users(tools: set[str]) -> set[tuple[str, int]]:
        # The sites of the controls that run one of these NARROW_PINS tools (by its name in the harness's table; `tools`
        # itself fills that table for every control), run lint.sh's gates or name a gate that uses the tool.
        lines = {s for t in tools for s in src.string_lines(t, exact=True) if src.unit_at(s) != ("name", "tools")}
        lines |= src.lint_sh_gate_runs()
        for g in {g for t in tools for g in NARROW_PINS[t]}:
            lines |= src.string_lines(g, exact=True)
        return lines

    def take_fixture_classes() -> None:
        # The real-tree selection tests (FIXTURE_SUITES: test_bar.py's ControlSelection) pin what plan() picks; a new
        # control class can change that (one reading tools/ by pattern joins every tools/ edit's picks).
        for s, cls in FIXTURE_SUITES.items():
            if wsp + s in suites:
                take(wsp + s, {i for _, ids in parts[wsp + s] for i in ids or () if i.startswith(cls + ".")})

    def fixture_pins() -> set[str]:
        # The files the real-tree selection tests name: what an edit of one selects may be pinned there. A name that many
        # directories have is left out (COMMON_FILES): a control naming some lib.rs says nothing about the pinned one. A name
        # that two files have stays in: counted as unknown, a second .verus-mutants.toml took its tests away.
        named = {Path(n).name for s, cls in FIXTURE_SUITES.items() for nm, ids in parts.get(wsp + s, ())
                 if any(i.startswith(cls + ".") for i in ids or ()) for n in nm if "\n" not in n}
        ls = subprocess.run(["git", "-C", str(root), "ls-files"], capture_output=True, text=True).stdout.splitlines()
        return named & {Path(f).name for f in ls} - COMMON_FILES

    def take_gone(p: str) -> None:
        # A renamed or removed test id: every test naming it as a string (a selection test pins ids) fails until it
        # names the new one. A class name counts alone or before a dot, not inside a longer word.
        gone = _gone_ids(root, p)
        names_it = lambda v: any(v == g or v.startswith(g + ".") or ("." in g and g in v) for g in gone)
        if not gone:
            return
        for s in suites:
            if s != me:
                take_named(s, lambda nm: any(map(names_it, nm)))
        if me is not None and (tests := src.tests_for_lines({site for site, v in src.strings if names_it(v)})):
            take(me, tests)

    controls = f"{wsp}tools/lint_tests/"
    unread = [] if unread is None else unread
    if lost := lost_paths(paths, root):
        # A test that names a path the change deleted or moved away fails, whatever else the path selects below.
        for s in suites:
            for f in [root / s, *_split_files(root / s)] if s != me else ():
                text = f.read_text(encoding="utf-8") if f.is_file() else ""
                for _, line in named_paths.sites(text, lost):
                    take(s, set(_text_ids(text, line) or _text_ids(text)) or None)
        for f, line in stale_sites(lost) if me is not None else ():
            take(me, (src.tests_for_lines({(f, line)}) or set()) & src.tests_in_file(f) or src.tests_in_file(f))
    rust = [p for p in paths if p.startswith(wsp) and p.endswith((".rs", "/Cargo.toml"))]
    if wsp + PROC_MACRO_CONTROL[0] in suites and rust:
        dirs = proc_macro_dirs(root / wsp)
        if dirs is None or f"{wsp}Cargo.toml" in rust and renames_a_crate(root / wsp / "Cargo.toml") or any(p.startswith(f"{wsp}{d}/") for p in rust for d in dirs):
            take(wsp + PROC_MACRO_CONTROL[0], {PROC_MACRO_CONTROL[1]})
    for s, ids in whole_tree_tests(rust, suites, root).items():
        take(s, ids)
    for listers in crate_listers(root, rust, suites).values():
        for s, ids in listers.items():
            take(s, ids)
    for p in paths:
        if Path(p).name.startswith("test_") and p.endswith(".py") and p.startswith(f"{wsp}tools/"):
            take_gone(p)
        # A suite's file that names other files than before, or a workflow added or removed, changes what plan() picks.
        if (p in suites or p.startswith(controls) or _split_suite(p, suites)) and p.endswith(".py") and \
                (_files_named_change(root, p) or _pinned_readers_change(root, p, fixture_pins())) or \
                p.startswith(WORKFLOWS) and _added_or_removed(root, p):
            take_fixture_classes()
        if p in suites:
            take(p, None)
            continue
        if p == f"{wsp}{KNOWN_RED}":
            sides = _base_and_head(root, p)
            change = sides if isinstance(sides, str) else known_red_change(sides[1], sides[2])
            if isinstance(change, str):
                return f"{p} changed: {change}", {}
            for i in sorted(change):
                suite, sep, test = i.partition("::")
                if not sep or suite not in suites or not test:
                    return f"{p} changed: entry {i!r} names no listed suite's test", {}
                take(suite, {test})
            continue
        if p == f"{wsp}tools/{TOOL_PINS}":
            sides = _base_and_head(root, p)
            change = sides if isinstance(sides, str) else pins_change(sides[1], sides[2])
            if isinstance(change, str):
                return f"{p} changed: {change}", {}
            for s in suites if change <= set(NARROW_PINS) | set(JUDGING_PINS) else ():
                if s != me:  # the tests that say a tool's name: one that says the file's alone has it as a path, and one on stand-ins (FIXTURE_SUITES) reads a pin only when it says both
                    both = s in {wsp + f for f in FIXTURE_SUITES}
                    take_named(s, lambda nm, both=both: any(t in n for n in nm for t in change) and (not both or any(TOOL_PINS in n for n in nm)))
            for tool in sorted(change & set(JUDGING_PINS)):
                for s in suites:
                    if s != me and s not in {wsp + f for f in FIXTURE_SUITES} and starts_tool(root / s, JUDGING_PINS[tool]):
                        take(s, None)
                if tool == "VERUS_LINT":
                    ids = rules_judged_anew(sides[1], sides[2], WS / RULES_AT)
                    if isinstance(ids, str):
                        print(f"plan: {p}: every control, for another version of verus-lint can change every rule: {ids}", file=sys.stderr)
                        if me is not None:
                            take(me, None)
                        continue
                    print(f"plan: {p}: the rules that the new version of verus-lint judges by other code: {' '.join(sorted(ids)) or 'none'}", file=sys.stderr)
                    lines = {x for i in lint_harness.with_family(ids) for x in src.string_lines(i, exact=True)}
                else:
                    lines = src.string_lines(STRATA_CONFIG, exact=True)
                tests = src.tests_for_lines(lines | src.readers_of(TOOL_PINS))
                if tests is None:
                    return f"{p} changed: a control it reaches is module-level code here", {}
                if me is not None:
                    take(me, tests)
            change -= set(JUDGING_PINS)
            if not change <= set(NARROW_PINS):
                # a pin that no rule here knows: every suite whole, but of one that runs on stand-ins for the tools
                # (FIXTURE_SUITES; lint_controls.sh runs it with no lint tool to find) only what reads this file
                for s in suites:
                    if s in {wsp + f for f in FIXTURE_SUITES}:
                        take_named(s, lambda nm: any(TOOL_PINS in n for n in nm))
                    else:
                        take(s, None)
                continue
            if change:
                # the controls that use the tool, and the suites that read this file
                tests = src.tests_for_lines(tool_users(change) | src.readers_of(TOOL_PINS))
                if tests is None:
                    return f"{p} changed: a control it reaches is module-level code here", {}
                if me is not None:
                    take(me, tests)
            if me is not None:
                take(me, src.tests_of(BASELINE))
            continue
        if p.startswith(controls) and me is not None:
            path = root / p
            if Path(p).parent.as_posix() + "/" == controls and Path(p).name.startswith("test_") and p.endswith(".py"):
                tests = src.tests_in_file(str(path.resolve())) if path.is_file() else set()
                # and the scans that read every control file (an added, edited or removed one changes what they read)
                tests |= src.suite_scans()
                if tests:  # an empty selection would read as the whole suite
                    take(me, tests)
                if _classes_change(root, p):
                    take_fixture_classes()
                if wsp + RULE_CONTROLS in suites:
                    take(wsp + RULE_CONTROLS, None)
            else:
                take(me, None)
            continue
        split = _split_suite(p, suites)
        if split is not None:  # a file of another split suite (tools/<name>_tests/ beside tools/test_<name>.py)
            suite, path = split
            if path.name.startswith("test_") and path.suffix == ".py":
                tests = set(_split_file_ids(root / p)) if (root / p).is_file() else set()
                if tests:  # an empty selection would read as the whole suite
                    take(suite, tests)
                if path.parent.name == "bar_tests" and _classes_change(root, p):  # a new bar_tests file or class
                    take_fixture_classes()
            else:
                take(suite, None)
            continue
        if wsp and p == f"{wsp}Cargo.toml":
            change = root_manifest_change(root, p)
            if isinstance(change, str):
                return f"{p} changed: {change}", {}
            members, dirs, wide, fresh = change
            keys = {k for kind in wide for k in ROOT_WIDE_KINDS[kind]} | wide.get("dependencies", set())
            # A glob over a new directory: a test here naming the directory (or its last part, a path built in
            # parts) or a suite naming the directory may plant a crate there.
            fresh_keys = {k for d in fresh for k in (d, d.rsplit("/", 1)[-1])}
            if me is not None:
                take(me, src.tests_of(BASELINE))
                # A plant that adds a `members` entry works the same beside any entries, while its text is there.
                lines = src.root_manifest_edit_lines()
                if MEMBERS_OPEN in (root / p).read_text(encoding="utf-8"):
                    lines -= src.member_plants
                lines |= {site for site, v in src.strings if any(_names_key(k, v) for k in keys | fresh_keys)}
                tests = src.tests_for_lines(lines)
                if tests is None:
                    return f"{p} changed: a control it reaches is module-level code here", {}
                take(me, None if "members" in wide else tests)
            for s in suites:
                if s != me:
                    take_named(s, lambda nm: any(_names_key(k, n) for k in keys | fresh for n in nm))
            for s in MANIFEST_SUITES:
                if wsp + s in suites:
                    take(wsp + s, None)
            sites = anchor_sites() if sites is None else sites
            hits = {f"{d}/Cargo.toml" for d in members | dirs} & set(sites)
            offs = [o for a in hits for o in sites[a]]
            tests = src.tests_for_lines(set(offs))
            if tests is None:
                return f"{p} changed: a control it reaches is module-level code here", {}
            if tests and me is not None:
                take(me, tests)
            continue
        if p == f"{wsp}{MUTANTS_CONFIG}":
            change = mutants_change(root, p)
            if isinstance(change, str) and change.startswith("a shared setting changed"):
                # A setting of verus-mutants, which judges no crate's code (NARROW_PINS): the controls that use the tool,
                # this file or its item files (the diff may change entries too), and the suites that name them; of a
                # suite that runs in repositories of its own (FIXTURE_SUITES), what names this file.
                tests = src.tests_for_lines(tool_users({"VERUS_MUTANTS"}) | src.string_lines(MUTANTS_CONFIG, exact=False)
                                            | src.string_lines(MUTANTS_DIR, exact=False))
                if tests is None:
                    return f"{p} changed: a control it reaches is module-level code here", {}
                if me is not None:
                    take(me, src.tests_of(BASELINE) | tests)
                for s in suites:
                    if s != me:
                        keys = (MUTANTS_CONFIG,) if s in {wsp + f for f in FIXTURE_SUITES} else (MUTANTS_CONFIG, MUTANTS_DIR)
                        take_named(s, lambda nm, keys=keys: any(k in n for n in nm for k in keys))
                continue
            if isinstance(change, str):
                return f"{p} changed: {change}", {}
            # Each entry is attributed as if it were its own item file config/planted-faults/<id>.toml (below), plus the
            # tests here that name this file; a removed entry too (a test may name its id). Clean lints the tree with
            # the edited file, so a malformed entry fails there.
            lines = src.string_lines(MUTANTS_CONFIG, exact=True)
            for i in {k.split(":", 1)[1] for k in change[0] | change[1]}:
                lines |= src.dir_lines(MUTANTS_DIR, f"{MUTANTS_DIR}/{i}.toml") | src.string_lines(i, exact=True)
            tests = src.tests_for_lines(lines)
            if tests is None:
                return f"{p} changed: a control it reaches is module-level code here", {}
            if me is not None:
                take(me, src.tests_of(BASELINE) | tests)
            for s in suites:
                if s != me and change != (set(), set()):
                    take_named(s, lambda nm: MUTANTS_DIR in nm)
            continue
        if p == f"{wsp}{STRATA_CONFIG}":
            # Only cargo-strata reads it (verus-lint and the planted controls never do): the tests that run cargo-strata
            # with the tree's configuration (Tree.strata and its users), BASELINE, and the suites naming the file.
            tests = src.tests_for_lines(src.string_lines(STRATA_CONFIG, exact=True))
            if tests is None:
                return f"{p} changed: a control it reaches is module-level code here", {}
            if me is not None:
                take(me, src.tests_of(BASELINE) | tests)
            for s in suites:
                if s != me:
                    take_named(s, lambda nm: _names_file(nm, p))
            continue
        if p == f"{wsp}{LINT_CONFIG}":
            sides = _base_and_head(root, p)
            change = sides if isinstance(sides, str) else lint_config_change(sides[1], sides[2])
            if isinstance(change, str):
                return f"{p} changed: {change}", {}
            if me is not None:
                take(me, None if change else src.tests_of(BASELINE))
            for s in suites:
                if s != me and change:
                    take_named(s, lambda nm: _names_file(nm, p))
            continue
        if p == f"{wsp}{DENY_CONFIG}" and not any(n in ln for ln in lint_sh for n in (DENY_CONFIG, DENY_REPORT)):
            before = {k: (None if v is None else set(v)) for k, v in sel.items()}
            tests = src.tests_for_lines(src.readers_of(DENY_CONFIG))
            if tests is None:
                return f"{p} changed: a control it reaches is module-level code here", {}
            if tests and me is not None:
                take(me, tests)
            take_readers(lambda nm: _names_file(nm, p))
            if sel == before:
                unread.append(p)
            continue
        if p == f"{wsp}tools/{LINT_SH}":
            sides = _base_and_head(root, p)
            change = sides if isinstance(sides, str) else lint_sh_change(sides[1], sides[2])
            if isinstance(change, str):
                return f"{p} changed: {change}", {}
            gates, tools, files = change
            # BASELINE, the tests that run lint.sh's gates (a broken section breaks the whole script), the tests here
            # naming a changed gate or a file whose presence in lint.sh changed, the suites naming such a file, and what
            # a change to each script the changed sections run would select.
            lines = src.lint_sh_gate_runs()
            for g in gates:
                lines |= src.string_lines(g, exact=True)
            for f in files:
                lines |= src.readers_of(f)
            tests = src.tests_for_lines(lines)
            if tests is None:
                return f"{p} changed: a control it reaches is module-level code here", {}
            if me is not None:
                take(me, src.tests_of(BASELINE) | tests)
            for s in suites:
                if s != me:
                    take_named(s, lambda nm: any(_names_file(nm, f) for f in files))
            for t in sorted(tools):
                why, sub = plan([f"{wsp}tools/{t}"], suites, root)
                if why is not None:
                    return f"{p} changed: its edited gates {sorted(gates)} run {t}, and {why}", {}
                for s, ids in sub.items():
                    take(s, set(ids) or None)
            continue
        if wsp and p.startswith(CI_HOOKS_DIR):
            hooks = [s for s in CI_HOOK_SUITES if s in suites]
            if not hooks:
                return f"{p} changed: none of its suites ({', '.join(CI_HOOK_SUITES)}) is in the list", {}
            for s in hooks:
                take(s, None)
            continue
        if wsp and p.startswith(CI_DIR) and p.endswith(".md"):
            # A page about ci/ runs nowhere: as a doc in the workspace root below. (Else ci/README.md selects the full list: a list
            # in this file has the word README.md.)
            take_readers(lambda nm: p in nm)
            if wsp + MARKDOWN_SUITE in suites:
                take(wsp + MARKDOWN_SUITE, None)
            continue
        if wsp and p.startswith(CI_DIR) and "/" not in p[len(CI_DIR):]:
            # A CI script: the suites naming it or a CI script that reads it (with their own ci/test_<stem>.py), the
            # tests here naming one, and what an edit of each gate tool that runs or reads one selects.
            if Path(p).name in CI_ENVIRONMENT:
                return f"{p} changed: every control runs inside it (the CI image)", {}
            if Path(p).name in CI_ENTRY and me is not None:
                take(me, src.tests_of(BASELINE))
            # A suite's runners (ci/run_ci_tests.py's SUITES, ci/py_suites.py) name it to run it: an edit of the suite
            # changes no runner's behavior, and the bar's test lane runs the edited suite itself (ci/py_suites.py,
            # ci/run_ci_tests.py --base). So a ci/test_*.py selects only what names it, not its runners' readers.
            is_suite = Path(p).name.startswith("test_") and p.endswith(".py")
            readers = set() if is_suite else _ci_readers(p, root, wsp)
            ci_files = {p} | {r for r in readers if r.startswith(CI_DIR)}
            lines = set()
            for f in ci_files:
                own = (Path(f).parent / f"test_{Path(f).stem}.py").as_posix()
                if own in suites:
                    take(own, None)
                lines |= src.readers_of(Path(f).name)
                for s in suites:  # as for a tool: its name or module (a path ending in it is a fixture's input)
                    if s != me:
                        take_named(s, lambda nm: {Path(f).name, Path(f).stem} & nm)
            tests = src.tests_for_lines(lines)
            if tests is None:
                return f"{p} changed: a control it reaches is module-level code here", {}
            if tests and me is not None:
                take(me, tests)
            fixture = {wsp + s: cls for s, cls in FIXTURE_SUITES.items() if wsp + s in suites}
            for r in sorted(readers - ci_files):
                reason, more = plan([r], suites, root)
                if reason is not None:
                    return f"{p} changed: {r} runs or reads it, and {reason}", {}
                for s, t in more.items():
                    if s in fixture and not t:  # whole through the tool: its real-tree class only (FIXTURE_SUITES)
                        if _code_of(root / p) is not None:
                            take(s, {i for _, ids in parts[s] for i in ids or () if i.startswith(fixture[s] + ".")})
                        continue
                    take(s, set(t) if t else None)
            continue
        tool_suite = (Path(p).parent / f"test_{Path(p).stem}.py").as_posix()
        in_lint_sh = p.startswith(wsp) and any(Path(p).name in ln for ln in lint_sh)
        outside = p == f"{wsp}tools/{Path(p).name}" and Path(p).name in LINT_SH_TOOLS_OUTSIDE_THE_CONTROLS
        if tool_suite not in suites and not in_lint_sh and _own_job_dir(root, p, suites):
            # A file of a tools/ directory whose suites all run in their own job, none here (tools/trace/): the
            # controls naming the file by name, else none. Not by stem (a stem is often a plain word), and not the full
            # list (nearly all of a bar's time).
            name = Path(p).name
            lines = src.string_lines(name, exact=True) if me is not None else set()
            tests = src.tests_for_lines(lines) if lines else set()
            if tests is None:
                return f"{p} changed: a control it reaches is module-level code here", {}
            before = {k: (None if v is None else set(v)) for k, v in sel.items()}
            if tests:
                take(me, tests)
            for s in suites:
                if s != me:
                    take_named(s, lambda nm: name in nm)
            if sel == before:
                unread.append(p)
            continue
        if tool_suite in suites and Path(p).stem != "lint" and (not in_lint_sh or outside):
            take(tool_suite, None)  # a tool its own suite tests, outside the lint gate or untested by its controls
            if me is not None and p.startswith(wsp):
                lines = src.string_lines(Path(p).name, exact=True)
                for ln in lint_sh:  # `step <gate> python3 .../<tool>`: the tests naming that gate
                    m = re.match(r"\s*step\s+(\S+)\s", ln)
                    if m and Path(p).name in ln:
                        lines |= src.string_lines(m.group(1), exact=True)
                if Path(p[len(wsp):]).parent == Path("tools"):
                    lines |= src.tools_dir_readers()
                tests = src.tests_for_lines(lines)
                if tests is None:
                    return f"{p} changed: a control it reaches is module-level code here", {}
                if tests:
                    take(me, tests)
            for s in suites:
                if s not in (me, tool_suite):
                    take_named(s, lambda nm: {Path(p).name, Path(p).stem} & nm)
            continue
        plain = _plain_input(p, wsp)
        if plain is not None:
            if isinstance(plain, str):
                return f"{p} changed: {plain}", {}
            lines = src.readers_of(Path(p).name)
            if plain:  # lint.sh runs it: the tests that run lint.sh's gates run it too
                lines |= src.lint_sh_gate_runs()
            if me is not None and p.startswith(wsp):  # a file of the tree Clean lints, and of tools/
                take(me, src.tests_of(BASELINE))
                lines |= src.tools_dir_readers()
            tests = src.tests_for_lines(lines)
            if tests is None:
                return f"{p} changed: a control it reaches is module-level code here", {}
            if tests and me is not None:
                take(me, tests)
            for s in suites:
                if s != me:
                    take_named(s, lambda nm: _names_file(nm, p))
            continue
        if not p.startswith(wsp):
            unread.append(p)  # outside the workspace and none of the above: no control reads it
            continue
        rel = p[len(wsp):]
        ap = WS / rel
        parent = Path(rel).parent
        lines: set[tuple[str, int]] = set()
        others: list[str] = []  # strings that select another suite whole
        if parent.as_posix() in ITEM_DIRS and rel.endswith(".toml"):
            ids = _item_file_ids(root, p, ap)
            if isinstance(ids, str):
                return f"{p} changed: {ids}", {}
            lines |= src.dir_lines(parent.as_posix(), rel)
            for i in ids:
                lines |= src.string_lines(i, exact=True)
            if me is not None:
                take(me, src.tests_of(BASELINE))
            others.append(parent.as_posix())
            # A test may name the one file it reads by its path (test_sign_homes.py reads tcb-inventory.toml:
            # an edit of that file has to select it).
            take_readers(lambda nm, p=p, rel=rel: p in nm or rel in nm)
        elif rel.startswith(CLI_SOURCE) and rel.endswith(".rs"):
            for k in CLI_NAMES:
                lines |= src.string_lines(k, exact=False)
            if me is not None:
                take(me, src.tests_of(BASELINE))
            for s in CLI_SUITES:
                if wsp + s in suites:
                    take(wsp + s, None)
            others += [rel, p]
        elif (doc_dir := _tools_data_dir(rel, TOOLS_DOC_SUFFIXES)) is not None:
            # A doc beside the data (config/consumers/README.md): it changes no lint verdict (lint.sh's hygiene gate checks
            # the paths it names), so only the suites that read the directory run; none reading it, nothing runs.
            others += _folder_names(doc_dir)
            if not [s for s in suites if s != me and set(others) & names[s]]:
                unread.append(p)  # a doc no suite reads
                continue
        elif (data_dir := _tools_data_dir(rel)) is not None:
            r = Path(rel)
            # The directory must be named first: a file's stem or ids matching a literal of some control (a planted
            # function named like the file) is no evidence that the control reads a directory it never names.
            lines |= src.string_lines(_folder_names(data_dir)[-1], exact=False)
            others += _folder_names(data_dir)
            named = [s for s in suites if s != me and set(others) & names[s]]
            if not lines - src.docs and not named:
                return f"{p} changed: no control names its directory {data_dir.as_posix()}", {}
            for i in _toml_ids(ap) | {r.stem, r.name.split(".", 1)[0]} if r.suffix == ".toml" else {r.stem}:
                lines |= src.string_lines(i, exact=True)
            if me is not None:
                take(me, src.tests_of(BASELINE))
        else:
            sites = anchor_sites() if sites is None else sites
            # not a root file (the configurations) or the lint tools (tools/, tools/cli/): those run all. The other
            # crates under tools/ feed neither lint.sh nor the controls: they are attributed like any crate.
            narrow = len(Path(rel).parts) > 1 and (Path(rel).parts[0] not in TOOL_ROOTS or _plain_tools_crate(rel))
            read = suite_names() if read is None and narrow else read
            if narrow and me is not None and (lost := [*lost_sites(read.found), *(crate_name_sites([p], root) if rel.endswith("/Cargo.toml") else ())]):
                tests = src.tests_for_lines(set(lost))  # what they plant in is gone: this diff may have taken it
                if tests is None:
                    return f"{p} changed: a control it reaches is module-level code here", {}
                take(me, src.tests_of(BASELINE) | tests)
            if narrow and rel not in sites and is_deleted(rel) and (gone := deleted_sites(rel, read)):
                sites = {**sites, rel: gone}  # a control names the file this diff deletes
            hit = [a for a in sites if narrow and (a == rel or a.endswith("/") and rel.startswith(a))]
            # A suite naming the file, or a directory of three or more parts above it (runtime/execution/src), reads it,
            # whether or not a control here anchors it too: test_hygiene.py plants in the engine's session files.
            above = {rel, *(d.as_posix() for d in Path(rel).parents if len(d.parts) >= 3)} if narrow else set()
            over = [s for s in suites if s != me and any(n.rstrip("/") in above for n in names[s])]
            for s in over:
                take_named(s, lambda nm, above=above: any(n.rstrip("/") in above for n in nm))
            if narrow and Path(rel).name == "Cargo.toml":
                # a crate manifest changes the real dependency graph and metadata every control's tree is copied
                # from; the controls compare against that tree's own findings, and Clean checks the tree itself
                if me is not None:
                    take(me, src.tests_of(BASELINE))
                    if dependencies_change(root, p):
                        take(me, src.dependency_controls())
                    if features_change(root, p):
                        take(me, src.feature_readers())
                for s in MANIFEST_SUITES:
                    if wsp + s in suites:
                        take(wsp + s, None)
            elif narrow and Path(rel).name == "Cargo.lock":
                others += [rel, p]  # cargo's own output for a crate outside the workspace: only what names it
            elif not hit and narrow:
                # a file below the workspace root, outside tools/ or in a crate there that is no lint tool (it feeds
                # neither lint.sh nor the controls; the bar's test lane runs the edited crate's own tests), that
                # no control anchors: the suites naming it or its directory read it (a data folder that one test
                # of another suite reads); none naming it, no control reads it (a doc, an offline crate's test file)
                d = Path(rel).parent.as_posix()

                # A doc's neighbors are other docs: only the directory or the file itself names it.
                doc = rel.endswith(".md")

                def reads_it(nm: set[str], d: str = d, rel: str = rel, doc: bool = doc) -> bool:
                    return any(n in (rel, d) or (n in (f"{d}/", f"{wsp}{rel}") if doc else n.startswith(d + "/")) for n in nm)

                if not over and not [s for s in suites if s != me and reads_it(names[s])]:
                    unread.append(p)
                    continue
                if doc:
                    take_readers(reads_it)
                    continue
                for s in suites:
                    if s != me:
                        take_named(s, reads_it)
                continue
            elif not hit and _tools_subdir_file(rel):
                # A script or data file below a tools/ directory : the tests and suites whose code names its directory, or a path to
                # the file, or (its name being its own, not also a file directly in the workspace root, as
                # verus-lint.toml is) its name, and what an edit of each gate tool in tools/ that names it selects.
                # Code beside data the controls read (tools/old-name-rules/planted.py) keeps the full list. None
                # naming it, no control reads it. A script lint.sh runs keeps the full list too: gate tools are looked
                # for in tools/*.py only. But a test suite that it runs (its kbuild step) is run whole by the gate itself, and
                # the controls run that step with a stand-in: it selects the tests that run lint.sh's gates, as a tool
                # directly in tools/ does (else each kernel change runs the full list).
                r, d = Path(rel), Path(rel).parent
                own_name = not (WS / r.name).exists()

                def reads_it(nm: set[str], r: Path = r, d: Path = d, own: bool = own_name) -> bool:
                    return any(n.rstrip("/") == d.name or n.rstrip("/").endswith(d.as_posix())
                               or n.endswith(f"{d.name}/{r.name}") or own and n.lstrip("/") == r.name for n in nm)

                strings = {v for site, v in src.strings if site not in src.docs}
                in_code = r.suffix in (".py", ".sh")
                dirs = {n for n in strings if n.rstrip("/") == d.name or n.rstrip("/").endswith(d.as_posix())}
                run_by_lint = any(re.search(rf"(?<![\w.-]){re.escape(r.name)}(?![\w-])", ln) for ln in lint_sh)
                suite = run_by_lint and r.name.startswith("test_") and r.suffix == ".py"
                if in_code and (dirs or run_by_lint and not suite):
                    return f"{p} changed: code {'lint.sh runs' if run_by_lint else 'in a directory a control names'}", {}
                before = {k: (None if v is None else set(v)) for k, v in sel.items()}
                lines |= {site for site, v in src.strings if site not in src.docs and reads_it({v})}
                if suite:
                    lines |= src.lint_sh_gate_runs()
                take_readers(reads_it)
                for t in sorted(HERE.glob("*.py")):
                    if t.name.startswith("test_") or t.name in {Path(q).name for q in paths}:
                        continue
                    code = _code_of(t)
                    if code is not None and any(n.endswith(f"{d.name}/{r.name}") for n in code[0]):
                        reason, more = plan([f"{wsp}tools/{t.name}"], suites, root)
                        if reason is not None:
                            return f"{p} changed: tools/{t.name} reads it, and {reason}", {}
                        fixture = {wsp + q: c for q, c in FIXTURE_SUITES.items() if wsp + q in suites}
                        for q, ids in more.items():
                            if q not in fixture or ids:
                                take(q, set(ids) if ids else None)
                if not lines and sel == before:
                    unread.append(p)
                    continue
            elif not hit and rel.endswith(".md"):
                # A doc in the workspace root: no lint tool or control reads its text but MARKDOWN_SUITE, and the suites
                # that name it by its path. The full list for an edit of coral/README.md would be nearly all of its bar.
                take_readers(lambda nm: p in nm)
                if wsp + MARKDOWN_SUITE in suites:
                    take(wsp + MARKDOWN_SUITE, None)
                continue
            elif not hit and rel == "outside.lock":
                # The crates from outside, each with its version and checksum. No gate of lint.sh and no control here reads it: only the suites that name it
                # do. The full list would be nearly all of such a change's bar.
                take_readers(lambda nm: bool({p, rel} & nm))
                continue
            elif not hit:
                return f"{p} changed: no control is attributed to it", {}
            if hit and me is not None:
                take(me, src.tests_of(BASELINE))
            offs = [o for a in hit for o in sites[a]]
            lines |= set(offs)
            if hit and not lines - src.docs:
                return f"{p} changed: its anchor is only named in prose here", {}
        if lines:
            tests = src.tests_for_lines(lines)
            if tests is None:
                return f"{p} changed: a control it reaches is module-level code here", {}
            if tests and me is not None:
                take(me, tests)
        for s in suites:
            if s != me:
                take_named(s, lambda nm: set(others) & nm)
    if me in sel and sel[me] is not None and sel[me] >= src.all_tests():
        sel[me] = None
    return None, {s: sorted(t) if t is not None else [] for s, t in sel.items()}


def visible_cpus(cpu_max: Path = Path("/sys/fs/cgroup/cpu.max")) -> int:
    """The cores this run may use: the affinity count, capped by the cgroup v2 CPU quota (cpu.max, "QUOTA PERIOD" in
    microseconds, or "max PERIOD" for none), rounded up. A container started with docker --cpus N (in-image.sh caps a
    pool run that way) keeps every host core in its affinity mask, so the affinity count alone made a run on an 8-core
    pool slot of a 64-core host start 64 workers: 66 verus-lint-ast processes at about 1.2 GB each, 54 GB held by one
    run (a pool host)."""
    n = len(os.sched_getaffinity(0))
    try:
        quota, period = cpu_max.read_text().split()[:2]
        if quota != "max":
            n = min(n, max(1, -(-int(quota) // int(period))))
    except (OSError, ValueError):
        pass
    return n


def lint_threads(budget: str | None, jobs: int) -> int:
    """Rayon threads for each lint process when `jobs` tests run at once. RAYON_NUM_THREADS, if set, is this run's
    whole thread budget (coral-next sets 8 for a job, bar.sh 8 for lint-tests), else the visible cores. Each of the
    `jobs` workers gets an equal share, at least 1 and at most 2. A shared CI host runs about 30 such jobs, and a
    larger share only adds load: test_lint shard 1/2 at -j 4 took 204 s and 33 CPU-minutes with 8 threads per
    process, against 193 s and 23 CPU-minutes with 2 (one loaded 176-core host)."""
    total = int(budget) if budget and budget.isdigit() and int(budget) > 0 else visible_cpus()
    return max(1, min(2, total // max(1, jobs)))


def warm_threads(budget: str | None) -> int:
    """Rayon threads for the one cache warm-up run (lint_harness.warm_cache), which runs alone before the workers
    start: the run's whole budget (RAYON_NUM_THREADS, else visible_cpus()), at most 8."""
    total = int(budget) if budget and budget.isdigit() and int(budget) > 0 else visible_cpus()
    return max(1, min(8, total))


MANY = 150  # so many tests are about most kinds of rule
BUILD_LIMIT_S = 240  # of cargo-coral's build before the tests, which no test's limit covers


def build_tool(ids: list[str]) -> None:
    """cargo-coral, built once before the workers fork when a selected test's file asks for it, and its seconds said: built by the first
    test that asked, on a host at a third of its speed, it took that test's whole 60 s. A build that fails or
    runs over BUILD_LIMIT_S says so here, and the tests that need it fail by name as before."""
    asks = {c for c, cls in cases().items() if "cargo_coral()" in Path(inspect.getfile(cls)).read_text()}
    if not any(i.split(".")[0] in asks for i in ids):
        return
    t0 = time.monotonic()
    try:
        lint_harness.cargo_coral(BUILD_LIMIT_S)
        said = "built"
    except Exception as e:  # noqa: BLE001  any fault: the tests that need it name it
        said = f"NOT built ({(str(e) or type(e).__name__).splitlines()[0]})"
    print(f"test_lint: before the tests: cargo-coral {said} in {time.monotonic() - t0:.1f} s", flush=True)


def prepare(ids: list[str], needs_tools: bool, budget: str | None) -> None:
    """What the tests share, made once before the workers fork. needs_tools: a lint-free test needs no tool (see lint_free()); a promoted
    one does."""
    if needs_tools:
        lint_harness.tools()
    lint_harness.pristine()  # every worker shares the copy and the tool paths
    if needs_tools:
        lint_harness.parse_cache()  # lint.sh's persistent cache (else one in the pristine run dir)
        asked = [cls for name, cls in cases().items() if name in {i.split(".")[0] for i in ids}]
        few = lint_harness.rules_said(asked) if len(ids) < MANY else None
        if few is None or len(few) > lint_harness.FEW_KINDS or any("lint_harness.WARMED" in inspect.getsource(c) for c in asked):  # the last: the control of the run of every rule before the workers
            lint_harness.warm_cache(warm_threads(budget))  # any cold parse once, with the whole budget, not once per worker
        else:
            lint_harness.warm_few(warm_threads(budget), few, BASELINE in {c.__name__ for c in asked})
        build_tool(ids)


def main(argv: list[str]) -> int:
    if argv == ["--anchors"]:
        print("\n".join(anchors()))
        return 0
    if argv[:1] == ["--lint-sh-gates"] and len(argv) == 2:  # --lint-sh-gates BASE (tools/bar.sh: mutate and doc)
        rel = (HERE / LINT_SH).relative_to(WS.parent).as_posix()
        old = subprocess.run(["git", "-C", str(WS.parent), "show", f"{argv[1]}:{rel}"], capture_output=True, text=True)
        change = lint_sh_change(old.stdout if old.returncode == 0 else None, (HERE / LINT_SH).read_text())
        print(f"all\t{change}" if isinstance(change, str) else "gates\t" + " ".join(sorted(change[0])))
        return 0
    if argv[:1] == ["--folder-manifests"] and len(argv) == 2:  # --folder-manifests CHANGED_FILE (tools/bar.sh): those of folder_readers and crate_listers
        paths, suites = Path(argv[1]).read_text().split("\n"), [f.relative_to(WS.parent).as_posix() for f in sorted(HERE.glob("test_*.py"))]
        print("".join(f"{p}\n" for p in sorted({*folder_readers(WS.parent, paths, anchor_sites()), *crate_listers(WS.parent, paths, suites)})), end="")
        return 0
    if argv[:1] == ["--plan"]:  # --plan CHANGED_FILE SUITE... (tools/lint_controls.sh --changed)
        changed = [ln for ln in Path(argv[1]).read_text().splitlines() if ln.strip()]
        unread: list[str] = []
        reason, sel = plan(changed, argv[2:], unread=unread)
        if unread and reason is None:
            print(f"test_lint.py --plan: no control reads {' '.join(unread)}; coral-next gates-lint-controls runs the"
                  " full list", file=sys.stderr)
        if reason is not None:
            print(f"full\t{reason}")
        elif not sel:
            print("none\tno control reads the changed files; coral-next gates-lint-controls runs the full list")
        else:
            for suite in argv[2:]:
                if suite in sel:
                    print("\t".join([suite, *sel[suite]]))
        return 0
    jobs, names, listing, free_only, promote, last = visible_cpus(), [], False, False, None, None
    it = iter(argv)
    for a in it:
        if a in ("-j", "--jobs"):
            jobs = int(next(it))
        elif a == "--list":
            listing = True
        elif a == "--lint-free":
            free_only = True
        elif a == "--last":  # SECONDS: each test once, with at least that limit: tools/bar.sh asks so what the clock cut twice, when nothing else runs any more
            last = float(next(it))
        elif a == "--promote":
            promote = [ln for ln in Path(next(it)).read_text().splitlines() if ln.strip()]
        elif a.startswith("-"):
            sys.exit(f"usage: {sys.argv[0]} [-j N] [--list] [--last SECONDS] [--lint-free [--promote CHANGED_FILE]] [Class[.test_name] ...]"
                     f" (unknown option {a})")
        else:
            names.append(a)
    loader = unittest.defaultTestLoader
    module = case_module()
    suite = loader.loadTestsFromNames(names, module) if names else loader.loadTestsFromModule(module)

    def flat(s):
        for t in s:
            yield from (flat(t) if isinstance(t, unittest.TestSuite) else [t])

    ids = [case_id(t) for t in flat(suite)]
    needs_tools = not free_only
    if free_only:
        free = set(lint_free(ids))
        up = promoted(promote) if promote else set()
        if isinstance(up, str):
            print(f"test_lint.py: --promote: none promoted ({up})", file=sys.stderr)
            up = set()
        needs_tools = bool(up - free) and any(i in up for i in ids)
        ids = [i for i in ids if i in free or i in up]
    if listing:
        print("\n".join(ids))
        return 0
    jobs = max(1, jobs)  # not capped at len(ids): each case of a looped test is its own task
    budget = os.environ.get("RAYON_NUM_THREADS")
    os.environ["RAYON_NUM_THREADS"] = str(lint_threads(budget, jobs))
    prepare(ids, needs_tools, budget)
    start, failed, cut = time.monotonic(), [], []
    # Alone, a test may use the threads of one job.
    alone = lambda: os.environ.update(RAYON_NUM_THREADS=str(lint_threads(budget, 1)))  # noqa: E731
    for label, ok, out, secs in run_all(_run_one, ids, jobs, (lambda t: max(last, limit_of(t))) if last else limit_of, alone, last is not None):
        print(f"{label} ... {'CUT' if ok == AGAIN else 'ok' if ok else 'FAIL'} ({secs:.1f} s)", flush=True)
        lines = out.splitlines() if ok is not True else [ln for ln in out.splitlines() if "rejected as expected" in ln]
        if lines:
            print("\n".join(lines))
        if not ok:
            (cut if ok is None else failed).append(label)
    print("\n" + verdict(len(ids), time.monotonic() - start, jobs, failed, cut))
    return 1 if failed or cut else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
