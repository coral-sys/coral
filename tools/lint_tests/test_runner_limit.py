"""Lint controls: classes RunnerLimit and RealCargo (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import atexit
import collections
import contextlib
import importlib.util
import io
import multiprocessing.connection
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import lint_harness
from lint_harness import HERE


def runner():
    """tools/test_lint.py as a module: the runner under test. Not imported at the top: plan() cannot tell which tests a
    module-level use of tools/ reaches, and would run every suite for an edit there."""
    spec = importlib.util.spec_from_file_location("runner_under_test", HERE / "test_lint.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def planted(task: tuple[str, int]) -> tuple[str, int, bool, str, float, int]:
    """One planted task by its name: it answers, its process dies, or it hangs with a child process of its own."""
    name, shard = task
    if name == "dies":
        os._exit(3)
    if name == "makes":  # as Tree.shared() does: removed at exit, which a killed process never reaches
        d = tempfile.mkdtemp()
        atexit.register(shutil.rmtree, d)
        return name, shard, True, d, 0.0, 0
    if name.startswith("hangs, stopped"):
        stands_still(Path(name.split(":", 1)[1]))
    if name.startswith("hangs"):
        never_answers(subprocess.Popen(["sleep", "300"]), Path(name.split(":", 1)[1]))
    return name, shard, True, "", 0.0, 0


def never_answers(child: subprocess.Popen, says: Path) -> None:
    says.with_suffix(".new").write_text(str(child.pid))
    says.with_suffix(".new").rename(says)
    child.wait()


def stands_still(says: Path) -> None:
    """The process is stopped, and goes on a second after the runner asked for its stack: until then the signal is before it. The runner
    hears of it (`says`) only once it is stopped. (Said just before, a signal that comes between the two is taken
    first, with the process stopped before the handler's first line: no longer pending, so nobody sees that the runner has asked.)"""
    wakes = f"""if 1:
        import os, re, signal, time
        from pathlib import Path
        now = lambda key: re.search(key + r":\\s*(\\w+)", Path("/proc/{os.getpid()}/status").read_text())[1]
        while now("State") != "T": time.sleep(0.01)
        Path({str(says)!r}).write_text(str(os.getpid()))
        while not int(now("ShdPnd"), 16) >> (signal.SIGUSR1 - 1) & 1: time.sleep(0.01)
        time.sleep(1)
        os.kill({os.getpid()}, signal.SIGCONT)"""
    child = subprocess.Popen([sys.executable, "-c", wakes])
    os.kill(os.getpid(), signal.SIGSTOP)
    child.wait()
    child = subprocess.Popen(["sleep", "300"])
    child.wait()


class RunnerLimit(unittest.TestCase):
    """test_lint.py's run_tasks(): no test can hold the suite. A multiprocessing.Pool waits for ever for a task whose worker died."""

    def run_planted(self, *names: str) -> dict[str, tuple[bool, str]]:
        """The results of the tasks. The limit of 30 s is over, by the runner's own clock, once the one that hangs says that it does and the
        others have ended: a slow machine cannot make one of those late."""
        tasks, got, run = collections.deque((n, 0) for n in names), {}, runner()
        hangs = [Path(n.split(":", 1)[1]) for n in names if n.startswith("hangs")]
        over = lambda: hangs and hangs[0].exists() and len(got) == len(names) - 1
        run.time = types.SimpleNamespace(monotonic=lambda: time.monotonic() + (30.0 if over() else 0.0))
        wait = multiprocessing.connection.wait
        with mock.patch.object(multiprocessing.connection, "wait", lambda conns, left: wait(conns, min(left, 0.05))):
            for r in run.run_tasks(planted, tasks, 2, lambda _: 30.0):
                got[r[0]] = (r[2], r[3])
        return got

    def test_a_test_whose_process_dies_fails_by_name_and_the_rest_run(self):
        got = self.run_planted("a", "dies", "b", "c", "d")
        self.assertEqual({n for n, (ok, _) in got.items() if ok}, {"a", "b", "c", "d"})
        self.assertIn("ended without a result (exit code 3)", got["dies"][1])

    def test_a_test_past_its_limit_fails_with_its_stack_and_is_stopped(self):
        with tempfile.TemporaryDirectory() as d:
            pid = Path(d) / "pid"
            got = self.run_planted("a", f"hangs:{pid}", "b", "c")
            self.assertEqual({n for n, (ok, _) in got.items() if ok}, {"a", "b", "c"})
            why = got[f"hangs:{pid}"][1]
            self.assertIn("stopped after 30 s, the limit of one test", why)
            self.assertIn("never_answers", why)
            state = Path(f"/proc/{pid.read_text()}/stat")  # its child is stopped too (gone, or a zombie nobody reaped)
            for _ in range(50):
                if not state.exists() or state.read_text().rsplit(")", 1)[1].split()[0] == "Z":
                    break
                time.sleep(0.1)
            else:
                self.fail("the hung test's child process still runs")

    def test_a_test_that_gets_no_cpu_when_it_is_asked_still_says_its_stack(self):  # else the stack it says is empty
        with tempfile.TemporaryDirectory() as d:
            name = f"hangs, stopped:{d}/pid"
            why = self.run_planted("a", name)[name][1]
            self.assertIn("stopped after 30 s, the limit of one test", why)
            self.assertIn("stands_still", why)

    def test_a_worker_leaves_no_temp_directory(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(tempfile, "tempdir", d):
            got = self.run_planted("makes", "dies", f"hangs:{d}/pid")
            self.assertTrue(got["makes"][0])
            self.assertTrue(got["makes"][1].startswith(d + os.sep), got["makes"][1])
            self.assertEqual(os.listdir(d), ["pid"])

    def test_a_test_that_exits_is_a_failure(self):
        class Exits(unittest.TestCase):
            def test_it(self):
                sys.exit("planted exit")
        run = runner()
        run.cases()["Exits"] = Exits
        name, _, ok, out, _, _ = run._run_one(("Exits.test_it", 0))
        self.assertEqual((name, ok), ("Exits.test_it", False))
        self.assertIn("planted exit", out)

    def prepared(self, *ids: str, build=lambda: "exe", tools: bool = True, few: set[str] = frozenset(map(str, range(99)))) -> tuple[list[str], str]:
        """What prepare() makes for the tests `ids`, in its order, and what it prints. Not through the runner's entry point: plan() matches
        by name, and every edit of a tool would select these tests. `few`: the kinds of rule that the tests' files name."""
        run, seen, out = runner(), [], io.StringIO()
        step = lambda n, f=lambda *a: None: mock.patch.object(run.lint_harness, n, lambda *a, **k: (seen.append(n), f())[1])
        with step("tools"), step("pristine"), step("parse_cache"), step("warm_cache"), step("warm_few"), step("cargo_coral", build), contextlib.redirect_stdout(out), \
                mock.patch.object(run.lint_harness, "rules_said", lambda classes: set(few)):
            run.prepare([*ids], tools, None)
        return seen, out.getvalue()

    ALL = ["tools", "pristine", "parse_cache", "warm_cache", "cargo_coral"]

    def test_the_tool_a_test_asks_for_is_built_before_the_first_test(self):  # else the build takes that test's whole time limit
        asks, other = "PlantedScoped.test_a_dead_control_fails_after_the_fallback", "RunnerLimit.test_a_test_that_exits_is_a_failure"
        seen, out = self.prepared(other, asks)
        self.assertEqual(seen, self.ALL)
        self.assertRegex(out, r"before the tests: cargo-coral built in [0-9.]+ s")
        self.assertEqual(self.prepared(other)[0], self.ALL[:-1])  # control: no test of its file asks
        self.assertEqual(self.prepared(asks, tools=False)[0], ["pristine"])

    def test_controls_of_few_rules_have_the_unchanged_tree_linted_by_these_alone(self):
        one, few = "RunnerLimit.test_a_test_that_exits_is_a_failure", ["tools", "pristine", "parse_cache", "warm_few"]
        self.assertEqual(self.prepared(one, few={"size", "modes"})[0], few)
        self.assertEqual(self.prepared(one)[0], self.ALL[:-1])  # controls: many kinds; many tests; the control of the run of every rule
        self.assertEqual(self.prepared(*[one] * 150, few={"size"})[0], self.ALL[:-1])
        self.assertEqual(self.prepared("ParseCache.test_cache_is_warmed_before_the_workers", few={"size"})[0], self.ALL[:-1])

    def test_a_build_that_fails_is_said_and_the_tests_still_run(self):
        def broken():
            raise RuntimeError("test_lint: building cargo-coral offline failed:\nerror: x")
        seen, out = self.prepared("PlantedScoped.test_x", build=broken)
        self.assertEqual(seen, self.ALL)
        self.assertIn("cargo-coral NOT built (test_lint: building cargo-coral offline failed:)", out)

    def test_a_build_that_cannot_start_or_hangs_does_not_hold_the_suite(self):
        for fault in (OSError(28, "No space left on device"), StopIteration(), subprocess.TimeoutExpired("cargo", 240)):
            seen, out = self.prepared("PlantedScoped.test_x", build=mock.Mock(side_effect=fault))
            self.assertEqual(seen, self.ALL)
            self.assertIn("cargo-coral NOT built (", out)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(lint_harness, "_CARGO_CORAL", []):
            (Path(d) / "cargo").write_text("#!/bin/sh\nexec sleep 30\n")
            (Path(d) / "cargo").chmod(0o755)
            with mock.patch.dict(os.environ, PATH=f"{d}{os.pathsep}{os.environ['PATH']}", CARGO_TARGET_DIR=f"{d}/target"), \
                    self.assertRaises(subprocess.TimeoutExpired):
                lint_harness.cargo_coral(0.5)

    def asked(self, *names: str, cases: int = 1) -> tuple[list[tuple[str, object]], dict[str, str], str]:
        """run_all() over planted tests of `cases` cases: each label with its answer, in order; what it said last; the suite's last line. The name says
        what a test does: `cut once` hangs the first time, `cut twice` each time, `fails, cut` hangs behind a failure, `dies`, `fails`, else it passes."""
        run, seen, said = runner(), [], {}
        with tempfile.TemporaryDirectory() as d:
            def case(task):
                name, shard = task
                mark = Path(d) / f"{name}.{shard}"
                first = not mark.exists()
                with mark.open("a") as f:
                    f.write("x")

                class Planted(unittest.TestCase):
                    def test_it(self):
                        if name == "dies":
                            os._exit(3)
                        with self.subTest("before the hang"):
                            self.assertNotIn("fails", name, "planted failure")
                        if "cut" in name and (name != "cut once" or first and shard == 0):
                            time.sleep(300)
                buf = io.StringIO()
                ok = unittest.TextTestRunner(stream=buf, resultclass=run.Said).run(Planted("test_it")).wasSuccessful()
                return name, shard, ok, buf.getvalue(), 0.0, cases
            with mock.patch.object(run, "run_tasks", wraps=run.run_tasks) as rounds:
                for label, ok, out, _ in run.run_all(case, [*names], 3, lambda t: 2.0 if "cut" in t[0] else 60.0):
                    seen.append((label, ok))
                    said[label] = out
            asks = {f.name: len(f.read_text()) for f in Path(d).iterdir()}
        # Only a cut test is asked again, its other cases once; and then one at a time.
        self.assertEqual(asks, {f"{n}.{k}": 2 if k == 0 and n in ("cut once", "cut twice") else 1 for n in names for k in range(cases)})
        self.assertEqual([c.args[2] for c in rounds.call_args_list], [3, 1] if {"cut once", "cut twice"} & {*names} else [3])
        return seen, said, run.verdict(len(names), 1.0, 3, [n for n, ok in seen if ok is False], [n for n, ok in seen if ok is None])

    def test_a_cut_test_is_asked_once_more_after_the_others_and_that_answer_counts(self):
        seen, said, end = self.asked("cut once", "a", "b", "c", "d")
        self.assertEqual(seen[-1], ("cut once", True))
        self.assertEqual(dict(seen[:-1]), {"cut once": "again", "a": True, "b": True, "c": True, "d": True})
        self.assertEqual(end, "Ran 5 tests in 1.0 s with 3 jobs: OK")

    def test_the_other_cases_of_a_test_whose_first_was_cut_run_too(self):
        seen, said, end = self.asked("cut once", cases=2)  # case 0 alone says how many there are
        self.assertEqual([label for label, _ in seen][:2], ["cut once", "cut once [case 0]"])
        self.assertEqual(seen[-1], ("cut once [case 1]", True))

    def test_a_test_cut_twice_is_red_and_named_apart_from_the_failed(self):
        seen, said, end = self.asked("cut twice", "fails", "a")
        self.assertEqual(seen[-1], ("cut twice", None))
        self.assertIn("stopped after 2 s, the limit of one test", said["cut twice"])
        self.assertEqual(end, "Ran 3 tests in 1.0 s with 3 jobs: FAILED 2: failed: fails; cut: cut twice")

    def test_the_last_try_of_a_test_is_one_try(self):  # tools/bar.sh asks so what was cut twice, with a longer limit
        rounds, run = [], runner()
        with mock.patch.object(run, "run_tasks", lambda _, tasks, jobs, limit_of: rounds.append(jobs) or iter([("a", 0, True, "", 1.0, 1), ("b", 0, None, "stopped", 120.0, 0)])):
            got = [(n, ok) for n, ok, _, _ in run.run_all(None, ["a", "b"], 1, None, last=True)]
        self.assertEqual((got, rounds), ([("a", True), ("b", None)], [1]))

    def test_a_test_that_failed_is_never_asked_again(self):
        seen, said, end = self.asked("fails", "fails, cut", "dies", "a")
        self.assertEqual(dict(seen), {"fails": False, "fails, cut": False, "dies": False, "a": True})
        self.assertIn("stopped after 2 s", said["fails, cut"])
        self.assertIn("planted failure", said["fails, cut"])
        self.assertEqual(end, "Ran 4 tests in 1.0 s with 3 jobs: FAILED 3: failed: dies, fails, fails, cut")

    def test_the_bar_names_what_failed_and_what_was_cut(self):
        bar = (HERE / "bar.sh").read_text()
        body = bar[bar.index("\nsuite_failures() {"):]
        body = body[:body.index("\n}\n") + 3]
        for failed, cut, said in ((["A.test_a"], ["B.test_b"], "failed: A.test_a, cut: B.test_b"), ([], ["B.test_b"], "cut: B.test_b"),
                                  ([f"A.test_{k}" for k in range(9)], [], "failed: " + ", ".join(f"A.test_{k}" for k in range(8)) + " (+1 more)")):
            with self.subTest(said), tempfile.NamedTemporaryFile("w") as log:
                log.write(f"{runner().verdict(9, 1.0, 6, failed, cut)}\nlint-controls: rc 1 after 9 s: python3 coral/tools/test_lint.py -j 6\n")
                log.flush()
                out = subprocess.run(["bash", "-c", f'{body}suite_failures "$1"', "_", log.name], capture_output=True, text=True).stdout
                self.assertEqual(out, f"coral/tools/test_lint.py: {said}\n")
                log.write("py-suites: ci/test_a.py: no test of it says a name that the change's lines have\npy-suites: ci/test_b.py: rc 0 and no test ran\n")  # the first is no red
                log.flush()
                out = subprocess.run(["bash", "-c", f'{body}suite_failures "$1"', "_", log.name], capture_output=True, text=True).stdout
                self.assertEqual(out, f"coral/tools/test_lint.py: {said}\nci/test_b.py: it ran no test\n")

    def test_only_the_tests_that_build_crates_have_a_longer_limit(self):
        run = runner()
        longer = {n: c.limit_s for n, c in run.cases().items() if getattr(c, "limit_s", 0) > run.TEST_LIMIT_S}
        self.assertEqual(longer, {"ExternalBuild": 240})


class RealCargo(unittest.TestCase):
    """lint_harness.real_cargo(): a stand-in `cargo` reaches the real one behind the build pool's guard, which looks for
    the next `cargo` on PATH and would find the stand-in again."""

    def test_a_stand_in_reaches_cargo_behind_the_pools_guard(self):
        with tempfile.TemporaryDirectory() as d:
            root, dirs = Path(d), {}
            for name, text in (
                    ("vg/bin", 'p=":$PATH:"; p=${p//":${0%/*}:"/:}\nexec "$(PATH=$p command -v cargo)" "$@"\n'),
                    ("stand-in", '[ "${TURN:=0}" -lt 9 ] || { echo "it starts itself"; exit 9; }\nexport TURN=$((TURN + 1))\nexec "$REAL_CARGO" "$@"\n'), ("real", 'echo "real $*"\n')):
                dirs[name] = root / name
                dirs[name].mkdir(parents=True)
                (dirs[name] / "cargo").write_text(f"#!/bin/bash\n{text}")
                (dirs[name] / "cargo").chmod(0o755)
            path = os.pathsep.join([str(dirs["vg/bin"]), str(dirs["real"]), "/usr/bin", "/bin"])
            with mock.patch.dict(os.environ, VG_DIR=str(root / "vg"), PATH=path):
                found = lint_harness.real_cargo()
                naive = shutil.which("cargo")
            run = lambda real: subprocess.run([dirs["stand-in"] / "cargo", "metadata"], capture_output=True, text=True,
                                              env={"REAL_CARGO": real, "PATH": f"{dirs['stand-in']}{os.pathsep}{path}"}).stdout
            self.assertEqual(run(found), "real metadata\n")
            self.assertEqual(run(naive), "it starts itself\n")  # negative control: the first cargo on PATH, the old choice
