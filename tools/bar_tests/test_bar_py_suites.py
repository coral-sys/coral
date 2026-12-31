import hashlib
import os
import re
import shutil
import subprocess

from bar_harness import HERE


class BarPySuites:
    """The test lane runs the PR's own Python suites (ci/py_suites.py --cap 30): a ci/ script's sibling test_*.py, a
    changed test_*.py, a `# bar-reads` match; a suite whose recorded seconds pass the cap is left to coral-main-tests'
    py-suites job (an unguarded `import tomllib` shows only there)."""

    PART_OF = "Bar"

    def plant(self) -> None:
        ci = self.ws.parent / "ci"
        ci.mkdir(exist_ok=True)
        (ci / "hooks").mkdir(exist_ok=True)
        for f in ("py_suites.py", "suite_ran.py", "named_" + "paths.py", "hooks/size_" + "freeze.py"):
            shutil.copy(HERE.parent.parent / "ci" / f, ci / f)
        (ci / "tool.py").write_text("X = 1\n")
        (ci / "test_tool.py").write_text("import pathlib, sys\n"
                                         "src = (pathlib.Path(__file__).parent / 'tool.py').read_text()\n"
                                         "print('Ran 1 test in 0.0s')\n"
                                         "sys.exit(1 if 'import tomllib' in src else 0)\n")
        (ci / "slow.py").write_text("Y = 1\n")
        (ci / "test_slow.py").write_text("raise SystemExit(0)\n")
        # the seconds this host measured: the bar's cache beside CARGO_TARGET_DIR, never a committed file
        cache = self.tmp / "ci-cache"
        cache.mkdir(exist_ok=True)
        seen = lambda f: hashlib.sha256((ci / f).read_bytes()).hexdigest()[:16]
        (cache / "py_suite_seconds.tsv").write_text(f"# measured\nci/test_tool.py\t3\t{seen('test_tool.py')}\n"
                                                    f"ci/test_slow.py\t45\t{seen('test_slow.py')}\n")
        subprocess.run(self.git + ["add", "-A"], check=True)
        subprocess.run(self.git + ["commit", "-qm", "ci tools and their suites"], check=True)

    def slow_suite(self, text: str) -> None:
        """ci/test_slow.py with this text, 45 s recorded of it."""
        (self.ws.parent / "ci/test_slow.py").write_text(text)
        cache = self.tmp / "ci-cache" / "py_suite_seconds.tsv"
        kept = [ln for ln in cache.read_text().splitlines() if not ln.startswith("ci/test_slow.py")]
        cache.write_text("\n".join([*kept, f"ci/test_slow.py\t45\t{hashlib.sha256(text.encode()).hexdigest()[:16]}"]) + "\n")

    def edit(self, rel: str, text: str) -> None:
        with open(self.ws.parent / rel, "a") as fh:
            fh.write(text)
        subprocess.run(self.git + ["commit", "-qam", f"edit {rel}"], check=True)

    def test_a_ci_script_breaking_its_suite_fails_the_bar(self):  # an unguarded import
        self.plant()
        self.edit("ci/tool.py", "import tomllib\n")
        rc, out = self.bar()
        self.assertEqual(rc, 1, out)
        self.assertIn("py-suites: rc 1 in", out)
        self.assertIn("Python suites: 1 run in", self.row(out, "test"))
        self.assertIn("FAILED: ci/test_tool.py", self.row(out, "test"))

    def test_a_red_suite_is_told_while_the_lane_runs_on(self):  # its output comes at the end of the lane, once 16 minutes behind the red
        self.plant()
        self.edit("ci/tool.py", "import tomllib\n")
        rc, out = self.bar(STUB_TEST_SLEEP="4", STUB_TEST_SLEEP_ON="/")
        said = "SEEN-NOW: test: python-suites: red tests: ci/test_tool.py no test of it is named; not judged yet: whether main has them too is still asked\n"
        self.assertEqual((rc, out.count("SEEN-NOW: test: "), said in out), (1, 1, True), out)
        self.assertLess(out.index("SEEN-NOW: test: "), out.index("== lane test: ended"))

    def test_a_clean_ci_edit_runs_its_suite_and_passes(self):  # control
        self.plant()
        self.edit("ci/tool.py", "Z = 2\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertIn("Python suites: 1 run in", self.row(out, "test"))

    def test_a_suite_over_the_cap_is_left_to_main(self):
        self.plant()
        self.slow_suite("import time\ntime.sleep(60)\n")  # longer than anything else of this check: it is stopped with it
        self.edit("ci/slow.py", "Z = 2\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertIn("left to coral-main-tests: ci/test_slow.py (45 s recorded, over the 30 s cap)", out)
        self.assertIn("over the 30 s cap, left to coral-main-tests: ci/test_slow.py", self.row(out, "test"))

    def test_a_suite_over_the_cap_goes_on_while_clippy_works(self):
        self.plant()
        self.slow_suite("import unittest\n\n\nclass T(unittest.TestCase):\n    def test_a(self):\n        pass\n\n\nunittest.main()\n")
        self.edit("ci/slow.py", "Z = 2\n")
        self.commit("alpha/src/lib.rs", "// edit\n")
        verus = self.stub / "bin" / "cargo-verus"
        verus.write_text(verus.read_text().replace("#!/bin/bash\n", "#!/bin/bash\nsleep 8\n", 1))
        rc, out = self.bar(base="HEAD~2")
        self.assertEqual(rc, 0, out)
        self.assertIn("python3 ci/test_slow.py (whole, beside the proofs)", out)
        self.assertNotIn("left to coral-main-tests: ci/test_slow.py", out)

    def test_a_file_that_moves_away_runs_the_suite_that_still_names_it(self):
        """A suite may name a moved file by its old path, in two pieces: the bar has to run it, or main turns red."""
        self.plant()
        ci, stale = self.ws.parent / "ci", "Python suites: 1 run in"
        (ci / "old").mkdir()
        (ci / "old" / "list.txt").write_text("a\n")
        (ci / "test_reader.py").write_text("import pathlib, unittest\nROOT, OLD = pathlib.Path(__file__).parents[1], 'ci/' + 'old'\n\n\n"
                                           "class T(unittest.TestCase):\n    def test_a(self):\n"
                                           "        self.assertTrue((ROOT / f'{OLD}/list.txt').is_file())\n\n\nunittest.main()\n")
        subprocess.run(self.git + ["add", "-A"], check=True)
        subprocess.run(self.git + ["commit", "-qm", "a suite that reads a file"], check=True)
        for change, rc, row in ((["rm", "-q", "ci/slow.py"], 0, "Python suites: none selected"),  # nothing names it
                                (["mv", "ci/old/list.txt", "ci/list.txt"], 1, stale)):
            subprocess.run([*self.git, *change], cwd=self.ws.parent, check=True)
            subprocess.run(self.git + ["commit", "-qm", "gone"], check=True)
            with self.subTest(change=change):
                got, out = self.bar()
                self.assertEqual(got, rc, out)
                self.assertIn(row, self.row(out, "test"))
        self.assertIn("FAILED: ci/test_reader.py", self.row(out, "test"))
        self.assertIn("ci/test_reader.py: its line 7 names ci/old/list.txt, which is gone", out)

    def test_an_edited_file_does_not_run_a_suite_that_names_it(self):  # control: only what is gone does
        self.plant()
        (self.ws.parent / "ci" / "test_reader.py").write_text("raise SystemExit('ci/data.txt')\n")
        self.commit("../ci/data.txt", "a\n", "a file and a suite that names it")
        self.edit("ci/data.txt", "b\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertIn("Python suites: none selected", self.row(out, "test"))

    def test_an_edited_suites_old_time_does_not_leave_it_to_main(self):
        # else a time measured while a suite was slow keeps every bar from running it, also once it is fast
        self.plant()
        self.edit("ci/test_slow.py", "# faster now\n")
        rc, out = self.bar()
        self.assertIn("in 0 s: python3 ci/test_slow.py", out)
        self.assertNotIn("left to coral-main-tests: ci/test_slow.py", out)

    def test_an_unmeasured_suite_past_the_cap_is_stopped_left_to_main_and_measured(self):
        self.plant()
        (self.ws.parent / "ci" / "test_slow.py").write_text("import time\ntime.sleep(5)\n")
        self.edit("ci/slow.py", "Z = 2\n")
        costs = self.tmp / "own-costs.tsv"  # no recorded seconds for test_slow.py on this host
        env = {k: v for k, v in os.environ.items() if not k.startswith(("BAR_", "CORAL_"))}
        r = subprocess.run(["python3", "ci/py_suites.py", "--base", "HEAD~1", "--cap", "1"], cwd=self.ws.parent,
                           env={**env, "PY_SUITE_COSTS": str(costs)}, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("py-suites: left to coral-main-tests: ci/test_slow.py (stopped at the 1 s cap", r.stdout)
        secs = int(re.search(r"(?m)^ci/test_slow\.py\t(\d+)\t", costs.read_text())[1])
        self.assertGreater(secs, 1)  # measured, and over the cap that stopped it: recorded as the cap itself it would run its time in vain in the next check too
        r = subprocess.run(["python3", "ci/py_suites.py", "--base", "HEAD~1", "--cap", "1"], cwd=self.ws.parent,
                           env={**env, "PY_SUITE_COSTS": str(costs)}, capture_output=True, text=True, timeout=60)
        self.assertIn(f"left to coral-main-tests: ci/test_slow.py ({secs} s recorded, over the 1 s cap)", r.stdout)  # the same cap: it is not begun

    def fake_driver(self, rc: int, out: str, hand: tuple[int, str] = (0, "fake-driver: not run: no program")) -> None:
        """A commit adding a stub tests/fake-driver/run.sh that records its arguments, prints `out` and exits `rc`; asked for the programs of runs by hand alone, it does so by `hand`."""
        d = self.ws / "tests" / "fake-driver"
        d.mkdir(parents=True)
        (d / "run.sh").write_text(f'if [ "$1" = --by-hand ]; then echo "${{FAKE_DRIVER_HAND_DIR##*/}} $*" >> "$STUB_DIR/by_hand.args"; echo "{hand[1]}"; exit {hand[0]}; fi\necho "$*" >> "$STUB_DIR/fake_driver.args"\necho "$FAKE_DRIVER_BY_HAND" >> "$STUB_DIR/fake_driver.by_hand"\necho "$(ls "$CARGO_TARGET_DIR"/bar/*/test-built | wc -l)" > "$STUB_DIR/fake_driver.began"\necho "{out}"\nexit {rc}\n')
        subprocess.run(self.git + ["add", "-A"], check=True)
        subprocess.run(self.git + ["commit", "-qm", "fake driver stub"], check=True)

    def edits_a_fake_driver_test(self, rc: int, line: str, **env: str) -> tuple[int, str]:
        self.fake_driver(rc, line)
        self.commit("tests/fake-driver/tests/seats.rs", "// edit\n", "a test of the fake driver")
        return self.bar(**env)

    def test_the_programs_of_runs_by_hand_that_a_request_edits_are_compiled_in_its_check(self):  # else an edit of them lands without having been compiled once
        ok, cases = "fake-driver: ok: 1 test files", "alpha/tests/on_fakes/cases.rs"
        compiles = "fake-driver: ok: 0 test files would run, none asked, what the cfgs of runs by hand hide compiles in graph_order open_h100"
        for all_tests in ("", "1"):
            for hand, want, row in (((0, compiles), 0, r"programs of runs by hand: compile, graph_order open_h100 in \d+ s"), ((0, "fake-driver: not run: no program"), 0, ""),
                                    ((1, "error[E0405]: cannot find trait\n  --> tests/fake-driver/tests/graph_order/engine/memory_on.rs:136:14"), 1, r"programs of runs by hand: FAILED in \d+ s"),
                                    ((3, "fake-driver: CUT: the check was stopped"), int(all_tests == "1"), r"programs of runs by hand: CUT AT THEIR LIMIT")):
                with self.subTest(all_tests=all_tests, hand=hand):
                    self.setUp()
                    self.fake_driver(0, ok, hand)
                    self.commit(cases, "fn t() {}\n")
                    rc, out = self.bar(BAR_ALL_TESTS=all_tests)
                    self.assertEqual(rc, want, out)
                    self.assertEqual((self.args("by_hand"), self.args("fake_driver")), (f"clippy --by-hand --edited coral/{cases}\n", f"--most 5 --edited coral/{cases}\n"))
                    self.assertEqual((self.stub / "fake_driver.by_hand").read_text().split(), ["0"], out)  # never twice
                    self.assertRegex(self.row(out, "clippy"), row) if row else self.assertNotIn("runs by hand", self.row(out, "clippy"))
                    self.assertEqual("clippy: programs of runs by hand: error[E0405]: cannot find trait (tests/fake-driver/tests/graph_order/engine/memory_on.rs:136:14)" in out, hand[0] == 1, out)
                    self.assertEqual("left to coral-main-fake-driver" in self.row(out, "clippy"), (hand[0], all_tests) == (3, ""), out)

    def test_the_callers_of_what_a_request_changes_for_others_are_compiled(self):  # a changed signature broke a caller in another crate behind a green check
        lost = "error[E0061]: this function takes 2 arguments\n --> beta/src/lib.rs:3:5\n  |\n3 |     {0}(1);\n"
        lint = "error: this looks odd\n --> beta/src/lib.rs:3:5\n"
        for says, cargo, rc_, want, row in (("names begin\ncrate beta\npretend\n", "", 0, 0, r"callers: 1 crates compile in \d+ s"), ("names begin\ncrate beta\n", lost.format("begin"), 101, 1, r"callers: 1 crates FAILED in"),
                                            ("names begin\ncrate beta\n", lost.format("other_fn"), 101, 0, r"callers: 1 crates MAIN'S OWN: E0061 at beta/src/lib\.rs:3, which this request"),
                                            ("names begin\ncrate beta\n", lint, 101, 0, r"callers: 1 crates NOT COMPILED to the end, exit 101"), ("", "", 0, 0, ""), (None, "", 0, 0, r"callers: which crates say what changes is not known")):
            with self.subTest(says=says, cargo=cargo):
                self.setUp()
                shutil.copy(HERE / "lost_names_of_main.py", self.ws / "tools")
                (self.ws / "tools/callers.py").write_text(f"print({says!r}, end='')\n" if says is not None else "raise SystemExit(3)\n")
                stub = self.stub / "bin/cargo"
                stub.write_text(stub.read_text().replace("\n", f"\nif [ \"$1\" = clippy ] && [[ \"$*\" == *'-p beta --tests'* ]]; then echo \"$*\" >> \"$STUB_DIR/callers.args\"; cat \"$STUB_DIR/callers.says\"; exit {rc_}; fi\n", 1))
                (self.stub / "callers.says").write_text(cargo)
                self.fake_driver(0, "fake-driver: ok: 1 test files")
                self.commit("alpha/src/lib.rs", "pub fn begin(a: u8) {}\n")
                rc, out = self.bar(BAR_ALL_TESTS="")
                self.assertEqual(rc, want, out)
                self.assertRegex(self.row(out, "clippy"), row) if row else self.assertNotIn("callers", self.row(out, "clippy"))
                self.assertEqual(bool(self.args("callers")), "crate" in (says or ""))
                self.assertEqual("clippy: callers: error[E0061]: this function takes 2 arguments (beta/src/lib.rs:3:5)" in out, want == 1, out)

    def test_a_name_that_main_lost_in_a_program_of_runs_by_hand_is_not_the_requests(self):  # main was broken there for 20 minutes, and two other requests were red for it
        shutil.copy(HERE / "lost_names_of_main.py", self.ws / "tools")
        lost = "error[E0425]: cannot find function \\`gone\\` in this scope\n  --> tests/fake-driver/tests/graph_order/probe.rs:9:1"
        for text, want in (("fn t() {}\n", 0), ("fn t() { gone() }\n", 1)):  # the second says the name itself
            with self.subTest(text=text):
                if want:
                    self.setUp()
                    shutil.copy(HERE / "lost_names_of_main.py", self.ws / "tools")
                self.fake_driver(0, "fake-driver: ok: 1 test files", (1, lost))
                self.commit("alpha/tests/on_fakes/cases.rs", text)
                rc, out = self.bar(BAR_ALL_TESTS="")
                self.assertEqual(rc, want, out)
                self.assertRegex(self.row(out, "clippy"), "programs of runs by hand: FAILED" if want else r"programs of runs by hand: MAIN'S OWN: gone at tests/fake-driver/tests/graph_order/probe\.rs:9, which this request neither says nor edits in")

    def test_the_fake_driver_programs_that_a_request_edits_run_in_its_bar(self):  # else a request edits a program that does not pass, and its bar is green
        got, out = self.edits_a_fake_driver_test(1, "test seats::given_twice ... FAILED")
        self.assertEqual(got, 1, out)
        self.assertEqual(self.args("fake_driver"), "--most 5 --edited coral/tests/fake-driver/tests/seats.rs\n")
        self.assertRegex(out, r"\nFAILURES:\n  test: fake-driver: test seats::given_twice \.\.\. FAILED\n")
        self.assertIn("edited fake-driver programs: FAILED in", self.row(out, "test"))
        self.setUp()  # run.sh gets every file of the diff, and it alone says which programs they select
        self.fake_driver(1, "warning: unused\n  --> tests/other.rs:1:1\n\nerror[E0061]: this function takes 7 arguments\n  --> tests/fake-driver/src/ckpt.rs:93:66")
        self.commit("alpha/tests/on_fakes/cases.rs", "fn t() {}\n")
        got, out = self.bar(base="HEAD~2")
        self.assertEqual(got, 1, out)
        self.assertEqual(self.args("fake_driver"), "--most 5 --edited coral/alpha/tests/on_fakes/cases.rs coral/tests/fake-driver/run.sh\n")
        self.assertEqual((self.stub / "fake_driver.began").read_text(), "1\n")  # it stands on the lane's own builds: when they have ended
        self.assertIn("test: fake-driver: error[E0061]: this function takes 7 arguments (tests/fake-driver/src/ckpt.rs:93:66)", out)

    def test_a_program_that_the_text_says_ran_at_this_head_is_not_built_for_again(self):  # one file can ask for dozens of crates, minutes beside the other lanes
        seats, words = (f"coral/tests/fake-driver/tests/{n}.rs" for n in ("seats", "words"))
        library = "coral/tests/fake-driver/src/ckpt.rs"
        self.fake_driver(0, "fake-driver: ok: 1 test files, 3 tests in 4 s")
        for f in (library, words, seats):
            self.commit(f.removeprefix("coral/"), "// edit\n")
        head = subprocess.run([*self.git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
        for body, asked in ((f"edited-tests-ran: {seats} at {head}, log a.log\r\n", [library, words]), (f"edited-tests-ran: {seats} {words} at {head}, log a.log\n", [library]),
                            (f"edited-tests-ran: {seats} at {'d' * 40}, log a.log\n", [library, seats, words]), (f"edited-tests-ran: {seats} at {head}\n", [library, seats, words]),
                            (f"edited-tests-ran: {seats} {library} at {head}, log a.log\n", [library, words])):  # of the library run.sh speaks itself
            with self.subTest(body=body):
                (self.stub / "fake_driver.args").unlink(missing_ok=True)
                rc, out = self.bar(base="HEAD~3", CORAL_PR_BODY=body)
                self.assertEqual(rc, 0, out)
                self.assertEqual(self.args("fake_driver"), f"--most 5 --edited {' '.join(asked)}\n")

    def test_an_edited_test_that_is_none_of_the_fake_drivers_says_nothing_of_it(self):
        got, out = self.edits_a_fake_driver_test(0, "fake-driver: not run: no edited file is one of the test files, and none takes one in")
        self.assertEqual(got, 0, out)
        self.assertNotIn("fake-driver", self.row(out, "test"))

    def test_an_edited_fake_driver_program_that_passes_leaves_the_bar_green_and_what_is_left_is_named(self):
        got, out = self.edits_a_fake_driver_test(0, "fake-driver: left: 7 test files\nfake-driver: ok: 1 test files, 3 tests in 4 s")
        self.assertEqual(got, 0, out)
        self.assertRegex(self.row(out, "test"), r"edited fake-driver programs: 1 test files, 3 tests in 4 s in \d+ s; left to coral-main-fake-driver: 7 test files")

    def test_an_edited_fake_driver_program_that_a_limit_stopped_is_named_and_the_bar_is_red(self):
        for rc, line, says in ((3, "fake-driver: CUT: the build was stopped at its 300 s limit; load 90", "FAKE-DRIVER-CUT: the build was stopped"), (3, "nothing at all", "FAKE-DRIVER-CUT: stopped at a limit")):
            with self.subTest(line=line):
                self.setUp()
                got, out = self.edits_a_fake_driver_test(rc, line)
                self.assertEqual(got, 1, out)
                self.assertRegex(out, rf"\nCUT AT ITS LIMIT, SO THE BAR IS RED [^\n]*\n  {says}")
                self.assertRegex(self.row(out, "test"), r"^test +1 +\d+  CUT AT ITS LIMIT, SO RED; nothing else failed: FAKE-DRIVER-CUT; ")
                self.assertNotIn("FAILURES:", out)
                self.setUp()
                got, out = self.edits_a_fake_driver_test(rc, line, BAR_ALL_TESTS="")  # in a request's check it is named and left to main
                self.assertEqual(got, 0, out)
                self.assertRegex(out, rf"\nCUT AT ITS LIMIT, LEFT TO MAIN'S OWN RUNS [^\n]*\n  {says}")
                self.assertRegex(self.row(out, "test"), r"^test +0 +\d+  CUT AT ITS LIMIT, LEFT TO MAIN: FAKE-DRIVER-CUT; ")
        for all_tests in ("", "1"):  # one that failed is red in both
            self.setUp()
            self.assertEqual(self.edits_a_fake_driver_test(1, "test seats::given_twice ... FAILED", BAR_ALL_TESTS=all_tests)[0], 1)
        self.setUp()
        got, out = self.edits_a_fake_driver_test(2, "killed")  # red without a word of its own
        self.assertEqual(got, 1, out)
        self.assertRegex(out, r"\nFAILURES:\n  test: fake-driver: exit 2, see ")

    def test_the_fake_drivers_other_tests_are_left_to_main_by_name(self):  # heavy tests behind the merge; coral-main-quick runs them on each push
        self.fake_driver(0, "fake-driver: left: every test file that does not run here, for an edit in std/backends/gpu")
        self.commit("gamma/src/lib.rs", "// edit\n", "a Rust edit")
        got, out = self.bar()
        self.assertEqual(got, 0, out)
        self.assertRegex(self.row(out, "test"), r"edited fake-driver programs: none run in \d+ s; left to coral-main-fake-driver: every test file that does not run here")

    def test_a_fake_driver_program_that_got_long_stands_in_the_row(self):  # a word, not a red
        said = "tests/fake-driver/two 170.8 s, 66.0 before; the tests are stopped at 200 s: cut it in two"
        self.fake_driver(0, f"fake-driver: longer: {said}")
        self.commit("gamma/src/lib.rs", "// edit\n", "a Rust edit")
        got, out = self.bar()
        self.assertEqual(got, 0, out)
        self.assertRegex(self.row(out, "test"), rf"edited fake-driver programs: none run in \d+ s; LONGER, look at it: {re.escape(said)}")

    def test_a_python_suite_runs_when_it_its_script_or_a_file_that_its_line_names_is_edited_and_for_a_folder_when_it_is_quick(self):
        self.plant()
        (self.ws.parent / "ci/data.txt").write_text("x\n")
        self.edit("ci/test_tool.py", "# bar-reads: ci\n")
        costs = self.tmp / "ci-cache/py_suite_seconds.tsv"
        for secs, says in ((6, "Python suites: none selected"), (5, "Python suites: 1 run")):  # its line names the folder alone: a dear suite is main's to ask, a quick one runs
            costs.write_text(f"ci/test_tool.py\t{secs}\t{hashlib.sha256((self.ws.parent / 'ci/test_tool.py').read_bytes()).hexdigest()[:16]}\n")
            self.commit("../ci/data.txt", f"y{secs}\n")
            rc, out = self.bar(BAR_ALL_TESTS="")
            self.assertEqual(rc, 0, out)
            self.assertIn(says, self.row(out, "test"), secs)
        self.edit("ci/test_tool.py", "# bar-reads: ci/data.txt\n")
        self.commit("../ci/data.txt", "z\n")  # and here the file itself: the suite runs
        rc, out = self.bar(BAR_ALL_TESTS="")
        self.assertEqual(rc, 0, out)
        self.assertIn("Python suites: 1 run", self.row(out, "test"))
        self.edit("ci/tool.py", "import tomllib\n")  # its script: the suite of that name runs and is red
        rc, out = self.bar(BAR_ALL_TESTS="")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAILED: ci/test_tool.py", self.row(out, "test"))
