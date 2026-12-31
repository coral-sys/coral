import subprocess
from pathlib import Path


class BarLintEnds:
    """A red lint lane ends the bar (bar.sh's header, "Lanes"): the lanes beside it are stopped, whole trees, unless the pull request's text or
    BAR_REST=1 asks for the rest (test_bar_four_lanes.py has that side)."""

    PART_OF = "Bar"

    # The test lane's binaries sleep two minutes in a process group of their own (as `timeout` without --foreground gives), and
    # the lint gate is red once they run: the bar has to end them.
    def slow_tests_beside_a_red_lint(self) -> dict[str, str]:
        exe = self.stub / "bin" / "stub-test-binary"
        text = exe.read_text()
        exe.write_text(text.replace("shift 2\n", 'shift 2\ncase " $* " in *" --list "*) ;; *) exec python3 -c \'import os, sys, time\n'
                                                  'os.setpgid(0, 0)\nopen(os.environ["STUB_DIR"] + "/own-group", "a").write(str(os.getpid()) + "\\n")\n'
                                                  'time.sleep(120)\nopen(os.environ["STUB_DIR"] + "/slept-out", "w")\' ;; esac\n', 1))
        lint = self.ws / "tools" / "lint.sh"
        lint.write_text(lint.read_text().replace("echo 'stub lint.sh: step 3 failed'",
                                                 'until [ -s "$STUB_DIR/own-group" ]; do sleep 0.05; done\necho \'stub lint.sh: step 3 failed\''))
        subprocess.run(self.git + ["commit", "-qam", "lint waits for the tests"], check=True)
        return {"base": "HEAD~2", "STUB_LINT_RC": "1"}

    def test_a_red_lint_ends_the_bar_and_what_runs_beside_it(self):
        rc, out = self.bar(**self.slow_tests_beside_a_red_lint())
        self.assertEqual(rc, 1, out)
        self.assertFalse((self.stub / "slept-out").exists(), "the bar waited for the tests")
        for pid in (self.stub / "own-group").read_text().split():
            stat = Path(f"/proc/{pid}/stat")
            state = stat.read_text().rsplit(") ", 1)[1][0] if stat.exists() else "gone"
            self.assertIn(state, ("gone", "Z"), f"test binary {pid} outlived its lane")
        self.assertRegex(self.row(out, "test"), r"^test +- +0  stopped after \d+ s: lint is red \(`bar-rest: yes`")
        self.assertRegex(out, r"\nFAILURES:\n  lint: lint-gates: [^\n]*\n(?! )")  # that alone
        self.assertIn("RESULT: FAIL", out)
        self.assertNotIn("DEPENDENTS-LEFT", out)
        self.assertLess(out.index("== lane lint: ended"), out.index("== lane test: stopped"))

    # ci/main_tests_daily.py as the bar asks it: it prints what the file `said` holds, and is red when that is something.
    def ignored_list(self, said: str) -> None:
        self.commit("../ci/main_tests_daily.py", "import pathlib, sys\nassert sys.argv[1:] == ['--check']\n"
                    f"said = {said!r}\nprint(said, end='')\nsys.exit(bool(said))\n")
        self.commit("gamma/src/lib.rs", "// edit\n", "a Rust edit")

    def test_an_ignored_test_without_its_line_is_said_before_any_other_gate(self):  # else it is said a whole bar later
        name = self.ws.name
        own = f"ignored-tests: {name}/gamma/src/lib.rs: #[ignore] on slow_one: not in ci/ignored_tests.tsv, so nothing says who runs it\n"
        end = "ignored-tests: FAILED: 1 of the above\n"
        self.ignored_list(own + end)
        rc, out = self.bar()
        self.assertEqual(rc, 1, out)
        self.assertRegex(out, r"\nFAILURES:\n  lint: [^\n]*#\[ignore\] on slow_one: not in ci/ignored_tests\.tsv[^\n]*\n(?! )")
        self.assertRegex(self.row(out, "lint"), r"^lint +1 +\d+  an ignored test and ci/ignored_tests\.tsv do not agree; no other gate ran")
        self.assertNotIn("== lint: fmt", out)

    def test_with_the_rest_asked_for_the_other_gates_run_beside_a_missing_line(self):
        self.ignored_list(f"ignored-tests: {self.ws.name}/gamma/src/lib.rs: #[ignore] on slow_one: not in ci/ignored_tests.tsv\n")
        rc, out = self.bar(BAR_REST="1")
        self.assertEqual(rc, 1, out)
        self.assertIn("== lint: fmt", out)
        self.assertRegex(self.row(out, "lint"), r"FAILED: ignored-tests ")
        self.assertRegex(self.row(out, "test"), r"^test +0 ")

    def test_a_line_that_main_lacks_already_fails_no_other_request(self):  # negative control
        self.ignored_list(f"ignored-tests: {self.ws.name}/alpha/src/lib.rs: #[ignore] on slow_one: not in ci/ignored_tests.tsv\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertIn("== lint: fmt", out)

    def test_a_check_of_the_list_that_breaks_is_red(self):  # fail closed
        self.commit("../ci/main_tests_daily.py", "raise SystemExit('no list')\n")
        self.commit("gamma/src/lib.rs", "// edit\n", "a Rust edit")
        rc, out = self.bar()
        self.assertEqual(rc, 1, out)
        self.assertIn("no list", out)

    def test_words_that_do_not_ask_for_the_rest(self):  # negative control
        for ask in ({"CORAL_PR_BODY": "with `bar-rest: yes` the rest runs"}, {"CORAL_PR_BODY": "bar-rest: no"}, {"BAR_REST": "0"}):
            with self.subTest(ask=ask):
                rc, out = self.bar(STUB_LINT_RC="1", BAR_LANES="0", **ask)
                self.assertEqual(rc, 1, out)
                for lane in ("verus", "clippy", "test"):
                    self.assertRegex(self.row(out, lane), rf"^{lane} +- +0  not run: lint is red")
        self.assertEqual(self.ran_binaries(), [])

    def test_a_lane_that_ended_before_the_red_lint_keeps_its_row_and_its_line(self):
        lint = self.ws / "tools" / "lint.sh"  # red once the test lane is done, while the verus lane still runs
        lint.write_text(lint.read_text().replace("echo 'stub lint.sh: step 3 failed'",
                                                 'until ls "$CARGO_TARGET_DIR"/bar/*/lanes/test.done; do sleep 0.05; done\necho \'stub lint.sh: step 3 failed\''))
        verus = self.stub / "bin" / "cargo-verus"
        verus.write_text(verus.read_text().replace("#!/bin/bash\n", "#!/bin/bash\nsleep 120\n", 1))
        subprocess.run(self.git + ["commit", "-qam", "lint waits for the test lane"], check=True)
        rc, out = self.bar(base="HEAD~2", STUB_LINT_RC="1")
        self.assertEqual(rc, 1, out)
        self.assertRegex(self.row(out, "verus"), r"^verus +- +0  stopped after")
        self.assertRegex(self.row(out, "test"), r"^test +0 +\d+  \d+ crates")
        self.assertRegex(out, r"\nDEPENDENTS-LEFT: 1 crates .*: beta\n")
