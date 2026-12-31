import subprocess


class BarRedFix:  # bar.sh header, "what a red-fix cures"
    PART_OF = "Bar"

    # A cure must not land while the very test that it is to cure is left to main.

    NOW = "beta/beta=a::slow+gamma/other=x::y"

    def fix(self, body: str = "", now: str = NOW, labels: str = "red-fix", **env: str):
        """The check of a red-fix that edits alpha. A row of config/consumers says that alpha's files move beta's a::slow and b::slow, which other checks leave to main; a::slow and gamma's x::y are red on main now."""
        d = self.ws / "config/consumers"
        d.mkdir(parents=True, exist_ok=True)
        (d / "90-t.toml").write_text('[premerge]\n"coral/alpha/src/**" = ["beta=a::slow", "beta=b::slow"]\n')
        subprocess.run([*self.git, "add", "-A"], check=True)
        subprocess.run([*self.git, "commit", "-qm", "a row"], check=True)
        self.commit("alpha/src/lib.rs", "// the cure\n")
        self.name_targets()
        return self.bar(**{"BAR_ALL_TESTS": "", "CORAL_PR_LABELS": labels, "CORAL_PR_BODY": body, "CORAL_FIX_NOW": now, "STUB_TEST_LIST": "a::slow: test\nb::slow: test\n", "STUB_TEST_BY_NAME": "1", "STUB_TEST_FILTERS": "1", **env})

    def betas(self) -> list[str]:
        return [r for r in self.ran_binaries() if r.startswith("beta/")]

    def test_what_is_red_on_main_and_reached_runs_whole_and_alone(self):
        rc, out = self.fix(BAR_TEST_CAP_S="1", STUB_TEST_SLOW_NAMES="a::slow", STUB_TEST_SLEEP="3", STUB_TEST_SLEEP_ON="no binary")  # three times what another test may take
        self.assertEqual((rc, self.betas()), (0, ["beta/beta --exact a::slow"]), out)
        self.assertRegex(out, r"\nRED-FIX: cured: a::slow \d+ s; red still: none; not ended: none\n")

    def test_one_that_cures_nothing_is_red(self):  # must fail, also when main's list excuses the test
        for more in ({}, {"CORAL_PR_REDFIX": "1", "CORAL_MAIN_FAILED": "beta::a::slow"}):
            with self.subTest(more=more):
                self.setUp()
                rc, out = self.fix(STUB_TEST_FAIL_NAMES="a::slow", **more)
                self.assertEqual(rc, 1, out)
                self.assertIn("  test: red-fix: it cures nothing: red on main and here: a::slow (", out)
                self.assertIn("RED-FIX: cured: none; red still: a::slow; not ended: none\n", out)

    def test_one_whose_test_is_cut_is_no_pass(self):  # must fail
        rc, out = self.fix(BAR_RED_TEST_S="1", STUB_TEST_SLOW_NAMES="a::slow", STUB_TEST_SLEEP="20", STUB_TEST_SLEEP_ON="no binary")
        self.assertEqual(rc, 1, out)
        self.assertIn("RED TEST CUT: beta: a::slow: what this red-fix is to cure, stopped at its limit of 1 s", out)
        self.assertIn("\nNOT RUN: beta=a::slow\n", out)
        self.assertNotIn("FAILURES:", out)

    def test_another_red_of_main_beside_the_cured_one_is_mains(self):
        rc, out = self.fix(now="beta/beta=a::slow+beta/beta=b::slow", STUB_TEST_FAIL_NAMES="b::slow")
        self.assertEqual(rc, 0, out)
        self.assertRegex(out, r"RED-FIX: cured: a::slow \d+ s; red still: b::slow;")

    def test_the_test_that_the_text_names_has_to_be_cured(self):
        rc, out = self.fix("Cure.\r\nred-test: `beta/beta::b::slow`\r\n", now="")
        self.assertEqual((rc, self.betas()), (0, ["beta/beta --exact b::slow"]), out)
        for body, env, why in (("red-test: beta/beta::a::slow\nred-test: beta/beta::b::slow\n", {"STUB_TEST_FAIL_NAMES": "b::slow"}, "b::slow, which its text says it cures, does not end ok"),  # must fail: one of two
                               ("red-test: beta/beta::a::gone\n", {"STUB_TEST_GONE_NAMES": "a::gone"}, "a::gone, which its text says it cures, does not end ok")):  # must fail: no such test
            with self.subTest(body=body):
                self.setUp()
                rc, out = self.fix(body, now="", **env)
                self.assertEqual(rc, 1, out)
                self.assertIn(f"  test: red-fix: {why}", out)

    def test_one_that_names_no_test_ends_the_check_before_it_builds(self):  # must fail
        rc, out = self.fix("red-test: beta/gone::a::slow\n", now="")
        self.assertEqual((rc, self.ran_binaries()), (1, []), out)
        self.assertIn("a red-test line names no test: beta/gone::a::slow: beta has no program `gone`, and its library no module of that name with tests; its programs: ", self.row(out, "select"))
        self.setUp()
        rc, out = self.fix("red-test: beta/gone::a::slow\n", now="", labels="quick")  # control: no red-fix
        self.assertEqual(rc, 0, out)

    def test_a_line_that_nobody_can_read_ends_the_check_too(self):  # must fail: it said so in its log, and passed
        body = "red-test: test_lint/lint_tests::Lines.test_x\nred-test: beta/beta::a::slow\n"
        rc, out = self.fix(body, now="")
        self.assertEqual((rc, self.ran_binaries()), (1, []), out)
        for says in ("this check cannot read: test_lint/lint_tests::Lines.test_x: write `red-test: <crate>/<program>::<test>`", "`red-test: coral/tools/lint_tests/<file>.py::<Class.test>`"):
            self.assertIn(says, self.row(out, "select"))
        self.setUp()
        rc, out = self.fix(body, now="", labels="quick")  # control: no red-fix
        self.assertEqual(rc, 0, out)

    def fake(self, body: str, log: str, rc: int = 0, now: str = "", labels: str = "red-fix") -> tuple[int, str]:
        """The check of a red-fix that names tests of beta's program `cards`, which cargo starts for run.sh alone; run.sh says `log` and ends with `rc`."""
        self.setUp()
        run = self.ws / "tests/fake-driver/run.sh"
        run.parent.mkdir(parents=True, exist_ok=True)
        run.write_text(f'echo "$*" >> "$STUB_DIR/fake_driver.args"\nprintf \'%b\' \'{log}\'\nexit {rc}\n')
        real = self.bar

        def bar(**env):
            self.list_target("beta", "test", "cards", "tests/cards.rs", **{"required-features": ["only-by-run-sh"]})
            return real(**env)
        self.bar = bar
        try:
            return self.fix(body, now, labels)
        finally:
            del self.bar

    RAN = "     Running beta/tests/cards.rs (/x/cards-1)\\n\\nrunning 1 test\\ntest m::two ... {}\\n\\n     Running beta/tests/other.rs (/x/other-1)\\ntest m::three ... ok\\nfake-driver: ok: 2 test files\\n"

    def test_a_named_test_of_a_program_that_run_sh_alone_starts_is_asked_of_that_step(self):  # cargo refused the whole build by such a name, and the check was red beside the green run of that test
        rc, out = self.fake("red-test: beta/cards::m::two\n", self.RAN.format("ok"))
        self.assertEqual(rc, 0, out)
        self.assertIn("--most 5 --edited coral/alpha/src/lib.rs coral/beta/tests/cards.rs\n", self.args("fake_driver"))
        self.assertNotIn("--test cards", self.args("test") if (self.stub / "test.args").exists() else "")
        self.assertIn("\nRED-FIX: tests of the fake driver: cured: beta/cards::m::two; not green: none\n", out)
        self.assertNotIn("no test that is red on main now is named", out)

    def test_one_that_did_not_run_there_or_is_not_green_is_red(self):  # must fail, each
        for name, log, step, why in (("m::two", self.RAN.format("FAILED"), 1, "beta/cards::m::two"), ("m::gone", self.RAN.format("ok"), 0, "beta/cards::m::gone (the fake-driver step did not run it)"),
                                     ("m::three", self.RAN.format("ok"), 0, "beta/cards::m::three (the fake-driver step did not run it)"),  # another program has a test of that name
                                     ("m::two", self.RAN.format("ignored"), 0, "beta/cards::m::two (it is ignored there: main alone runs it)"), ("m::two", "fake-driver: not run\\n", 0, "beta/cards::m::two (the fake-driver step did not run it)")):
            with self.subTest(name=name, why=why):
                rc, out = self.fake(f"red-test: beta/cards::{name}\n", log, step)
                self.assertEqual(rc, 1, out)
                self.assertIn(f"  test: red-fix: {why}, which its text says it cures, is not green\n", out)

    def test_beside_a_test_of_cargos_each_is_asked_of_its_own_step(self):
        rc, out = self.fake("red-test: beta/cards::m::two\nred-test: beta/beta::a::slow\n", self.RAN.format("ok"))
        self.assertEqual((rc, self.betas()), (0, ["beta/beta --exact a::slow"]), out)
        self.assertIn("RED-FIX: tests of the fake driver: cured: beta/cards::m::two; not green: none\n", out)
        self.assertRegex(out, r"\nRED-FIX: cured: a::slow \d+ s; red still: none")
        rc, out = self.fake("red-test: beta/cards::m::two\n", self.RAN.format("ok"), labels="quick")  # control: no red-fix
        self.assertEqual(rc, 0, out)
        self.assertNotIn("RED-FIX", out)

    def test_main_s_red_of_such_a_program_does_not_stop_the_build(self):  # the lander hands main's red tests over, and beta is reached
        rc, out = self.fake("", self.RAN.format("ok"), now="beta/cards=m::two+beta/beta=a::slow")
        self.assertEqual((rc, self.betas()), (0, ["beta/beta --exact a::slow"]), out)

    def test_without_such_a_test_the_summary_says_so(self):
        for body, now, says in (("", "", "RED-FIX: no test that is red on main now is named or reached"), ("", "gamma/other=x::y", "RED-FIX: no test that is red on main now is named or reached"),
                                ("red-test: none, a proof\n", self.NOW, "RED-FIX: its text says that it cures no test")):
            with self.subTest(body=body, now=now):
                self.setUp()
                rc, out = self.fix(body, now)
                self.assertEqual((rc, self.betas()), (0, []), out)
                self.assertIn(f"\n{says}", out)

    def test_a_red_that_is_in_verus_is_not_judged_by_mains_red_tests(self):  # 29 December: main stood broken for three minutes more, for five tests that were red there and that the cure had nothing to do with
        line = "check-red: {}, error[E0425] cannot find function `lemma_plus_minus`\n"
        for crate, more in (("alpha", ""), ("coral-beta", "; coral-beta is not edited here, so main is the first to ask it again")):
            with self.subTest(crate=crate):
                self.setUp()
                rc, out = self.fix("Cure.\r\n" + line.format(crate), STUB_TEST_FAIL_NAMES="a::slow")
                self.assertEqual((rc, self.betas()), (0, []), out)
                self.assertIn(f"\nRED-FIX: the red it cures is no test, by its check-red line: {crate}, error[E0425] cannot find function `lemma_plus_minus`{more}\n", out)
        self.setUp()
        rc, out = self.fix(line.format("alpha") + "red-test: beta/beta::a::slow\n", STUB_TEST_FAIL_NAMES="a::slow")  # must fail: it names a test too, and does not cure it
        self.assertEqual(rc, 1, out)
        self.assertIn("  test: red-fix: a::slow, which its text says it cures, does not end ok", out)
        self.setUp()
        rc, out = self.fix(line.format("alpha"), plan={"alpha": "verification results:: 4 verified, 1 errors"})  # must fail: the part of the check that judges it
        self.assertEqual(rc, 1, out)
        self.assertIn("failing: alpha", self.row(out, "verus"))

    def test_a_request_that_is_no_red_fix_is_as_before(self):  # control
        rc, out = self.fix("red-test: beta/beta::a::slow\n", now="", labels="quick")
        self.assertEqual((rc, self.betas()), (0, []), out)
        self.assertNotIn("RED-FIX:", out)

    TOOL = "red-test: coral/tools/test_tiny.py::Tiny."

    def tool_fix(self, body: str, cured: bool):
        """The check of a red-fix whose main has two small tool tests, test_one red and test_two red; the request cures test_one, or nothing. The third, test_skipped, never runs."""
        tools = self.ws / "tools"
        (tools / "test_tiny.py").write_text(
            "import pathlib\nimport unittest\n\n\nclass Tiny(unittest.TestCase):\n    def test_one(self):\n        self.assertEqual((pathlib.Path(__file__).parent / 'one.txt').read_text(), 'one')\n\n"
            "    def test_two(self):\n        self.fail('main')\n\n    @unittest.skip('no tool')\n    def test_skipped(self):\n        pass\n\n\nif __name__ == '__main__':\n    unittest.main()\n")
        (tools / "one.txt").write_text("none")
        subprocess.run([*self.git, "add", "-A"], check=True)
        subprocess.run([*self.git, "commit", "-qm", "main"], check=True)
        (tools / ("one.txt" if cured else "other.txt")).write_text("one")
        subprocess.run([*self.git, "add", "-A"], check=True)
        subprocess.run([*self.git, "commit", "-qm", "the request"], check=True)
        return self.bar(CORAL_PR_LABELS="red-fix", CORAL_PR_BODY=body)

    def test_a_tool_test_that_the_text_names_has_to_be_cured(self):  # main's own red does not excuse it
        one = self.TOOL.removeprefix("red-test: ") + "test_one"
        rc, out = self.tool_fix(self.TOOL + "test_one\r\n", cured=True)
        self.assertEqual(rc, 0, out)
        self.assertIn(f"\nRED-FIX: tool tests: cured: {one}; not green: none\n", out)
        self.assertNotIn("RED-FIX: no test", out)
        for body, cured, bad in ((self.TOOL + "test_one\n", False, "test_one"),  # must fail: red still
                                 (self.TOOL + "test_one\n" + self.TOOL + "test_two\n", True, "test_two"),  # must fail: one of two
                                 (self.TOOL + "test_gone\n", True, "test_gone"),  # must fail: no such test
                                 (self.TOOL + "test_skipped\n", True, "test_skipped")):  # must fail: it did not run
            with self.subTest(body=body, cured=cured):
                self.setUp()
                rc, out = self.tool_fix(body, cured)
                self.assertEqual(rc, 1, out)
                self.assertIn(f"  lint: red-fix: not green, and its text says it cures them: {one.removesuffix('test_one')}{bad}{' (skipped: test_skipped)' * (bad == 'test_skipped')}\n", out)

    def test_a_whole_file_is_cured_by_those_that_ran_and_names_the_skipped_ones(self):
        self.tool_fix("", cured=True)
        tiny = self.ws / "tools/test_tiny.py"
        for old, new, rc, says in (("self.fail('main')", "pass", 0, "cured: coral/tools/test_tiny.py (skipped: test_skipped); not green: none"),
                                   ("def test_", "@unittest.skip('all')\n    def test_", 1, "cured: none; not green: coral/tools/test_tiny.py (skipped: test_one test_skipped test_two)")):  # must fail: none ran
            with self.subTest(says=says):
                tiny.write_text(tiny.read_text().replace(old, new))
                subprocess.run([*self.git, "commit", "-qam", "the request"], check=True)
                got, out = self.bar(CORAL_PR_LABELS="red-fix", CORAL_PR_BODY="red-test: coral/tools/test_tiny.py\n")
                self.assertEqual(got, rc, out)
                self.assertIn(f"\nRED-FIX: tool tests: {says}\n", out)

    def test_a_line_that_names_no_test_is_said_and_handed_to_nobody(self):  # `tools/x` went to cargo as a crate and its program
        for words in ("coral/tools/../../x.py::T.t", "tools/no_such_file.py", "coral-main-tests lint-controls Tiny.test_one"):
            with self.subTest(words=words):
                self.setUp()
                rc, out = self.tool_fix(f"red-test: {words}\n", cured=True)
                self.assertEqual(rc, 1, out)  # must fail: it said so and passed, without the test that it is to cure
                self.assertIn(f"this check cannot read: {words.split()[0]}: write `red-test: ", self.row(out, "select"))
                self.assertNotIn("-p tools", out)

    def test_a_python_file_may_stand_without_coral_and_without_a_test(self):
        rc, out = self.tool_fix("red-test: tools/test_tiny.py::Tiny.test_one, tools/test_tiny.py::Tiny.test_skipped\n", cured=True)
        self.assertEqual(rc, 1, out)  # must fail: the second does not run
        self.assertIn("\nRED-FIX: tool tests: cured: coral/tools/test_tiny.py::Tiny.test_one; not green: coral/tools/test_tiny.py::Tiny.test_skipped (skipped: test_skipped)\n", out)
        self.setUp()
        rc, out = self.tool_fix("red-test: tools/test_tiny.py\n", cured=True)  # must fail: all of its tests, and test_two is red
        self.assertEqual(rc, 1, out)
        self.assertIn("  lint: red-fix: not green, and its text says it cures them: coral/tools/test_tiny.py\n", out)
