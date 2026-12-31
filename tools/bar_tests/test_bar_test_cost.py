import os
import re
import subprocess

from bar_harness import HERE


class BarTestCost:  # bar.sh header, "What a pull request adds to main's test shard": the TEST-COST line
    PART_OF = "Bar"

    # New tests, none of them slow alone, add up over many pull requests and can more than double main's one test
    # shard, so each bar says what its request adds.

    OLD = "a::fast: test\na::slow: test\n"

    def cost_bar(self, *new: str, **env: str):
        """Both binaries list the base's two tests and `new`; run by name, STUB_TEST_BURN_NAMES take 1.5 CPU s."""
        listing = self.OLD + "".join(f"{n}: test\n" for n in new)
        return self.bar(**{"STUB_TEST_LIST": listing, "STUB_TEST_BY_NAME": "1", "STUB_TEST_BURN": "1.5",
                           "STUB_TEST_BURN_NAMES": "a::added_dear a::slow", **env})

    def cost_line(self, out: str) -> str:
        lines = [ln for ln in out.splitlines() if ln.startswith("TEST-COST: ")]
        self.assertLessEqual(len(lines), 1, out)
        return lines[0] if lines else ""

    def cost_runs(self) -> list[str]:
        return [r for r in self.ran_binaries() if " --exact " in r]

    def test_a_new_tests_cpu_seconds_are_said_and_pass_under_the_limit(self):
        rc, out = self.cost_bar("a::added_dear", "a::added_cheap")
        self.assertEqual(rc, 0, out)
        self.assertRegex(self.cost_line(out), r"adds [345] CPU s to every coral-main-tests run: 4 new tests "
                         r"\((alpha|gamma) (1\.[5-9]|2\.\d), (alpha|gamma) (1\.[5-9]|2\.\d)\)$")
        self.assertEqual(self.cost_runs(), [f"{b} --exact a::added_dear a::added_cheap"
                                            for b in ("alpha/alpha", "gamma/gamma")])  # once, never an old test

    def test_a_new_test_that_only_waits_costs_nothing(self):  # control: seconds of the clock would say 3
        rc, out = self.cost_bar("a::added_wait", STUB_TEST_SLOW_NAMES="a::added_wait", STUB_TEST_SLEEP="3",
                                STUB_TEST_SLEEP_ON="no binary")
        self.assertEqual(rc, 0, out)
        self.assertRegex(self.cost_line(out), r"adds [01] CPU s to every coral-main-tests run: 2 new tests \(")

    def test_a_diff_with_no_new_test_says_nothing(self):  # control: a::slow burns, and the base has it
        rc, out = self.cost_bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual((self.cost_line(out), self.cost_runs()), ("", []))

    def test_a_new_test_stopped_at_the_limit_costs_or_more(self):
        rc, out = self.cost_bar("a::added_dear", STUB_TEST_BURN="30", BAR_NEW_TEST_S="2")
        self.assertEqual(rc, 0, out)
        self.assertRegex(self.cost_line(out), r"adds \d CPU s or more to every coral-main-tests run: 2 new tests "
                         r"\(\w+ \d\.\d\+, \w+ \d\.\d\+\)$")

    def test_a_failed_binary_is_not_timed(self):
        rc, out = self.cost_bar("a::added_dear", STUB_TEST_FAIL_ON="gamma/gamma")
        self.assertEqual(rc, 1, out)
        self.assertEqual((self.cost_line(out), self.cost_runs()), ("", []))

    def test_no_new_test_starts_after_the_time_for_them(self):
        """One at a time, and the first binary's takes all of it: the second is named as not timed, never waited for."""
        rc, out = self.cost_bar("a::added_dear", STUB_TEST_BURN="30", BAR_NEW_TEST_S="1", BAR_TEST_PARALLEL="1")
        self.assertEqual(rc, 0, out)
        self.assertRegex(self.cost_line(out), r"adds \d CPU s or more to every coral-main-tests run: 1 new test "
                         r"\(\w+ \d\.\d\+; 1 not timed\)$")
        self.assertEqual(len(self.cost_runs()), 1)

    # Over the warning (30 CPU s; here 1, where the two binaries' new test takes 3) the tests are named, and the bar passes.

    NAMED = r"\nTEST-COST over 1 CPU s, smaller cases or one shared fixture\? gamma (1\.[5-9]|2\.\d) CPU s: a::added_dear\n"

    def test_new_tests_over_the_warning_are_named_and_the_bar_passes(self):
        rc, out = self.cost_bar("a::added_dear", BAR_NEW_COST_WARN_S="1")
        self.assertEqual(rc, 0, out)
        self.assertRegex(out, self.NAMED)
        self.assertRegex(self.row(out, "test"), r"; new tests cost [345] CPU s, over 1 \(a warning: see TEST-COST\);")

    def test_under_the_warning_none_is_named(self):  # control: the same tests, and the bar's own 30
        rc, out = self.cost_bar("a::added_dear")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("TEST-COST over", out)
        self.assertNotIn("new tests cost", self.row(out, "test"))

    def test_the_environment_can_only_lower_the_warning(self):
        """The rule itself, bar.sh's own lines run alone: that the number reaches the note is the first test above (at 1) and the second
        (the bar's own). Two binaries burning over 30 CPU s for real are cut by the clock on a loaded host."""
        text = (HERE / "bar.sh").read_text().splitlines()
        rule = [ln for ln in text if re.search(r"(?<!BAR_)\bNEW_COST_WARN_S=", ln)]
        self.assertEqual(len(rule), 2, rule)  # the number, and the line that lowers it: no other line sets it
        self.assertLess(text.index(rule[0]), text.index(rule[1]))

        def warns_at(given: str | None) -> str:
            env = {"PATH": os.environ["PATH"], **({} if given is None else {"BAR_NEW_COST_WARN_S": given})}
            r = subprocess.run(["bash", "-uc", "\n".join([*rule, 'echo "$NEW_COST_WARN_S"'])], env=env, capture_output=True, text=True)
            self.assertEqual((r.returncode, r.stderr), (0, ""))
            return r.stdout.strip()
        for given, want in ((None, "30"), ("5000", "30"), ("31", "30"), ("29", "29"), ("1", "1"), ("", "30"), ("x", "30"), ("-5", "30")):
            with self.subTest(given):
                self.assertEqual(warns_at(given), want)
