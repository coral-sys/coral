import json
import subprocess
import sys
import time

from bar_harness import HERE


class BarRedfixExcuse:  # bar.sh step_test: a red-fix's failed test that main's coral-main-tests also fails is excused
    PART_OF = "Bar"

    # Two changes can each fix one of main's two failing tests of one crate, and each bar fails on the
    # other's test (the bar runs the whole crate). The lander passes CORAL_PR_REDFIX=1 and main's failed tests
    # (tools/main_red_tests.py fetch) for land.py's express() pull requests.

    MAIN = "alpha::planted,zeta::other"

    def redfix_bar(self, **env: str):
        """The bar on a diff editing alpha (its stub test binary fails when STUB_TEST_FAIL_ON names it)."""
        self.commit("alpha/src/lib.rs", "// edit\n")
        return self.bar(**env)

    def test_a_red_fix_failing_only_on_mains_failed_test_passes(self):
        rc, out = self.redfix_bar(STUB_TEST_FAIL_ON="alpha/", CORAL_PR_REDFIX="1", CORAL_MAIN_FAILED=self.MAIN)
        self.assertEqual(rc, 0, out)
        row = self.row(out, "test")
        self.assertIn("red-fix: failed on main too, excused: alpha::planted", row)
        self.assertNotIn("FAILED:", row)

    def test_a_failure_main_does_not_have_fails_the_red_fix(self):  # negative control
        rc, out = self.redfix_bar(STUB_TEST_FAIL_ON="alpha/", CORAL_PR_REDFIX="1", CORAL_MAIN_FAILED="zeta::other")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAILED: alpha/alpha (rc 101)", self.row(out, "test"))

    def test_no_red_fix_flag_or_no_main_list_excuses_nothing(self):  # fail closed
        for env in ({"CORAL_MAIN_FAILED": self.MAIN}, {"CORAL_PR_REDFIX": "1"},
                    {"CORAL_PR_REDFIX": "1", "CORAL_MAIN_FAILED": ""}):
            with self.subTest(env=env):
                rc, out = self.redfix_bar(STUB_TEST_FAIL_ON="alpha/", **env)
                self.assertEqual(rc, 1, out)
                self.assertNotIn("excused", self.row(out, "test"))

    def test_a_crash_is_never_excused(self):  # a nonzero exit other than libtest's 101, the same FAILED line printed
        rc, out = self.redfix_bar(STUB_TEST_OUT="test planted ... FAILED", STUB_TEST_RC="139", CORAL_PR_REDFIX="1",
                           CORAL_MAIN_FAILED=self.MAIN)
        self.assertEqual(rc, 1, out)
        self.assertIn("(rc 139)", self.row(out, "test"))

    OUT = ("running 1 test\ntest rows::planted ... FAILED\n\nfailures:\n\n---- rows::planted stdout ----\n\nthread 'rows::planted' (7) panicked at alpha/src/rows.rs:3:5:\n{}\nnote: run with `RUST_BACKTRACE=1` environment variable\n\n\n"
           "failures:\n    rows::planted\n\ntest result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out")

    def test_a_cargo_test_that_is_red_on_main_with_the_same_message_is_mains(self):  # any request's; the record is read when the test fails
        sys.path.insert(0, str(HERE))
        import main_red_tests  # noqa: PLC0415
        for why, message, record_s, mains in (("the same", "left: 1", 0, True), ("another message", "left: 2", 0, False), ("an old record", "left: 1", 3600, False), ("no record", "left: 1", None, False)):
            with self.subTest(why):
                self.setUp()
                record = self.tmp / "main-red.json"
                on = subprocess.run([*self.git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
                if record_s is not None:
                    said = main_red_tests.programs("##[group]main-tests: alpha alpha: FAILED in 1.0s\n" + self.OUT.format("left: 1"))
                    record.write_text(json.dumps({"t": time.time() - record_s, "runs": [{"id": 52, "sha": on, "whole": True, "programs": said}]}))
                rc, out = self.redfix_bar(STUB_TEST_OUT=self.OUT.format(message), STUB_TEST_RC="101", CORAL_MAIN_RECORD=str(record))
                line = f"alpha/alpha::rows::planted (main's run 52 of {on[:12]})"
                self.assertEqual((rc, f"MAIN'S OWN: {line}" in self.row(out, "test"), f"\nMAIN'S OWN: {line}\n" in out, "FAILED: alpha/alpha (rc 101)" in self.row(out, "test")), (0, True, True, False) if mains else (1, False, False, True), out)
