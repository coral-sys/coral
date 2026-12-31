import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from bar_harness import HERE, clean_env

# A suite as lint_controls.sh runs it (test_lint.py takes -j N first): Fake.test_ok passes, Fake.test_red fails (with
# a subtest), and Fake.test_crash, run alone, exits without a `Ran N tests` line.
FAKE_LINT = '''import os, sys, unittest

class Fake(unittest.TestCase):
    def test_ok(self):
        pass

    def test_red(self):
        with self.subTest(case=1):
            self.assertEqual(1, 2)

    def test_crash(self):
        if os.environ.get("FAKE_CRASH"):
            os._exit(1)

if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["-j"]:
        args = args[2:]
    unittest.main(argv=[sys.argv[0], *args])
'''
PASSING = "import unittest\n\nclass Pass(unittest.TestCase):\n    def test_ok(self):\n        pass\n\nunittest.main()\n"
FUTURE, PAST = "2099-01-01T12:00:00-08:00", "2020-01-01T12:00:00-08:00"


def entry(test: str, expires: str = FUTURE, owner: str = "vtools-am") -> str:
    return (f'[[red]]\nid = "coral/tools/test_lint.py::{test}"\nreason = "planted"\nowner = "{owner}"\n'
            f"expires = {expires}\n\n")


class KnownRed(unittest.TestCase):
    """lint_controls.sh's known-red list (lint_tests/known_red.toml, known_red.py), run end to end on a copied tree whose
    suites are fakes: a listed failure is reported, not failed; an unlisted failure, a stale entry, an expired entry, a
    crash and a malformed list each fail the run (the planted controls)."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="test_known_red."))
        self.addCleanup(shutil.rmtree, self.root, True)
        tools = self.root / "coral" / "tools"
        (tools / "lint_tests").mkdir(parents=True)
        for f in ("lint_controls.sh", "known_red.py", "lint_controls_basediff.py", "lint_basediff.py", "main_red.py"):
            shutil.copy(HERE / f, tools / f)
        text = (HERE / "lint_controls.sh").read_text()
        suites = re.search(r"^SUITES=\((.*?)\)", text, re.S | re.M)[1].split()
        self.assertIn("coral/tools/test_lint.py", suites)
        for s in suites:
            (self.root / s).parent.mkdir(parents=True, exist_ok=True)
            (self.root / s).write_text(FAKE_LINT if s.endswith("/test_lint.py") else PASSING)
        shutil.copy(HERE.parent.parent / "ci" / "suite_ran.py", self.root / "ci" / "suite_ran.py")
        self.list = tools / "lint_tests" / "known_red.toml"

    def run_list(self, listed: str, **env: str) -> tuple[int, str]:
        self.list.write_text(listed)
        p = subprocess.run(["bash", str(self.root / "coral/tools/lint_controls.sh")], cwd=self.root, capture_output=True,
                           text=True, timeout=120, env=clean_env(**env))
        return p.returncode, p.stdout + p.stderr

    def test_a_listed_failure_is_reported_and_the_run_passes(self):
        rc, out = self.run_list(entry("Fake.test_red"))
        self.assertEqual(rc, 0, out)
        self.assertIn("known-red: coral/tools/test_lint.py::Fake.test_red failed as listed (owner vtools-am", out)
        self.assertIn("FAIL: test_red", out)  # it ran and printed in full: a label, not a skip
        self.assertIn("lint-controls: rc 0 after", out)

    def test_planted_an_unlisted_failure_fails(self):
        rc, out = self.run_list("")
        self.assertEqual(rc, 1, out)
        self.assertIn("known-red: coral/tools/test_lint.py::Fake.test_red failed and is not on known_red.toml", out)

    def test_a_stale_entry_is_reported_not_failed(self):  # Fake.test_ok passes: reported with its owner, run passes
        rc, out = self.run_list(entry("Fake.test_red") + entry("Fake.test_ok"))
        self.assertEqual(rc, 0, out)
        self.assertIn("known-red: coral/tools/test_lint.py::Fake.test_ok is listed but passed (stale entry", out)
        self.assertIn("::warning title=known-red stale entry::", out)

    def test_control_a_stale_entry_beside_a_new_failure_still_fails(self):  # the stale note never hides a new red
        rc, out = self.run_list(entry("Fake.test_ok"))
        self.assertEqual(rc, 1, out)
        self.assertIn("failed and is not on known_red.toml: a new failure", out)

    def test_a_pre_merge_run_does_not_judge_stale_entries(self):  # CORAL_CONTROLS_BASE excuses inherited caps there
        rc, out = self.run_list(entry("Fake.test_red") + entry("Fake.test_ok"), CORAL_CONTROLS_BASE="HEAD")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("stale entry", out)

    def test_planted_an_expired_entry_fails(self):
        rc, out = self.run_list(entry("Fake.test_red", expires=PAST))
        self.assertEqual(rc, 1, out)
        self.assertIn("known-red: coral/tools/test_lint.py::Fake.test_red expired at 2020-01-01T12:00:00-08:00", out)

    def test_planted_a_crash_is_never_excused(self):  # every test listed, but the suite dies before its result line
        rc, out = self.run_list(entry("Fake.test_red") + entry("Fake.test_crash"), FAKE_CRASH="1")
        self.assertEqual(rc, 1, out)
        self.assertIn("printed no `Ran N tests` line", out)

    def test_planted_a_malformed_list_fails(self):
        for bad in ('[[red]]\nid = "coral/tools/test_lint.py::Fake.test_red"\nreason = "x"\nowner = ""\n'
                    f"expires = {FUTURE}\n",  # no owner
                    '[[red]]\nid = "Fake.test_red"\nreason = "x"\nowner = "o"\nexpires = 2099-01-01\n',  # no suite
                    entry("Fake.test_red") + entry("Fake.test_red")):  # twice
            with self.subTest(bad=bad):
                rc, out = self.run_list(bad)
                self.assertEqual(rc, 1, out)
                self.assertIn("known-red: known_red.toml", out)

    def test_expiry_is_not_judged_on_a_changed_run(self):  # the bar's --changed run: the main jobs carry the expiry
        self.list.write_text(entry("Fake.test_red", expires=PAST))
        p = subprocess.run(["python3", str(self.root / "coral/tools/known_red.py"), "check", "--no-expiry"],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        p = subprocess.run(["python3", str(self.root / "coral/tools/known_red.py"), "check"], capture_output=True,
                           text=True, timeout=60)
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)

    def test_a_listed_test_the_run_did_not_select_is_not_stale(self):
        log = "Ran 1 test in 0.0s\n\nOK\n"
        self.list.write_text(entry("Fake.test_red"))
        p = subprocess.run(["python3", str(self.root / "coral/tools/known_red.py"), "judge", "--suite",
                            "coral/tools/test_lint.py", "--rc", "0", "--log", "/dev/stdin", "--", "Fake.test_ok"],
                           input=log, capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertNotIn("stale entry", p.stdout)
        p = subprocess.run(["python3", str(self.root / "coral/tools/known_red.py"), "judge", "--suite",
                            "coral/tools/test_lint.py", "--rc", "0", "--log", "/dev/stdin", "--", "Fake"],
                           input=log, capture_output=True, text=True, timeout=60)  # the class ran: stale, reported
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("stale entry", p.stdout)


class KnownRedList(unittest.TestCase):
    """The repository's own list is well formed (its expiry is the main jobs' business, not every test run's)."""

    def test_the_list_is_well_formed(self):
        p = subprocess.run(["python3", str(HERE / "known_red.py"), "check", "--no-expiry"], capture_output=True,
                           text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
