#!/usr/bin/env python3
"""Controls for tools/lint_controls_basediff.py (bar.sh's lint-tests: a failed test fails the bar only when the merge
base does not fail it the same way, whether or not the change reaches it).
Run: python3 coral/tools/test_lint_controls_basediff.py"""
from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lint_controls_basediff as lcb  # noqa: E402

# A stand-in for a whole-tree control: it "lints" the tree (every line of coral/FINDINGS is a finding) and expects only
# its planted rule, like test_lint.py's only_vla; Whole asserts the whole tree is clean with a long list (unittest
# truncates its diff, like Clean.test_clean_tree_passes_both); Cases has one subtest per case; Planted's rule check
# comes from its helper file, test_helper_part.py (a split suite's class file).
SUITE = textwrap.dedent('''\
    import sys, unittest
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import test_helper_part
    ROOT = Path(__file__).resolve().parent.parent

    def findings():
        p = ROOT / "FINDINGS"
        return [ln for ln in p.read_text().splitlines() if ln] if p.exists() else []

    class Quarantine(unittest.TestCase):
        def test_planted(self):
            errs = findings() + ["error[bytes]: planted.rs:1:1: a planted finding"]
            self.assertEqual({e.split("[")[1].split("]")[0] for e in errs}, {"bytes"}, "\\n".join(errs))

        def test_rule_is_on(self):
            test_helper_part.check(self)

        def test_passes(self):
            pass

    class Whole(unittest.TestCase):
        def test_clean(self):
            self.assertEqual(findings() * 40, [])

    class Fixtured(unittest.TestCase):
        @classmethod
        def setUpClass(cls):
            assert not findings(), "\\n".join(findings())

        def test_one(self):
            pass

    class Cases(unittest.TestCase):
        def test_each(self):
            for rule in ("a", "b"):
                with self.subTest(rule=rule):
                    self.assertNotIn(f"error[{rule}]", "\\n".join(findings()))

    if __name__ == "__main__":
        unittest.main(verbosity=2)
''')
HELPER = textwrap.dedent('''\
    from pathlib import Path
    def check(case):
        off = (Path(__file__).resolve().parent.parent / "RULE_OFF").exists()
        case.assertFalse(off, "the planted rule is not refused")
''')
# A test whose failure message quotes run-specific text, as a bar.sh control's AssertionError quotes the bar's output:
# the shas it ran on and its log directory, different in every run.
RUN_TEXT = textwrap.dedent('''\

    class RunText(unittest.TestCase):
        def test_bar_output(self):
            import hashlib, os, time
            sha = hashlib.sha1(f"{os.getpid()} {time.time()}".encode()).hexdigest()
            logs = f"/tmp/t/target/bar/{sha[:12]}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{os.getpid()}"
            self.assertEqual(findings(), [], f"bar.sh (pre-merge): head {sha}, base {sha[:8]}, logs in {logs}")
''')
# A test that asks git which files are tracked, as test_contract_items.py's reading of every source does.
TRACKED = textwrap.dedent('''\

    class Tracked(unittest.TestCase):
        def test_every_file_reads(self):
            import subprocess
            ask = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=True).stdout.split()
            ask("merge-base", "HEAD", "origin/main")
            self.assertEqual([f for f in ask("ls-files", "*.rs") if "bad" in (ROOT / f).read_text()], [])
''')
MAIN_FINDINGS = "error[vendor]: a.rs:3:1: main's finding\nerror[choose]: b.rs:9:2: another of main's\n"


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


class Fixture:
    """A repository with coral/tools/test_fake.py, a base commit (main, with FINDINGS) and the head's working tree."""
    SUITE_PATH = "coral/tools/test_fake.py"

    def __init__(self, d: Path):
        self.repo = d / "repo"
        (self.repo / "coral" / "tools").mkdir(parents=True)
        git(self.repo, "init", "-q")
        git(self.repo, "config", "user.email", "t@t")
        git(self.repo, "config", "user.name", "t")
        self.log = d / "lint-tests.log"

    def commit(self, files: dict[str, str | None]) -> str:
        for r, text in files.items():
            p = self.repo / r
            if text is None:
                p.unlink()
            else:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(text)
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "--allow-empty", "-m", "c")
        return git(self.repo, "rev-parse", "HEAD")

    def base(self, findings: str = MAIN_FINDINGS, extra: dict[str, str | None] | None = None) -> str:
        return self.commit({self.SUITE_PATH: SUITE, "coral/tools/test_helper_part.py": HELPER,
                            "coral/FINDINGS": findings, **(extra or {})})

    def head_log(self, ids: list[str], suite: str | None = None, mangle=None) -> None:
        """lint_controls.sh's log of the head running `ids` of the suite, in its format."""
        suite = suite or self.SUITE_PATH
        p = subprocess.run([sys.executable, suite, *ids], cwd=self.repo, capture_output=True, text=True)
        out = p.stdout + p.stderr
        if mangle:
            out = mangle(out)
        self.log.write_text(f"lint-controls: selected: fake[{len(ids)} tests]\n"
                            f"== lint-controls: python3 {suite} {' '.join(ids)}\n{out}"
                            f"lint-controls: rc {p.returncode} after 1 s: python3 {suite} {' '.join(ids)}\n")

    def judge(self, base: str) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = lcb.main(["--log", str(self.log), "--repo", str(self.repo), "--base-rev", base])
        return rc, buf.getvalue()


class Excused(unittest.TestCase):
    def setUp(self):
        self._d = tempfile.TemporaryDirectory()
        self.f = Fixture(Path(self._d.name))

    def tearDown(self):
        self._d.cleanup()

    def test_main_findings_on_both_trees_are_mains(self):
        b = self.f.base()
        self.f.commit({"coral/src.rs": "fn x() {}\n"})  # an unrelated edit
        self.f.head_log(["Quarantine.test_planted", "Quarantine.test_passes"])
        rc, out = self.f.judge(b)
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE: coral/tools/test_fake.py::Quarantine.test_planted fails identically on the merge base", out)
        self.assertRegex(out, r"lint_controls_basediff: cost archive \d+ s, test_fake.py \d+ s \(1 id\(s\), rc 1\)")

    def tracked(self, here: dict[str, str | None]) -> tuple[int, str]:
        """A main with a tracked source that the test does not read, and a change that commits `here`."""
        b = self.f.base("", {self.f.SUITE_PATH: SUITE.replace('if __name__', TRACKED + '\nif __name__'), "coral/a.rs": "bad\n"})
        git(self.f.repo, "update-ref", "refs/remotes/origin/main", b)
        self.f.commit(here)
        self.f.head_log(["Tracked.test_every_file_reads"])
        return self.f.judge(b)

    def test_a_test_that_asks_git_fails_on_the_base_for_its_own_reason(self):
        rc, out = self.tracked({"coral/other.rs": "good\n"})
        self.assertEqual(rc, 0, out)
        self.assertIn("Tracked.test_every_file_reads fails identically on the merge base", out)
        self.assertEqual(git(self.f.repo, "status", "--porcelain", "-uno"), "")  # the change's own index is as it was

    def test_a_second_such_file_is_the_changes(self):  # must fail
        rc, out = self.tracked({"coral/b.rs": "bad\n"})
        self.assertEqual(rc, 1, out)
        self.assertIn("fails on the merge base too, but for another reason", out)

    def test_a_fixed_main_finding_still_excuses(self):
        # The change fixes one of main's findings: the head's message is a subset of the base's.
        b = self.f.base()
        self.f.commit({"coral/FINDINGS": "error[vendor]: a.rs:3:1: main's finding\n"})
        self.f.head_log(["Quarantine.test_planted"])
        rc, out = self.f.judge(b)
        self.assertEqual(rc, 0, out)

    def test_a_moved_finding_and_truncated_diff_still_excuse(self):
        # Line numbers move, a whole-tree list loses its first element: unittest's truncated diff lines differ, the
        # rest is the same.
        b = self.f.base()
        self.f.commit({"coral/FINDINGS": "error[choose]: b.rs:19:2: another of main's\n"})
        self.f.head_log(["Whole.test_clean", "Quarantine.test_planted"])
        rc, out = self.f.judge(b)
        self.assertEqual(rc, 0, out)
        self.assertEqual(out.count("NOTE:"), 2, out)

    def test_failed_subtests_are_matched_by_their_parameters(self):
        b = self.f.base("error[a]: x.rs:1:1: m\nerror[b]: y.rs:1:1: m\n")
        self.f.commit({"coral/src.rs": "x\n"})
        self.f.head_log(["Cases.test_each"])
        rc, out = self.f.judge(b)
        self.assertEqual(rc, 0, out)
        self.assertIn("Cases.test_each (rule='a')", out)
        self.assertIn("Cases.test_each (rule='b')", out)


class ParseDocstring(unittest.TestCase):
    def test_a_failing_test_with_a_docstring_is_one_block(self):
        # unittest prints a test's docstring's first line between the header and the dashes; were such a block
        # dropped, the block count would fall short of `FAILED (...)` and the whole suite would be judged.
        with tempfile.TemporaryDirectory() as d:
            t = Path(d) / "test_doc.py"
            t.write_text(textwrap.dedent('''\
                import unittest
                class A(unittest.TestCase):
                    def test_doc(self):
                        """First line of the doc.

                        More."""
                        self.fail("boom")
                    def test_plain(self):
                        self.fail("x")
                    def test_sub(self):
                        """Doc of a subtest case."""
                        with self.subTest(rule="a"):
                            self.fail("y")
                unittest.main(verbosity=2)
            '''))
            p = subprocess.run([sys.executable, str(t)], capture_output=True, text=True)
        [suite] = lcb.parse(p.stdout + p.stderr, "coral/tools/test_doc.py")
        self.assertEqual(suite.failed_count, 3)
        self.assertEqual(sorted(b.key for b in suite.blocks), ["A.test_doc", "A.test_plain", "A.test_sub (rule='a')"])
        doc = next(b for b in suite.blocks if b.key == "A.test_doc")
        self.assertIn("AssertionError: boom", doc.body)
        self.assertIn("First line of the doc.", doc.body)  # the description is part of the message

    def test_a_multi_line_description_and_a_glued_failed_line_still_count(self):
        # test_lint.py -j: a test whose description spans lines (findings printed before the dashes), and a FAILED line
        # with another worker's stderr glued onto its end.
        log = "\n".join([
            "== lint-controls: python3 coral/tools/test_x.py -j 4",
            "=" * 70, "FAIL: test_a (m.A.test_a)", "error[r]: a.rs:1:1: one", "error[r]: b.rs:2:2: two", "-" * 70,
            "AssertionError: x", "", "-" * 70, "Ran 1 test in 1.0s", "",
            "FAILED (failures=1)worker 3: no Cargo.lock in the tree copy",
            "=" * 70, "FAIL: test_b (m.A.test_b)", "-" * 70, "AssertionError: y", "", "-" * 70, "Ran 1 test in 1.0s", "",
            "FAILED (failures=1)",
            "lint-controls: rc 1 after 2 s: python3 coral/tools/test_x.py -j 4", ""])
        [suite] = lcb.parse(log)
        self.assertEqual((len(suite.blocks), suite.failed_count), (2, 2))
        self.assertIn("error[r]: b.rs:2:2: two", suite.blocks[0].body)

    def test_the_log_of_the_test_lanes_python_suites(self):  # ci/py_suites.py: a whole suite, a part of one, one that it stopped, which has no word
        red = lambda name: ["=" * 70, f"FAIL: {name} (__main__.A.{name})", "-" * 70, "AssertionError: x", "", "-" * 70, "Ran 1 test in 0.1s", "", "FAILED (failures=1)", "", "::endgroup::"]  # noqa: E731
        log = "\n".join(["py-suites: ci/test_a.py: ci/a.py changed", "::group::ci/test_slow.py (stopped at 30 s)", "", "::endgroup::", "py-suites: left to coral-main-tests: ci/test_slow.py (stopped at the 30 s cap on its first run here)",
                         "::group::ci/test_a.py (rc 1, 0 s)", *red("test_a"), "py-suites: rc 1 in 0 s: python3 ci/test_a.py", "::group::ci/test_b.py (rc 0, 0 s)", "OK", "::endgroup::", "py-suites: rc 0 in 0 s: python3 ci/test_b.py",
                         "::group::ci/test_slow.py, a part", *red("test_c"), "py-suites: rc 1 in 2 s: python3 ci/test_slow.py (a part: 1 test failed)", "py-suites: FAILED: ci/test_a.py ci/test_slow.py"])
        self.assertEqual([(s.path, s.rc, [b.key for b in s.blocks]) for s in lcb.parse(log)], [("ci/test_a.py", 1, ["A.test_a"]), ("ci/test_b.py", 0, []), ("ci/test_slow.py", 1, ["A.test_c"])])


class Judged(unittest.TestCase):
    """Negative controls: each fails the bar, and each passes the other rules."""

    def setUp(self):
        self._d = tempfile.TemporaryDirectory()
        self.f = Fixture(Path(self._d.name))

    def tearDown(self):
        self._d.cleanup()

    def test_a_finding_the_change_adds_is_judged(self):
        b = self.f.base()
        self.f.commit({"coral/FINDINGS": MAIN_FINDINGS + "error[nlarith]: c.rs:1:1: the change's own\n"})
        self.f.head_log(["Quarantine.test_planted"])
        rc, out = self.f.judge(b)
        self.assertEqual(rc, 1, out)
        self.assertIn("fails on the merge base too, but for another reason", out)
        self.assertIn("the change's own", out)

    def test_a_second_copy_of_a_main_finding_is_judged(self):
        b = self.f.base()
        self.f.commit({"coral/FINDINGS": MAIN_FINDINGS + "error[vendor]: a.rs:30:1: main's finding\n"})
        self.f.head_log(["Quarantine.test_planted"])
        rc, out = self.f.judge(b)
        self.assertEqual(rc, 1, out)

    def test_run_specific_shas_and_log_dirs_are_not_a_new_failure(self):
        suite = SUITE.replace('if __name__ == "__main__":', RUN_TEXT + '\nif __name__ == "__main__":')
        b = self.f.base(extra={self.f.SUITE_PATH: suite})
        self.f.commit({"coral/src.rs": "fn x() {}\n"})
        self.f.head_log(["RunText.test_bar_output"])
        # The message names /tmp/t. A runner's temp directory is /tmp or another: normalized on the head alone, the line would look new.
        for tmp in ("/tmp", self._d.name):
            with self.subTest(tmp=tmp), mock.patch.object(tempfile, "tempdir", tmp):
                rc, out = self.f.judge(b)
                self.assertEqual(rc, 0, out)
                self.assertIn("NOTE: coral/tools/test_fake.py::RunText.test_bar_output", out)

    def test_shas_of_every_shape_read_the_same(self):  # short shas of digits only, or of letters only, too
        for head, base in (("1234567890ab", "abcdef012345"), ("12345678", "0a1b2c3d"), ("1234567890ab", "abcdefab0123"),
                           ("abcdef0123456789" * 2 + "abcdef01", "9" * 40)):
            self.assertEqual(lcb.message([f"head {head}, base {head[:8]}"], []),
                             lcb.message([f"head {base}, base {base[:8]}"], []), (head, base))
        self.assertNotEqual(lcb.message(["the defaced row"], []), lcb.message(["the effaced row"], []))

    def test_a_different_assertion_beside_run_specific_text_is_judged(self):  # negative control for the one above
        suite = SUITE.replace('if __name__ == "__main__":', RUN_TEXT + '\nif __name__ == "__main__":')
        b = self.f.base(extra={self.f.SUITE_PATH: suite})
        self.f.commit({"coral/FINDINGS": MAIN_FINDINGS + "error[bytes]: c.rs:1:1: the change's own\n"})
        self.f.head_log(["RunText.test_bar_output"])
        rc, out = self.f.judge(b)
        self.assertEqual(rc, 1, out)
        self.assertIn("RunText.test_bar_output fails on the merge base too, but for another reason", out)
        self.assertIn("the change's own", out)

    def test_a_test_that_passes_on_the_base_is_judged(self):
        b = self.f.base("")
        self.f.commit({"coral/FINDINGS": "error[vendor]: a.rs:3:1: new\n"})
        self.f.head_log(["Quarantine.test_planted"])
        rc, out = self.f.judge(b)
        self.assertEqual(rc, 1, out)
        self.assertIn("Quarantine.test_planted fails here and not on the merge base", out)

    def test_another_failure_of_a_test_main_also_fails_is_judged(self):
        # The change turns the planted rule off (a tool edit): the test now fails for that reason too, while main
        # fails it on its own findings. Same id, a message line the base lacks.
        b = self.f.base()
        self.f.commit({"coral/RULE_OFF": "x\n"})
        self.f.head_log(["Quarantine.test_rule_is_on", "Quarantine.test_planted"])
        rc, out = self.f.judge(b)
        self.assertEqual(rc, 1, out)
        self.assertIn("Quarantine.test_rule_is_on fails here and not on the merge base", out)
        self.assertIn("NOTE: coral/tools/test_fake.py::Quarantine.test_planted", out)

    def test_an_error_where_the_base_fails_is_judged(self):
        b = self.f.base()
        self.f.commit({"coral/FINDINGS": "error[vendor a.rs:3:1: no closing bracket\n"})
        self.f.head_log(["Quarantine.test_planted"])
        rc, out = self.f.judge(b)
        self.assertEqual(rc, 1, out)
        self.assertIn("for another reason", out)

    def test_a_test_whose_body_the_change_edits_is_judged(self):
        b = self.f.base()
        self.f.commit({Fixture.SUITE_PATH: SUITE.replace("a planted finding", "the planted finding")})
        self.f.head_log(["Quarantine.test_planted"])
        rc, out = self.f.judge(b)
        self.assertEqual(rc, 1, out)
        self.assertIn("the change edits its test function Quarantine.test_planted (coral/tools/test_fake.py): judged",
                      out)

    def test_a_test_whose_helper_file_in_the_traceback_the_change_edits_is_judged(self):
        b = self.f.base(extra={"coral/RULE_OFF": "x\n"})
        self.f.commit({"coral/tools/test_helper_part.py": HELPER.replace("is not refused", "is not refused here")})
        self.f.head_log(["Quarantine.test_rule_is_on"])
        rc, out = self.f.judge(b)
        self.assertEqual(rc, 1, out)
        self.assertIn("uses what the change edits (check in coral/tools/test_helper_part.py): judged", out)

    def test_a_crashed_suite_is_judged(self):
        b = self.f.base()
        self.f.commit({Fixture.SUITE_PATH.replace("test_fake", "test_crash"): "raise SystemExit('boom')\n"})
        self.f.head_log([], suite="coral/tools/test_crash.py")
        rc, out = self.f.judge(b)
        self.assertEqual(rc, 1, out)
        self.assertIn("with 0 FAIL/ERROR block(s)", out)

    def test_a_suite_with_fewer_blocks_than_failures_is_judged(self):
        b = self.f.base()
        self.f.commit({"coral/src.rs": "x\n"})
        self.f.head_log(["Quarantine.test_planted"], mangle=lambda o: o.replace("FAILED (failures=1)", "FAILED (failures=2)"))
        rc, out = self.f.judge(b)
        self.assertEqual(rc, 1, out)
        self.assertIn("1 FAIL/ERROR block(s) for 2 counted failure(s)", out)

    def test_a_killed_suite_is_judged(self):
        b = self.f.base()
        self.f.head_log(["Quarantine.test_planted"])
        self.f.log.write_text("\n".join(self.f.log.read_text().splitlines()[:-1]) + "\n")
        rc, out = self.f.judge(b)
        self.assertEqual(rc, 1, out)
        self.assertIn("never printed its end line", out)

    def test_no_merge_base_is_judged(self):
        self.f.base()
        self.f.head_log(["Quarantine.test_planted"])
        rc, out = self.f.judge("")
        self.assertEqual(rc, 1, out)
        self.assertIn("no merge base to compare with", out)

    def test_a_suite_missing_on_the_base_is_judged(self):
        b = self.f.base()
        new = "coral/tools/test_new.py"
        self.f.commit({new: SUITE})
        # not an edit of its file by name: the log names it under another path the change did not touch
        self.f.head_log(["Quarantine.test_planted"], suite=new)
        rc, out = self.f.judge(b)
        self.assertEqual(rc, 1, out)
        self.assertIn("coral/tools/test_new.py", out)

    def test_a_log_with_no_failed_suite_is_judged(self):
        b = self.f.base("")
        self.f.head_log(["Quarantine.test_passes"])
        rc, out = self.f.judge(b)
        self.assertEqual(rc, 1, out)
        self.assertIn("no failed suite found", out)


class FunctionLevel(unittest.TestCase):
    """Reach: the change edits a test's own function (or adds or renames it), or something it uses: a helper or
    fixture in its file, or a name of a module it imports. Every failed test runs on the base; a reached one is
    excused only when main fails it identically, and its NOTE names why it was reached. Planted controls: each case
    that reaches a test with main's identical failure is excused with that reason; a reached test main passes, or
    fails differently, is judged."""

    def setUp(self):
        self._d = tempfile.TemporaryDirectory()
        self.f = Fixture(Path(self._d.name))

    def tearDown(self):
        self._d.cleanup()

    def run_suite(self, base: str, head_suite: str, ids: list[str], extra: dict[str, str | None] | None = None):
        self.assertNotEqual(head_suite, SUITE, "the planted edit did not apply")
        self.f.commit({Fixture.SUITE_PATH: head_suite, **(extra or {})})
        self.f.head_log(ids)
        return self.f.judge(base)

    def test_editing_another_test_excuses_an_untouched_red_one(self):
        b = self.f.base()
        rc, out = self.run_suite(b, SUITE.replace("    def test_passes(self):\n        pass\n",
                                                  "    def test_passes(self):\n        self.assertTrue(1)\n"),
                                 ["Quarantine.test_planted"])
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE: coral/tools/test_fake.py::Quarantine.test_planted fails identically on the merge base",
                      out)

    def test_editing_the_red_tests_body_is_still_compared(self):
        b = self.f.base()
        rc, out = self.run_suite(b, SUITE.replace('["error[bytes]: planted.rs:1:1: a planted finding"]',
                                                  '["error[bytes]: planted.rs:2:1: a planted finding"]'),
                                 ["Quarantine.test_planted"])
        self.assertEqual(rc, 0, out)  # the change reaches it, but main fails it identically
        self.assertIn("edits its test function Quarantine.test_planted", out)

    def test_editing_a_helper_both_use_compares_both(self):
        b = self.f.base()
        rc, out = self.run_suite(b, SUITE.replace("if ln]", "if ln.strip()]"),
                                 ["Quarantine.test_planted", "Whole.test_clean"])
        self.assertEqual(rc, 0, out)  # the change reaches it, but main fails it identically
        self.assertIn("Quarantine.test_planted failed and uses what the change edits (findings in "
                      "coral/tools/test_fake.py), but fails identically", out)
        self.assertIn("Whole.test_clean failed and uses what the change edits (findings", out)

    def test_a_module_constant_reaches_only_its_users(self):
        # ROOT is read by findings(), which test_planted calls; test_rule_is_on reaches neither (it fails on the base
        # too: RULE_OFF is main's).
        b = self.f.base(extra={"coral/RULE_OFF": "x\n"})
        rc, out = self.run_suite(b, SUITE.replace("ROOT = Path(__file__).resolve().parent.parent",
                                                  "ROOT = Path(__file__).resolve().parents[1]"),
                                 ["Quarantine.test_planted", "Quarantine.test_rule_is_on"])
        self.assertEqual(rc, 0, out)  # the change reaches it, but main fails it identically
        self.assertIn("Quarantine.test_planted failed and uses what the change edits (", out)
        self.assertIn("NOTE: coral/tools/test_fake.py::Quarantine.test_rule_is_on fails identically", out)

    def test_a_new_test_is_judged_and_its_red_neighbour_excused(self):
        b = self.f.base()
        rc, out = self.run_suite(b, SUITE.replace("    def test_passes(self):\n",
                                                  "    def test_new(self):\n"
                                                  "            self.assertEqual(findings(), [])\n\n"
                                                  "    def test_passes(self):\n"),
                                 ["Quarantine.test_new", "Quarantine.test_planted"])
        self.assertEqual(rc, 1, out)
        self.assertIn("Quarantine.test_new is new or renamed in this change (coral/tools/test_fake.py): judged", out)
        self.assertIn("NOTE: coral/tools/test_fake.py::Quarantine.test_planted fails identically", out)

    def test_a_renamed_test_is_judged(self):
        b = self.f.base()
        rc, out = self.run_suite(b, SUITE.replace("def test_planted(self):", "def test_planted_once(self):"),
                                 ["Quarantine.test_planted_once"])
        self.assertEqual(rc, 1, out)
        self.assertIn("Quarantine.test_planted_once is new or renamed in this change", out)

    def test_a_moved_test_is_still_compared(self):
        b = self.f.base()
        planted = SUITE[SUITE.index("    def test_planted"):SUITE.index("    def test_rule_is_on")]
        moved = SUITE.replace(planted, "").replace("    def test_passes(self):\n        pass\n",
                                                   "    def test_passes(self):\n        pass\n\n" + planted)
        rc, out = self.run_suite(b, moved, ["Quarantine.test_planted"])
        self.assertEqual(rc, 0, out)  # the change reaches it, but main fails it identically
        self.assertIn("edits its test function Quarantine.test_planted", out)

    def test_a_fixture_of_its_class_is_still_compared(self):
        b = self.f.base()
        rc, out = self.run_suite(b, SUITE.replace("class Quarantine(unittest.TestCase):\n",
                                                  "class Quarantine(unittest.TestCase):\n"
                                                  "    def setUp(self):\n        self.n = 1\n\n"),
                                 ["Quarantine.test_planted"])
        self.assertEqual(rc, 0, out)  # the change reaches it, but main fails it identically
        self.assertIn("Quarantine.test_planted failed and uses what the change edits (Quarantine in", out)

    def test_an_untouched_class_fixture_is_excused_and_an_edited_one_judged(self):
        b = self.f.base()
        rc, out = self.run_suite(b, SUITE.replace("    def test_passes(self):\n        pass\n",
                                                  "    def test_passes(self):\n        self.assertTrue(1)\n"),
                                 ["Fixtured"])
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE: coral/tools/test_fake.py::Fixtured.setUpClass fails identically", out)
        rc, out = self.run_suite(b, SUITE.replace('assert not findings(), "', 'assert not findings(), "found: "+"'),
                                 ["Fixtured"])
        self.assertEqual(rc, 1, out)
        self.assertIn("Fixtured.setUpClass failed and uses what the change edits (Fixtured in", out)

    def test_a_comment_between_tests_excuses(self):
        b = self.f.base()
        rc, out = self.run_suite(b, SUITE.replace("    def test_passes(self):\n",
                                                  "    # a note about the next test\n"
                                                  "    def test_passes(self):\n"),
                                 ["Quarantine.test_planted"])
        self.assertEqual(rc, 0, out)

    def test_a_module_statement_no_test_can_be_told_apart_from_reaches_all(self):
        b = self.f.base()
        rc, out = self.run_suite(b, SUITE.replace("import test_helper_part\n",
                                                  "import test_helper_part\nprint('loaded', file=sys.stderr)\n"),
                                 ["Quarantine.test_planted"])
        self.assertEqual(rc, 0, out)  # the change reaches it, but main fails it identically
        self.assertIn("a statement of coral/tools/test_fake.py no test can be told apart from", out)

    def test_an_unused_addition_to_an_imported_helper_excuses(self):
        b = self.f.base(extra={"coral/RULE_OFF": "x\n"})
        self.f.commit({"coral/tools/test_helper_part.py": HELPER + "def other(case):\n    return 1\n"})
        self.f.head_log(["Quarantine.test_rule_is_on", "Quarantine.test_planted"])
        rc, out = self.f.judge(b)
        self.assertEqual(rc, 0, out)
        self.assertEqual(out.count("NOTE:"), 2, out)

    def test_a_main_guard_in_an_imported_helper_excuses(self):
        # A new tool imported by a test's module: its `if __name__ == "__main__":` block never runs on import.
        b = self.f.base()
        self.f.commit({"coral/tools/test_helper_part.py": HELPER + 'if __name__ == "__main__":\n    print("cli")\n'})
        self.f.head_log(["Quarantine.test_planted"])
        rc, out = self.f.judge(b)
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE: coral/tools/test_fake.py::Quarantine.test_planted fails identically", out)

    def test_any_other_module_statement_in_an_imported_helper_judges(self):  # negative control
        b = self.f.base()
        self.f.commit({"coral/tools/test_helper_part.py": HELPER + 'if True:\n    print("on import")\n'})
        self.f.head_log(["Quarantine.test_planted"])
        rc, out = self.f.judge(b)
        self.assertEqual(rc, 0, out)  # the change reaches it, but main fails it identically
        self.assertIn("no test can be told apart from, but fails identically", out)

    def test_an_imported_helper_change_judges_its_user_only(self):
        b = self.f.base(extra={"coral/RULE_OFF": "x\n"})
        self.f.commit({"coral/tools/test_helper_part.py": HELPER.replace('"RULE_OFF"', '"RULE" + "_OFF"')})
        self.f.head_log(["Quarantine.test_rule_is_on", "Quarantine.test_planted"])
        rc, out = self.f.judge(b)
        self.assertEqual(rc, 1, out)
        self.assertIn("Quarantine.test_rule_is_on failed and uses what the change edits (check in "
                      "coral/tools/test_helper_part.py): judged", out)
        self.assertIn("NOTE: coral/tools/test_fake.py::Quarantine.test_planted fails identically", out)

    def test_a_reached_test_main_passes_is_judged(self):  # negative control for the base comparison of reached tests
        b = self.f.base(findings="")
        rc, out = self.run_suite(b, SUITE.replace("if ln]", "if ln] + ['error[vendor]: x.rs:1:1: the change adds']"),
                                 ["Quarantine.test_planted"])
        self.assertEqual(rc, 1, out)
        self.assertIn("Quarantine.test_planted failed and uses what the change edits (findings in "
                      "coral/tools/test_fake.py): judged; it fails here and not on the merge base", out)
        self.assertNotIn("NOTE:", out)

    def test_an_edited_runner_reaches_its_tests(self):
        # A suite whose tests live in another file (test_lint.py and lint_tests/): an edit to the runner reaches every
        # test it runs.
        runner = textwrap.dedent('''\
            import sys, unittest
            from pathlib import Path
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from test_fake import *
            if __name__ == "__main__":
                unittest.main(verbosity=2)
        ''')
        b = self.f.base(extra={"coral/tools/test_runner.py": runner})
        self.f.commit({"coral/tools/test_runner.py": runner.replace("verbosity=2", "verbosity=1")})
        self.f.head_log(["Quarantine.test_planted"], suite="coral/tools/test_runner.py")
        rc, out = self.f.judge(b)
        self.assertEqual(rc, 0, out)  # the change reaches it, but main fails it identically
        self.assertIn("the change edits its suite runner coral/tools/test_runner.py, but fails identically", out)


# A suite whose tests live in other files, like test_lint.py and lint_tests/: with `-j N` it runs each test id in its own
# process, N at a time, and prints test_lint.py -j's format: a `label ... ok|FAIL (N s)` line per test, a failed test's
# whole output (its own `Ran 1 test` and FAILED line) and a last `Ran N tests ... with J jobs:` line. With no id it runs
# every test of test_fake.py. FAKE_CRASH set: it dies after one test; FAKE_BARE=<id>: that test fails with no block
# (test_lint.py's error_callback, a worker that died).
RUNNER = textwrap.dedent('''\
    import os, subprocess, sys, unittest
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    HERE = Path(__file__).resolve().parent
    sys.path.insert(0, str(HERE))
    import test_fake

    def ids_of(suite):
        for t in suite:
            if isinstance(t, unittest.TestSuite):
                yield from ids_of(t)
            else:
                yield ".".join(t.id().split(".")[1:3])

    def main(argv):
        jobs = 1
        if argv[:1] == ["-j"]:
            jobs, argv = int(argv[1]), argv[2:]
        ids = argv or sorted(set(ids_of(unittest.defaultTestLoader.loadTestsFromModule(test_fake))))
        run = lambda i: subprocess.run([sys.executable, "-m", "unittest", "-v", f"test_fake.{i}"], cwd=HERE,
                                       capture_output=True, text=True)
        failed = []
        with ThreadPoolExecutor(jobs) as ex:
            for n, (i, p) in enumerate(zip(ids, ex.map(run, ids))):
                bare = i == os.environ.get("FAKE_BARE")  # test_lint.py's worker error: a FAIL with repr(e) only
                ok = p.returncode == 0 and not bare
                print(f"{i} ... {'ok' if ok else 'FAIL'} (0.1 s)")
                if bare:
                    print("BrokenProcessPool('a worker died')")
                elif not ok:
                    print(p.stderr + p.stdout)
                    failed.append(i)
                sys.stdout.flush()
                if os.environ.get("FAKE_CRASH") and n == 0:
                    os._exit(3)
        print(f"\\nRan {len(ids)} tests in 0.1 s with {jobs} jobs: " + (f"FAILED {len(failed)}" if failed else "OK"))
        return 1 if failed else 0

    if __name__ == "__main__":
        sys.exit(main(sys.argv[1:]))
''')
RUNNER_PATH = "coral/tools/test_lint.py"  # the name gets `-j` on the base, like the real one


class ParallelRunner(unittest.TestCase):
    """test_lint.py -j's format, from a real parallel runner: a test marked `... FAIL` with no block after it (a worker
    that died: test_lint.py's error_callback prints repr(e) only, no FAILED line) is judged, never passed."""

    def setUp(self):
        self._d = tempfile.TemporaryDirectory()
        self.f = Fixture(Path(self._d.name))
        self.b = self.f.base(extra={RUNNER_PATH: RUNNER})
        self.f.commit({"coral/README": "an unrelated edit\n"})

    def tearDown(self):
        self._d.cleanup()

    def test_a_parallel_fail_with_no_block_is_judged(self):
        os.environ["FAKE_BARE"] = "Whole.test_clean"
        try:
            self.f.head_log(["-j", "2", "Quarantine.test_planted", "Whole.test_clean"], suite=RUNNER_PATH)
        finally:
            del os.environ["FAKE_BARE"]
        rc, out = self.f.judge(self.b)
        self.assertEqual(rc, 1, out)
        self.assertIn("1 failed test(s) with no FAIL/ERROR block (Whole.test_clean): judged", out)

    def test_parallel_failures_with_blocks_are_compared_on_the_base(self):  # the same run, no dead worker
        self.f.head_log(["-j", "2", "Quarantine.test_planted", "Whole.test_clean"], suite=RUNNER_PATH)
        rc, out = self.f.judge(self.b)
        self.assertEqual(rc, 0, out)
        self.assertIn(f"NOTE: {RUNNER_PATH}::Whole.test_clean fails identically", out)


class Parse(unittest.TestCase):
    """test_lint.py -j's format: a `... FAIL` line, then a one-test block with its own `Ran 1 test` and FAILED line."""
    LOG = textwrap.dedent('''\
        == lint-controls: python3 coral/tools/test_lint.py -j 4 OldNames.test_planted Quarantine.test_x
        OldNames.test_planted [case 0] ... FAIL (7.4 s)
        ======================================================================
        FAIL: test_planted (coral_lint_test_old_names.OldNames.test_planted) (rule='no-role')
        ----------------------------------------------------------------------
        Traceback (most recent call last):
          File "/work/coral/tools/lint_tests/test_old_names.py", line 54, in test_planted
            self.assertTrue(new, f"{rule}: the planted old name is not refused")
            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
        AssertionError: set() is not true : no-role: the planted old name is not refused

        ----------------------------------------------------------------------
        Ran 1 test in 7.388s

        FAILED (failures=1)
        Quarantine.test_x ... FAIL (5.7 s)
        ======================================================================
        ERROR: test_x (coral_lint_test_quarantine.Quarantine.test_x)
        ----------------------------------------------------------------------
        Traceback (most recent call last):
          File "/work/coral/tools/lint_tests/test_quarantine.py", line 45, in test_x
            self.only_vla("bytes", "keeps out no finding")
          File "/work/coral/tools/lint_tests/lint_harness.py", line 544, in only_vla
            raise KeyError("x")
        KeyError: 'x'

        ----------------------------------------------------------------------
        Ran 1 test in 5.701s

        FAILED (errors=1)
        lint-controls: rc 1 after 78 s: python3 coral/tools/test_lint.py -j 4 OldNames.test_planted Quarantine.test_x
    ''')

    def test_blocks_keys_frames_and_counts(self):
        [s] = lcb.parse(self.LOG)
        self.assertEqual((s.path, s.rc, s.failed_count), ("coral/tools/test_lint.py", 1, 2))
        self.assertEqual([b.key for b in s.blocks], ["OldNames.test_planted (rule='no-role')", "Quarantine.test_x"])
        self.assertEqual([b.rerun for b in s.blocks], ["OldNames.test_planted", "Quarantine.test_x"])
        self.assertEqual(s.blocks[1].frames, ["/work/coral/tools/lint_tests/test_quarantine.py",
                                              "/work/coral/tools/lint_tests/lint_harness.py"])
        self.assertEqual(dict(lcb.message(s.blocks[0].body, ["/work"])),
                         {"AssertionError: set() is not true": 1, "no-role: the planted old name is not refused": 1})
        self.assertEqual(dict(lcb.message(s.blocks[1].body, ["/work"])), {"KeyError: 'x'": 1})

    def test_a_class_fixture_error_reruns_its_class(self):
        log = self.LOG.replace("ERROR: test_x (coral_lint_test_quarantine.Quarantine.test_x)",
                               "ERROR: setUpClass (coral_lint_test_quarantine.Quarantine)")
        [s] = lcb.parse(log)
        self.assertEqual(s.blocks[1].rerun, "Quarantine")


class Cost(unittest.TestCase):
    def test_a_base_rerun_of_one_failed_test_takes_seconds(self):
        with tempfile.TemporaryDirectory() as d:
            f = Fixture(Path(d))
            b = f.base()
            f.head_log(["Quarantine.test_planted"])
            t0 = sum(os.times()[:4])
            rc, out = f.judge(b)
            self.assertEqual(rc, 0, out)
            self.assertLess(sum(os.times()[:4]) - t0, 30, out)  # of the CPU, its processes included


if __name__ == "__main__":
    unittest.main(verbosity=2)
