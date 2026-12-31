#!/usr/bin/env python3
"""Tests of onboarding_report.py. Run: python3 coral/tools/test_onboarding_report.py"""
# bar-reads: coral/tools/kernel-onboarding coral/tools/kernel-onboarding/README.md
import contextlib
import io
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import onboarding_report as r  # noqa: E402

LOG = """entry = "{entry}"
date = 2026-12-{day:02}
case = "{case}"
{top}
[minutes]
all = {minutes}
[lines]
contract = 10
[scaffold]
slots = 3
filled = 1
corrected = {corrected}
{rest}
"""


class Report(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = pathlib.Path(t.name) / "logs"
        self.d.mkdir()

    def log(self, entry, day=1, case="known", minutes=30, corrected=0, top="", rest=""):
        text = LOG.format(entry=entry, day=day, case=case, minutes=minutes, corrected=corrected, top=top, rest=rest)
        (self.d / f"{entry}.toml").write_text(text, encoding="utf-8")

    def fix(self, name, day, *keys):
        text = f"date = 2026-12-{day:02}\nchange = \"#1\"\nfixes = {list(keys)}\n".replace("'", '"')
        (self.d / f"fix-{name}.toml").write_text(text, encoding="utf-8")

    def run_it(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = r.main([str(self.d)])
        return rc, out.getvalue() + err.getvalue()

    def test_no_logs_yet(self):
        self.assertEqual(self.run_it()[0], 0)

    def test_the_folder_that_it_reads_is_in_the_tree(self):
        """A folder that is not there holds no log, and the report passes: a move would have left it empty and green."""
        self.assertTrue((r.LOGS / "README.md").is_file(), r.LOGS)

    def test_the_examples_pass(self):
        """The two files a reader copies: the log, and the repair that answers its trigger."""
        examples = [p for p in (HERE / "gated_act.example.toml", HERE / "fix-cache-flag.example.toml",
                                HERE / "kernel-onboarding/README.md") if p.is_file()]
        if examples[-1].name == "README.md":  # on main they stand in the directory's README
            log, fix = [x.split("```")[0] for x in examples[-1].read_text(encoding="utf-8").split("```toml\n")[1:3]]
        else:
            log, fix = [p.read_text(encoding="utf-8") for p in examples]
        (self.d / "ind_267af156.toml").write_text(log, encoding="utf-8")
        rc, out = self.run_it()
        self.assertEqual(rc, 1, out)
        self.assertIn("ind_267af156:outside", out)
        (self.d / "fix-cache-flag.toml").write_text(fix, encoding="utf-8")
        rc, out = self.run_it()
        self.assertEqual((rc, "no trigger holds" in out), (0, True), out)

    def test_a_later_speedup_leaves_old_logs_alone(self):
        for i in range(6):
            self.log(f"slow{i}", day=1 + i, minutes=100)
        self.assertEqual(self.run_it()[0], 0)
        for i in range(8):
            self.log(f"quick{i}", day=10 + i, minutes=10)
        rc, out = self.run_it()
        self.assertEqual(rc, 0, out)

    def test_the_budget_is_the_median_of_the_five_before(self):
        for i in range(5):
            self.log(f"a{i}", day=1 + i, minutes=10)
        self.log("b", day=9, minutes=21)
        rc, out = self.run_it()
        self.assertEqual(rc, 1)
        self.assertIn("b:budget  21 min, budget 10", out)
        self.log("b", day=9, minutes=20)
        self.assertEqual(self.run_it()[0], 0)

    def test_the_first_budget_until_there_are_five(self):
        for i in range(4):
            self.log(f"a{i}", day=1 + i, minutes=10)
        self.log("b", day=9, minutes=119)
        self.assertEqual(self.run_it()[0], 0)

    def test_a_log_cannot_clear_itself(self):
        self.log("a", corrected=1, top='fixes = ["a:scaffold"]')
        rc, out = self.run_it()
        self.assertEqual(rc, 2)
        self.assertIn("a repair has a file of its own", out)

    def test_a_repair_clears_what_it_names(self):
        self.log("a", day=5, corrected=1, rest='[[fault]]\nwhat = "x"\ncaught = "hardware"')
        self.fix("fill", 6, "a:scaffold")
        rc, out = self.run_it()
        self.assertEqual(rc, 1)
        self.assertIn("a:hardware", out)
        self.assertNotIn("a:scaffold", out)
        self.fix("check", 5, "a:hardware")
        self.assertEqual(self.run_it()[0], 0)

    def test_a_repair_older_than_the_trigger_or_of_nothing(self):
        self.log("a", day=5, corrected=1)
        self.fix("early", 4, "a:scaffold")
        self.assertEqual(self.run_it()[0], 2)
        self.fix("early", 6, "a:scafold")
        rc, out = self.run_it()
        self.assertEqual(rc, 2)
        self.assertIn("no log ever met a:scafold", out)

    def test_one_friction_in_two_of_three(self):
        f = '[[friction]]\nkind = "build"\nminutes = 9\nnote = "n"'
        self.log("a", day=1, rest=f)
        self.log("b", day=2)
        self.log("c", day=3)
        self.log("d", day=4, rest=f)
        self.assertEqual(self.run_it()[0], 0, "three logs apart")
        self.log("e", day=5)
        self.log("f", day=6, rest=f)
        rc, out = self.run_it()
        self.assertEqual(rc, 1)
        self.assertIn("f:twice-build", out)
        self.fix("image", 6, "f:twice-build")
        self.assertEqual(self.run_it()[0], 0)

    def test_malformed(self):
        for top, rest in (('x = "', ""), ("", '[[friction]]\nkind = "other"'), ("", '[[fault]]\nwhat = "x"\ncaught = "luck"'),
                          ("", '[[outside]]\npath = "p"')):
            self.log("a", top=top, rest=rest)
            self.assertEqual(self.run_it()[0], 2, (top, rest))
        self.log("a", minutes=-1)
        self.assertEqual(self.run_it()[0], 2)
        self.log("a", case="other")
        self.assertEqual(self.run_it()[0], 2)


if __name__ == "__main__":
    unittest.main()
