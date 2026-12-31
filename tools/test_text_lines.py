"""text_lines.py: every line that a request's text lacks, in the first seconds of its check."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import text_lines  # noqa: E402

AT = "coral/config/planted-faults"
CONTROL = '[planted_features.expect."{0}"]\nsite = "a/src/lib.rs::f"\n[[planted_features.expect."{0}".edit]]\nfile = "a/src/lib.rs"\nreplace = "{1}"\nwith = "drop()"\n'


class TextLines(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.top = Path(d.name).resolve()
        (self.top / "ci/hooks").mkdir(parents=True)
        (self.top / "ci/hooks/early_lint.py").write_text((HERE.parents[1] / "ci/hooks/early_lint.py").read_text())
        self.git("init", "-q")
        self.base = self.commit({f"{AT}/{i}.toml": CONTROL.format(i, "keep()") for i in ("PF-a.mut-x", "PF-a.mut-y", "PF-b.mut-z")})
        self.commit({f"{AT}/PF-a.mut-x.toml": CONTROL.format("PF-a.mut-x", "kept()"), f"{AT}/PF-a.mut-y.toml": None})

    def git(self, *a):
        return subprocess.run(["git", "-C", str(self.top), "-c", "user.name=t", "-c", "user.email=t@t", *a], capture_output=True, text=True, check=True).stdout.strip()

    def commit(self, files):
        for f, text in files.items():
            (self.top / f).parent.mkdir(parents=True, exist_ok=True)
            (self.top / f).unlink() if text is None else (self.top / f).write_text(text)
        self.git("add", "-A"), self.git("commit", "-qm", "x")
        return self.git("rev-parse", "HEAD")

    def lacks(self, body: str | None, **said: str) -> list[str]:
        """With tools that say `said` ({its name without .py: its output})."""
        tools = self.top / "tools"
        tools.mkdir(exist_ok=True)
        for t in ("driver_runs", "pr_size", "stop_list", "could_be_proved"):
            (tools / f"{t}.py").write_text(f"import sys, time\n{said.get(t, '')}\n")
        env = {k: v for k, v in os.environ.items() if k not in ("CORAL_PR", "GH_TOKEN", "CORAL_PR_BODY")} | ({} if body is None else {"CORAL_PR_BODY": body})
        with mock.patch.object(text_lines, "HERE", tools), mock.patch.dict(os.environ, env, clear=True), mock.patch.object(text_lines, "ASK_S", 3):
            return text_lines.lacks(self.top / "coral", self.base)

    def test_a_control_that_the_text_does_not_name_is_said_with_its_form(self):
        both = "sites: `control-changed: <id>, <why>` for PF-a.mut-x; `control-retired: <id>, <why>` for PF-a.mut-y"
        self.assertEqual(self.lacks("no line"), [both])
        self.assertEqual(self.lacks("- `control-changed: PF-a.mut-x, meant`\r\n"), ["sites: `control-retired: <id>, <why>` for PF-a.mut-y"])
        self.assertEqual(self.lacks("control-changed: PF-a.*, meant\ncontrol-retired: PF-a.mut-y, gone\n"), [])  # nothing is missing
        self.assertEqual(self.lacks("the text says control-changed: PF-a.mut-x within a sentence"), [both])  # control: no line of its own
        self.assertEqual(self.lacks(None), [])  # a text that cannot be read lacks nothing that is known

    def test_all_rules_are_said_together_and_what_is_no_line_is_not(self):
        got = self.lacks("control-changed: PF-a.*, x\ncontrol-retired: PF-a.*, x", driver_runs="print('error[driver-runs]: the body has no `driver-run:` line')", pr_size="print('error[prsize]: the pull request touches 257 files')",
                         stop_list="print('error[stop-list]: the list file is broken'); print('error[other]: x')", could_be_proved="print('error[could-be-proved]: the trusted code grows')")
        self.assertEqual(got, ["driver-runs: the body has no `driver-run:` line", "prsize: the pull request touches 257 files", "could-be-proved: the trusted code grows"])

    def test_an_asker_that_is_slow_or_breaks_takes_no_other_away(self):
        got = self.lacks("", driver_runs="time.sleep(30)", pr_size="raise ValueError('planted')", stop_list="print('error[stop-list]: the pull request adds 1 form', file=sys.stderr)")
        self.assertEqual([g.split(":")[0] for g in got], ["stop-list", "sites"])

    def test_the_rules_are_words_of_the_tools(self):  # a rule that got another name would be said by its gate alone
        for rule, tool in (("driver-runs", "driver_runs"), ("prsize", "pr_size"), ("stop-list", "stop_list"), ("could-be-proved", "could_be_proved")):
            self.assertIn(f"error[{rule}]: {text_lines.RULES[rule]}", (HERE / f"{tool}.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
