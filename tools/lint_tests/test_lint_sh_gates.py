"""Lint controls: class LintShGates (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import importlib.util
import re
import sys
import unittest

from lint_harness import HERE


def runner():
    """tools/test_lint.py as a module (it defines no test): LintSh and lint_sh_change."""
    name = "coral_lint_runner_for_lint_sh_gates"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / "test_lint.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def after(text: str, anchor: str, line: str) -> str:
    """`text` with `line` inserted after the first line starting with `anchor`."""
    i = text.index("\n", text.index("\n" + anchor) + 1) + 1
    return text[:i] + line + "\n" + text[i:]


class LintShGates(unittest.TestCase):
    """test_lint.py's lint_sh_change: an edit of tools/lint.sh selects only the gates whose sections it changes, and
    anything it cannot pin to gates selects every gate (fail closed). What plan() selects for those gates is tested in
    tools/test_bar.py (ControlSelection), which runs the selection as bar.sh does."""

    def setUp(self):
        self.tl = runner()
        self.live = (HERE / "lint.sh").read_text()

    def change(self, new: str, old: str | None = None):
        return self.tl.lint_sh_change(self.live if old is None else old, new)

    def test_live_file_cuts_into_one_section_per_gate(self):
        sh = self.tl.LintSh(self.live)
        self.assertEqual(sorted(set().union(*sh.gates.values())), sorted(sh.steps))
        self.assertEqual([k for k, why in sh.shared.items() if why], [], "a section of lint.sh is shared")
        self.assertEqual(self.change(self.live), (set(), set(), set()))

    def test_one_gate_edit_selects_only_that_gate(self):
        self.assertEqual(self.change(after(self.live, "sites_check() {", "  : edited"))[0], {"sites"})
        gates, tools, _ = self.change(after(self.live, "step prsize ", ": edited"))
        self.assertEqual((gates, tools), ({"prsize"}, {"pr_size.py"}))  # the script that gate runs
        # a removed line counts on the old side
        self.assertEqual(self.change(self.live, after(self.live, "mutate_shard() {", "  : edited"))[0], {"mutate"})

    def test_comment_edit_selects_no_gate(self):
        for anchor in ("#   1. strata", "# step NAME CMD", "# manual_packages:"):
            with self.subTest(anchor=anchor):
                self.assertEqual(self.change(after(self.live, anchor, "# edited comment")), (set(), set(), set()))

    def test_added_gate_selects_it(self):
        new = self.live.replace('steps="', 'steps="edited ', 1)
        new = after(new, "step manual ", 'echo "== edited"\nstep edited true')
        self.assertEqual(self.change(new)[0], {"edited"})

    def test_shared_code_selects_every_gate(self):  # negative controls: fail closed
        cases = {
            "the step helper": after(self.live, "step() {", "  : edited"),
            "the tool installs": after(self.live, "install() {", "  : edited"),
            "argument parsing": after(self.live, "  --only | --skip)", "    : edited"),
            "the trailer": self.live.replace('exit "$rc"', 'exit "$rc" # edited', 1),
            "a gate removed": re.sub(r'(?m)^(steps=".*) parked ', r"\1 ", self.live),
            "gates reordered": re.sub(r'(?m)^steps="strata ast ', 'steps="ast strata ', self.live),
            # at the end of the file: nothing after it can close the quote (bash, like the lexer, reads on through
            # comment lines, so a planted quote mid-file closes at the next apostrophe in any later comment)
            "unbalanced quotes": self.live + "echo 'edited\n",
            "an unbalanced block": after(self.live, "sites_check() {", "  if true; then"),
            "a heredoc": after(self.live, "sites_check() {", "  cat <<EOF\nedited\nEOF"),
            "no sections": re.sub(r'(?m)^echo "== ', 'echo "-- ', self.live),
        }
        for what, new in cases.items():
            with self.subTest(what=what):
                self.assertNotEqual(new, self.live)
                self.assertIsInstance(self.change(new), str)
        self.assertIsInstance(self.tl.lint_sh_change(None, self.live), str)  # added
        self.assertIsInstance(self.tl.lint_sh_change(self.live, None), str)  # deleted
        # a section whose definition another region uses is shared: an edit of it selects every gate
        leak = after(after(self.live, "sites_check() {", "  : edited"), "step manual ", "sites_check")
        why = self.change(after(leak, "sites_check() {", "  : again"), leak)
        self.assertIsInstance(why, str)
        self.assertIn("defines sites_check", why)
