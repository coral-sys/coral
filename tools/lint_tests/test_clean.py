"""Lint controls: classes Clean and CleanCapBase (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import lint_harness
from lint_harness import Base, Tree


class Clean(Base):
    def test_clean_tree_passes_both(self):
        self.assertEqual(self.t.strata(whole=True), [])
        # the whole tree, caps included, less main's own listed findings (tools/lint_baseline.tsv): the lines of the run that warmed the
        # cache on this very tree, not a second run of it (ParseCache holds that a second one gives the same lines)
        raw = Base.BASELINE if Base.BASELINE is not None else sorted(lint_harness._whole())
        deny = [e for e in raw if e.startswith("error[")]
        self.assertEqual(lint_harness.not_main_listed(lint_harness.own_findings(deny, sizes=True)), [])


# A size rule with tiny caps: crate `a` (56 lines) is over max_crate_lines on the base, as main is when it is red.
CAP_CONFIG = """\
[ast.rules.size]
kind = "crate_hygiene"
tests = true
max_file_lines = 30
max_crate_lines = 50
"""


def fns(n: int, tag: str) -> str:
    return "".join(f"pub fn {tag}{i}() {{}}\n" for i in range(n))


class CleanCapBase(unittest.TestCase):
    """Clean's lint half on a pull request head, as bar.sh's lint-tests runs it (lint_harness.excuse_caps with the
    merge base, then Tree.vla): a count cap already over on the base and not made worse by the head is excused; a head
    that crosses a cap, or grows a count already over it, still fails. A small git workspace, the real pinned
    verus-lint."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(prefix="test-clean-cap-")
        self.addCleanup(tmp.cleanup)
        self.addCleanup(setattr, lint_harness, "EXCUSED", lint_harness.EXCUSED)
        self.ws = Path(tmp.name) / "ws"
        files = {
            "Cargo.toml": '[workspace]\nmembers = ["a", "b"]\n',
            "verus-lint.toml": CAP_CONFIG,
            "a/Cargo.toml": '[package]\nname = "a"\n',
            "a/src/lib.rs": fns(28, "a"),
            "a/src/x.rs": fns(28, "x"),
            "b/Cargo.toml": '[package]\nname = "b"\n',
            "b/src/lib.rs": fns(20, "b"),
        }
        for rel, text in files.items():
            self.write(rel, text)
        self.git("init", "-q")
        self.base = self.commit("main, over the crate cap in a")

    def write(self, rel: str, text: str) -> None:
        p = self.ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def git(self, *args: str) -> str:
        env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
                   GIT_COMMITTER_EMAIL="t@t")
        return subprocess.run(["git", "-C", str(self.ws), *args], capture_output=True, text=True, check=True,
                              env=env).stdout.strip()

    def commit(self, msg: str) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", msg)
        return self.git("rev-parse", "HEAD")

    def clean(self, base: str) -> list[str]:
        """Clean's verus-lint findings on the committed head, read against `base` ("" : no base)."""
        self.commit("pull request")
        lint_harness.excuse_caps(self.ws, self.ws, base)
        return Tree(self.ws, copy=False).vla(sizes=True)

    def test_inherited_over_cap_crate_passes(self):
        """(a) main over a crate cap, the pull request touches another crate: Clean passes."""
        self.write("b/src/lib.rs", fns(21, "b"))
        self.assertEqual(self.clean(self.base), [])

    def test_no_base_keeps_the_cap_absolute(self):
        """The same tree without a base (coral-next, bar.sh --full, the main watcher): the inherited finding fails."""
        self.write("b/src/lib.rs", fns(21, "b"))
        errs = self.clean("")
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("a/Cargo.toml: crate `a` has 56 lines (cap 50)", errs[0])
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_crossing_a_cap_fails(self):
        """(b) the pull request pushes crate b over its cap: Clean fails, naming b only."""
        self.write("b/src/more.rs", fns(29, "m"))
        self.write("b/src/lib.rs", fns(25, "b"))
        errs = self.clean(self.base)
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("b/Cargo.toml: crate `b` has 54 lines (cap 50)", errs[0])
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_growing_an_over_cap_crate_fails(self):
        """(c) the pull request makes crate a, already over its cap on main, bigger: Clean fails."""
        self.write("a/src/y.rs", fns(4, "y"))
        errs = self.clean(self.base)
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("a/Cargo.toml: crate `a` has 60 lines (cap 50)", errs[0])
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_unreadable_base_keeps_the_cap_absolute(self):
        """A base revision git cannot read fails closed: every cap absolute, the inherited finding fails."""
        self.write("b/src/lib.rs", fns(21, "b"))
        errs = self.clean("0" * 40)
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("a/Cargo.toml: crate `a` has 56 lines (cap 50)", errs[0])
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")
