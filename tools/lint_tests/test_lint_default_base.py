"""Lint controls: class LintDefaultBase (run by tools/test_lint.py; shared harness in lint_harness.py).

tools/lint.sh with no base given (no --base, CORAL_LINT_BASE unset) judges the change against the merge base with
origin/main, as the bar does, so a ratchet refuses a new finding locally too: a run with no base only prints a
NOTE, and a change would pass local lint and then fail the bar. Each case builds a small git repository whose workspace `coral/` has
the real lint.sh, cap_delta.py and trust_sign.py, Coral's own config/lint-rules/no-nested-ghost-seq.toml and one crate
under std, sets refs/remotes/origin/main, and runs `lint.sh --only ast`.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from lint_harness import HERE, WS

RULE = "no-nested-ghost-seq-theorems"
LIB = "core/theorems/src/lib.rs"
OLD = "pub fn old(t: Seq<Seq<int>>) {}\n"
NEW = "pub fn planted(t: Seq<Seq<u8>>) {}\n"
GIT_ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}


class LintDefaultBase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="lint-default-base-")
        self.repo = Path(self.tmp.name)
        ws = self.ws = self.repo / "coral"
        (ws / "tools").mkdir(parents=True)
        # Each file by name (a `HERE / <variable>` would read as reading every tools/ file, test_lint.py's
        # tools_dir_readers, and join every tools/ edit's control selection).
        shutil.copy(HERE / "lint.sh", ws / "tools")
        shutil.copy(HERE / "lint-tools.env", ws / "tools")
        shutil.copy(HERE / "cap_delta.py", ws / "tools")
        shutil.copy(HERE / "could_be_proved.py", ws / "tools")  # its import, as trust_sign.py and those below
        shutil.copy(HERE / "trust_sign.py", ws / "tools")
        shutil.copy(HERE / "driver_runs.py", ws / "tools")
        shutil.copy(HERE / "claim_reach.py", ws / "tools")
        (self.repo / "ci").mkdir()  # cap_delta reads the generated blocks' list from ci/ beside coral/
        shutil.copy(WS.parent / "ci" / "generated_refresh.py", self.repo / "ci" / "generated_refresh.py")
        shutil.copy(WS.parent / "ci" / "freshness.py", self.repo / "ci" / "freshness.py")  # its import
        (ws / "config/lint-rules").mkdir(parents=True)
        shutil.copy(WS / "config/lint-rules" / "no-nested-ghost-seq-theorems.toml", ws / "config/lint-rules")
        # cap_delta measures the trusted code through a tcb-inventory instance (as tools/test_cap_delta.py's CONFIG).
        self.write("verus-lint.toml", 'include = ["config/lint-rules"]\n\n[ast.rules.tcb-inventory]\nkind = "tcb_boundary"\n'
                   'include = ["tcb/**"]\ntests = true\nloc = { count = "code" }\n')
        self.write("Cargo.toml", '[workspace]\nmembers = ["core/theorems", "tcb/t"]\n')
        self.write("tcb/t/Cargo.toml", '[package]\nname = "t"\n')
        self.write("tcb/t/src/lib.rs", "pub fn t() {}\n")
        self.write("core/theorems/Cargo.toml", '[package]\nname = "r"\n')
        self.write(LIB, OLD)
        self.git("init", "-q")
        self.base = self.commit("main: one nested Seq")
        self.git("update-ref", "refs/remotes/origin/main", self.base)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def write(self, rel: str, text: str) -> None:
        p = self.ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def git(self, *args: str) -> str:
        return subprocess.run(["git", "-C", str(self.repo), *args], capture_output=True, text=True, check=True,
                              env={**os.environ, **GIT_ENV}).stdout.strip()

    def commit(self, msg: str) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "-m", msg)
        return self.git("rev-parse", "HEAD")

    # Named for this file alone: plan() follows a call by its name, and a `self.lint` here would reach
    # LintGateSelection.lint, whose stubs read tools/ by pattern, so every tools/ edit would select this class
    # and ControlSelection fail.
    def ast_gate(self, *args: str, env: dict[str, str] | None = None) -> tuple[int, str]:
        e = {k: v for k, v in os.environ.items() if not k.startswith("CORAL_LINT") and k not in ("CORAL_PR",
                                                                                                    "CORAL_PR_BODY")}
        e.update(CORAL_LINT_JOBS="1", CORAL_PR_BODY="", **(env or {}))
        r = subprocess.run(["bash", str(self.ws / "tools" / "lint.sh"), *args, "--only", "ast"], capture_output=True,
                           text=True, env=e)
        return r.returncode, r.stdout + r.stderr

    def plant(self) -> None:
        self.git("checkout", "-q", "-b", "change")
        self.write(LIB, OLD + NEW)
        self.commit("change: a second nested Seq")

    def test_unset_base_refuses_a_new_nested_seq(self):  # planted control: the real gap
        self.plant()
        rc, out = self.ast_gate()
        self.assertEqual(rc, 1, out)
        self.assertIn(f"lint: base {self.base} (merge-base with origin/main)", out)
        self.assertIn(f"error[{RULE}]: {LIB}:2:", out)
        # The reason ends what the step says: the passing trust-sign line stands above it.
        self.assertRegex(out, rf"error\[{RULE}\]: .*\n(?:  help: .*\n)?cap_delta: refused for the 1 error.*\n   step ast: rc=1")
        self.assertLess(out.index("trust-sign: "), out.index(f"error[{RULE}]"))
        print(f"  [{self._testMethodName}] rejected as expected: {LIB}:2 {RULE}")

    def test_uncommitted_plant_on_main_is_refused(self):  # planted control: HEAD at main, the change in the tree
        self.write(LIB, OLD + NEW)
        rc, out = self.ast_gate()
        self.assertEqual(rc, 1, out)
        self.assertIn(f"lint: base {self.base} (merge-base with origin/main)", out)
        self.assertIn(f"error[{RULE}]: {LIB}:2:", out)

    def test_explicit_base_and_no_base_keep_their_meaning(self):
        self.plant()
        rc, out = self.ast_gate(env={"CORAL_LINT_BASE": self.base})
        self.assertEqual(rc, 1, out)
        self.assertNotIn("merge-base with origin/main", out)
        rc, out = self.ast_gate("--base", self.base)
        self.assertEqual(rc, 1, out)
        # The absolute mode (the post-merge jobs): the ratchet prints its NOTE only.
        for args, env in ((("--no-base",), None), ((), {"CORAL_LINT_BASE": "none"})):
            with self.subTest(args=args, env=env):
                rc, out = self.ast_gate(*args, env=env)
                self.assertEqual(rc, 0, out)
                self.assertIn(f"NOTE[{RULE}]: 2 finding(s) on this tree", out)

    def test_main_itself_runs_absolute(self):  # the main watcher: HEAD is origin/main, the tree is clean
        rc, out = self.ast_gate()
        self.assertEqual(rc, 0, out)
        self.assertIn("lint: no base (HEAD", out)
        self.assertIn("the absolute mode", out)

    def test_no_origin_main_fails_loudly(self):  # negative control: a shallow or offline checkout
        self.plant()
        self.git("update-ref", "-d", "refs/remotes/origin/main")
        rc, out = self.ast_gate()
        self.assertEqual(rc, 2, out)
        self.assertIn("origin/main does not resolve", out)
        self.assertNotIn(f"error[{RULE}]", out)
