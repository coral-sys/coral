"""Lint controls: class KeptControls (run by tools/test_lint.py; shared harness in lint_harness.py).

lint.sh's sites step with a base: a change that plants a new control in the source is refused, and a change that touches a control's file keeps every planted control of the base, or the
pull request's body names what differs. Each case is a small git repository whose workspace has the real lint.sh and cap_delta.py,
one crate and two controls kept outside the source."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from lint_harness import HERE, WS

GIT_ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
LIB = "k/src/lib.rs"
ALL, ONE = (f"config/planted-faults/PF-kept-k.mut-{n}.toml" for n in ("all", "one"))


def control(name: str, fn: str, replace: str, text: str) -> str:
    key = f'planted_features.expect."PF-kept-k.{name}"'
    return (f'[{key}]\nsite = "{LIB}::{fn}"\n[[{key}.edit]]\nfile = "{LIB}"\nfn = "{fn}"\n'
            f"replace = '{replace}'\nwith = '{text}'\n")


class KeptControls(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="lint-kept-")
        self.ws = Path(self.tmp.name) / "coral"
        (self.ws / "tools").mkdir(parents=True)
        # Each file by name, as in test_lint_default_base.py.
        shutil.copy(HERE / "lint.sh", self.ws / "tools")
        shutil.copy(HERE / "lint-tools.env", self.ws / "tools")
        shutil.copy(HERE / "cap_delta.py", self.ws / "tools")
        shutil.copy(HERE / "trust_sign.py", self.ws / "tools")
        shutil.copy(HERE / "driver_runs.py", self.ws / "tools")
        shutil.copy(HERE / "claim_reach.py", self.ws / "tools")
        # This workspace has no outside crates, whose faults the step asks for too (class ExternalVerus asks that).
        self.write("tools/external_build.sh", '[ "$*" = --sites ]\n')
        (self.ws.parent / "ci").mkdir()
        shutil.copy(WS.parent / "ci" / "generated_refresh.py", self.ws.parent / "ci" / "generated_refresh.py")
        shutil.copy(WS.parent / "ci" / "freshness.py", self.ws.parent / "ci" / "freshness.py")
        self.write("Cargo.toml", '[workspace]\nmembers = ["k"]\nresolver = "2"\n')
        self.write("k/Cargo.toml", '[package]\nname = "kept-k"\nversion = "0.0.0"\nedition = "2021"\n[features]\nmutant = []\n')
        self.write(LIB, "pub fn small(n: u32) -> bool { n < 4 }\npub fn one() -> u32 { 1 }\n")
        self.write(".verus-mutants.toml", 'include = ["config/planted-faults"]\n[planted_features]\nprefix = "mut-"\n'
                   'cfg_key = "coral_mut"\nrequire_sites = true\n')
        self.write(ALL, control("mut-all", "small", "n < 4", "true"))
        self.write(ONE, control("mut-one", "one", "1", "2"))
        subprocess.run(["cargo", "generate-lockfile", "--offline"], cwd=self.ws, check=True, capture_output=True)
        self.git("init", "-q")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "two controls")
        self.base = self.git("rev-parse", "HEAD")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def write(self, rel: str, text: str) -> None:
        p = self.ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def git(self, *args: str) -> str:
        return subprocess.run(["git", "-C", str(self.ws.parent), *args], capture_output=True, text=True, check=True,
                              env={**os.environ, **GIT_ENV}).stdout.strip()

    def sites_with(self, body: str = "") -> tuple[int, str]:
        env = {k: v for k, v in os.environ.items() if not k.startswith("CORAL_LINT") and k not in ("CORAL_PR", "CARGO")}
        env.update(CORAL_LINT_JOBS="1", CORAL_PR_BODY=body, CARGO_NET_OFFLINE="true")
        r = subprocess.run(["bash", str(self.ws / "tools" / "lint.sh"), "--base", self.base, "--only", "sites"],
                           capture_output=True, text=True, env=env)
        return r.returncode, r.stdout + r.stderr

    def refused(self, *words: str) -> None:
        code, out = self.sites_with()
        self.assertNotEqual(code, 0, out)
        for w in words:
            self.assertIn(w, out)
        print(f"  [{self._testMethodName}] rejected as expected: {words[0]}")

    def test_a_weakened_control_is_refused_unless_the_body_names_it(self):
        # Negative control: the planted text still changes the function, but it is a mistake that no proof has to see.
        self.write(ALL, control("mut-all", "small", "n < 4", "n < 3"))
        self.refused("PF-kept-k.mut-all: its edits are not those it had", "control-changed: PF-kept-k.mut-all, <reason>")
        code, out = self.sites_with("Some text.\n\ncontrol-changed: PF-kept-k.mut-all, the check takes three now\n")
        self.assertEqual(code, 0, out)
        self.assertIn("changed PF-kept-k.mut-all", out)

    def test_a_lost_control_is_refused_unless_the_body_retires_it(self):
        (self.ws / ONE).unlink()
        self.refused("control PF-kept-k.mut-one is gone")
        code, out = self.sites_with("control-retired: PF-kept-k.mut-*, its function goes\n")
        self.assertEqual(code, 0, out)

    def test_an_exact_revert_takes_the_controls_that_its_landing_brought(self):
        """A revert removes the controls that came with its landing: it must not be asked a line for each."""
        new = "config/planted-faults/PF-kept-k.mut-new.toml"
        self.write(new, control("mut-new", "one", "1", "3"))
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "a landing with a control")
        self.base = landing = self.git("rev-parse", "HEAD")
        (self.ws / new).unlink()
        self.refused("control PF-kept-k.mut-new is gone")  # negative control: nobody has said that this is a revert
        with unittest.mock.patch.dict(os.environ, {"CORAL_REVERTS": landing}):
            code, out = self.sites_with()
            self.assertEqual(code, 0, out)
            (self.ws / ONE).unlink()  # and one that is older than the landing
            code, out = self.sites_with()
            self.assertNotEqual(code, 0, out)
            self.assertIn("control PF-kept-k.mut-one is gone", out)
            self.assertNotIn("control PF-kept-k.mut-new is gone", out)

    def test_a_control_that_follows_its_code_and_a_new_one_pass(self):
        self.write(LIB, "pub fn small(n: u32) -> bool { 4 > n }\npub fn one() -> u32 { 1 }\n")
        self.write(ALL, control("mut-all", "small", "4 > n", "true"))
        self.write("config/planted-faults/PF-kept-k.mut-new.toml", control("mut-new", "one", "1", "3"))
        code, out = self.sites_with()
        self.assertEqual(code, 0, out)
        self.assertIn("plants the same: PF-kept-k.mut-all", out)

    def test_a_control_that_moves_with_its_function_needs_no_line(self):
        # The function goes to a file of its own, the control's file follows it. Negative control: a weaker plant on the way.
        moved = control("mut-all", "small", "n < 4", "true").replace(LIB, "k/src/small.rs")
        self.write("k/src/small.rs", "pub fn small(n: u32) -> bool { n < 4 }\n")
        self.write(LIB, "pub mod small;\npub fn one() -> u32 { 1 }\n")
        self.write(ALL, moved.replace("'true'", "'n < 3'"))
        self.refused("control PF-kept-k.mut-all: refused at")
        self.write(ALL, moved)
        code, out = self.sites_with()
        self.assertEqual(code, 0, out)
        self.assertIn("moved with its function: PF-kept-k.mut-all", out)

    def test_a_new_control_in_the_source_is_refused_and_an_old_one_may_move(self):
        clean = (self.ws / LIB).read_text()
        inside = '#[cfg(all(feature = "mutant", coral_mut = "mut-in"))]\npub fn planted() {}\n'
        self.write(LIB, clean + inside)
        self.write("config/planted-faults/PF-kept-k.mut-in.toml",
                   f'[planted_features.expect]\n"PF-kept-k.mut-in" = "{LIB}::small"\n')
        # Negative control: the pull request that plants it, and the way out in the text.
        self.refused("coral/k/src/lib.rs:3: mut-in", "convert-planted --mutant PF-kept-k.mut-in", "[planted_features.expect.")
        # Where the base has it already, it may move to another file.
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "one inside")
        self.base = self.git("rev-parse", "HEAD")
        self.write(LIB, "mod other;\n" + clean)
        self.write("k/src/other.rs", inside)
        code, out = self.sites_with()
        self.assertEqual(code, 0, out)
