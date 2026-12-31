#!/usr/bin/env python3
"""Controls for tools/publish_freeze.py (lint.sh step `publish`): a pull request adds no crate to the crates.io set
without the Core lead's signature line, and a new crate that is not published asks no line. Each case builds a repository whose workspace `coral/` has one published and
one unpublished crate, commits a base, then commits the change."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import publish_freeze as pf  # noqa: E402


def manifest(name: str, publish: bool | None) -> str:
    line = "" if publish is None else f"publish = {'true' if publish else 'false'}\n"
    return f'[package]\nname = "{name}"\nversion = "0.1.0"\n{line}'


class PublishFreeze(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ws = self.root / "coral"
        self.git("init", "-q", "-b", "main")
        self.write("Cargo.toml", '[workspace]\nmembers = ["sdk", "engine"]\n')
        self.write("sdk/Cargo.toml", manifest("coral-sdk", True))
        self.write("engine/Cargo.toml", manifest("coral-runtime-execution", False))
        self.base = self.commit("base")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def git(self, *args: str) -> str:
        env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
               "GIT_COMMITTER_EMAIL": "t@t"}
        return subprocess.run(["git", "-C", str(self.root), *args], capture_output=True, text=True, check=True,
                              env=env).stdout.strip()

    def write(self, rel: str, text: str) -> None:
        p = self.ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def commit(self, msg: str) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", msg)
        return self.git("rev-parse", "HEAD")

    def run_it(self, body: str | None) -> tuple[bool, str]:
        ok, lines = pf.verdict(self.ws, self.base, lambda: (body, "the test body"))
        return ok, "\n".join(lines)

    def test_a_new_unpublished_crate_asks_no_line_and_is_named(self) -> None:
        for top in ("core", "runtime", "std/planted", "engines/planted"):
            self.write(f"{top}/x/Cargo.toml", manifest(f"coral-{top.replace('/', '-')}-x", False))
        self.write("engine/Cargo.toml", manifest("coral-engine-renamed", False))
        self.commit("four crates and a rename")
        ok, out = self.run_it(None)
        self.assertTrue(ok, out)
        self.assertIn("crate-count: 2 -> 6 crates in the workspace; new: coral-core-x, coral-engine-renamed, coral-engines-planted-x, coral-runtime-x, coral-std-planted-x\n", out)
        self.assertIn("no crate joins the crates.io set", out)

    def test_a_new_published_crate_is_refused_unless_signed(self) -> None:
        self.write("sdk/micro/Cargo.toml", manifest("coral-sdk-micro", True))
        self.commit("micro crate")
        ok, out = self.run_it(None)
        self.assertFalse(ok, out)
        self.assertIn("publish-new: coral-sdk-micro, signed: Core lead", out)
        for wrong in ("publish-new: coral-sdk-micro, signed: Velocity lead", "publish-new: coral-other, signed: Core lead"):
            self.assertFalse(self.run_it(wrong)[0], wrong)
        both = "Why.\n\n`publish-new: coral-sdk-micro, signed: Core lead`\n"
        ok, out = self.run_it(both)
        self.assertTrue(ok, out)
        self.write("runtime/micro/Cargo.toml", manifest("coral-engine-micro", True))
        self.commit("a published one in the engine")
        both += "publish-new: coral-engine-micro, signed: Core lead\n"
        ok, out = self.run_it(both)
        self.assertTrue(ok, out)

    def test_a_flip_to_published_is_refused(self) -> None:
        self.write("engine/Cargo.toml", manifest("coral-runtime-execution", True))
        self.commit("flip")
        ok, out = self.run_it(None)
        self.assertFalse(ok, out)
        self.assertIn("adds coral-runtime-execution to the crates.io set", out)

    def test_a_flip_to_published_is_disclosed_in_the_bar(self) -> None:  # CORAL_LINT_SIGNS=advisory (bar.sh)
        self.write("engine/Cargo.toml", manifest("coral-runtime-execution", True))
        self.commit("flip")
        os.environ["CORAL_LINT_SIGNS"] = "advisory"
        try:
            ok, out = self.run_it(None)
        finally:
            del os.environ["CORAL_LINT_SIGNS"]
        self.assertTrue(ok, out)
        self.assertEqual([ln for ln in out.splitlines() if ln.startswith("DISCLOSE: ")],
                         ["DISCLOSE: publish-new coral-runtime-execution joins the crates.io set (publish = true); no "
                          "`publish-new: <crate>, signed: Core lead` line"])
        self.assertNotIn("error[publish-freeze]", out)

    def test_a_flip_to_unpublished_or_a_removal_passes(self) -> None:
        self.write("sdk/Cargo.toml", manifest("coral-sdk", False))
        self.commit("flip to false")
        self.assertTrue(self.run_it(None)[0])

    def test_a_crate_without_a_publish_line_counts_as_published(self) -> None:
        # Cargo publishes a crate with no `publish` key, so the gate counts it.
        self.write("engine/new/Cargo.toml", manifest("coral-new", None))
        self.commit("no publish line")
        ok, out = self.run_it(None)
        self.assertFalse(ok, out)
        self.assertIn("adds coral-new", out)

    def test_a_merge_of_main_that_adds_a_published_crate_is_not_this_change(self) -> None:
        self.git("checkout", "-q", "-b", "pr")
        self.write("engine/Cargo.toml", manifest("coral-runtime-execution", False).replace("0.1.0", "0.1.1"))
        self.commit("pr work")
        self.git("checkout", "-q", "main")
        self.write("sdk2/Cargo.toml", manifest("coral-sdk2", True))
        main = self.commit("main adds a signed SDK crate")
        self.git("checkout", "-q", "pr")
        self.git("merge", "-q", "--no-edit", main)
        self.base = main
        ok, out = self.run_it(None)
        self.assertTrue(ok, out)

    def test_the_committed_tree_passes_against_itself(self) -> None:
        here = Path(__file__).resolve().parent.parent
        ok, lines = pf.verdict(here, "HEAD", lambda: (None, "none"))
        self.assertTrue(ok, "\n".join(lines))


if __name__ == "__main__":
    unittest.main(verbosity=2)
