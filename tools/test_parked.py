#!/usr/bin/env python3
"""Tests for parked.py (pure: no cargo; fixture workspaces in temporary directories).
Run: python3 coral/tools/test_parked.py

Each negative control plants one failure mode of `parked.py --check` (lint.sh step `parked`) and asserts its refusal
text: a crate outside parked.list depending on a parked one (normal, dev, build, target-specific, through the workspace
table), and a parked.list naming no member, unsorted or repeated."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import parked  # noqa: E402

ROOT = """[workspace]
resolver = "2"
members = [
    "core/*",
    "std/memory/*",
    "engines/dllm",
]
exclude = ["core/notes"]

[workspace.dependencies]
core-a = { path = "core/a", version = "0.1.0" }
mem-tiered = { path = "std/memory/tiered", version = "0.1.0" }
mem-paged = { path = "std/memory/paged", version = "0.1.0" }
dllm = { path = "engines/dllm", version = "0.1.0" }
"""

CRATES = {"core/a": ("core-a", ""), "std/memory/tiered": ("mem-tiered", "core-a = { workspace = true }\n"),
          "std/memory/paged": ("mem-paged", "core-a = { workspace = true }\n"),
          "engines/dllm": ("dllm", "mem-tiered = { workspace = true }\n")}


def workspace(parked_list: str = "engines/dllm\nstd/memory/tiered\n") -> Path:
    """A fixture workspace: four crates, dllm depending on the parked mem-tiered (both parked by default)."""
    ws = Path(tempfile.mkdtemp())
    (ws / "Cargo.toml").write_text(ROOT)
    (ws / "core" / "notes").mkdir(parents=True)  # excluded: no crate
    for rel, (name, deps) in CRATES.items():
        (ws / rel / "src").mkdir(parents=True)
        (ws / rel / "Cargo.toml").write_text(f'[package]\nname = "{name}"\nversion = "0.1.0"\n\n[dependencies]\n{deps}')
    (ws / "parked.list").write_text("# parked\n" + parked_list)
    return ws


def refused(test: unittest.TestCase, ws: Path, text: str) -> None:
    errs = parked.findings(ws)
    test.assertTrue(any(text in e for e in errs), (text, errs))
    print(f"  [{test._testMethodName}] rejected as expected")


class Basics(unittest.TestCase):
    def test_a_clean_workspace_passes(self):  # control: dllm -> mem-tiered, both parked
        self.assertEqual(parked.findings(workspace()), [])

    def test_names_lists_package_names(self):
        ws = workspace()
        out = subprocess.run([sys.executable, str(HERE / "parked.py"), "--workspace", str(ws), "--names"],
                             capture_output=True, text=True, check=True).stdout
        self.assertEqual(out.split(), ["dllm", "mem-tiered"])

    def test_parse_skips_comments_and_blanks(self):
        self.assertEqual(parked.parse_parked("# a\n\n x/y/  # why\nz\n"), ["x/y", "z"])

    def test_coral_parked_turns_parking_off(self):
        self.assertTrue(parked.parked_enabled({}))
        self.assertFalse(parked.parked_enabled({"CORAL_PARKED": "1"}))


class Refusals(unittest.TestCase):
    def test_unparked_crate_depending_on_parked_is_refused(self):  # negative control: normal dependency
        ws = workspace(parked_list="std/memory/tiered\n")  # dllm stays, but depends on the parked mem-tiered
        refused(self, ws, "engines/dllm (`dllm`, not parked) depends on parked crate std/memory/tiered (`mem-tiered`) "
                          "in [dependencies]")

    def test_dev_dependency_on_parked_is_refused(self):  # negative control: a dev dependency by relative path
        ws = workspace()
        p = ws / "std/memory/paged/Cargo.toml"
        p.write_text(p.read_text() + '\n[dev-dependencies]\nmem-tiered = { path = "../tiered" }\n')
        refused(self, ws, "std/memory/paged (`mem-paged`, not parked) depends on parked crate std/memory/tiered "
                          "(`mem-tiered`) in [dev-dependencies]")

    def test_target_build_dependency_on_parked_is_refused(self):  # negative control: target-specific build dependency
        ws = workspace()
        p = ws / "core/a/Cargo.toml"
        p.write_text(p.read_text() + "\n[target.'cfg(unix)'.build-dependencies]\ndllm = { workspace = true }\n")
        refused(self, ws, "core/a (`core-a`, not parked) depends on parked crate engines/dllm (`dllm`) in "
                          "[build-dependencies]")

    def test_unknown_entry_is_refused(self):  # negative control: a typo or a moved crate
        ws = workspace(parked_list="engines/dllm\nstd/memory/gone\nstd/memory/tiered\n")
        refused(self, ws, "names `std/memory/gone`, which is not a workspace member crate directory")

    def test_unsorted_list_is_refused(self):  # negative control
        refused(self, workspace(parked_list="std/memory/tiered\nengines/dllm\n"), "entries are not sorted")

    def test_repeated_entry_is_refused(self):  # negative control
        refused(self, workspace(parked_list="engines/dllm\nengines/dllm\nstd/memory/tiered\n"),
                "lists `engines/dllm` more than once")

    def test_check_exits_1_on_a_finding(self):  # the lint.sh step's verdict
        ws = workspace(parked_list="std/memory/tiered\n")
        r = subprocess.run([sys.executable, str(HERE / "parked.py"), "--workspace", str(ws), "--check"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("error[parked]: engines/dllm (`dllm`, not parked) depends on parked crate std/memory/tiered",
                      r.stderr)


class RealTree(unittest.TestCase):
    def test_the_tree_passes(self):  # the committed parked.list passes the gate
        self.assertEqual(parked.findings(HERE.parent), [])

    def test_lint_sh_runs_the_gate(self):
        text = (HERE / "lint.sh").read_text()
        self.assertRegex(text, r'(?m)^steps="[^"]* parked [^"]*"$')
        self.assertIn('step parked python3 "$here/parked.py" --workspace "$ws" --check', text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
