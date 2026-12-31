"""Lint controls: class TreeReset (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import os
import unittest

from lint_harness import Tree, crate_path, pristine

MEMORY = crate_path("coral-collections", "src/lib.rs")


class TreeReset(unittest.TestCase):
    """`Tree.reset` puts the shared per-process tree back to pristine, so no plant leaks into the next test."""

    def test_reset_undoes_edits_new_files_and_new_dirs(self):
        t, base = Tree.shared(), pristine()
        t.append(MEMORY, "\n// planted\n")
        t.write(crate_path("coral-collections", "src/planted/deep/x.rs"), "fn x() {}\n")
        t.write("planted-top/Cargo.toml", "")
        self.assertFalse(os.path.samefile(t.root / MEMORY, base / MEMORY))
        t.reset()
        self.assertTrue(os.path.samefile(t.root / MEMORY, base / MEMORY))
        self.assertFalse((t.root / crate_path("coral-collections", "src/planted")).exists())
        self.assertFalse((t.root / "planted-top").exists())
        # every file is the pristine tree's own (a hard link to it), and there is no other: so a lint run finds what it found there
        files = [{os.path.relpath(p, root): (os.stat(p).st_dev, os.stat(p).st_ino) for d, _, fs in os.walk(root) for p in (os.path.join(d, f) for f in fs)}
                 for root in (t.root, base)]
        self.assertEqual(sorted(files[0].items() ^ files[1].items()), [])
        self.assertGreater(len(files[1]), 1000)
