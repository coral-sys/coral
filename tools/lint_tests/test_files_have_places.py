"""Lint controls: class FilesHavePlaces (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import subprocess

from lint_harness import Base


class FilesHavePlaces(Base):
    """cargo-strata's `[files]` (strata.toml): a tracked file stands in a crate or in a named folder. Each plant is what a move left behind, where no glob of the
    workspace's members reaches: under one that does (std/*/*), cargo itself refuses a folder with no manifest.
    What a move leaves in std/ itself is refused by tools/hygiene.py (test_hygiene.py, test_the_facade_has_features_and_no_code)."""

    def test_a_folder_that_is_no_place(self):
        planted = ["core/t-old/src/a.rs", "docs/plans.d/a.md", "layers.d/a.toml", "tools/retired.d/a.toml"]
        allowed = ["docs/guarantee/planted.md", "std/ops/dense/tests/planted/a.txt", "tests/fixtures/planted/a.txt"]
        for f in [*planted, *allowed, "tools/untracked.d/a.toml"]:
            self.t.write(f, "")
        for args in (["init", "-q"], ["add", "-f", "--", *planted, *allowed]):
            subprocess.run(["git", "-C", str(self.t.root), *args], check=True)
        found = [e.split(": ")[1] for e in self.t.strata() if e.startswith("error[place]")]
        self.assertEqual(found, planted)
