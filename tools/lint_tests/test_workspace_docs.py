"""Lint controls: class WorkspaceDocs (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import PLUGIN, STATE, Base, crate_path, siblings

SERVER = crate_path("coral-server-command", "src/lib.rs")

RULE = "workspace-docs"


class WorkspaceDocs(Base):
    """config/lint-rules/workspace-docs.toml (warn): no production crate turns the workspace's `missing_docs` lint off."""

    def test_allowing_missing_docs_is_found(self):
        for path in self.cases((STATE, PLUGIN, SERVER)):
            with self.subTest(path):
                self.t.append(path, "#[allow(missing_docs)]\npub fn planted_undocumented() {}\n")
                self.only_new(RULE, "missing_docs")

    def test_a_documented_item_passes(self):
        self.t.append(STATE, "/// Documented.\npub fn planted_documented() {}\n")
        self.assertEqual(self.new_findings(rules=siblings(RULE)), [])
