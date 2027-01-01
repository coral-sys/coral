"""Lint controls: class StagedCopiesLayer (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import LayersCase, crate_path


class StagedCopiesLayer(LayersCase):
    """cargo-strata: the staged copies (runtime/staged-copies, layer 408) name no table, page or store. A dependency on
    the crates that do (the table checks, the session's tables, the memory pools) is refused, so a KV type never
    reaches the channel."""

    def test_never_depends_on_a_table_or_store_crate(self):
        for dst in ("coral-runtime-table-checks", "coral-runtime-session-tables", "coral-memory-pools"):
            with self.subTest(dst):
                self.t.reset()
                self.edge(crate_path("coral-runtime-staged-copies"), crate_path(dst))
