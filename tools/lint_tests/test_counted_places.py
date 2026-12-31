"""Lint controls (run by tools/test_lint.py; shared harness in lint_harness.py): rule counted-places, only the two files that count for us write `Pos0`."""

from __future__ import annotations

from lint_harness import Base, crate_path

PLAIN = crate_path("coral-frontend-openai", "src/lib.rs")


class CountedPlaces(Base):
    def test_a_place_that_is_counted_by_hand_is_refused(self):
        self.t.append(PLAIN, "use coral_graph_ir::plugin::op::Pos0;\n")
        self.only_vla("counted-places", "Pos0")

    def test_the_word_in_a_comment_or_a_string_passes(self):
        self.t.append(PLAIN, '// Pos0 is the first place.\nconst PLANTED: &str = "Pos0";\n')
        self.assertEqual(self.new_findings(rules=("counted-places",)), [])
