"""Lint controls: class SameDefault (run by tools/test_lint.py; shared harness in lint_harness.py).

Rule same-default (verus-lint same_field_values): a setting that nearly every target writes alike is named."""

from __future__ import annotations

from lint_harness import Base, crate_path, siblings

RULE = "same-default"
TARGETS = [crate_path(c, "src/lib.rs") for c in (
    "coral-llama31-mi210", "coral-llama31-h100", "coral-gemma3-mi210", "coral-qwen36-h100", "coral-deepseek2-h100")]


class SameDefault(Base):
    def planted(self, values: list[str], paths: list[str] = TARGETS) -> list[str]:
        for path, value in zip(paths, values):
            self.t.append(path, f"const PLANTED: WorldConfig = WorldConfig {{ planted_setting: {value} }};\n")
        notes = self.t.vla_run(rules=siblings(RULE)).stdout.splitlines()  # a report: Tree.vla reads errors alone
        return [e for e in notes if e.startswith(f"note[{RULE}]") and "planted_setting" in e]

    def test_a_default_that_the_targets_paste_is_named(self):
        for values in self.cases([["false"] * 5, ["None", "None", "None", "Some(4)", "Some(8)"], ["Pace::NONE"] * 5]):
            with self.subTest(values):
                lines = self.planted(values)
                self.assertTrue(len(lines) == 1 and "is no choice of a target" in lines[0], "\n".join(lines))

    def test_a_choice_passes(self):
        # Three write another value; all differ; a name that each crate gives a meaning of its own; too few to say.
        for values in self.cases([["1", "1", "2", "3", "4"], ["1", "2", "3"], ["MAX_PAGES"] * 5, ["plans"] * 5, ["false"] * 4]):
            with self.subTest(values):
                self.assertEqual(self.planted(values), [])

    def test_the_shared_roots_and_tests_fill_in_no_table(self):
        roots = [crate_path(c, "src/lib.rs") for c in ("coral-shared-h100", "coral-shared-mi210")]
        self.assertEqual(self.planted(["false"] * 6, [*roots, *TARGETS[:4]]), [])
