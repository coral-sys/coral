"""Lint controls: class ServingShows (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import Base, crate_path

RULE = "serving-shows"
CONFIG = "config/lint-rules/serving-shows.toml"
ROOT = crate_path("coral-runtime-serving", "src/lib.rs")
HELD = "coral_runtime_session::execution_state::CheckedExecution"


class ServingShows(Base):
    """What coral-runtime-serving shows of the checked execution is the list in the rule's file. How a name is found is tested where the rule is written, in verus-lint."""

    def test_a_name_that_is_not_listed_is_refused(self):
        plants = {f"pub fn planted(h: &{HELD}) {{}}": "signature planted CheckedExecution", f"pub struct PlantedShown(pub {HELD});": "signature PlantedShown CheckedExecution",
                  f"vstd::prelude::verus! {{ pub proof fn planted(x: int)\n    ensures planted_of::<{HELD}>(x),\n{{ }} }}": "contract planted CheckedExecution",
                  f"pub use {HELD} as PlantedShown;": "reexport PlantedShown CheckedExecution"}
        for text, line in self.cases(plants.items()):
            with self.subTest(text):
                self.t.append(ROOT, f"\n{text}\n")
                self.only_vla(RULE, f"has no line `{line}`")

    def test_a_line_that_shows_nothing_any_more_is_refused(self):
        self.t.edit(CONFIG, "[ast.rules.serving-shows.shown]\n", '[ast.rules.serving-shows.shown]\n"signature planted CheckedExecution" = "planted"\n')
        self.only_vla(RULE, "the line `signature planted CheckedExecution` shows nothing any more")

    def test_the_invariants_promise_shows_by_its_line_alone(self):
        """The engine's `invariant_says` shows in serving for the theorem of a claim. With its line taken out, it is refused."""
        shown = "body RunningSession::known_by_invariant_says invariant_says"
        lines = [x for x in (self.t.root / CONFIG).read_text().splitlines(keepends=True) if x.startswith(f'"{shown}" = ')]
        self.assertEqual(len(lines), 1)
        self.t.edit(CONFIG, lines[0], "")
        self.only_vla(RULE, f"has no line `{shown}`")

    def test_what_the_crate_keeps_to_itself_passes(self):
        """Positive control."""
        self.t.append(ROOT, f"\npub(crate) fn planted(h: &{HELD}) {{}}\npub struct PlantedShut {{ held: {HELD} }}\n")
        self.assertFalse([e for e in self.t.vla(rules=("shown_names",)) if "planted" in e.lower()])
