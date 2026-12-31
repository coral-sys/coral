"""Lint controls: class StoredWeight (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import ENGINE, Base, crate_path

RULE = "stored-weight-callsite"
OPENED = crate_path("coral-runtime-execution", "src/session/opened.rs")
LOADER = crate_path("coral-runtime-runner", "src/loader/entry.rs")


class StoredWeight(Base):
    """config/lint-rules/stored-weight-callsite.toml: only verified startup joins bytes that no file has to a weight's."""

    def test_another_maker_of_a_weight_with_made_bytes_is_refused(self):
        # Negative controls: the engine and the loader join such bytes, by the function's path and by its bare name.
        for file, call in self.cases(((ENGINE, "StoredWeight::with_made(f, p, a, b)"), (LOADER, "with_made::<F, S>(f, p, a, b)"))):
            with self.subTest(file=file):
                self.t.append(file, f"\nfn planted() {{ let _ = {call}; }}\n")
                self.only_vla(RULE, "with_made")

    def test_startup_dropped_from_the_list_is_refused(self):
        # Negative control: the rule sees the real call, so its list is the caller that is there.
        self.t.judges = (OPENED,)
        self.t.edit("config/lint-rules/stored-weight-callsite.toml", f', "{OPENED}"', "")
        self.only_vla(RULE, "with_made")
