"""Lint controls: class StoreKinds (run by tools/test_lint.py; shared harness in lint_harness.py).

Rule store-kinds-at-home (config/lint-rules/store-kinds-at-home.toml): generic runtime code names no kind of kept state and no store of one, so a store from
outside needs no edit there. The files where Coral's own kinds and stores stand are left out."""

from __future__ import annotations

from lint_harness import Base, crate_path

RULE = "store-kinds-at-home"
SESSION = crate_path("coral-runtime-session", "src/execution_state/open.rs")
HOME = crate_path("coral-runtime-table-checks", "src/state_served.rs")


class StoreKinds(Base):
    def test_a_store_or_a_kind_named_in_the_session_is_refused(self):
        for name in self.cases(("StateStore", "KeptStates", "SampleOne")):
            with self.subTest(name):
                self.t.append(SESSION, f"fn planted(_: &{name}) {{}}\n")
                self.only_vla(RULE, name)

    def test_the_home_of_corals_own_may_name_them(self):  # positive control
        self.t.append(HOME, "fn planted(_: &StateStore, _: &KeptStates) {}\n")
        self.assertEqual(self.new_findings(rules=(RULE,)), [])
