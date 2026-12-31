"""Lint controls: class CutAndWrittenOpened (run by tools/test_lint.py; shared harness in lint_harness.py). Only core/spec and core/theorems open
how the claim cuts a run and writes its records down: config/lint-rules/cut-and-written-opened.toml. The rule's own tests hold every spelling."""

from __future__ import annotations

import re

from lint_harness import Base, crate_path, rule_config

RULE = "cut-and-written-opened"
CORE = "core/spec/src/execution/run"
OUTSIDE = "runtime/execution/src/session/planted_cut.rs"
CORE_CRATES = ("coral-plan-ir", "coral-math")  # crates of core/ that may not either
INSIDE = (f"{CORE}/planted_cut.rs", "core/theorems/src/execution/run/planted_cut.rs")


def proof(uses: str, body: str) -> str:
    return f"{uses}\nverus! {{\nproof fn planted() {{ {body} }}\n}}\n"


class CutAndWrittenOpened(Base):
    OPENS = (
        ("use coral_spec::execution::run::unfinished_run::cut;", "reveal(cut);"),
        ("use coral_spec::execution::run::written::written;", "reveal(written);"),
        ("use coral_spec::execution::run::unfinished_run::trace;", "reveal(trace::replay);"),
        ("", "reveal_with_fuel(coral_spec::execution::run::written::invocations_from, 2);"),
    )

    def test_a_reveal_outside_the_core_is_refused(self):
        for uses, body in self.cases(self.OPENS):
            with self.subTest(uses=uses, body=body):
                self.t.write(OUTSIDE, proof(uses, body))
                self.only_vla(RULE, "reveal")

    def test_another_crate_of_the_core_may_not(self):
        """The plan data moved into core/ and may not open them for that."""
        for crate in self.cases(CORE_CRATES):
            with self.subTest(crate=crate):
                self.t.write(crate_path(crate, "src/planted_cut.rs"), proof(*self.OPENS[0]))
                self.only_vla(RULE, "reveal")

    def test_the_two_crates_may_open_them(self):
        for uses, body in self.cases(self.OPENS):
            with self.subTest(uses=uses, body=body):
                self.t.write(INSIDE[0], proof(uses.replace("coral_spec", "crate"), body.replace("coral_spec", "crate")))
                self.t.write(INSIDE[1], proof(uses, body))
                self.assertEqual(self.new_findings((RULE,)), [])

    def test_another_function_may_be_opened(self):
        """Another fact of the same files, and a function called `kept` that is another's."""
        for uses, body in self.cases((("use coral_spec::execution::run::written::plans_run;", "reveal(plans_run);"), ("use crate::session::own::kept;", "reveal(kept);"))):
            with self.subTest(body=body):
                self.t.write(OUTSIDE, proof(uses, body))
                self.assertEqual(self.new_findings((RULE,)), [])

    def test_every_listed_name_is_an_open_and_opaque_function_of_the_core(self):
        """A name that nothing answers to would protect nothing."""
        text = "".join((self.t.root / f"{CORE}/{f}.rs").read_text() for f in ("unfinished_run", "unfinished_run/trace", "written"))
        for name in rule_config(RULE)["symbols"]:
            with self.subTest(name=name):
                self.assertRegex(text, r"#\[verifier::opaque\]\npub open spec fn " + re.escape(name) + r"\(")
