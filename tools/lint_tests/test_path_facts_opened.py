"""Lint controls: class PathFactsOpened (run by tools/test_lint.py; shared harness in lint_harness.py). Only the path's own files and
the witness crates open what a path keeps: config/lint-rules/path-facts-opened.toml. The rule's own tests hold every spelling."""

from __future__ import annotations

from lint_harness import Base, crate_path, rule_config

RULE = "path-facts-opened"
ENGINE_CRATE = crate_path("coral-runtime-execution")
SESSION = f"{ENGINE_CRATE}/src/session"
HOME = "groups"  # the module of the facts, of which `FACT` is one
FACT = "path_state"
OUTSIDE = f"{SESSION}/execution_state/planted_facts.rs"
INSIDE = f"{SESSION}/path/planted_facts.rs"
WITNESS = "tests/witness/planted-facts"


def proof(uses: str, body: str) -> str:
    return f"{uses}\nverus! {{\nproof fn planted() {{ {body} }}\n}}\n"


class PathFactsOpened(Base):
    USE = f"use crate::session::path::{HOME}"
    OPENS = (
        (f"{USE}::{FACT};", f"reveal({FACT});"),
        (f"{USE}::{FACT} as kept;", "reveal(kept);"),
        (f"{USE} as facts;", f"reveal_with_fuel(facts::{FACT}, 1);"),
        (f"{USE}::*;", f"assert(true) by {{ reveal({FACT}); }}"),
        ("", f"reveal(crate::session::path::{HOME}::{FACT});"),
    )

    def test_a_fact_opened_outside_the_path_is_refused(self):
        for uses, body in self.cases(self.OPENS):
            with self.subTest(uses=uses, body=body):
                self.t.write(OUTSIDE, proof(uses, body))
                self.only_vla(RULE, f"opens `{FACT}` ({SESSION}/path/{HOME}.rs:")

    def test_a_fact_opened_in_another_crate_is_refused(self):
        self.t.new_crate("std/policy/planted", "coral-planted-policy", [ENGINE_CRATE], files={
            "src/lib.rs": proof(f"use coral_runtime_execution::session::path::{HOME}::{FACT} as kept;", "reveal(kept);")})
        self.only_vla(RULE, f"`reveal(kept)` opens `{FACT}` (")

    def test_a_crate_goes_by_the_name_of_its_library(self):
        """Its package may have another name (coral-sdk's library is `coral`): what no rule protects may be opened through it, a fact may not, and the package's name leads nowhere."""
        face, free = "std/policy/planted-face", "\nverus! {\n#[verifier::opaque]\npub open spec fn planted_free() -> bool { true }\n}\n"
        self.t.new_crate(face, "coral-planted-face", [ENGINE_CRATE], files={"src/lib.rs": f"pub use coral_runtime_execution::session::path::{HOME}::{FACT};{free}"})
        self.t.append(f"{face}/Cargo.toml", '\n[lib]\nname = "face"\n')
        user = "std/policy/planted"
        self.t.new_crate(user, "coral-planted-policy", [face])
        for body, says in (("reveal(face::planted_free);", None), (f"reveal(face::{FACT});", f"`reveal(face::{FACT})` opens `{FACT}` ("),
                           ("reveal(coral_planted_face::planted_free);", "`reveal(coral_planted_face::planted_free)`")):
            with self.subTest(body=body):
                self.t.write(f"{user}/src/lib.rs", proof("", body))
                if says is None:
                    self.assertEqual(self.new_findings((RULE,)), [])
                else:
                    self.only_vla(RULE, says)

    def test_a_new_fact_is_protected_without_being_listed(self):
        fact = "\nverus! {\n#[verifier::opaque]\npub open spec fn planted_fact() -> bool { true }\n}\n"
        for file, module, plant in self.cases((
                (INSIDE, "path::planted_facts", self.t.write), (f"{SESSION}/path.rs", "path", self.t.append))):
            with self.subTest(file=file):
                plant(file, fact)
                self.t.write(OUTSIDE, proof(f"use crate::session::{module}::planted_fact;", "reveal(planted_fact);"))
                self.only_vla(RULE, f"opens `planted_fact` ({file}:")

    def test_a_reveal_nothing_answers_to_is_refused(self):
        """An import the lint cannot follow could hide a fact under any name; vstd's own functions pass."""
        self.t.write(OUTSIDE, proof(f"extern crate self as me;\nuse me::session::path::{HOME}::{FACT} as kept;", "reveal(kept);"))
        self.only_vla(RULE, "`reveal(kept)`: no function the lint knows answers to this path")
        self.t.write(OUTSIDE, proof("use vstd::prelude::*;", "reveal_with_fuel(Seq::filter, 2);"))
        self.assertEqual(self.new_findings((RULE,)), [])

    def test_the_path_and_a_witness_may_open_a_fact(self):
        for uses, body in self.cases(self.OPENS):
            with self.subTest(uses=uses, body=body):
                self.t.write(INSIDE, proof(uses, body))
                self.t.new_crate(WITNESS, "coral-planted-witness", [ENGINE_CRATE], files={
                    "src/lib.rs": proof(uses.replace("crate::", "coral_runtime_execution::"), body.replace("crate::", "coral_runtime_execution::"))})
                self.assertEqual(self.new_findings((RULE,)), [])

    def test_another_function_of_the_same_name_passes(self):
        """Another crate's function with the name of a fact may be revealed, the fact may not. The other one is planted: a pair of the sources ends with the next new name."""
        self.t.write(f"{crate_path('coral-runtime-table-checks')}/src/planted_same_name.rs",
                     f"verus! {{\n#[verifier::opaque]\npub open spec fn {FACT}() -> bool {{ true }}\n}}\n")
        self.t.write(OUTSIDE, proof(f"use coral_runtime_table_checks::planted_same_name::{FACT};", f"reveal({FACT});"))
        self.assertEqual(self.new_findings((RULE,)), [])
        self.t.write(OUTSIDE, proof(f"{self.USE}::{FACT};", f"reveal({FACT});"))
        self.only_vla(RULE, f"opens `{FACT}` ({SESSION}/path/{HOME}.rs:")

    def test_the_rule_is_pinned(self):
        """Every key but its words: test code is judged, and only the path's own files and the witness crates may open a fact."""
        rule = {k: v for k, v in rule_config(RULE).items() if k != "help"}
        self.assertEqual(rule, {"kind": "restrict_reveal", "level": "deny", "tests": True,
                                "defined_in": [f"{SESSION}/path.rs", f"{SESSION}/path/**"], "revealed_in": ["tests/witness/**"]})
