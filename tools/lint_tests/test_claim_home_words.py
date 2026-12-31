"""Lint controls (run by tools/test_lint.py; shared harness in lint_harness.py): rule claim-home-words. Words that have no place in core/spec, which holds
what the release claim says. What may stand there is tools/claim_home.py's, with controls of its own."""

from __future__ import annotations

from lint_harness import CORE_LIB, Base, crate_path, module_of

PLANT = crate_path("coral-spec", "src/planted.rs")


def verus(body: str) -> str:
    return f"use vstd::prelude::*;\nverus! {{\n{body}\n}}\n"


class ClaimHomeWords(Base):
    def test_each_word_is_refused(self):
        for text in self.cases((verus("pub broadcast proof fn lemma_x() {}"), verus("pub broadcast group group_x { vstd::seq::group_seq_axioms }"), verus("broadcast use vstd::seq::group_seq_axioms;"),
                                verus("pub axiom fn axiom_x();"), "#[test]\nmod t {}\n", '#[path = "memory.rs"]\nmod t;\n', '#[cfg_attr(verus_keep_ghost, path = "memory.rs")]\nmod t;\n',
                                'include!("memory.rs");\n', 'const T: &str = include_str!("memory.rs");\n', "extern crate vstd as v;\n", "pub trait PlantedEmpty {}\n",
                                "macro_rules! m { () => {}; }\n", verus("global size_of usize == 8;"), verus("global layout usize is size == 8, align == 8;"))):
            with self.subTest(text):
                self.t.append(CORE_LIB, "pub mod planted;\n")
                self.t.write(PLANT, text)
                self.only_vla("claim-home-words", PLANT)

    def test_a_named_lemma_has_no_allowance_for_them(self):
        home, lemma = module_of("coral-spec", "pub proof fn lemma_no_pin("), "pub proof fn lemma_no_pin()"
        for new in self.cases((lemma.replace("pub proof", "pub broadcast proof"), "proof fn other() { broadcast use vstd::seq::group_seq_axioms; }\n" + lemma)):
            with self.subTest(new):
                self.t.edit(home, lemma, new)
                self.only_vla("claim-home-words", home)

    def test_words_of_the_claim_pass(self):
        """Positive control: definitions, a type and one with a derive, a constant, parameters named `test` and `broadcast`, a `'static` text, a name of the crate given out."""
        self.t.append(CORE_LIB, "pub mod planted;\n")
        self.t.write(PLANT, "pub use crate::memory::Addr;\n" + verus("pub ghost struct PlantedP { pub x: int }\n#[derive(Clone, Copy, PartialEq, Eq, Debug)]\npub struct PlantedD { pub x: u64, pub name: &'static str }\n"
                                                                 "pub open spec fn s(p: PlantedP, test: bool, broadcast: bool) -> bool { test && broadcast ==> p.x > 0 }\npub const N: u64 = 1;"))
        self.assertFalse([e for e in self.t.vla(rules=("quarantined_syntax",)) if PLANT in e])
