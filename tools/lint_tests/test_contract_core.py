"""Lint controls (run by tools/test_lint.py; shared harness in lint_harness.py): the contract core stays small in form. Rules one-exact-one-op (no second
operator with the same exact rule), decides-at-home (only the two operators that choose say what they accept beside it) and no-tolerance-in-core (no bound,
tolerance or list of mistakes in core/ and std/ops/)."""

from __future__ import annotations

from lint_harness import Base, crate_path

DENSE = "coral-op-dense"
QUANT = "coral-op-quant"
PLANT = "src/planted_op.rs"
ARGS = "w: Seq<nat>, ins: Seq<Seq<Tensor>>"


def verus(body: str) -> str:
    return f"use vstd::prelude::*;\nverus! {{\n{body}\n}}\n"


def op(name: str, body: str, args: str = ARGS, more: str = "") -> str:
    """An operator as far as the source rules read it."""
    return f"pub struct {name};\nimpl OpSpec for {name} {{\n    open spec fn exact({args}) -> Option<Tensor> {{\n        {body}\n    }}\n{more}}}\n"


DECIDES = "    open spec fn decides(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) -> bool { true }\n"


class ContractCore(Base):
    def test_a_second_operator_with_the_same_exact_rule_is_refused(self):
        """The second stands beside the first in its crate, in another crate by its path, and with other names for its inputs and a comment."""
        for crate, text in self.cases(((DENSE, op("PlantedWide", "attention_exact(w, ins)")), (QUANT, op("PlantedWide", "coral_op_dense::attention::attention_exact(w, ins)")),
                                       (DENSE, op("PlantedWide", "attention_exact( // wider\n            words, xs)", "words: Seq<nat>, xs: Seq<Seq<Tensor>>")))):
            with self.subTest(text, crate=crate):
                self.t.whole = True  # its twin stands in a crate that the plant's does not depend on
                self.t.new_module(crate_path(crate, PLANT), verus(text))
                self.only_vla("one-exact-one-op", "`PlantedWide`")

    def test_an_operator_of_its_own_and_one_without_an_exact_value_pass(self):
        """Positive control. The third says the same as another in other words: the rule compares text, and says so."""
        self.t.new_module(crate_path(DENSE, PLANT), verus(op("PlantedOwn", "planted_exact(w, ins)") + op("PlantedNone", "None") + op("PlantedWords", "attention_exact(w + seq![], ins)")))
        self.assertFalse([e for e in self.t.vla(rules=("one_impl_per_body",)) if "planted" in e.lower()])

    def test_a_rule_of_its_own_for_what_an_operator_accepts_is_refused(self):
        for crate in self.cases((DENSE, QUANT, "coral-plan-ir", "coral-spec")):
            with self.subTest(crate):
                self.t.new_module(crate_path(crate, PLANT), verus(op("PlantedNear", "planted_exact(w, ins)", more=DECIDES)))
                self.only_vla("decides-at-home", "PlantedNear::decides")

    def test_a_number_for_how_near_a_kernel_comes_is_refused(self):
        for crate, text in self.cases(((DENSE, "pub const PLANTED_BOUND: u32 = 2;"), (QUANT, "pub fn mistakes() -> Vec<u8> { vec![] }"), (DENSE, "pub struct PlantedP { pub rtol: u32 }"),
                                       ("coral-plan-ir", "pub open spec fn planted_tolerance() -> int { 3 }"), ("coral-spec", "pub ghost struct PlantedMistake { pub at: int }"),
                                       (DENSE, "pub struct PlantedP { pub atol_bits: u32 }"))):
            with self.subTest(text, crate=crate):
                self.t.new_module(crate_path(crate, PLANT), verus(text))
                self.only_vla("no-tolerance-in-core", crate_path(crate, PLANT))

    def test_words_that_only_look_like_one_pass(self):
        """Positive control: the size that an input may have, a lower bound of an index, a text, a proof that a wrong result is not the exact one."""
        self.t.new_module(crate_path(DENSE, PLANT), verus("pub enum PlantedPortBound { AtMost }\npub open spec fn bound_at(boundary: int) -> int { boundary }\npub const PLANTED_SAID: &str = \"no tolerance\";\npub proof fn refuse_mistakes() {}"))
        self.assertFalse([e for e in self.t.vla(rules=("no-tolerance-in-core",)) if PLANT in e])
