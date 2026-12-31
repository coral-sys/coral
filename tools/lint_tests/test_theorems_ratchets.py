"""config/lint-rules/no-new-open-spec-theorems.toml and no-nested-ghost-seq-theorems.toml: the core's proofs gain no open spec fn and no nested ghost sequence. Both
are presence ratchets (test_cap_delta.py, Day0PresenceGate): what stands on main is the ceiling, so each case plants one more in the real crate and asks for that one."""

from __future__ import annotations

from lint_harness import Base, crate_path, siblings

PROOFS, WORDS = (crate_path(name, "src/lib.rs") for name in ("coral-theorems", "coral-spec"))
OPEN, SEQ = "no-new-open-spec-theorems", "no-nested-ghost-seq-theorems"
LIGHT = "(x: int) -> bool { x > 0 }\n"


def verus(src: str) -> str:
    return "verus! {\n" + src + "}\n"


class TheoremsRatchets(Base):
    def test_an_open_spec_fn_more_is_found(self):
        for name, src in self.cases([("planted_open", "pub open spec fn planted_open" + LIGHT), ("planted_crate", "pub open(crate) spec fn planted_crate" + LIGHT)]):
            with self.subTest(name):
                self.t.append(PROOFS, verus(src))
                self.only_new(OPEN, f"{PROOFS}::{name}: heavy open spec (1 lines (max 0))")

    def test_a_nested_sequence_more_is_found(self):
        self.t.append(PROOFS, verus("proof fn lemma_planted(rows: Seq<Seq<int>>) {}\n"))
        self.only_new(SEQ, "`lemma_planted`")

    def test_control_what_the_rules_spare_passes(self):
        for name, path, src in self.cases([
                ("closed", PROOFS, "pub closed spec fn planted_closed" + LIGHT), ("opaque", PROOFS, "#[verifier::opaque]\npub open spec fn planted_opaque" + LIGHT),
                ("a reason", PROOFS, f"// verus-lint: allow({OPEN}): planted reason\npub open spec fn planted_reasoned" + LIGHT),
                ("an op's inputs", PROOFS, "spec fn planted_inputs(xs: Seq<Seq<Tensor>>) -> int { 0 }\n"),
                ("a word of the claim", WORDS, "pub open spec fn planted_word" + LIGHT)]):
            with self.subTest(name):
                self.t.append(path, verus(src))
                self.assertEqual(self.new_findings(rules=(*siblings(OPEN), *siblings(SEQ))), [])
