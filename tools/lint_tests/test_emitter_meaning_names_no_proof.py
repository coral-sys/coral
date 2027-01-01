"""What a text of the emitter means names nothing of the core's proofs (emitter-meaning-names-no-proof)."""

from __future__ import annotations

from lint_harness import Base, crate_path

RULE = "emitter-meaning-names-no-proof"
WIRE = crate_path("coral-lowering-stablehlo", "src/meaning/wire.rs")
ROOT = crate_path("coral-lowering-stablehlo", "src/meaning.rs")
PROOF = crate_path("coral-lowering-stablehlo", "src/proofs/rows.rs")


class EmitterMeaningNamesNoProof(Base):
    """config/lint-rules/emitter-meaning-names-no-proof.toml: who reads what a text means opens no proof."""

    def test_a_word_of_the_proofs_in_the_meaning_is_refused(self):
        # Negative controls: by a `use`, a whole module, the crate under another name, and in full inside `verus!`.
        for file, code in self.cases((
            (WIRE, "use coral_theorems::execution::kernel_contract::lemma_one_apart as planted;"),
            (WIRE, "use coral_theorems::execution::kernel_contract::*;"),
            (ROOT, "use coral_theorems as planted;"),
            (WIRE, "verus! {\nproof fn planted() { coral_theorems::execution::kernel_contract::lemma_one_apart(0, 1, 1, 0); }\n}"),
        )):
            with self.subTest(file=file, code=code):
                self.t.append(file, f"{code}\n")
                self.only_new(RULE, "coral_theorems")

    def test_the_proofs_may_name_it(self):
        self.t.append(PROOF, "use coral_theorems::execution::kernel_contract::lemma_one_apart as planted;\n")
        self.clean_vla(rule=RULE)
