"""Lint controls: class ClaimPremises (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import Base

RULE = "claim-premises"


class ClaimPremises(Base):
    """config/lint-rules/claim-premises.toml: an engine's claim.rs lists the trust assumptions its theorem rests on, each named in
    trust/README.md or in a file of trust/assumptions/."""

    def claim(self, text: str) -> None:
        self.t.new_crate("engines/planted/mi210", "coral-planted-root",
                         files={"src/lib.rs": "//! Planted.\nmod claim;\n", "src/claim.rs": "//! Planted.\n" + text})

    def test_a_premise_that_is_no_trust_row_is_refused(self):
        self.claim('pub const PREMISES: &[&str] = &["code-pin", "planted-no-such-row"];\n')
        self.only_vla(RULE, "planted-no-such-row")

    def test_a_claim_without_its_premise_list_is_refused(self):
        self.claim("pub fn planted() {}\n")
        self.only_vla(RULE, "missing `pub const PREMISES")

    def test_a_claim_naming_real_rows_passes(self):
        self.claim('pub const PREMISES: &[&str] = &["code-pin"];\n')
        self.clean_vla()
