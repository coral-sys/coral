"""Lint controls: class EarlyRefusals (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import Base, crate_path

RULE = "early-refusals-give-no-value"
FILE = crate_path("coral-plan-schema", "src/binary/early.rs")
DECLARED = crate_path("coral-plan-schema", "src/declared/early.rs")


class EarlyRefusals(Base):
    """early-refusals-give-no-value: the file of early refusals gives no value to a contract."""

    def test_a_function_that_gives_a_value_is_refused(self):  # negative control
        plants = (("pub const fn planted_place(b: &Binary) -> usize { b.params.len() }", "planted_place"),
                  ("pub fn planted_bytes(b: &Binary) -> Option<u64> { None }", "planted_bytes"),
                  ("pub(crate) const fn planted_same(b: &Binary) -> bool { true }", "planted_same"),
                  ("const fn planted_own(b: &Binary) -> usize { 0 }", "planted_own"),
                  ("pub fn planted_build(b: &Binary) -> Result<Binary, String> { Ok(*b) }", "planted_build"))
        for line, says in self.cases(plants):
            with self.subTest(line):
                self.t.append(FILE, f"/// Planted.\n{line}\n")
                self.only_vla(RULE, says)

    def test_the_file_beside_the_declaration_is_held_too(self):  # negative control
        self.t.append(DECLARED, "/// Planted.\npub(super) fn planted_range(c: &ContractWire) -> Option<i64> { None }\n")
        self.only_vla(RULE, "planted_range")

    def test_a_constant_is_refused(self):  # negative control
        self.t.append(FILE, "/// Planted.\npub const PLANTED_WIDTH: usize = 8;\n")
        self.only_vla(RULE, "PLANTED_WIDTH")

    def test_a_refusal_passes(self):
        self.t.append(FILE, "/// Planted.\npub const fn planted_refuses(b: &Binary) {}\n/// Planted.\n"
                            "pub fn planted_says(b: &Binary) -> Result<(), String> { Ok(()) }\n")
        self.assertEqual(self.new_findings(rules=(RULE,)), [])
