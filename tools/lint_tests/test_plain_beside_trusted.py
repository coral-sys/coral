"""Lint controls: class PlainBesideTrusted (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import tomllib

from lint_harness import WS, Base, crate_path

RULE = "plain-beside-trusted"
# A file of coral-collections, a crate the inventory does not count.
PLANT = crate_path("coral-collections", "src/planted_trusted.rs")


def rule_table(name: str) -> dict:
    return tomllib.loads((WS / "config/lint-rules" / f"{name}.toml").read_text())["ast"]["rules"][name]


class PlainBesideTrusted(Base):
    """config/lint-rules/plain-beside-trusted.toml (kind plain_beside_trusted): in a crate with an external_body function,
    a file with plain code is counted by tcb-inventory."""

    def test_counted_is_the_inventorys_list(self):
        # The rule's lists are those of tcb-inventory and tcb-test-inventory, so whatever it asks for is what one of them counts.
        rule, inv = rule_table(RULE), rule_table("tcb-inventory")
        self.assertEqual(rule["counted"], [*inv["include"], *rule_table("tcb-test-inventory")["include"]])
        self.assertEqual(rule.get("uncounted", []), inv.get("exclude", []))

    def test_plain_code_beside_external_body_in_an_uncounted_crate_is_refused(self):
        # Negative control: a crate gains an external_body function, and its plain Rust is not counted.
        self.t.write(PLANT, "verus! {\n#[verifier::external_body]\npub fn planted_raw() {}\n}\n\n"
                            "pub fn planted_plain() {}\n")
        self.only_vla(RULE, "`planted_plain`")

    def test_all_verified_code_beside_external_body_passes(self):
        # Must pass: the planted file holds nothing outside verus!. coral-collections has plain code elsewhere (its
        # plain impls), and that is no finding of this rule.
        self.t.write(PLANT, "verus! {\npub fn planted_ok() {}\n}\n")
        self.assertEqual([e for e in self.t.vla(rules=[RULE]) if f"[{RULE}]" in e], [])

    def test_a_plain_function_in_each_uncounted_file_beside_external_body_is_refused(self):
        # Negative control: a file that the inventory leaves out, as all of it is inside verus!, gains a plain function. The other files that it
        # leaves out are in crates without an external_body function: rule uncounted-is-verified asks the same of every one.
        files = [f for f in rule_table(RULE)["uncounted"] if f.startswith(crate_path("coral-backend-gpu") + "/")]
        self.assertTrue(files)
        for i, f in enumerate(files):
            self.t.append(f, f"\npub fn planted_plain_{i}() {{}}\n")
        found = [e for e in self.t.vla(rules=[RULE]) if f"[{RULE}]" in e]
        for i, f in enumerate(files):
            with self.subTest(file=f):
                self.assertTrue([e for e in found if f"`planted_plain_{i}`" in e and f in e], found)
