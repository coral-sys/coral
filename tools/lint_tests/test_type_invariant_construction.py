"""Lint controls: class TypeInvariantConstruction (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import tomllib
from pathlib import Path

from lint_harness import WS, Base, crate_path, siblings

RULE = "type-invariant-construction"
CONFIG = "config/lint-rules/type-invariant-construction.toml"
# A planted type with a type invariant and its verified constructor, in a crate outside the trusted crates of support/.
PLANTED = crate_path("coral-collections", "src/planted_inv.rs")
TYPE = """
verus! {
/// A planted type whose invariant says its count is positive.
pub struct PlantedPos { n: u64 }
impl PlantedPos {
    #[verifier::type_invariant]
    spec fn inv(self) -> bool { self.n > 0 }
    /// The verified constructor: Verus proves the invariant here.
    pub fn one() -> PlantedPos { PlantedPos { n: 1 } }
}
}
"""
FORGE = "\nimpl PlantedPos {\n    /// A planted plain-Rust bypass of the invariant.\n" \
        "    pub fn planted_forge() -> PlantedPos { PlantedPos { n: 0 } }\n}\n"
# A planted enum with a type invariant, for the variant controls.
INV_ENUM = """
verus! {
/// A planted enum with a type invariant.
pub enum PlantedKind { Leaf(u64), Empty }
impl PlantedKind {
    #[verifier::type_invariant]
    spec fn inv(self) -> bool { true }
}
}
"""

class TypeInvariantConstruction(Base):
    """config/lint-rules/type-invariant-construction.toml (kind type_invariant_construction): a type with a type invariant
    is built and changed only inside `verus!` code Verus checks, outside the trusted crates of support/."""

    def invariant_findings(self) -> list[str]:
        return [e for e in self.t.vla(rules=siblings(RULE)) if f"[{RULE}]" in e]

    def assert_invariant_refused(self, needle: str) -> None:
        found = self.invariant_findings()
        self.assertTrue(any(needle in e for e in found), f"no {RULE} line mentions {needle!r}:\n" + "\n".join(found))

    def test_plain_rust_construction_outside_tcb_is_refused(self):
        # Negative control: plain Rust beside the type builds it from its private fields, so Verus never checks the
        # invariant: refused at the construction, naming the type and function.
        self.t.write(PLANTED, TYPE + FORGE)
        self.assert_invariant_refused("`PlantedPos` has a type invariant and is built in `PlantedPos::planted_forge`")

    def test_external_body_construction_is_refused(self):
        # Negative control: inside `verus!` but in a body Verus does not check, the same bypass.
        forge = "\nverus! {\n/// A planted unchecked mint.\n#[verifier::external_body]\n" \
                "pub fn planted_mint() -> PlantedPos { PlantedPos { n: 0 } }\n}\n"
        self.t.write(PLANTED, TYPE + forge)
        self.assert_invariant_refused("built in `planted_mint`")

    def test_construction_inside_verus_passes(self):
        # Must pass: the verified constructor, where Verus proves the invariant.
        self.t.write(PLANTED, TYPE)
        self.assertEqual(self.invariant_findings(), [])

    def test_construction_in_test_code_passes(self):
        # Must pass: a `#[cfg(test)]` forger is test code, compiled into no build that serves.
        test = "\n#[cfg(test)]\nmod planted_tests {\n    use super::PlantedPos;\n" \
               "    fn forge() -> PlantedPos { PlantedPos { n: 0 } }\n}\n"
        self.t.write(PLANTED, TYPE + test)
        self.assertEqual(self.invariant_findings(), [])

    def test_construction_in_tcb_passes(self):
        # Must pass: the trusted code's unverified constructions are its trust assumptions' business (rule tcb-inventory).
        self.t.write(crate_path("coral-driver-ffi", "src/planted_inv.rs"), TYPE + FORGE)
        self.assertEqual(self.invariant_findings(), [])

    def test_semicolon_macro_construction_is_refused(self):
        # Negative control: `vec![T { .. }; n]` builds the type in macro arguments separated by `;`.
        self.t.write(PLANTED, TYPE + "\nfn planted_many() -> Vec<PlantedPos> { vec![PlantedPos { n: 0 }; 2] }\n")
        self.assert_invariant_refused("`PlantedPos` has a type invariant and is built in `planted_many`")

    def test_unreadable_macro_naming_the_type_is_refused(self):
        # Negative control: a macro body the rule cannot read as expressions, naming the type, fails closed.
        self.t.write(PLANTED, TYPE + "\nmacro_rules! planted_mint { () => { PlantedPos { n: 0 } } }\n")
        self.assert_invariant_refused("names `PlantedPos` (which has a type invariant) in arguments this rule cannot read")

    def test_alias_from_another_file_is_refused(self):
        # Negative control: an alias in the parent module, used in a child module's file (`super::A { .. }` and
        # `Self { .. }` inside `impl A`).
        self.t.write(PLANTED, TYPE + "\npub(crate) type PlantedAlias = PlantedPos;\n")
        self.t.write(crate_path("coral-collections", "src/planted_inv/child.rs"),
                     "impl super::PlantedAlias {\n    fn planted_self() -> Self { Self { n: 0 } }\n}\n"
                     "fn planted_super() -> super::PlantedAlias { super::PlantedAlias { n: 0 } }\n")
        found = self.invariant_findings()
        for item in ("PlantedAlias::planted_self", "planted_super"):
            self.assertTrue(any(f"built in `{item}`" in e for e in found), f"{item}:\n" + "\n".join(found))

    def test_lowercase_rename_and_imported_variant_are_refused(self):
        # Negative control: names the type and a variant under other spellings.
        self.t.write(PLANTED, TYPE + INV_ENUM + "\nuse self::PlantedPos as planted_pos;\nuse self::PlantedKind::Leaf;\n"
                     "fn planted_lower() -> PlantedPos { planted_pos { n: 0 } }\n"
                     "fn planted_leaf() -> PlantedKind { Leaf(0) }\n")
        found = self.invariant_findings()
        for item in ("planted_lower", "planted_leaf"):
            self.assertTrue(any(f"built in `{item}`" in e for e in found), f"{item}:\n" + "\n".join(found))

    def test_glob_import_of_the_variants_is_refused(self):
        # Negative control: a glob import would hide every variant construction from the rule.
        self.t.write(PLANTED, TYPE + INV_ENUM + "\nuse self::PlantedKind::*;\n")
        self.assert_invariant_refused("imports the variants of `PlantedKind`")

    def test_field_writes_are_refused_and_reads_pass(self):
        # Negative control: plain Rust beside the type breaks the invariant of a value Verus built: an assignment, a
        # `&mut` borrow and a mutating method call; a read passes.
        self.t.write(PLANTED, TYPE + "\nimpl PlantedPos {\n"
                     "    fn planted_zero(&mut self) { self.n = 0; }\n"
                     "    fn planted_lend(&mut self) -> &mut u64 { &mut self.n }\n"
                     "    fn planted_bump(&mut self) { self.n.add_assign(1); }\n"
                     "    fn planted_read(&self) -> u64 { self.n.clone() }\n}\n")
        found = self.invariant_findings()
        for item, how in (("planted_zero", "is assigned"), ("planted_lend", "borrowed `&mut`"),
                          ("planted_bump", "the receiver of `.add_assign()`")):
            self.assertTrue(any(f"PlantedPos::{item}" in e and how in e for e in found), f"{item}:\n" + "\n".join(found))
        self.assertFalse(any("planted_read" in e for e in found), "\n".join(found))

    def test_nested_function_in_external_body_is_refused(self):
        # Negative control: a function nested in an unchecked body is unchecked too.
        self.t.write(PLANTED, TYPE + "\nverus! {\n/// A planted unchecked body.\n#[verifier::external_body]\n"
                     "pub fn planted_outer() -> u64 {\n    fn planted_inner() -> PlantedPos { PlantedPos { n: 0 } }\n"
                     "    0\n}\n}\n")
        self.assert_invariant_refused("built in `planted_inner`")

    def test_default_derive_is_refused(self):
        # Negative control: a derived `Default` builds the type with no check.
        self.t.write(PLANTED, TYPE.replace("pub struct PlantedPos", "#[derive(Default)]\npub struct PlantedPos"))
        self.assert_invariant_refused("derives `Default`")

    def test_only_the_trusted_base_is_excluded(self):
        # Verified code outside the trusted crates of support/ (the SIMT Backend impl, say) is never exempt by its file.
        rule = tomllib.loads((WS / CONFIG).read_text())["ast"]["rules"][RULE]
        self.assertEqual(rule["exclude"], [crate_path("coral-tcb") + "/**", crate_path("coral-real-axioms") + "/**", crate_path("coral-driver-ffi") + "/**", crate_path("coral-driver-cuda") + "/**", crate_path("coral-driver-hip") + "/**", crate_path("coral-driver-pjrt") + "/**"])
        self.assertIs(rule.get("guarded_fields"), True)

    def test_the_landed_entries_only_shrink(self):
        # The one debt, a function of trusted code its trust assumption names: an entry added or raised fails here.
        landed = {("device.rs", "KernelTable::new"): 1}
        allow = tomllib.loads((WS / CONFIG).read_text())["ast"]["rules"][RULE]["allow"]
        held = [(Path(a["file"]).name, a["item"]) for a in allow]
        self.assertEqual(len(held), len(set(held)), held)
        for key, a in zip(held, allow):
            self.assertLessEqual(a["count"], landed.get(key, 0), a)

    def test_plain_construction_of_a_struct_with_a_private_field_is_refused(self):
        # Negative control (guarded_fields): no type invariant, but a field only its constructors set; a plain-Rust
        # builder beside it is refused at the construction.
        src = "verus! {\n/// A planted struct with a private field.\n" \
              "pub struct PlantedKeyed { pub n: u64, key: u64 }\n}\n" \
              "impl PlantedKeyed {\n    /// A planted plain builder.\n" \
              "    pub fn planted_build() -> PlantedKeyed { PlantedKeyed { n: 0, key: 7 } }\n}\n"
        self.t.write(PLANTED, src)
        self.assert_invariant_refused(
            "`PlantedKeyed` is declared inside `verus!` with a field `key` that is not `pub` and is built in "
            "`PlantedKeyed::planted_build`")

    def test_plain_construction_of_a_struct_with_a_ghost_field_is_refused(self):
        # Negative control (guarded_fields): a ghost field verified code reads, built in an external_body body.
        src = "verus! {\n/// A planted struct with a ghost field.\n" \
              "pub struct PlantedSealed { pub n: u64, pub g: Ghost<int> }\n" \
              "/// A planted unchecked builder.\n#[verifier::external_body]\n" \
              "pub fn planted_seal() -> PlantedSealed { PlantedSealed { n: 0, g: Ghost(0) } }\n}\n"
        self.t.write(PLANTED, src)
        self.assert_invariant_refused(
            "`PlantedSealed` is declared inside `verus!` with a ghost field `g` and is built in `planted_seal`")

    def test_a_guarded_name_declared_twice_is_refused(self):
        # Negative control: a second struct of the name in another module must not switch the rule off for the first.
        src = "verus! {\n/// A planted struct with a private field.\n" \
              "pub struct PlantedTwice { pub n: u64, key: u64 }\n}\n" \
              "/// A planted module.\npub mod planted_other {\n    /// A planted plain struct of the same name.\n" \
              "    pub struct PlantedTwice { pub n: u64 }\n}\n"
        self.t.write(PLANTED, src)
        self.assert_invariant_refused("`PlantedTwice` is declared 2 times in its crate")
