"""Lint controls: class TrustItemsOneAssumption (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import tomllib

from lint_harness import WS, Base, crate_path, module_of

RULE = "trust-items-one-assumption"
TRAITS = "trust-traits-one-assumption"  # the same rule for trait specifications, in the same file


def one_row_rule() -> dict:
    """The rule instance: `include` names the file it covers, `require_tag` the trust assumptions' directory."""
    return tomllib.loads((WS / "config/lint-rules" / f"{RULE}.toml").read_text())["ast"]["rules"][RULE]


def one_row_vendor() -> str:
    """A file of the raw calls whose last item is plain Rust: what a test appends has no tag above it."""
    [f] = [f for f in one_row_rule()["include"] if f.endswith("/backend/vendor/raw/launch.rs")]
    return f


ASKED = module_of("coral-plan-devices", "spec fn all_declared")
OPAQUE = "#[verifier::external_body]\npub struct PlantedEx(PlanWire);\n"
SPEC = "#[verifier::external_type_specification]\n"


class TrustItemsOneAssumption(Base):
    """config/lint-rules/trust-items-one-assumption.toml (kind tcb_boundary, require_tag with unique_in): each external_body item
    of the SIMT vendor layer is tagged with the one trust assumption that lists it."""

    def findings(self, rule: str = RULE) -> list[str]:
        return [e for e in self.t.vla(rules=[rule]) if f"[{rule}]" in e]

    def test_the_landed_file_passes(self):
        self.assertEqual(self.findings(), [])
        self.assertEqual(self.findings(TRAITS), [])

    def test_the_two_rules_cover_the_same_files_the_same_way(self):
        rules = tomllib.loads((WS / "config/lint-rules" / f"{RULE}.toml").read_text())["ast"]["rules"]
        items, traits = rules[RULE], rules[TRAITS]
        self.assertEqual(items["require_tag"].pop("patterns"), ["external_body"])
        self.assertEqual(traits["require_tag"].pop("patterns"), ["external_trait_specification"])
        self.assertEqual(items, traits)

    def test_an_untagged_raw_call_is_refused(self):
        # Negative control: a new external_body call with no tag.
        self.t.append(one_row_vendor(), "\nverus! {\n#[verifier::external_body]\nfn raw_planted() {}\n}\n")
        found = self.findings()
        self.assertTrue(any("without a `Trust assumption `{row}`` tag" in e for e in found), "\n".join(found))

    def test_a_tag_on_an_unlisted_raw_call_is_refused(self):
        # Negative control: the tag names a real assumption, which does not list the new call.
        self.t.append(one_row_vendor(), "\nverus! {\n// Trust assumption `simt-launch`.\n#[verifier::external_body]\n"
                              "fn raw_planted() {}\n}\n")
        found = self.findings()
        self.assertTrue(any("`raw_planted`" in e and "does not list" in e for e in found), "\n".join(found))

    def test_a_trait_specification_no_row_lists_is_refused(self):
        # Negative control: a trait of another crate is made known to the proofs, with no tag, and with the file's own assumption, which does not list it.
        for tag, needle in (("", "without a `Trust assumption `{row}`` tag"), ("// Trust assumption `simt-vendor-calls`.\n", "does not list")):
            with self.subTest(tag=tag):
                self.t.append(one_row_vendor(), f"\nverus! {{\n{tag}#[verifier::external_trait_specification]\npub trait PlantedEx {{\n"
                                                "    type ExternalTraitSpecificationFor: Planted;\n}\n}\n")
                found = self.findings(TRAITS)
                self.assertTrue(any("external_trait_specification" in e and needle in e for e in found), "\n".join(found))

    def test_a_trait_specification_that_the_row_forgets_is_refused(self):
        # Negative control: each trait specification that the tree has is listed in the assumption by its own name.
        rows = one_row_rule()["require_tag"]["ledger"]
        self.t.edit(f"{rows}/simt-vendor-calls.md", "`ExVendorMaps`", "`ExVendorMap`")
        found = self.findings(TRAITS)
        self.assertTrue(any("`ExVendorMaps`" in e and "does not list" in e for e in found), "\n".join(found))

    def test_an_item_two_rows_list_is_refused(self):
        # Negative control: another assumption also lists raw_wait, which assumption simt-launch trusts: simt-collectives, which names its file too, and
        # simt-memory, whose own file has no such item.
        rows = one_row_rule()["require_tag"]["ledger"]
        for row, first in self.cases([("simt-collectives", "`raw_join_comm`, "), ("simt-memory", "`raw_alloc`, ")]):
            with self.subTest(row):
                self.t.edit(f"{rows}/{row}.md", first, f"{first}`raw_wait`, ")
                found = self.findings()
                self.assertEqual(len(found), 1, "\n".join(found))
                self.assertTrue("`raw_wait`" in found[0] and f"{row}.md" in found[0] and "also list" in found[0], found[0])

    def test_a_row_that_does_not_name_the_file_of_its_item_is_refused(self):
        # Negative control: assumption simt-memory lists the calls of mem.rs and names another file.
        rows = one_row_rule()["require_tag"]["ledger"]
        self.t.edit(f"{rows}/simt-memory.md", "vendor/raw/mem.rs", "vendor/raw/lt.rs")
        found = self.findings()
        self.assertTrue(any("`raw_alloc`" in e and "does not name" in e and "vendor/raw/mem.rs" in e for e in found), "\n".join(found))

    def test_two_rows_may_list_a_name_that_each_file_has(self):
        # Must pass: each card's file has a raw_prepare_group of its own, and the assumption of each lists its own.
        rows = one_row_rule()["require_tag"]["ledger"]
        for card in ("cuda", "hip"):
            self.assertIn("`raw_prepare_group`", (WS / rows / f"{card}-open.md").read_text())
            self.assertIn("fn raw_prepare_group", (WS / f"std/backends/{card}/src/vendor/raw.rs").read_text())
        self.assertEqual(self.findings(), [])

    def test_a_trusted_function_beside_the_check_of_the_declarations_is_refused(self):
        # Negative control: what holds each contract against the target's declarations is proved, so its file may hold no trusted function, tagged or not.
        for tag in ("", "// Trust assumption `kernel-declarations`.\n"):
            with self.subTest(tag=tag):
                self.t.append(ASKED, f"\nverus! {{\n{tag}#[verifier::external_body]\nfn step_planted() {{}}\n}}\n")
                found = [e for e in self.t.vla(rules=["tcb-external-body"]) if "[tcb-external-body]" in e]
                self.assertTrue(any(ASKED in e for e in found), "\n".join(found))

    def test_an_opaque_type_in_another_file_is_refused(self):
        # Negative control: in a file that no list names, neither word is allowed, even with the tag of a real assumption.
        other = crate_path("coral-graph-verifier", "src/copies.rs")
        self.t.append(other, f"\nverus! {{\n{SPEC}// Trust assumption `simt-launch`.\n{OPAQUE}}}\n")
        rules = ("tcb-type-specs", "tcb-external-body")
        found = [e for e in self.t.vla(rules=rules) if other in e]
        for rule in rules:
            self.assertTrue(any(f"[{rule}]" in e for e in found), "\n".join(found))
