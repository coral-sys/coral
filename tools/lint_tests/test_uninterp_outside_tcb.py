"""Lint controls: class UninterpOutsideTcb (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import Base, crate_path, module_of, rule_config, siblings

SPEC = module_of("coral-collections", "spec fn")

RULE = "uninterp-outside-tcb"
PLANT = "\nverus! {\n/// A planted placeholder premise.\npub uninterp spec fn NAME(s: u32) -> bool;\n}\n"
# The other form of the same thing: Verus reads no body of an `external_body` item, so the function is only its name.
UNREAD = "\nverus! {\n/// A planted placeholder premise.\nATTR\nVIS spec fn NAME(s: u32) -> bool {\n    arbitrary()\n}\n}\n"
UNREAD_IN_IMPL = ("\nverus! {\npub struct PlantedHolder;\nimpl PlantedHolder {\n    #[verifier::external_body]\n"
                  "    pub closed spec fn NAME(&self) -> bool {\n        arbitrary()\n    }\n}\n}\n")
SPELLINGS = (
    ("#[verifier::external_body]", "pub closed"),
    ("#[verifier::external_body]\n#[verifier::opaque]\n// Trust assumption `simt-memory`.\n#[allow(dead_code)]", "pub closed"),
    ("#[verifier::external_body]", "pub(super) open"),
    ("#[verifier(external_body)]", "pub(crate) closed"),
    ("#[external_body]", ""),
)


def plant(name: str) -> str:
    return PLANT.replace("NAME", name)


def unread(name: str, attr: str = SPELLINGS[0][0], vis: str = SPELLINGS[0][1]) -> str:
    return UNREAD.replace("ATTR", attr).replace("VIS ", f"{vis} ".lstrip()).replace("NAME", name)


class UninterpOutsideTcb(Base):
    """config/lint-rules/uninterp-outside-tcb.toml (kind quarantined_syntax): no new uninterpreted spec
    function outside the trusted crates of support/, written `uninterp` or with `external_body`."""

    def lines(self) -> list[str]:
        return [e for e in self.t.vla(rules=siblings(RULE)) if f"[{RULE}]" in e]

    def refused(self, needle: str) -> None:
        # The plant may trip other rules too; judge this rule's lines only.
        errs = self.lines()
        self.assertTrue(any(needle in e for e in errs), f"no {RULE} line mentions {needle!r}:\n" + "\n".join(errs))

    def test_new_uninterp_in_core_is_refused(self):
        # Negative control: a new placeholder premise, which can make a theorem vacuous
        # (say `slot_holds`): the solver may give it any meaning, so a contradiction stays hidden.
        self.t.append(SPEC, plant("planted_cache_fact"))
        self.refused("`uninterp spec fn` outside the trusted code")

    def test_new_uninterp_in_a_new_file_is_refused(self):
        # Negative control: a new file of a verified crate gets no pass.
        self.t.write(crate_path("coral-collections", "src/planted.rs"), plant("planted_certified"))
        self.refused(crate_path("coral-collections", "src/planted.rs"))

    def test_crate_private_uninterp_is_refused(self):
        # Negative control: visibility does not matter; a private placeholder hides a contradiction as well.
        self.t.append(SPEC, plant("planted_private").replace("pub uninterp", "pub(crate) uninterp"))
        self.refused("`uninterp spec fn` outside the trusted code")

    def test_uninterp_in_tcb_passes(self):
        # Must pass: the trusted code may declare one (its trust assumption and pinned keys are other rules' business).
        self.t.write(crate_path("coral-driver-ffi", "src/planted.rs"), plant("planted_trusted"))
        self.assertEqual(self.lines(), [])

    def test_an_external_body_spec_fn_is_refused(self):
        # Negative control: the same placeholder with a body that Verus does not read, in each spelling of the attribute.
        for i, (attr, vis) in enumerate(SPELLINGS):
            with self.subTest(attr=attr, vis=vis):
                self.t.reset()
                self.t.append(SPEC, unread(f"planted_unread_{i}", attr, vis))
                self.refused("`external_body` on a `spec fn` outside the trusted code")

    def test_an_inner_external_body_is_refused(self):
        # Negative control: the attribute at the start of the body, where no line above the function shows it.
        self.t.append(SPEC, unread("planted_inner", "").replace("    arbitrary()", "    #![verifier::external_body]\n    arbitrary()"))
        self.refused("`external_body` on a `spec fn` outside the trusted code")

    def test_the_mode_as_an_attribute_is_refused(self):
        # Negative control: a spec function that no word `spec` before `fn` shows, outside `verus!`.
        self.t.append(SPEC, "\n#[verifier::spec]\n#[verifier::external_body]\npub fn planted_mode() -> bool {\n    arbitrary()\n}\n")
        self.refused("`external_body` on a `spec fn` outside the trusted code")

    def test_an_external_body_spec_fn_in_an_impl_is_refused(self):
        self.t.append(SPEC, UNREAD_IN_IMPL.replace("NAME", "planted_unread"))
        self.refused("`external_body` on a `spec fn` outside the trusted code")

    def test_an_external_body_exec_or_proof_fn_is_not_this_rules(self):
        # Must pass here: trusted code of these modes states its promise (rules tcb-external-body and trust-items-one-assumption).
        self.t.append(SPEC, "\nverus! {\n#[verifier::external_body]\npub fn planted_call() {}\n"
                            "#[verifier::external_body]\npub proof fn planted_law() {}\n}\n")
        self.assertEqual(self.lines(), [])

    def test_a_pinned_name_passes_in_its_own_file_alone(self):
        # The pinned names pass where they stand. Negative controls: each of them in another file, in both forms.
        self.assertEqual(self.lines(), [])
        pins = rule_config(RULE)["allow"]
        self.assertTrue(pins, "no name is pinned: this control judges nothing")
        for pin in pins:
            for form in (plant, unread):
                with self.subTest(pin=pin["item"], form=form.__name__):
                    self.t.reset()
                    self.assertNotEqual(pin["file"], SPEC)
                    self.t.append(SPEC, form(pin["item"].split("::")[-1]))
                    self.assertTrue(any(SPEC in e for e in self.lines()))

    def test_a_new_name_beside_the_pinned_ones_is_refused(self):
        # Negative control: a pin is for a name, not for its file.
        for file in sorted({pin["file"] for pin in rule_config(RULE)["allow"]}):
            for form in (plant, unread):
                with self.subTest(file=file, form=form.__name__):
                    self.t.reset()
                    self.t.append(file, form("planted_beside"))
                    self.assertTrue(any(file in e and "outside the trusted code" in e for e in self.lines()))
