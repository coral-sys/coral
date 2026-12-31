"""Lint controls: class UninterpAssumptions (run by tools/test_lint.py; shared harness in lint_harness.py).

Rule tcb-uninterp-assumptions (verus-lint named_items): exactly one trust assumption names each uninterpreted spec function of the trusted
code, whichever of the two forms it has."""

from __future__ import annotations

from lint_harness import Base, crate_path, rule_config, siblings

RULE = "tcb-uninterp-assumptions"
FORMS = {
    "uninterp": "\nverus! {\npub uninterp spec fn planted_unseen(s: &str) -> bool;\n}\n",
    "external_body": "\nverus! {\n#[verifier::external_body]\npub closed spec fn planted_unseen(s: &str) -> bool {\n"
                     "    arbitrary()\n}\n}\n",
    "inner external_body": "\nverus! {\npub closed spec fn planted_unseen(s: &str) -> bool {\n    #![verifier::external_body]\n"
                           "    arbitrary()\n}\n}\n",
    "mode as an attribute": "\n#[verifier::spec]\n#[verifier::external_body]\npub fn planted_unseen(s: &str) -> bool {\n"
                            "    arbitrary()\n}\n",
}


class UninterpAssumptions(Base):
    def lines(self) -> list[str]:
        return [e for e in self.t.vla(rules=siblings(RULE)) if f"[{RULE}]" in e]

    def test_the_landed_tree_passes(self):
        self.assertEqual(self.lines(), [])

    def refused_in(self, file: str) -> None:
        # Negative controls: a new name in `file` that no assumption names, in each form. One lint a form.
        for form, text in FORMS.items():
            with self.subTest(file=file, form=form):
                self.t.reset()
                self.t.append(file, text)
                lines = self.lines()
                self.assertTrue(any("planted_unseen" in e and file in e for e in lines), "\n".join(lines))

    def vendor_layer(self, backend: str) -> str:
        """The file of `backend`'s vendor layer among those that the rule reads; each of them has its own test here."""
        read = [f for f in rule_config(RULE)["include"] if f.endswith("/vendor/raw.rs")]
        self.assertEqual(sorted(f.split("/")[2] for f in read), ["cuda", "gpu", "hip"])
        [file] = [f for f in read if f.split("/")[2] == backend]
        return file

    def test_a_new_name_in_a_crate_that_verus_checks_is_refused(self):
        self.refused_in(crate_path("coral-real-axioms", "src/lib.rs"))

    def test_a_new_name_in_a_crate_of_plain_rust_is_refused(self):
        self.refused_in(crate_path("coral-driver-ffi", "src/lib.rs"))

    def test_a_new_name_in_the_simt_vendor_layer_is_refused(self):
        self.refused_in(self.vendor_layer("gpu"))

    def test_a_new_name_in_the_cuda_vendor_layer_is_refused(self):
        self.refused_in(self.vendor_layer("cuda"))

    def test_a_new_name_in_the_hip_vendor_layer_is_refused(self):
        self.refused_in(self.vendor_layer("hip"))
