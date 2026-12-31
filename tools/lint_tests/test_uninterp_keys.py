"""Lint controls: class UninterpKeys (run by tools/test_lint.py; shared harness in lint_harness.py).

Rule uninterp-keys (verus-lint pinned_uninterp_keys): every integer key of an uninterpreted function a trusted
ensures pins has a key note in its trust assumption, and a caller-chosen key is refused unless the note names its open fix."""

from __future__ import annotations

import re

from lint_harness import Base, crate_path, rule_config, siblings, trust_assumption

MINT = crate_path("coral-driver-ffi", "src/lib.rs")

ROW = trust_assumption("pinned-code")
PIN = ("\nverus! {\npub uninterp spec fn planted_sent(id: nat) -> nat;\n#[verifier::external_body]\n"
       "pub fn planted_pin(id: u64) -> (r: u64)\n    ensures r == planted_sent(id as nat),\n{ 0 }\n}\n")
# The same function in its other form: `external_body` on a `spec fn`.
UNREAD_PIN = PIN.replace("pub uninterp spec fn planted_sent(id: nat) -> nat;",
                         "#[verifier::external_body]\npub closed spec fn planted_sent(id: nat) -> nat {\n    arbitrary()\n}")


class UninterpKeys(Base):
    def pin(self, note: str) -> list[str]:
        """The findings of a new trusted declaration that pins a new integer-keyed uninterpreted function, with `note`
        in a trust assumption."""
        self.t.append(MINT, PIN)
        self.t.append(ROW, note)
        return [e for e in self.new_findings(rules=siblings("uninterp-keys")) if "[uninterp-keys]" in e]

    def test_a_planted_pin_needs_a_note(self):
        errs = self.pin("")
        self.assertTrue(any("uninterpreted `planted_sent` is pinned by trusted `planted_pin`" in e for e in errs), "\n".join(errs))

    def test_a_bare_caller_chosen_key_is_refused(self):
        errs = self.pin("\nKey `planted_sent(id)`: id caller-chosen.\n")
        self.assertTrue(any("key `id` of `planted_sent` is caller-chosen" in e for e in errs), "\n".join(errs))

    def test_a_minted_key_naming_no_function_is_refused(self):
        errs = self.pin("\nKey `planted_sent(id)`: id minted by `no_such_minter`.\n")
        self.assertTrue(any("names no function of the workspace" in e for e in errs), "\n".join(errs))

    def test_a_minted_key_naming_its_function_passes(self):
        self.assertEqual(self.pin("\nKey `planted_sent(id)`: id minted by `planted_pin`.\n"), [])

    def test_every_covered_vendor_file_needs_the_note_in_both_forms(self):
        # Negative controls: the crate with the driver's calls and each backend's vendor layer, the key pinned with no note.
        self.assertNotEqual(PIN, UNREAD_PIN)
        vendors = [f for f in rule_config("uninterp-keys")["include"] if re.search(r"/vendor(/raw(/\w+)?)?\.rs\Z", f)]
        self.assertGreaterEqual(len(vendors), 8)
        for form, text in (("uninterp", PIN), ("external_body", UNREAD_PIN)):  # one run a form: each file has a function of its own name
            self.t.reset()
            files = (MINT, *vendors)
            for n, file in enumerate(files):
                self.t.append(file, text.replace("planted_sent", f"planted_sent_{n}").replace("planted_pin", f"planted_pin_{n}"))
            errs = [e for e in self.new_findings(rules=siblings("uninterp-keys")) if "[uninterp-keys]" in e]
            for n, file in enumerate(files):
                with self.subTest(file=file, form=form):
                    self.assertTrue(any(f"`planted_sent_{n}` is pinned by trusted `planted_pin_{n}`" in e and file in e for e in errs), "\n".join(errs))
