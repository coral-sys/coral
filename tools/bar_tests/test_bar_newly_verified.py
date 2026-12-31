"""Cases of tools/test_bar.py's class Bar: a crate that Verus judges from a change on is verified together with its verified users, so that impls_check sees an impl of it that stands outside `verus!` where its trait is asked."""

from __future__ import annotations


class BarNewlyVerified:
    PART_OF = "Bar"

    def test_the_users_of_a_newly_verified_crate_are_verified_with_it(self):
        judged = '[package]\nname = "alpha"\n[package.metadata.verus]\nverify = true\n'
        self.commit("alpha/Cargo.toml", judged, "alpha is verified from here on")
        code, out = self.bar()
        self.assertEqual(code, 0, out)
        self.assertIn("== select: a crate is verified from this change on, so its users are verified with it: beta\n", out)
        self.assertRegex(out, r"== verus: 2 crates whole: alpha beta\b")
        self.commit("alpha/Cargo.toml", judged + "# more\n", "control: it was one before")
        code, out = self.bar()
        self.assertEqual(code, 0, out)
        self.assertRegex(out, r"== verus: 1 crates whole: alpha\b")
