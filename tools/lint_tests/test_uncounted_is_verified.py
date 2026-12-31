"""Lint controls: class UncountedIsVerified (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import tomllib

from lint_harness import WS, Base, siblings

RULE = "uncounted-is-verified"


def rule_table(name: str) -> dict:
    return tomllib.loads((WS / "config/lint-rules" / f"{name}.toml").read_text())["ast"]["rules"][name]


class UncountedIsVerified(Base):
    """config/lint-rules/uncounted-is-verified.toml (kind plain_exec_fns): a file that the inventory of trusted code leaves out holds no function
    that Verus does not check."""

    def test_the_files_are_those_that_the_inventory_leaves_out(self):
        rule = rule_table(RULE)
        self.assertEqual(rule["include"], rule_table("tcb-inventory")["exclude"])
        self.assertTrue(rule["include"])
        # Nothing takes a file out of the question again.
        self.assertEqual(set(rule), {"kind", "level", "help", "include"})

    def test_a_plain_function_in_each_file_left_out_is_refused(self):
        files = rule_table(RULE)["include"]
        self.assertTrue(files)
        for i, f in enumerate(files):
            self.t.append(f, f"\npub fn planted_plain_{i}() {{}}\n")
        found = [e for e in self.t.vla(rules=(RULE,)) if e.startswith(f"error[{RULE}]")]
        self.assertEqual(len(found), len(files), "\n".join(found))
        for i, f in enumerate(files):
            with self.subTest(file=f):
                self.assertTrue([e for e in found if f"planted_plain_{i}" in e and f in e], found)

    def test_a_function_that_verus_skips_is_refused(self):
        self.t.append(rule_table(RULE)["include"][0], "\nverus! {\n#[verifier::external]\npub fn planted_skipped() {}\n}\n")
        self.only_vla(RULE, "planted_skipped")

    def test_checked_and_test_functions_pass(self):
        self.t.append(rule_table(RULE)["include"][0], "\nverus! {\npub fn planted_checked() {}\n}\n\n#[cfg(test)]\nmod planted_tests {\n    fn planted_helper() {}\n}\n")
        self.assertEqual([e for e in self.t.vla(rules=siblings(RULE)) if f"[{RULE}]" in e and e.startswith("error[")], [])
