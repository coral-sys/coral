"""Lint controls: class Inventory (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import os
import sys
import unittest.mock

from lint_harness import (
    HERE, Base, crate_path, crate_row, ledger_dir, ledger_text, lint_rules, parse_cache, pristine_all, rule_of, siblings,
    tools, trust_assumption,
)

PLANTED_IN = crate_path("coral-real-axioms")


class Inventory(Base):
    def beside_the_rows(self) -> None:
        """The plant is a line of the trust assumptions alone, which touches no crate. One trusted crate is judged with it: every assumption is in each part, and
        each rule over the whole tree cost 37 s of a test's 60 on a busy host."""
        self.t.plants_only, self.t.judges = True, (f"{PLANTED_IN}/src/lib.rs",)
        self.assertIsNotNone(self.t.part(siblings("tcb-inventory")), "the whole tree would be linted")

    def only_inventory(self, needle: str) -> None:
        errs = [e for e in self.t.vla(rules=siblings("tcb-inventory")) if e not in pristine_all()]
        self.assertTrue(errs, f"expected a tcb-inventory finding mentioning {needle!r}")
        self.assertEqual({rule_of(e) for e in errs}, {"tcb-inventory"}, "\n".join(errs))
        self.assertTrue(any(needle in e for e in errs), "\n".join(errs))
        print(f"  [{self._testMethodName}] rejected as expected: {next(e for e in errs if needle in e)}")

    def size(self) -> dict:
        """The size of the one trusted crate that these controls plant in, as lint.sh's ast gate measures the trusted code (tools/cap_delta.py,
        rule instance tcb-inventory). They compare it with itself, so the other crates would add the same number twice."""
        sys.path.insert(0, str(HERE))
        import cap_delta
        # cap_delta reads the cache from the environment, as lint.sh sets it; without it each call parses the whole tree
        with unittest.mock.patch.dict(os.environ, {"CORAL_VLA_CACHE": str(parse_cache())}), self.t.alone(PLANTED_IN) as tree:
            counts, why = cap_delta.tcb_counts(tools()["VERUS_LINT_AST"], tree.root)
        self.assertIsNotNone(counts, why)
        return counts

    def test_growth_is_measured_not_capped(self):
        # No committed cap: 2,804 planted non-test lines (four files and their `mod` lines) are no verus-lint finding; the size grows by exactly them
        # (the growth check in tools/test_cap_delta.py then needs the signed line). Files stay under the file cap.
        before = self.size()
        for f in ("a", "b", "c", "d"):
            self.t.new_module(crate_path("coral-real-axioms", f"src/big_{f}.rs"), "pub const X: u8 = 0;\n" * 700)
        self.clean_vla()
        after = self.size()
        self.assertEqual((after["non_test"] - before["non_test"], after["total"] - before["total"]), (2804, 2804))

    def test_total_counts_tests(self):
        before = self.size()
        for f in ("a", "b"):
            self.t.write(crate_path("coral-real-axioms", f"tests/{f}.rs"), "#[test]\nfn t() {}\n" * 100)
        after = self.size()
        self.assertEqual((after["non_test"] - before["non_test"], after["total"] - before["total"]), (0, 400))

    def test_no_committed_counts(self):
        # No committed file holds per-crate line counts, totals or a size cap.
        texts = [(self.t.root / ledger_text()).read_text()]
        texts += [p.read_text() for p in (self.t.root / ledger_dir()).rglob("*.md")]
        self.assertFalse([t for t in texts if "Non-test lines" in t or "Totals:" in t])
        self.assertFalse([k for k in lint_rules()["tcb-inventory"]["loc"] if k.startswith("max_")])

    def test_comment_and_blank_lines_not_counted(self):
        # The size counts code lines only (`count = "code"`), so comments and blank lines change nothing.
        before = self.size()
        self.t.write(crate_path("coral-real-axioms", "src/notes.rs"), "// a note\n\n/* a\n   block */\n" * 100)
        self.assertEqual(self.size(), before)

    def test_stale_count_table_is_not_needed(self):
        # (d): a reintroduced per-crate count table with wrong counts, and a stale totals sentence, change nothing.
        crate = crate_path("coral-real-axioms")
        row = crate_row("coral-real-axioms")
        text = (self.t.root / row).read_text()
        self.t.write(row, text.replace("| Crate |", "| Crate | Lines | Non-test lines |", 1)
                     .replace("| --- |", "| --- | --- | --- |", 1)
                     .replace(f"| `{crate}` |", f"| `{crate}` | 1 | 1 |", 1))
        self.t.append(ledger_text(), "\nTotals: 9 lines, 9 non-test.\n")
        self.beside_the_rows()
        self.clean_vla(rule="tcb-inventory")

    def test_row_filed_under_another_name(self):
        # One assumption's table line in another's file: each name has a file of its own, so the inventory refuses it.
        # Its table lines only: the key notes under the table stay with their assumption (rule uninterp-keys).
        rows = (self.t.root / trust_assumption("code-pin")).read_text().splitlines(keepends=True)
        self.t.write(f"{ledger_dir()}/planted-row.md", "".join(ln for ln in rows if not ln.startswith("Key `")))
        self.beside_the_rows()
        self.only_inventory("in the file of row `planted-row`")

    def test_stale_row(self):
        self.t.write(f"{ledger_dir()}/tcb/gone-ffi.md", "| Crate | Assumption | Scope |\n| --- | --- | --- |\n| `tcb/gone-ffi` | x | x |\n")
        self.beside_the_rows()
        self.only_inventory("row for tcb/gone-ffi, which is not an included crate")

    def test_new_tcb_crate_without_row(self):
        self.t.new_crate("support/sha256/extra", "coral-extra")
        self.t.append("support/sha256/extra/src/lib.rs", "pub fn f() {}\n")
        self.only_inventory("support/sha256/extra has no row")
