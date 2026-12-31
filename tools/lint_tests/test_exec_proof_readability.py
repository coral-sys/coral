"""Lint controls: class ExecProofReadability (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import tomllib

from lint_harness import WS, Base, crate_path, siblings

RULE = "exec-proof-readability"
CONFIG = "config/lint-rules/exec-proof-readability.toml"
# A file of a verified crate that holds no baseline entry.
PLANT = crate_path("coral-collections", "src/planted_exec.rs")


def proof_lines(n: int) -> str:
    return "        planted_lemma(x);\n" * n


LEMMA = "verus! {\nproof fn planted_lemma(x: u64) {}\n"
LONG_PROOF = LEMMA + f"fn planted_long(x: u64) {{\n    proof {{\n{proof_lines(11)}    }}\n}}\n}}\n"
ASSERT_BY = LEMMA + "fn planted_assert_by(x: u64) {\n    assert(x >= 0) by {\n        planted_lemma(x);\n    }\n}\n}\n"
REVEALS = LEMMA + ("fn planted_reveals(x: u64) {\n    reveal(a);\n    proof { reveal(b); }\n"
                   "    reveal_with_fuel(c, 2);\n}\n}\n")
# Must pass: a 10-line proof block (a comment and a blank line do not count), a one-line assert-by with no proof body,
# two reveals and a hide; and the same long proof in a proof fn, which is where it belongs.
CLEAN = LEMMA + (f"fn planted_clean(x: u64) {{\n    proof {{\n{proof_lines(10)}        // why\n\n    }}\n"
                 "    assert(x * x >= 0) by (nonlinear_arith);\n    reveal(a);\n    reveal(b);\n    hide(c);\n}\n"
                 f"proof fn planted_proof(x: u64) {{\n{proof_lines(12)}"
                 "    assert(x >= 0) by { planted_lemma(x); }\n}\n}\n")


class ExecProofReadability(Base):
    """config/lint-rules/exec-proof-readability.toml (kind exec_proof_readability, level warn): an exec fn holds no proof
    block over 10 code lines, no assert-by with a proof body and no more than 2 reveals; `allow` is the baseline."""

    def rule_findings(self) -> list[str]:
        return [e for e in self.t.vla(warnings=True, rules=siblings(RULE)) if f"[{RULE}]" in e]

    def assert_found(self, needle: str) -> None:
        found = self.rule_findings()
        self.assertTrue(any(needle in e for e in found), f"no {RULE} line mentions {needle!r}:\n" + "\n".join(found))

    def test_a_long_proof_block_is_reported(self):
        self.t.write(PLANT, LONG_PROOF)
        self.assert_found("planted_long: proof block of 11 code lines (max 10) in exec fn")

    def test_an_assert_by_with_a_body_is_reported(self):
        self.t.write(PLANT, ASSERT_BY)
        self.assert_found("planted_assert_by: `assert .. by { .. }` in exec fn")

    def test_a_wall_of_reveals_is_reported(self):
        self.t.write(PLANT, REVEALS)
        self.assert_found("planted_reveals: 3 reveal calls in exec fn (max 2)")

    def test_a_clean_exec_fn_passes(self):
        self.t.write(PLANT, CLEAN)
        self.assertEqual([e for e in self.rule_findings() if "planted_" in e], [])

    def test_it_is_advisory(self):
        # The rule reports and never fails: level warn, so a run with its findings still exits 0 for it.
        rule = tomllib.loads((WS / CONFIG).read_text())["ast"]["rules"][RULE]
        self.assertEqual(rule["level"], "warn")
        self.t.write(PLANT, LONG_PROOF + "\n" + ASSERT_BY.replace("verus! {\nproof fn planted_lemma(x: u64) {}\n",
                                                                   "verus! {\n"))
        out = self.t.vla_run(rules=(RULE,))
        lines = [ln for ln in out.stdout.splitlines() if f"[{RULE}]" in ln]
        self.assertTrue(lines and all(ln.startswith("warning[") for ln in lines), out.stdout)
        self.assertEqual(out.returncode, 0, out.stdout)

    def test_the_baseline_keeps_out_its_count_and_only_shrinks(self):
        # The baseline entry for a planted function keeps out exactly its count; one above what the function holds
        # is itself reported (lower it), so the list only shrinks as code is cleaned.
        text = (WS / CONFIG).read_text()
        entry = '  {{ file = "{f}", item = "planted_assert_by", count = {n} }},\n'
        self.t.judges = (PLANT,)  # the entry names this file, and nothing else is judged
        self.t.write(PLANT, ASSERT_BY)
        self.t.write(CONFIG, text.replace("allow = [\n", "allow = [\n" + entry.format(f=PLANT, n=1), 1))
        self.assertEqual([e for e in self.rule_findings() if "planted_" in e or PLANT in e], [])
        self.t.write(CONFIG, text.replace("allow = [\n", "allow = [\n" + entry.format(f=PLANT, n=2), 1))
        self.assert_found("allow entry `planted_assert_by` allows 2 finding(s), but the function holds 1")
