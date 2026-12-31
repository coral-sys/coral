"""Lint controls: class DeclaredAnswers (run by tools/test_lint.py; shared harness in lint_harness.py).

Rule declared-answers (verus-lint quarantined_syntax): no target that a server can name defines what its declarations answered."""

from __future__ import annotations

from lint_harness import Base, crate_path, siblings

RULE = "declared-answers"
SIGNATURE = " answered(name: Seq<char>, row: u64, args: Seq<i64>, x: DeclaredKernel) -> bool"
UNDEFINED = f"    uninterp spec fn{SIGNATURE};\n"
# Each way to give it a definition. The bare one too: Verus asks no `open` or `closed` of a function in an impl of a trait.
DEFINED = ("open spec fn", "closed spec fn", "open(crate) spec fn", "spec fn", "closed spec(checked) fn", "#[verifier::opaque]\n    spec fn", "#[verifier::spec]\n    fn")


class DeclaredAnswers(Base):
    def lines(self) -> list[str]:
        return [e for e in self.t.vla(rules=siblings(RULE)) if f"[{RULE}]" in e]

    def test_the_landed_tree_passes(self):
        self.assertEqual(self.lines(), [])

    def test_a_served_target_that_defines_its_answers_is_refused(self):
        for crate in ("coral-kernel-h100-declarations", "coral-kernel-mi210-declarations"):
            file = crate_path(crate, "src/lib.rs")
            for form in DEFINED:
                with self.subTest(file=file, form=form):
                    self.t.reset()
                    self.t.edit(file, UNDEFINED, f"    {form}{SIGNATURE} {{\n        true\n    }}\n")
                    lines = self.lines()
                    self.assertTrue(any(file in e for e in lines), "\n".join(lines))
