"""Lint controls: class NumberFormats (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import Base, crate_path, module_of, trust_assumption

HOME, ROWS = "number-format-home", "number-format-assumptions"
NUMERIC = module_of("coral-format-tensor", "NumberFormat::Float {")
ROW = trust_assumption("number-formats")
# A third float format, half precision, as the two of main are written.
HALF = """
verus! {
pub struct PlantedHalf;

impl CodecSpec for PlantedHalf {
TAG    open spec fn format(w: Seq<nat>) -> NumberFormat {
        NumberFormat::Float { bits: 16, largest: RealData { num: 65504, den: 1, exp2: 0 } }
    }
}
}
"""
TAG = "    /// Trust assumption `number-formats`.\n"
FAR = "\n" * 30  # past the tag of the format above it


class NumberFormats(Base):
    """number-format-home and number-format-assumptions: a float format is in the file, and of a type, its trust assumption names."""

    def findings(self, rule: str) -> list[str]:
        return [e for e in self.t.vla(rules=(rule,)) if f"[{rule}]" in e]

    def test_a_format_in_another_file_is_refused(self):  # negative control
        self.t.write(crate_path("coral-format-tensor", "src/half.rs"), HALF.replace("TAG", TAG))
        errs = self.findings(HOME)
        self.assertEqual(len(errs), 1, errs)
        self.assertIn(crate_path("coral-format-tensor", "src/half.rs"), errs[0])
        self.assertIn("outside the files trust assumption number-formats names", errs[0])

    def test_a_third_float_with_no_row_is_refused(self):  # negative control
        self.t.append(NUMERIC, FAR + HALF.replace("TAG", ""))
        errs = self.findings(ROWS)
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("without a `Trust assumption", errs[0])

    def test_a_third_float_its_row_does_not_list_is_refused(self):  # negative control: a tag alone names no format
        self.t.append(NUMERIC, FAR + HALF.replace("TAG", TAG))
        errs = self.findings(ROWS)
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("`PlantedHalf::format`", errs[0])

    def test_a_third_layout_is_refused(self):  # negative control: a format that hides its Float behind another's
        self.t.append(NUMERIC, FAR + "\nverus! {\npub open spec fn planted_layout() -> FieldLayout {\n    FieldLayout "
                      "{ exp_bits: 5, man_bits: 10, bias: 15, special: Special::Ieee }\n}\n}\n")
        errs = self.findings(ROWS)
        self.assertTrue(errs and all("without a `Trust assumption" in e for e in errs), errs)

    def test_a_third_float_its_row_lists_passes(self):
        self.t.append(NUMERIC, FAR + HALF.replace("TAG", TAG))
        row = (self.t.root / ROW).read_text()
        self.t.write(ROW, row.replace("`F32` (", "`PlantedHalf` (`format`), `F32` ("))
        self.assertEqual(self.findings(ROWS), [])
