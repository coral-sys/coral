"""Controls for sass_fastmath.py: the fast-math signature in SASS against the manifest's compiler flags.

- A precise build (no .FTZ on f32 add/mul/fma) under a precise manifest passes; the same SASS under a manifest whose
  compiler line names --use_fast_math is refused, and the reverse (planted: a fast-math listing under a precise
  manifest) is refused.
- A listing with fewer than MIN_OPS f32 instructions is "too few to judge", never refused.
- Modifiers are matched as whole names (FTZ among .RN, .SAT ...), and immediate forms (FADD32I) count.
"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sass_fastmath as sf  # noqa: E402

PRECISE = 'provenance compiler nvcc 13.1.80 -x cu -cubin -arch=sm_90 -O3\n'
FAST = 'provenance compiler nvcc 13.1.80 -x cu -cubin -arch=sm_90a -O3 --use_fast_math\n'


def listing(n: int, ftz: bool) -> str:
    mod = '.FTZ' if ftz else ''
    ops = ['FADD', 'FMUL', 'FFMA', 'FADD32I']
    return '\n'.join(f'        /*{i:04x}*/   {ops[i % 4]}{mod} R{i}, R1, R2 ;' for i in range(n)) + '\n'


class FastMath(unittest.TestCase):
    def test_counts_whole_modifiers_and_immediate_forms(self):
        self.assertEqual(sf.ftz_counts('FADD.FTZ.RN R1, R2, R3 ;\nFMUL.SAT R1 ;\nFADD32I.FTZ R4 ;\nFFMA R5 ;\n'), (4, 2))

    def test_compiler_line_sets_the_expectation(self):
        self.assertFalse(sf.expected_fast(PRECISE))
        self.assertTrue(sf.expected_fast(FAST))
        self.assertTrue(sf.expected_fast('provenance compiler nvcc 13.1.80 -O3 -ftz=true\n'))

    def run_pair(self, sass: str, manifest: str) -> int:
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 'o.sass').write_text(sass)
            (Path(d) / 'm.manifest').write_text(manifest)
            return sf.main(['--sass', f'{d}/o.sass={d}/m.manifest'])

    def test_matching_builds_pass(self):
        self.assertEqual(self.run_pair(listing(40, False), PRECISE), 0)
        self.assertEqual(self.run_pair(listing(40, True), FAST), 0)

    def test_planted_fast_math_listing_under_a_precise_manifest_is_refused(self):
        self.assertEqual(self.run_pair(listing(40, True), PRECISE), 1)

    def test_precise_listing_under_a_fast_manifest_is_refused(self):
        self.assertEqual(self.run_pair(listing(40, False), FAST), 1)

    def test_a_minority_of_approximate_intrinsics_is_precise(self):
        self.assertEqual(sf.verdict(False, 89, 48), 'ok')
        self.assertEqual(sf.verdict(False, 100, 90), 'refused')

    def test_too_few_ops_is_never_refused(self):
        self.assertEqual(sf.verdict(False, sf.MIN_OPS - 1, sf.MIN_OPS - 1), 'too few to judge')
        self.assertEqual(self.run_pair(listing(sf.MIN_OPS - 1, True), PRECISE), 0)


if __name__ == '__main__':
    unittest.main()
