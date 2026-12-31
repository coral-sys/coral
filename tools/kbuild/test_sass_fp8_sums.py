"""Controls for sass_fp8_sums.py: a sum of FP8 products leaves the multiplier behind each 128 terms.

- Four multiply-adds a block, the first at 0, pass, unrolled or not, and so does a kernel without FP8 products, or with 16-bit ones alone.
- Planted: the experts' first product with its sum carried over the whole depth, its beginning by a flag of the run, is refused by its name; so is a
  block of five, and one wrong kernel beside a right one of the same object.
"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sass_fp8_sums as fs  # noqa: E402

OP = '        /*1960*/                   QGMMA.64x128x32.F32.E4M3.E4M3 R24, gdesc[UR8], {} ;   /* 0x0000000008187df0 */\n'
BLOCK = OP.format('RZ, !UPT') + 2 * OP.format('R24') + OP.format('R24, gsb0')
CARRIED = OP.format('R24, UP3') + 2 * OP.format('R24') + OP.format('R24, gsb0')


def kernel(name: str, body: str) -> str:
    return f'\t\tFunction : {name}\n\t.headerflags\t@"EF_CUDA_SM90"\n        /*0000*/  LDC R1, c[0x0][0x28] ;\n{body}'


class Fp8Sums(unittest.TestCase):
    def test_blocks_of_128_pass(self):
        for blocks in (1, 4, 16):
            sass = kernel('coral_experts_up', blocks * BLOCK)
            self.assertEqual(fs.counts(sass), {'coral_experts_up': (blocks, 3 * blocks)})
            self.assertEqual(fs.problems(sass), [])

    def test_planted_sum_carried_past_a_block_is_refused_by_its_name(self):
        said = fs.problems(kernel('coral_experts_up', CARRIED) + kernel('coral_experts_down', 2 * BLOCK))
        self.assertEqual(len(said), 1)
        self.assertTrue(said[0].startswith('coral_experts_up: 4 FP8 multiply-adds go on for 0 that begin at 0'), said)

    def test_a_block_of_160_is_refused(self):
        self.assertEqual(len(fs.problems(kernel('k', BLOCK + OP.format('R24')))), 1)

    def test_a_kernel_without_fp8_products_is_not_asked(self):
        other = OP.format('R24').replace('E4M3.E4M3', 'BF16.BF16')
        self.assertEqual(fs.counts(kernel('k', 9 * other)), {})
        self.assertEqual(fs.problems(kernel('k', 9 * other)), [])

    def test_the_command_says_each_kernel_and_ends_by_the_worst(self):
        with tempfile.TemporaryDirectory() as d:
            for name, body in (('right', BLOCK), ('wrong', CARRIED)):
                (Path(d) / f'{name}.sass').write_text(kernel(name, body))
            self.assertEqual(fs.main(['--sass', f'{d}/right.sass']), 0)
            self.assertEqual(fs.main(['--sass', f'{d}/right.sass', f'{d}/wrong.sass']), 1)
            self.assertEqual(fs.main(['--sass', f'{d}/none.sass']), 1)
            self.assertEqual(fs.main([]), 2)


if __name__ == '__main__':
    unittest.main()
