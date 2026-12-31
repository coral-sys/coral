"""Controls for bf16_store.py, plus the shipped tree itself.

- A guarded helper (the NaN test one line above the rounding) passes; the planted control, ds_silu_mul_bf16 with an
  inline store and no NaN test (`a[i] = (bf16)((r + 0x7fffu + ((r >> 16) & 1u)) >> 16);`), is refused.
- The NaN test counts only within 3 lines above; a test further away does not guard the store.
- Litmus and scripts directories are not read; .cu, .cuh and .hip files are.
- The coral tree has no unguarded store.
"""
# bar-reads: coral/std/kernels
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bf16_store as bs  # noqa: E402

GUARDED = '''__device__ bf16 f2bf(float x) {
    unsigned u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (bf16)0x7fffu;
    return (bf16)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
'''
OLD_SILU = '''        unsigned r = __float_as_uint(silu_mul(bf(g[i]), bf(u[i])));
        a[i] = (bf16)((r + 0x7fffu + ((r >> 16) & 1u)) >> 16);
'''


class Bf16Store(unittest.TestCase):
    def test_a_guarded_helper_passes(self):
        self.assertEqual(bs.unguarded(GUARDED), [])

    def test_the_old_silu_store_is_refused(self):
        self.assertEqual(bs.unguarded(OLD_SILU), [2])

    def test_a_far_nan_test_does_not_guard(self):
        far = 'if ((u & 0x7fffffffu) > 0x7f800000u) return 0;\n' + '\n' * 4 + 'u += 0x7fffu + ((u >> 16) & 1u);\n'
        self.assertEqual(bs.unguarded(far), [6])

    def test_litmus_and_scripts_are_not_read(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for rel in ('std/k/a.cu', 'std/k/litmus/b.cu', 'std/k/scripts/c.hip', 'std/k/d.hip', 'std/k/e.txt'):
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_text(OLD_SILU)
            got = [str(p.relative_to(root)) for p in bs.sources(root)]
            self.assertEqual(got, ['std/k/a.cu', 'std/k/d.hip'])
            self.assertEqual(bs.main([d]), 1)

    def test_the_coral_tree_has_no_unguarded_store(self):
        self.assertEqual(bs.main([]), 0)


if __name__ == '__main__':
    unittest.main()
