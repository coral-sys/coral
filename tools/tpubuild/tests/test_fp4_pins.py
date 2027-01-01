"""The experts' pinned kernel: its border against the kernel that the chips judged, by Pallas's interpreter."""
import unittest
from unittest import mock

import jax.numpy as jnp
import numpy as np

from kernels.fp4 import chosen, pins
from kernels.packed import products

ROWS, EXPERTS = 32, pins.EXPERTS


def weights(rng, experts):
    shapes = [a.shape for a in pins.shapes(ROWS, experts)[6:]]
    codes = lambda s: np.resize(rng.integers(0, 256, 1 << 20), s).astype(np.uint8)
    scales = lambda s: rng.integers(118, 130, s).astype(np.uint8)
    out = [codes(shapes[0]), scales(shapes[1]), codes(shapes[2]), scales(shapes[3])]
    for a in out[::2]:  # no two experts alike
        a ^= (np.arange(experts) * 37 % 251).astype(np.uint8).reshape(-1, *[1] * (a.ndim - 1))
    return out


class Border(unittest.TestCase):
    def test_a_tile_names_an_expert_of_the_arrays(self):
        """64 experts in the arrays, the second 32 asked for: the bits of the kernel over those 32 alone. A row that is nobody's stands in no tile."""
        rng = np.random.default_rng(11)
        both = weights(rng, 2 * EXPERTS)
        x = jnp.asarray(rng.standard_normal((ROWS, 4096), np.float32), jnp.bfloat16)
        ids = np.stack([rng.permutation(256)[: pins.TOP] for _ in range(ROWS)]).astype(np.int32)
        ids[:, 0] = rng.integers(0, EXPERTS, ROWS)
        ids[-3:] = -1
        shares = jnp.asarray(rng.random((ROWS, pins.TOP), np.float32))
        want = np.asarray(chosen.experts(x, jnp.asarray(ids), shares, *[jnp.asarray(a[EXPERTS:]) for a in both], parts=pins.PARTS, interpret=True))
        (order, expert, begin, size), share = chosen.tiles_of(jnp.asarray(ids), shares, 0, EXPERTS, chosen.TILE)
        self.assertEqual(expert.shape, (pins.tiles(ROWS),))
        told, rounded = chosen.call, products.rounded(x, least=33)
        with mock.patch.object(chosen, "call", lambda *a, **k: told(*a, interpret=True, **k)):
            of = lambda moved: np.asarray(pins.tiled(rounded, order, moved, begin, size, share, *map(jnp.asarray, both)))
            got, other = of(expert + EXPERTS), of(expert)
        self.assertTrue(np.array_equal(got, want))
        self.assertGreater(np.abs(want[:-3]).max(), 0)
        self.assertEqual(np.abs(want[-3:]).max(), 0)
        self.assertFalse(np.array_equal(other, want), "the first 32 experts give the same: nothing is shown")


if __name__ == "__main__":
    unittest.main()
