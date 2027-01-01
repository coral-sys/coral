"""What a page table may name, and a sick row beside healthy ones (`kernels/latent_part/names.py`): the kernel in Pallas's TPU interpret mode at narrow widths with the tables of each pinned size, and at the published widths; the twin in its place at each pinned size."""
import dataclasses
import functools
import time
import unittest

import jax

from kernels.latent.on_chip import Tally, short
from kernels.latent_part import names, pins, twin
from tests.share import workers
from tests.test_latent import interpreted
from tests.test_latent_part import SIZES

NARROW = dict(H=2, N=32, E=16, L=128, V=32, P=256, chips=4)  # in the blocks that are pinned
ASKED = {
    "small tables": (SIZES["narrow"], True),
    "DeepSeek's widths, small tables": (SIZES["DeepSeek's widths, 8 chips"], True),
    **{f"narrow, the tables of {s.R} rows and {s.Q} requests": (dataclasses.replace(s, **NARROW), True) for s in pins.SIZES},
    # a pool of 32 pages a chip: the pinned one takes 7 GB. The twin gets the tables cut to what a step names, so lists for 32 requests are to it the same step again
    **{f"{s.R} rows, the twin": (dataclasses.replace(s, P=256), False) for s in pins.SIZES if s.Q == min(s.R, 256)},
}


def checked(name: str) -> tuple[int, int]:
    (size, kernel), start = ASKED[name], time.perf_counter()
    by_text = jax.jit(functools.partial(twin.attend_latent_part, **size.meaning))
    plain = lambda _: lambda q, weight, pool, pages, lens, starts, chip: by_text(q, weight, pool, *short(pages, lens, starts, size.C), chip)
    for seed in range(20):
        tally = Tally()
        try:
            names.check(size, tally, interpreted if kernel else plain, seed=seed)
            break
        except ValueError as e:  # `exact` refuses the draw, whatever the kernel gives: its scores may move too far for a limit
            if "no limit can be given" not in str(e):
                raise
            print(f"{name}: draw {seed} has no limits: {e}", flush=True)
    print(f"draw {seed}, TOOK {time.perf_counter() - start:.0f} s: {name}", flush=True)
    return tally.right, tally.cases


class Names(unittest.TestCase):
    def test_the_five_cases_and_their_planted_faults(self):
        longest = sorted(ASKED, key=lambda name: -ASKED[name][0].R)
        with workers(7) as processes:
            for name, (right, cases) in zip(longest, processes.map(checked, longest), strict=True):
                with self.subTest(name):
                    self.assertEqual((right, cases), (16, 16))


if __name__ == "__main__":
    unittest.main()
