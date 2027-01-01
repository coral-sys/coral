"""Attention over pages of latents that are dealt to the chips: all chips' parts on the CPU, in Pallas's TPU interpret mode, by the cases that a chip gets (`kernels/latent_part/on_chip.py`)."""
import dataclasses
import unittest

import jax.numpy as jnp
import numpy as np

from kernels.latent.on_chip import Tally
from kernels.latent_part import kernel, on_chip, pins
from tests.share import workers
from tests.test_latent import CASES, FAULTS, interpreted

SMALL = pins.Part("v6e", H=2, N=32, E=16, L=128, V=32, C=16, R=40, Q=8, M=8, P=80, gain=pins.GAIN, running=(1, 2), prompts=(8, 2), chips=4)
SIZES = {
    "narrow": SMALL,
    "DeepSeek's widths, 8 chips": dataclasses.replace(SMALL, H=16, N=128, E=64, L=512, V=128, chips=8, prompts=(4, 1)),
    "large pages": dataclasses.replace(SMALL, C=32, M=4, running=(1, 1), prompts=(8, 1)),
}
LOADS = {name: (requests, shared, None) for name, (requests, shared) in CASES.items()} | {
    "a full step, dealt in turn": (*CASES["a full step"], on_chip.in_turn),
    "running among prompts, all on one chip": (*CASES["running among prompts"], on_chip.on_one_chip),
}
#: what each size is asked: loads by name, and the planted faults by None
ASKED = {
    "narrow": [*LOADS, None],
    "DeepSeek's widths, 8 chips": ["a full step, dealt in turn", None],
    "large pages": ["requests without a row", "a full step, dealt in turn", None],
}


#: the steps that name no more requests than they have rows, with pages of 256 and lists of 512 as they are played, at narrow widths: rows -> requests
PLAYED = {
    32: [(1, 700 + i) for i in range(6)] + [(0, 300), (0, 0)] + [(1, 1200)] * 4 + [(12, 1500), (0, 128), (3, 260)],
    64: [(1, 100 + 60 * i) for i in range(20)] + [(24, 3000), (0, 40), (20, 512)],
    128: [(1, 300 + 70 * i) for i in range(20)] + [(40, 1024), (28, 3000), (0, 7), (40, 40)],
    1024: [(1, 300 + 70 * i) for i in range(20)] + [(500, 3000), (0, 40), (300, 1024), (204, 700)],
}


def played(rows: int, requests: int) -> tuple[int, int]:
    """One load at the tables of a played size: the lists, requests and blocks are the pinned ones."""
    tally, real = Tally(), next(s for s in pins.SIZES if (s.R, s.Q) == (rows, requests))
    size = dataclasses.replace(real, H=2, N=32, E=16, L=128, V=32, P=256, chips=4)
    s, given = on_chip.check_load(size, "as it is played", PLAYED[rows], False, rows, tally, interpreted, 1, on_chip.Dealt, on_chip.in_turn(size))
    on_chip.check_parts(size, "as it is played", s, given, tally)
    return tally.right, tally.cases


def checked(size: str, load: str | None) -> tuple[int, int]:
    tally, size = Tally(), SIZES[size]
    if load is None:
        # as many pages a request whatever a page holds: what one page and so one chip has shows no fault of the putting together
        requests = [(rows, length * size.C // 16) for rows, length in FAULTS]
        on_chip.check_faults(size, "planted", requests, 0, tally, interpreted, on_chip.Dealt)
        on_chip.check_dealing(size, "planted", requests, 0, tally, interpreted)
        on_chip.check_empty_parts(size, "planted", requests, 0, tally, interpreted)
        on_chip.check_minus_infinity(size, "planted", requests, 0, tally, interpreted)
    else:
        requests, shared, deal = LOADS[load]
        s, given = on_chip.check_load(size, load, requests, shared, list(LOADS).index(load), tally, interpreted, 1, on_chip.Dealt, deal(size) if deal else None)
        on_chip.check_parts(size, load, s, given, tally)
    return tally.right, tally.cases


class Tables(unittest.TestCase):
    def test_a_chips_own_list(self):
        """Request 0 has 3 pages and a begun one, on chips 1, 0, 1, 1 of two with 10 each; request 1 has none that is begun."""
        pages, lens = jnp.array([[12, 3, 10, 19, 11], [1, 2, 3, 4, 5]], jnp.int32), jnp.array([50, 0], jnp.int32)
        words, before, mine = kernel.own_pages(pages, lens, jnp.int32(1), 10, 16)
        self.assertEqual([(int(w) >> 16, int(w) & 0xFFFF) for w in words[0, :3]], [(0, 2), (2, 0), (3, 9)])
        self.assertTrue(np.all(np.asarray(words)[0, 3:] >= kernel.ELSEWHERE) and np.all(np.asarray(words)[1] >= kernel.ELSEWHERE))
        self.assertEqual(before[0].tolist(), [0, 1, 1, 2, 3])
        # the last 4 rows: positions 46, 47 on the page that begins at 32, then 48, 49 on the last; a fifth row is past the live ones
        seen = kernel.seen_here(5, before, mine, lens, jnp.array([0, 4, 4], jnp.int32), 16)
        self.assertEqual(seen.tolist(), [31, 32, 33, 34, 0])
        on_the_other = kernel.seen_here(5, *kernel.own_pages(pages, lens, jnp.int32(0), 10, 16)[1:], lens, jnp.array([0, 4, 4], jnp.int32), 16)
        self.assertEqual(on_the_other.tolist(), [16, 16, 16, 16, 0])


class Kernel(unittest.TestCase):
    def test_the_steps_with_as_many_requests_as_rows(self):
        self.assertEqual([(s.R, s.Q) for s in pins.SIZES], [(32, 32), (64, 64), (128, 128), (256, 256), (512, 256), (2048, 256), (1024, 256), (512, 32), (1024, 32), (2048, 32)])
        kinds = [(s.R, s.Q) for s in pins.SIZES if s.R in PLAYED]
        with workers(5) as processes:
            for (rows, requests), (right, cases) in zip(kinds, processes.map(played, *zip(*kinds)), strict=True):
                with self.subTest(rows=rows, requests=requests):
                    self.assertEqual(right, cases)
                    self.assertEqual(cases, 15)

    def test_all_cases_and_planted_faults(self):
        kinds = [(size, load) for size, loads in ASKED.items() for load in loads]
        with workers(8) as processes:
            for (size, load), (right, cases) in zip(kinds, processes.map(checked, *zip(*kinds)), strict=True):
                with self.subTest(size, load=load or "planted faults"):
                    self.assertEqual(right, cases)
                    self.assertGreaterEqual(cases, 20 if load is None else 6)


if __name__ == "__main__":
    unittest.main()
