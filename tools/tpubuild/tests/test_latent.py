"""Attention over pages of latents: kernel, operator and twin on the CPU, the kernel in Pallas's TPU interpret mode, by the cases that a chip gets (`kernels/latent/on_chip.py`)."""
import dataclasses
import unittest

import jax
from jax._src.pallas.mosaic.interpret.interpret_pallas_call import InterpretParams, force_tpu_interpret_mode, reset_tpu_interpret_mode_state

from kernels.latent import on_chip, pins
from tests.share import workers
from tpubuild.pallas_views import views

SMALL = pins.Size("v6e", H=2, N=32, E=16, L=128, V=32, C=16, R=40, Q=8, M=4, P=40, gain=pins.GAIN, running=(1, 2), prompts=(8, 2))
SIZES = {
    "narrow": SMALL,
    "DeepSeek's widths": dataclasses.replace(SMALL, N=128, E=64, L=512, V=128),
    "four heads, one page at once": dataclasses.replace(SMALL, H=4, running=(1, 1), prompts=(4, 1)),
}

#: rows and positions of each request, and whether they share their first page of 16 positions
CASES = {
    "one row, one request": ([(1, 1)], False),
    "running requests alone, to a page's end and middle": ([(1, 40), (1, 16), (1, 17), (1, 64)], False),
    "a prompt alone": ([(37, 37)], False),
    "running before prompts": ([(1, 9), (1, 50), (13, 60), (8, 8), (17, 20)], False),
    "running among prompts": ([(9, 9), (1, 33), (1, 5), (11, 64), (1, 32)], False),
    "requests without a row": ([(1, 20), (0, 30), (1, 7), (0, 0), (12, 25), (0, 16), (5, 5)], False),
    "a full step": ([(1, 2), (6, 6), (1, 64), (8, 40), (4, 4), (16, 48), (3, 35), (1, 1)], False),
    "a shared page": ([(1, 40), (1, 33), (7, 30), (12, 64)], True),
    "a shared page, of which the first request has one position": ([(1, 1), (1, 33), (7, 30), (12, 64), (1, 16)], True),
}
FAULTS = [(1, 20), (0, 30), (1, 7), (12, 25), (6, 47), (0, 16), (5, 5)]


def interpreted(call):
    program = jax.jit(call)

    def run(*args):
        reset_tpu_interpret_mode_state()
        with views(), force_tpu_interpret_mode(InterpretParams()):
            return jax.block_until_ready(program(*args))

    return run


def checked(size: str, case: str | None) -> tuple[int, int]:
    """How many are right, of how many: one of `CASES`, or without a name the planted faults."""
    tally = on_chip.Tally()
    if case is None:
        on_chip.check_faults(SIZES[size], "planted", FAULTS, 0, tally, interpreted)
    else:
        requests, shared = CASES[case]
        on_chip.check_load(SIZES[size], case, requests, shared, list(CASES).index(case), tally, interpreted, repeats=1)
    return tally.right, tally.cases


class Kernel(unittest.TestCase):
    def test_all_cases_and_planted_faults(self):
        kinds = [(size, case) for size in SIZES for case in (*CASES, None)]
        with workers(6) as processes:
            for (size, case), (right, cases) in zip(kinds, processes.map(checked, *zip(*kinds)), strict=True):
                with self.subTest(size, case=case or "planted faults"):
                    self.assertEqual(right, cases)
                    self.assertGreaterEqual(cases, 6 if case is None else 3)

    def test_a_step_with_garbage_that_a_request_holds_is_refused(self):
        size, held = SMALL, on_chip.step(*CASES["a shared page"], **SMALL.sizes)
        on_chip.limits(held, **size.meaning)
        cells = held.cells.copy()
        cells[held.index(held.pages[1, 0]), 3, 5] = 0x7FC0
        with self.assertRaisesRegex(ValueError, "no limit can be given"):
            on_chip.limits(dataclasses.replace(held, cells=cells), **size.meaning)

    def test_no_request(self):
        size = SMALL
        s = on_chip.step([], False, **size.sizes)
        interpreted(size.call())(*s.arguments())


if __name__ == "__main__":
    unittest.main()
