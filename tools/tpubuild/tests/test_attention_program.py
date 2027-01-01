"""A step that stores first and then calls the pinned attention, in one program: compiled for the chip, and run on the CPU with the twin's text in the kernel's place."""
import dataclasses
import unittest

import numpy as np

from kernels.attention import pins, twin
from kernels.attention.cases import SICK
from kernels.attention.stored_first import bits, compiled, program, run, sick, step, wanted
from tests.test_attention import CASES, SMALL
from tpubuild import calls
from tpubuild.compiler import compile_text
from tpubuild.lower import Kernel, text_of
from tpubuild.targets import TARGETS


class Program(unittest.TestCase):
    def test_the_pinned_text_copies_no_pool(self):
        """`compile_text` refuses a program that copies the pool that it is given to keep."""
        sizes, done = [s for s in pins.SIZES if s.P >= 2048], 0
        for size in sizes:
            with self.subTest(size.name):
                name = f"attend_paged_read_{size.name}"
                text = program(size, name, calls.pinned()[name])
                self.assertEqual(calls.check(text, calls.pinned()), [name])
                made = compile_text(text, TARGETS[f"{size.generation}-1"])
                pool = 2 * size.P * size.C * 2 * size.D
                print(f"stored first, {size.name}: pool {pool} bytes, temp {made.temporary}")
                self.assertLess(made.temporary, pool // 16)
                done += 1
        print(f"stored first, compiled: {done} of {len(sizes)}")
        self.assertEqual(done, 15)

    def test_the_step_around_the_call(self):
        """The operations around the call, the script's own checks, and that the old pool shows: with the twin as the function that is called."""
        size = dataclasses.replace(pins.SIZES[0], **SMALL)
        text = text_of(Kernel("twin", "twin", "v5e", twin.attend_paged_read, size.shapes(), {}))
        now, before = (compiled(program(size, "twin", text, old_pool)) for old_pool in (False, True))
        sizes = dict(H=size.H, G=size.G, D=size.D, **SMALL)
        cases, done = {n: c for n, c in CASES.items() if c[0]}, 0
        for name, (requests, shared) in cases.items():
            with self.subTest(name):
                args = step(requests, shared, **sizes)
                live = int(args[-1][-1])
                (want, pool), (out, kept, _) = wanted(args), run(now, args)
                self.assertTrue(np.array_equal(bits(out)[:live], bits(want)[:live]))
                self.assertTrue(np.array_equal(kept, np.asarray(pool)))
                self.assertFalse(np.array_equal(bits(run(before, args)[0])[:live], bits(want)[:live]))
                one = next(r for r, (rows, _) in enumerate(requests) if rows)
                clean, dirty, others = sick(args, one, SICK["the largest alone"])
                self.assertTrue(np.array_equal(bits(run(now, clean)[0])[others], bits(run(now, dirty)[0])[others]))
                done += 1
        print(f"stored first, run with the twin: {done} of {len(cases)}")
        self.assertEqual(done, len(cases))
        self.assertGreater(done, 0)


if __name__ == "__main__":
    unittest.main()
