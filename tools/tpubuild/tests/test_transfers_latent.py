"""The steps in which `attend_latent_part` is followed (`kernels/latent_part/steps.py`): that their tables give the turns that they name, on what the order of the transfers hangs, and that a wait left out is refused by its clause."""
import pathlib
import types
import unittest
from unittest import mock

from kernels.latent_part import kernel, pins
from kernels.latent_part.largest import turns
from kernels.latent_part.steps import operands, request, tables
from tests.test_transfers_grounds import one_more_round
from tpubuild import transfers
from tpubuild.transfers import Race, follow, recorder

SMALL = next(s for s in pins.SIZES if (s.R, s.Q) == (32, 32))


class Steps(unittest.TestCase):
    def test_the_tables_give_the_turns_that_they_name(self):
        asked = 0
        for s in pins.SIZES:
            for first, second, requests in tables(s):
                with self.subTest(s.name, running=first, prompts=second):
                    self.assertEqual(turns(s, requests), (first, second))
                    asked += 1
        print(f"transfers, attend_latent_part: {asked} tables of {len(pins.SIZES)} sizes give the turns that they name")
        self.assertGreater(asked, 20 * len(pins.SIZES))

    def test_on_what_the_order_hangs(self):
        """On each block's turns and on the pages that a turn loads, and on no other number of a table."""
        load = SMALL.running[1]
        of = lambda *blocks: operands(SMALL, [request(SMALL, t, 1, load, last, other) for t, last, other in blocks])
        with recorder(SMALL.call(), SMALL.generation) as run:
            order = lambda *blocks: transfers.of_each_buffer(run(of(*blocks))[0])
            self.assertEqual(order((2, 1, False), (1, 0, False)), order((2, 2, False), (1, 1, True)))  # a page just begun or full, and a page of another chip before it
            self.assertNotEqual(order((2, 1, False), (1, 0, False)), order((2, 3, False), (1, 0, False)))  # a second page in the last turn
            self.assertNotEqual(order((2, 1, False), (1, 0, False)), order((1, 1, False), (2, 0, False)))  # the turns the other way about
            # blocks of one turn: two more of them are one more round over the two slots, for each buffer
            for short in (3, 4):
                few, many = (order(*[(1, 1, False)] * n) for n in (short, short + 2))
                self.assertEqual(few.keys(), many.keys())
                for buffer in few:
                    with self.subTest(blocks=short, buffer=buffer):
                        self.assertTrue(one_more_round(few[buffer], many[buffer]))

    def test_a_wait_left_out(self):
        source = pathlib.Path(kernel.__file__).read_text()
        for line, why in {
            "        answers(b - 2, wait=True)\n": "d. the body writes a slot whose store",
            "        cells(b, turn, wait=True)\n": "d. the body reads a slot whose load",
            "            queries(b, wait=True)\n": "d. the body reads a slot whose load",
            "        answers(b, wait=True)\n": "c. a transfer that nobody waited for",
        }.items():
            with self.subTest(line.strip()):
                self.assertEqual(source.count(line), 1)
                changed = types.ModuleType("latent_part_with_a_wait_too_few")
                exec(compile(source.replace(line, line[: len(line) - len(line.lstrip())] + "pass\n"), changed.__name__, "exec"), changed.__dict__)
                with mock.patch.object(pins, "kernel", changed), self.assertRaisesRegex(Race, why) as told:
                    follow(SMALL.name, SMALL.call(), pins.steps(SMALL), SMALL.generation)
                print(f"planted, {line.strip()} left out: {told.exception}")


if __name__ == "__main__":
    unittest.main()
