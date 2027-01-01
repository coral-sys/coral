"""The rule of `tpubuild/transfers.py`: its clauses, red by name with a wait too few. `test_transfers_grounds.py` has the grounds on which the steps that are followed stand for all, and `test_transfers_of_*.py` follow the pinned kernels."""
import dataclasses
import functools
import pathlib
import types
import unittest
from unittest import mock

import jax
import numpy as np

from kernels.attention import kernel as attention, pins as attention_pins
from kernels.small import pins as small_pins
from tpubuild import transfers
from tpubuild.lower import Transfer, _followed, files_of
from tpubuild.transfers import Event, Race, follow, judge

of = lambda role: [k for k in attention_pins.kernels() if k.role == role]


class Rule(unittest.TestCase):
    def test_each_clause(self):
        load, store = (lambda slot, size=8: Event("load", 0, (slot, slot + 1), slot, size)), (lambda slot, size=8: Event("store", 0, (slot, slot + 1), 10 + slot, size))
        wait, touch = (lambda semaphore, size=8: Event("wait", None, None, semaphore, size)), (lambda kind, slot: Event(kind, 0, (slot, slot + 1), None, 0))
        right = [load(0), wait(0), touch("read", 0), touch("write", 0), store(0), load(1), wait(10), load(0), wait(1), wait(0)]
        scratch = [Event("load", 1, (0, 1), 5, 8), wait(5), Event("write", 1, (0, 1), None, 0), Event("load", 1, (0, 1), 5, 8), wait(5)]  # a buffer that is never stored: the body may write what it likes
        self.assertEqual(dict(judge(right)), {"load": 3, "wait": 4, "read": 1, "write": 1, "store": 1})
        judge(right + scratch)
        wrong = {
            "^e. a load over": [touch("write", 0), load(0), wait(0), store(0), wait(10)],  # every wait is there, and what is stored is what was loaded
            "^e. what the body wrote was never stored": [touch("write", 0), store(0), wait(10), touch("write", 0)],
            "^a. a load": [store(0), load(0)], "^b. a store": [load(0), store(0)], "^c. a transfer": [store(0)], "^d. the body reads": [load(0), touch("read", 0)],
            "^d. the body writes a slot whose load": [load(0), touch("write", 0)], "^d. the body writes a slot whose store": [store(0), touch("write", 0)],
            "^a wait for more": [load(0), wait(0, 9)],
            "^a. a load into": [store(0, 0), load(0, 0)],  # a transfer of no bytes counts
            "^a. a load into a slot": [store(0), store(0), wait(10), load(0)],  # half of what was started is waited for: which half is not known
        }
        for why, events in wrong.items():
            with self.subTest(why), self.assertRaisesRegex(Race, why):
                judge(events)

    def test_which_slots_a_view_touches(self):
        """By brute force: the slots of all numbers that JAX's own view of an array of slot numbers gives."""
        from jax._src.state import indexing, types
        from tpubuild.pallas_views import _seen

        ds, done = indexing.ds, 0
        at = lambda shape, *indices: indexing.NDIndexer.from_indices_shape(indices, shape)
        cast, form = (lambda dtype: types.BitcastTransform(np.dtype(dtype))), types.ReshapeTransform
        shape = (3, 4, 6, 8)
        for views in (
            [], [at(shape, 1)], [at(shape, ds(1, 2))], [at(shape, 2, ds(1, 2)), at((2, 6, 8), 1, ds(2, 3))], [cast(np.uint32), at((3, 4, 3, 8), 1, 2), form((3, 8)), at((3, 8), ds(1, 2))],
            [at(shape, 2), cast(np.uint32), form((12, 8)), at((12, 8), ds(3, 4))], [form((72, 8)), at((72, 8), ds(20, 9))], [form((72, 8)), at((72, 8), ds(3, 4, 6))], [at(shape, 0, 3), cast(np.uint32), at((3, 8), 2)],
        ):
            with self.subTest(views):
                views = jax.tree.map(int, views)
                slots = np.broadcast_to(np.arange(3, dtype=np.uint16)[:, None, None, None], shape).copy()
                seen = functools.reduce(_seen, views, slots)
                touched = np.unique(np.asarray(seen).view(np.uint16))
                self.assertEqual(transfers._slots(views, shape, np.uint16), (touched.min(), touched.max() + 1))
                done += 1
        self.assertEqual(done, 9)

    def test_a_step_that_shows_nothing_is_a_fault(self):
        kernel = of("attend_paged_read")[0]
        with self.assertRaisesRegex(RuntimeError, "no step was followed"):
            follow("nothing", kernel.function, [], kernel.generation)


class Planted(unittest.TestCase):
    def test_a_kernel_that_gives_no_steps(self):
        kernel = of("attend_paged_read")[0]
        with self.assertRaisesRegex(Transfer, "gives no steps in which its transfers can be followed"):
            _followed(dataclasses.replace(kernel, steps=None))
        with self.assertRaisesRegex(Transfer, "gives no steps in which its transfers can be followed"):
            files_of([dataclasses.replace(kernel, steps=None)])  # each making of the pinned texts asks it
        _followed(small_pins.kernels()[0])  # it has no transfer

    def without(self, kernel, line, why):
        """`kernel` with this one line of upstream's attention left out is refused, by name."""
        source = pathlib.Path(attention.upstream.__file__).read_text()
        self.assertEqual(source.count("\n" + line), 1)
        changed = types.ModuleType("attention_with_a_wait_too_few")
        exec(compile(source.replace("\n" + line, "\n" + line[: len(line) - len(line.lstrip())] + "pass\n"), changed.__name__, "exec"), changed.__dict__)
        with mock.patch.object(attention, "upstream", changed), self.assertRaisesRegex(Race, why) as told:
            follow(kernel.name, kernel.function, kernel.steps(), kernel.generation)
        print(f"planted, {line.strip()} left out: {told.exception}")

    def test_one_wait_taken_out_of_the_attention(self):
        kernel = next(k for k, s in zip(of("attend_paged_read"), attention_pins.SIZES) if s.generation == "v6e" and s.R == 512)
        for line, why in {
            "                    wait_fetch_bq(seq_idx, bq_idx, bq_sem_idx)\n": "d. the body reads a slot whose load",
            "            wait_send_bo(bo_sem_idx)\n": "d. the body writes a slot whose store",
            "            wait_send_bo(bo_sem_idx=i)\n": "c. a transfer that nobody waited for",
        }.items():
            with self.subTest(line.strip()):
                self.without(kernel, line, why)

    def test_one_wait_taken_out_of_the_attention_that_stores(self):
        """A block of the pool goes back with the step's rows in it: the next block waits for that before it is loaded into the same slot."""
        self.without(of("attend_paged")[0], "            wait_update_kv_cache(bkv_sem_idx)\n", "a. a load into a slot whose store was not waited for")


if __name__ == "__main__":
    unittest.main()
