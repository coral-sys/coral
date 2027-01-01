"""The grounds of `tpubuild/transfers.py` on which the steps that are followed stand for all: a table changes only how many bytes move, and with as many blocks more as a buffer has slots the order is one round longer. `test_transfers.py` has the rule itself and its plants."""
import contextlib
import itertools
import pathlib
import types
import unittest
from unittest import mock

from kernels.attention import kernel as attention, pins as attention_pins, steps as attention_steps
from tpubuild import transfers
from tpubuild.lower import Kernel
from tpubuild.transfers import Race, follow, judge, recorder

of = lambda role: [k for k in attention_pins.kernels() if k.role == role]


@contextlib.contextmanager
def orders(kernel: Kernel, call=-1):
    """Gives what happens to each buffer in one of the kernel's two passes, that of prompts, or 0 for that of running requests, by the step's operands."""
    with recorder(kernel.function, kernel.generation) as run:
        yield lambda operands: transfers.of_each_buffer(run(operands)[call])


def one_more_round(short, long) -> bool:
    """Whether `long` is `short` with one piece put in that stands just before the place too: one more round of the loop."""
    more = len(long) - len(short)
    same = next((i for i, (a, b) in enumerate(zip(short, long)) if a != b), len(short))
    return more > 0 and short[same:] == long[same + more :] and any(long[at - more : at] == long[at : at + more] for at in range(more, same + 1))


class Grounds(unittest.TestCase):
    """Why a few steps stand for all."""

    def test_the_tables_change_only_the_bytes(self):
        kernel, size = next((k, s) for k, s in zip(of("attend_paged_read"), attention_pins.SIZES) if s.generation == "v6e" and s.R == 512)
        with orders(kernel, 0) as order:
            one, other = (order(attention_steps.operands(size, [(1, tokens) for tokens in case])) for case in ((1, 1, 1, 1), (100, 4096, 9, 300)))
        self.assertTrue(one)
        self.assertEqual(one, other)

    def rounds(self, kind, kernel, call, step, most=8, one_round=False, pieces=False):
        """With as many blocks more as a buffer has slots, its order is one round longer and else the same. `pieces`: transfers of one block that stand behind one another, alike in all but their bytes, count as one."""
        with orders(kernel, call) as order:
            found = {blocks: order(step(blocks)) for blocks in (most, most - 2, most - 3)}
        if pieces:
            found = {blocks: {buffer: [event for event, _ in itertools.groupby(events)] for buffer, events in of_all.items()} for blocks, of_all in found.items()}
        long = found[most]
        if one_round:  # one request has one block of rows and one answer whatever its tokens: only the buffer of the tokens goes round
            long = {buffer: events for buffer, events in long.items() if len({event[2] for event in events if event[0] in ("load", "store")}) > 1}
        for buffer, events in long.items():
            slots = len({event[2] for event in events if event[0] in ("load", "store")})
            with self.subTest(kind, buffer=buffer, slots=slots):
                self.assertIn(slots, (2, 3))
                self.assertTrue(one_more_round(found[most - slots][buffer], events))
        print(f"rounds, {kind}: {len(long)} buffers, {most} blocks against fewer by their slots")
        self.assertGreater(len(long), 0)

    def test_as_many_blocks_more_as_slots_are_one_round_more(self):
        kernel, size = next((k, s) for k, s in zip(of("attend_paged_read"), attention_pins.SIZES) if s.generation == "v6e" and s.R == 2048)
        self.rounds("running requests of the attention", kernel, 0, lambda n: attention_steps.operands(size, [(1, 100)] * n))
        self.rounds("a running request's tokens in the attention", kernel, 0, lambda b: attention_steps.operands(size, [(1, b * size.running[1])]), one_round=True)
        self.rounds("a prompt's rows in the attention", kernel, -1, lambda b: attention_steps.operands(size, [(b * size.prompts[0], b * size.prompts[0])]))

    def test_the_rounds_of_the_pass_of_pictures(self):
        """The third pass of the attention that reads steps with pictures: pictures one after another, and the tokens of one."""
        kernel, size = next((k, s) for k, s in zip(of("attend_runs_read"), attention_pins.GEMMA_PICTURES) if s.R == 1024 and not s.window)
        alone, tokens = lambda before: (before, [(attention_steps.PICTURE, 16)]), attention_pins.PICTURE[1]
        self.rounds("pictures of one block", kernel, -1, lambda n: attention_steps.with_pictures(size, [alone(50)] * n))
        self.rounds("a picture's tokens", kernel, -1, lambda b: attention_steps.with_pictures(size, [alone(b * tokens - 16)]), one_round=True)


class Stores(unittest.TestCase):
    """The attention that also stores the step's keys and values. Its buffer for blocks of tokens is loaded from the pool and from the step's own rows, and stored to the pool."""

    def setUp(self):
        self.kernel, self.size = next((k, s) for k, s in zip(of("attend_paged"), attention_pins.STORES) if s.R == 2048)

    def test_the_pool_is_stored_and_the_body_writes_no_such_block(self):
        """How many stores of blocks of tokens are followed, and that clause e has nothing to say of them: it asks after what the body wrote, and the body only reads there. That each new row is loaded and stored, and where, is seen
        by the pool's bits in `test_attention_store.py`, not by the rule."""
        stores = steps = 0
        with recorder(self.kernel.function, self.kernel.generation) as run:
            for what, operands in self.kernel.steps():
                with self.subTest(what):
                    here = 0
                    for events in run(operands):
                        judge(events)
                        both = {e.buffer for e in events if e.kind == "load"} & {e.buffer for e in events if e.kind == "store"}
                        here += sum(e.kind == "store" and e.buffer in both and e.size > 0 for e in events)
                        self.assertEqual([e for e in events if e.kind == "write" and e.buffer in both], [])
                    self.assertGreater(here, 0)  # every step has new rows, so every step stores
                    stores, steps = stores + here, steps + 1
        print(f"stores of the step's keys and values: {stores} followed in {steps} steps; clause e: no write of the body in that buffer, so nothing to say")

    def test_the_rounds(self):
        rounds, of_step = (lambda kind, call, requests, **named: Grounds.rounds(self, kind, self.kernel, call, lambda n: attention_steps.operands(self.size, requests(n), stores=True), **named)), self.size
        rounds("running requests of the attention that stores", 0, lambda n: [(1, 100)] * n)
        rounds("a running request's tokens in the attention that stores", 0, lambda b: [(1, b * of_step.running[1])], one_round=True)
        rounds("prompts of one block in the attention that stores", -1, lambda n: [(2, 50)] * n)
        rounds("a prompt's rows in the attention that stores", -1, lambda b: [(b * of_step.prompts[0], b * of_step.prompts[0])], pieces=True)  # its new rows are stored page by page

    def test_a_block_is_stored_page_by_page(self):
        """Why the rounds take the pieces of one block as one: a prompt of six and one of eight pages differ in two stores more, which stand beside the others, on the same slot and semaphore. The rule judges each of them alike."""
        with orders(self.kernel) as order:
            six, eight = (order(attention_steps.operands(self.size, [(n * self.size.C, n * self.size.C)], stores=True)) for n in (6, 8))
        buffer = next(b for b, events in eight.items() if {"load", "store"} <= {e[0] for e in events})
        stores = [[i for i, e in enumerate(events[buffer]) if e[0] == "store"] for events in (six, eight)]
        self.assertEqual([len(s) for s in stores], [6, 8])
        for s, events in zip(stores, (six[buffer], eight[buffer])):
            self.assertEqual(s, list(range(s[0], s[0] + len(s))))
            self.assertEqual(len({events[i] for i in s}), 1)

    def test_the_order_hangs_on_where_the_new_rows_lie(self):
        """Here a table changes more than bytes: a block is stored if new rows lie in it. So the steps lay them in every way that `steps.storing` names."""
        block = self.size.prompts[1]
        with orders(self.kernel) as order:
            last, both = (order(attention_steps.operands(self.size, [(2, tokens)], stores=True)) for tokens in (2 * block, block + 1))
        self.assertNotEqual(last, both)

    def test_waits_for_the_store_left_out(self):
        source = pathlib.Path(attention.upstream.__file__).read_text()
        for line, why in {"            wait_update_kv_cache(bkv_sem_idx)\n": "a. a load into a slot whose store was not waited for", "            wait_update_kv_cache(bkv_sem_idx=i)\n": "c. a transfer that nobody waited for"}.items():
            with self.subTest(line.strip()):
                self.assertEqual(source.count(line), 1)
                changed = types.ModuleType("attention_with_a_wait_too_few")
                exec(compile(source.replace(line, line[: len(line) - len(line.lstrip())] + "pass\n"), changed.__name__, "exec"), changed.__dict__)
                with mock.patch.object(attention, "upstream", changed), self.assertRaisesRegex(Race, why) as told:
                    follow(self.kernel.name, self.kernel.function, self.kernel.steps(), self.kernel.generation)
                print(f"planted, {line.strip()} left out: {told.exception}")


if __name__ == "__main__":
    unittest.main()
