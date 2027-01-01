"""Attention that stores: kernel and twin on the CPU, the answers and every bit of the pool."""
import itertools
import re
import unittest

import jax
import numpy as np

from kernels.attention import kernel, pins, twin
from kernels.attention.cases import SICK, apart_storing, furthest, limits, one_page, storing
from tests.share import workers
from tests.test_attention import BLOCKS, CASES, SMALL, interpreted
from tests.test_attention_texts import pools_made
from tpubuild import calls
from tpubuild.compiler import compile_text
from tpubuild.lower import text_of
from tpubuild.targets import TARGETS


def stored(name: str) -> tuple[float, bool, bool]:
    """How far the storing kernel's answers are from the twin's, whether the whole pool is the twin's bit for bit, and whether it still is
    when the kernel is told a length of the first request that is wrong by one."""
    requests, shared = CASES[name]
    args = storing(requests, shared, H=4, G=1, D=128, **SMALL)
    (ours, pool), (theirs, wanted) = interpreted(kernel.attend_paged, *args), jax.jit(twin.attend_paged)(*args)
    q, k, v, held, pages, lens, starts = args
    true_lens = lens
    if requests:
        lens = lens.at[0].add(1 if lens[0] < SMALL["C"] * SMALL["M"] and lens[0] % SMALL["C"] else -1)
    _, planted = interpreted(kernel.attend_paged, q, k, v, held, pages, lens, starts)
    return furthest(ours, theirs, limits(q, wanted, pages, true_lens, starts, **BLOCKS), starts), np.array_equal(pool, wanted), np.array_equal(planted, wanted)


def stored_apart(name: str) -> tuple[int, int]:
    """In how many of the steps with a sick request all other rows keep every bit and the whole pool is what the twin stores."""
    requests, shared = CASES[name]
    args = storing(requests, shared, H=4, G=1, D=128, **SMALL)
    same = tried = 0
    for one, words in itertools.product((r for r, (rows, _) in enumerate(requests) if rows), SICK.values()):
        clean, dirty, others = apart_storing(args, one, words)
        (a, _), (b, pool) = (interpreted(kernel.attend_paged, *x) for x in (clean, dirty))
        a, b = (np.asarray(x).view(np.uint16)[others] for x in (a, b))
        tried += 1
        same += np.array_equal(a, b) and np.array_equal(pool, jax.jit(twin.attend_paged)(*dirty)[1])
    return same, tried


class Store(unittest.TestCase):
    def test_store_behind_the_common_part_of_a_shared_page(self):
        for writer_first in (True, False):
            with self.subTest(writer_first=writer_first):
                q, k, v, pool, *tables = args = one_page(writer_first, H=4, G=1, D=128, **SMALL)
                (ours, kept), (theirs, wanted) = interpreted(kernel.attend_paged, *args), jax.jit(twin.attend_paged)(*args)
                self.assertEqual(int((np.asarray(kept) != np.asarray(pool)).any(axis=(2, 3, 4)).sum()), 4)
                self.assertTrue(np.array_equal(kept, wanted))
                self.assertLessEqual(furthest(ours, theirs, limits(q, wanted, *tables, **BLOCKS), tables[2]), 1)

    def test_store_with_a_sick_request(self):
        names = [n for n, (requests, _) in CASES.items() if requests]
        with workers(4) as processes:
            for name, (same, tried) in zip(names, processes.map(stored_apart, names), strict=True):
                with self.subTest(name):
                    print(f"store apart {name}: {same} of {tried}")
                    self.assertEqual(same, tried)
                    self.assertGreater(tried, 0)

    def test_store(self):
        with workers(4) as processes:
            for name, (far, same, planted) in zip(CASES, processes.map(stored, CASES), strict=True):
                with self.subTest(name):
                    print(f"store {name}: {far:.2e}")
                    self.assertLessEqual(far, 1)
                    self.assertTrue(same)
                    self.assertEqual(planted, not CASES[name][0], "a length wrong by one stores elsewhere")

    def test_store_then_read_bit_for_bit(self):
        """The answers are the reading kernel's over the pool that holds the new rows, and rows without a request leave the pool as it is."""
        done = 0
        for seed, (name, (requests, shared)) in enumerate(CASES.items()):
            if shared:  # there a request writes the page that others read: the kernel gives other answers by its contract
                continue
            with self.subTest(name):
                q, k, v, pool, *tables = storing(requests, shared, H=4, G=1, D=128, **SMALL, seed=seed)
                live = int(tables[2][-1])
                after = twin.attend_paged(q, k, v, pool, *tables)[1]
                (ours, kept), read = interpreted(kernel.attend_paged, q, k, v, pool, *tables), interpreted(kernel.attend_paged_read, q, after, *tables)
                word = lambda x: np.asarray(x).view(np.uint16)[:live]
                self.assertTrue(np.array_equal(word(ours), word(read)))
                self.assertTrue(np.array_equal(kept, after))
                done += 1
        print(f"store then read: {done} of {len(CASES) - 1} steps bit for bit")
        self.assertEqual(done, len(CASES) - 1)

    def test_the_pinned_texts_store_in_place(self):
        pinned, done = calls.pinned(), 0
        for k in (k for k in pins.kernels() if k.role == "attend_paged"):
            with self.subTest(k.name):
                text = text_of(k)
                self.assertEqual(text, pinned[k.name])
                takes, gives = re.search(r"func\.func private @[\w]+\((.*?)\) -> \((.*?)\) \{", text).groups()
                takes, gives = (re.findall(r"tensor<[^>]*>", x) for x in (takes, gives))
                self.assertEqual((takes[3], len(takes)), (gives[1], 7))
                for given in (True, False):  # planted: the pool is not given away, so there has to be a second one
                    word = lambda i: " {tf.aliasing_output = 1 : i32}" if i == 3 and given else ""
                    made = compile_text(
                        "module @step attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {\n"
                        f"func.func public @main({', '.join(f'%a{i}: {t}{word(i)}' for i, t in enumerate(takes))}) -> ({', '.join(gives)}) {{\n"
                        f"  %r:2 = func.call @{k.name}({', '.join(f'%a{i}' for i in range(7))}) : ({', '.join(takes)}) -> ({', '.join(gives)})\n"
                        f"  return %r#0, %r#1 : {', '.join(gives)}\n}}\n{text}}}\n", TARGETS[f"{k.generation}-1"])
                    pool = k.arguments[3].shape
                    print(f"{k.name}: the pool given {given}, temp {made.temporary}, makes a pool by {pools_made(made.hlo, pool)}")
                    self.assertEqual(bool(pools_made(made.hlo, pool)), not given)
                    if given:
                        self.assertLess(made.temporary, 2 * int(np.prod(pool)) // 4)
                done += 1
        self.assertEqual((done, len(pins.STORES), len(pins.GEMMA_STORES)), (11, 3, 8))


if __name__ == "__main__":
    unittest.main()
