"""Attention over pages: kernel and twin on the CPU, the kernel in Pallas's TPU interpret mode."""
import functools
import itertools
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from jax._src.pallas.mosaic.interpret.interpret_pallas_call import InterpretParams, force_tpu_interpret_mode, reset_tpu_interpret_mode_state

from kernels.attention import kernel, twin
from kernels.attention.cases import SICK, apart, furthest, limits, step
from tests.share import workers
from tpubuild.pallas_views import views

#: the heads of a chip that has one of keys and values: of Llama 3.1 and of Qwen 3.6
LLAMA, QWEN = dict(H=4, G=1, D=128), dict(H=2, G=1, D=256)
#: a call of Qwen 3.6 with the whole attention on each chip: one of two key heads and the queries that read it
WHOLE = dict(H=8, G=1, D=256)
SMALL = dict(C=16, R=40, Q=8, M=4, P=40)
BLOCKS = dict(running=(1, 64, 1, 64), prompts=(8, 32, 4, 16))

#: rows and positions of each request, and whether they share their first page
CASES = {
    "one row, one request": ([(1, 1)], False),
    "running requests alone": ([(1, 40), (1, 16), (1, 17), (1, 64)], False),
    "a prompt alone": ([(37, 37)], False),
    "running before prompts": ([(1, 9), (1, 50), (13, 60), (8, 8), (17, 20)], False),
    "running among prompts": ([(9, 9), (1, 33), (1, 5), (11, 64), (1, 32)], False),
    "a request without a row": ([(1, 20), (0, 30), (1, 7), (0, 0), (12, 25), (0, 16), (5, 5)], False),
    "a full step": ([(1, 2), (6, 6), (1, 64), (8, 40), (4, 4), (16, 48), (3, 35), (1, 1)], False),
    "shared pages": ([(1, 40), (1, 33), (7, 30), (12, 64)], True),
    "no request": ([], False),
}


@functools.cache
def _compiled(function, words):
    return jax.jit(functools.partial(function, **dict(words)))


def interpreted(function, *args, **words):
    """What `function` gives in Pallas's interpret mode. `words` are its named arguments, by default the block sizes of the small steps."""
    reset_tpu_interpret_mode_state()
    with views(), force_tpu_interpret_mode(InterpretParams()):
        return jax.block_until_ready(_compiled(function, tuple(sorted((BLOCKS | words).items())))(*args))


def distances(dtype: str, heads: dict) -> dict[str, float]:
    """How far kernel and twin are apart, case by case, in units of the limit."""
    dtype, sizes, far = getattr(jnp, dtype), heads | SMALL, {}
    for seed, (name, (requests, shared)) in enumerate(CASES.items()):
        args = step(requests, shared, dtype, **sizes, seed=seed)
        far[name] = furthest(interpreted(kernel.attend_paged_read, *args), jax.jit(twin.attend_paged_read)(*args), limits(*args, **BLOCKS), args[-1])
    return far


def integer_pool(name: str) -> tuple[bool, bool]:
    """Whether the kernel gives the same bits from a `ui16` pool as from a `bf16` one, and whether it still does after one bit of a key."""
    requests, shared = CASES[name]
    q, pool, *tables = step(requests, shared, jnp.bfloat16, H=4, G=1, D=128, **SMALL)
    pages, _, starts = tables
    live = int(starts[-1])
    call = lambda pool: np.asarray(interpreted(kernel.attend_paged_read, q, pool, *tables))[:live].view(np.uint16)
    want = call(jax.lax.bitcast_convert_type(pool, jnp.bfloat16))
    sign = pool.at[pages[0, 0], 0, 0, 0, 0].set(pool[pages[0, 0], 0, 0, 0, 0] ^ 0x8000)
    return np.array_equal(call(pool), want), np.array_equal(call(sign), want)


def kept_apart(name: str, heads: dict) -> tuple[int, int]:
    """In how many of the steps, two for each request filled with what `SICK` has, all other requests' rows keep every bit."""
    requests, shared = CASES[name]
    args = step(requests, shared, jnp.bfloat16, **heads, **SMALL)
    same = tried = 0
    for one, words in itertools.product((r for r, (rows, _) in enumerate(requests) if rows), SICK.values()):
        clean, dirty, others = apart(args, one, words)
        a, b = (np.asarray(interpreted(kernel.attend_paged_read, *x)).view(np.uint16) for x in (clean, dirty))
        mine = np.arange(len(others)) < int(args[-1][-1])
        gone = not others.all() and not np.array_equal(a[mine & ~others], b[mine & ~others])
        tried += 1
        same += np.array_equal(a[others], b[others]) and gone
    return same, tried


class Twin(unittest.TestCase):
    def test_a_later_value_that_is_no_number(self):
        """What the kernel does today, not what the contract asks: weight 0 times NaN is NaN, so the last row's value reaches the earlier
        rows of its own prompt that are in the same block of queries. A key does not: its score is replaced."""
        requests, shared = CASES["a full step"]
        q, pool, pages, lens, starts = step(requests, shared, jnp.bfloat16, H=4, G=1, D=128, **SMALL)
        one, block, C = 5, BLOCKS["prompts"][0], SMALL["C"]
        first, last, at = int(starts[one]), int(starts[one + 1]), int(lens[one]) - 1
        call = lambda pool: np.asarray(interpreted(kernel.attend_paged_read, q, pool, pages, lens, starts)).view(np.uint16)
        base = call(pool)
        for which, reached in ((0, [last - 1]), (1, list(range(first + (last - 1 - first) // block * block, last)))):
            for word in (0x7FC0, 0x7F80):
                with self.subTest("value" if which else "key", word=hex(word)):
                    got = call(pool.at[pages[one, at // C], at % C, 0, which].set(word))
                    self.assertEqual([t for t in range(int(starts[-1])) if not np.array_equal(got[t], base[t])], reached)

    def test_what_is_no_number_stays_in_its_request(self):
        kinds = [(n, heads) for heads in (LLAMA, QWEN, WHOLE) for n, (requests, _) in CASES.items() if requests]
        with workers(8) as processes:
            for (name, heads), (same, tried) in zip(kinds, processes.map(kept_apart, *zip(*kinds)), strict=True):
                with self.subTest(name, **heads):
                    print(f"apart {heads} {name}: {same} of {tried}")
                    self.assertEqual(same, tried)
                    self.assertGreater(tried, 0)

    def test_an_integer_pool_gives_the_same_bits(self):
        names = ("a full step", "running among prompts", "shared pages", "running requests alone")
        with workers(len(names)) as processes:
            for name, (same, after_a_bit) in zip(names, processes.map(integer_pool, names), strict=True):
                with self.subTest(name):
                    self.assertTrue(same)
                    self.assertFalse(after_a_bit)

    def test_read(self):
        # The interpreter runs one kernel at a time in a process, so each kind of step gets a process.
        kinds = [(dtype.__name__, heads) for dtype in (jnp.bfloat16, jnp.float32) for heads in (LLAMA, QWEN, WHOLE, dict(H=8, G=2, D=128))]
        with workers(len(kinds)) as processes:
            found = list(zip(kinds, processes.map(distances, *zip(*kinds)), strict=True))
        self.assertEqual(sum(len(far) for _, far in found), len(kinds) * len(CASES))
        for (dtype, heads), far in found:
            for name, distance in far.items():
                with self.subTest(name, dtype=dtype, **heads):
                    print(f"read {dtype} {heads} {name}: {distance:.2e}")
                    self.assertLessEqual(distance, 1)

    def test_planted_faults(self):
        for heads in (LLAMA, QWEN, WHOLE):
            requests, _ = CASES["running among prompts"]
            q, pool, pages, lens, starts = step(requests, False, jnp.bfloat16, **heads, **SMALL)
            right = jax.jit(twin.attend_paged_read)(q, pool, pages, lens, starts)
            limit = limits(q, pool, pages, lens, starts, **BLOCKS)
            self.assertLessEqual(furthest(interpreted(kernel.attend_paged_read, q, pool, pages, lens, starts), right, limit, starts), 1)
            faults = {
                "a page of another request": (q, pool, pages.at[1, 0].set(pages[3, 1]), lens, starts),
                "a length too short by one": (q, pool, pages, lens.at[3].add(-1), starts),
                "a row given to the next request": (q, pool, pages, lens, starts.at[1].add(-1)),
                "queries scaled by 1.5": (q * 1.5, pool, pages, lens, starts),
            }
            for name, args in faults.items():
                with self.subTest(name, **heads):
                    far = furthest(interpreted(kernel.attend_paged_read, *args), right, limit, starts)
                    print(f"fault, {heads} {name}: {far:.2e}")
                    self.assertGreater(far, 1)


if __name__ == "__main__":
    unittest.main()
