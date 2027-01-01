"""Attention over pages for two key heads, a divisor of its own and a window (Gemma 3): kernel and twin on the CPU, the kernel in Pallas's TPU interpret mode."""
import dataclasses
import functools
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from kernels.attention import kernel, pins, twin
from kernels.attention.cases import SICK, apart, furthest, limits, loud, step
from tests.share import workers
from tpubuild.targets import TARGETS, seen_as
from tests.test_attention import BLOCKS, CASES, SMALL, interpreted

HEADS = dict(H=4, G=2, D=128)
#: The window is no multiple of a block or of a page, and shorter than the longest requests, so that whole blocks lie behind it.
FORMS = {"window": dict(divisor=168, window=21), "whole text": dict(divisor=168)}
CORALS = dict(keys_before_values=True)
#: The pinned blocks and the pinned window, for four requests: three of one row and 29 rows of a prompt.
LONG = [(1, 1024 + 127), (1, 1024), (1, 900), (29, 1024 + 29 + 99)]


def read(args, **form):
    return interpreted(kernel.attend_paged_read, *args, **form)


def plain(args, **form):
    return jax.jit(functools.partial(twin.attend_paged_read, **form))(*args)


def of(name: str, dtype=jnp.bfloat16, **order):
    requests, shared = CASES[name]
    return step(requests, shared, dtype, seed=list(CASES).index(name), **HEADS, **SMALL, **order)


def against_the_twin(name: str, form: str) -> tuple[float, float, bool]:
    """How far kernel and twin are apart, in units of the limit: Coral's pool of bf16, and one of f32 in upstream's order. And whether Coral's pool gives the bits of upstream's."""
    form, far = FORMS[form], []
    for dtype, order in ((jnp.bfloat16, CORALS), (jnp.float32, {})):
        args = of(name, dtype, **order)
        got = read(args, **form, **order)
        far.append(furthest(got, plain(args, **form, **order), limits(*args, **BLOCKS, **form, **order), args[-1]))
        if order:
            live = int(args[-1][-1])
            other = read(of(name), **form)
            same = np.array_equal(*(np.asarray(x)[:live].view(np.uint16) for x in (got, other)))
    return *far, same


def kept_apart(name: str, form: str) -> tuple[int, int]:
    """In how many of the steps, two for each request filled with what `SICK` has, all other requests' rows keep every bit."""
    args, form = of(name, **CORALS), FORMS[form] | CORALS
    same = tried = 0
    for one in np.flatnonzero(np.diff(np.asarray(args[-1]))):
        for words in SICK.values():
            clean, dirty, others = apart(args, one, words)
            a, b = (np.asarray(read(x, **form)).view(np.uint16) for x in (clean, dirty))
            mine = slice(int(args[-1][one]), int(args[-1][one + 1]))
            tried += 1
            same += np.array_equal(a[others], b[others]) and not np.array_equal(a[mine], b[mine])
    return same, tried


def positions_of(s: pins.Size) -> tuple[str, str]:
    """The type of the numbers that a trace of the kernel for its chip compares positions in, and that of a processor."""
    trace = lambda: "i16" if "i16[" in str(jax.make_jaxpr(functools.partial(kernel.attend_paged_read, **s.told))(*s.shapes())) else "i32"
    with seen_as(TARGETS[f"{s.generation}-1"]):
        chip = trace()
    return chip, trace()


def edges(size: str) -> tuple[list[str], list[str]]:
    """(what was wrong, which planted windows were not seen) at the last position that a row does not see and at the first one that it does. "as on v6e": with positions in 16 bits, as upstream's
    kernel has them on that chip where a request's table has at most 32,767."""
    if size.endswith("as on v6e"):
        kernel.upstream.get_tpu_version = lambda: 6  # this process has no other test: `each` gives the size a new one
    if size.startswith("pinned"):
        window, blocks = 1024, next(s for s in pins.GEMMA if s.window and s.R == 32).blocks
        args = step(LONG, False, jnp.bfloat16, seed=1, **HEADS, C=128, R=32, Q=4, M=16, P=48, **CORALS)
    else:
        window, blocks = FORMS["window"]["window"], BLOCKS
        args = of("a full step", **CORALS)
    form = dict(divisor=168) | CORALS
    far = lambda args, w: furthest(read(args, **blocks, **form, window=w), plain(args, **form, window=window), limits(*args, **blocks, **form, window=window), args[-1])
    bits = lambda args, w: np.asarray(read(args, **blocks, **form, window=w)).view(np.uint16)
    outside, inside = loud(args, window), loud(args, window - 1)
    wrong = [f"no request is long enough, {back} back" for back, (_, rows) in ((window, outside), (window - 1, inside)) if len(rows) < 2]
    for name, a in (("as drawn", args), ("loud outside", outside[0]), ("loud inside", inside[0])):
        d = far(a, window)
        print(f"edges, {size} sizes, window {window}, {name}: {d:.2f} of the limit")
        wrong += [name] if d > 1 else []
    live = int(args[-1][-1])
    if not np.array_equal(bits(outside[0], window)[:live], bits(args, window)[:live]):
        wrong.append("a position outside the window changed a bit")
    unseen = []
    for w, a in ((window + 1, outside[0]), (window - 1, inside[0])):
        d = far(a, w)
        print(f"edges, {size} sizes, planted: a window of {w}: {d:.1f} times the limit")
        unseen += [str(w)] if d <= 1 else []
    return wrong, unseen


class TwoHeads(unittest.TestCase):
    def each(self, function, *kinds):
        with workers(8) as processes:
            yield from zip(kinds, processes.map(function, *zip(*kinds)), strict=True)

    def test_read(self):
        done, kinds = 0, [(name, form) for form in FORMS for name in CASES]
        for (name, form), (numbers, wide, same) in self.each(against_the_twin, *kinds):
            with self.subTest(name, form=form):
                print(f"read, two key heads, {form}, {name}: {numbers:.2e} of the limit, f32 {wide:.2e}, the bits of upstream's order: {same}")
                self.assertLessEqual(numbers, 1)
                self.assertLessEqual(wide, 1)
                self.assertTrue(same)
                done += 1
        print(f"read, two key heads: {done} of {len(kinds)}")
        self.assertEqual(done, len(kinds))

    def test_what_is_no_number_stays_in_its_request(self):
        kinds = [(name, form) for form in FORMS for name, (requests, _) in CASES.items() if requests]
        for (name, form), (same, tried) in self.each(kept_apart, *kinds):
            with self.subTest(name, form=form):
                print(f"apart, two key heads, {form}, {name}: {same} of {tried}")
                self.assertEqual(same, tried)
                self.assertGreater(tried, 0)

    def test_the_edges_of_the_window(self):
        for (size,), (wrong, unseen) in self.each(edges, ("small",), ("pinned",), ("pinned, as on v6e",)):
            with self.subTest(size):
                self.assertEqual((wrong, unseen), ([], []))

    def test_positions_in_16_bits_where_the_table_has_room(self):
        """Upstream's rule on v6e. The window's table has 4,096 positions, so the largest sum there, of a position and the window, is below 4,096 + 2,048 + 1,024. The whole text's has 131,072, which 16 bits do not hold."""
        for s in pins.GEMMA:
            with self.subTest(s.name):
                self.assertEqual(positions_of(s), ("i16" if s.window else "i32", "i32"))

    def test_planted_faults(self):
        for name, form in FORMS.items():
            q, pool, pages, lens, starts = args = of("running among prompts", **CORALS)
            right, limit = plain(args, **form, **CORALS), limits(*args, **BLOCKS, **form, **CORALS)
            far = lambda args, **other: furthest(read(args, **form | CORALS | other), right, limit, starts)
            self.assertLessEqual(far(args), 1)
            faults = {
                "a page of another request": far((q, pool, pages.at[1, 0].set(pages[3, 1]).at[1, 1].set(pages[3, 2]), lens, starts)),
                "the two key heads exchanged": far((q, pool[:, :, :, ::-1], pages, lens, starts)),
                "keys taken for values": far((q, pool[:, :, ::-1], pages, lens, starts)),
                "Coral's pool read in upstream's order": far(args, keys_before_values=False),
                "divisor 128": far(args, divisor=128),
            }
            for fault, d in faults.items():
                with self.subTest(fault, form=name):
                    print(f"fault, two key heads, {name}, {fault}: {d:.2e}")
                    self.assertGreater(d, 1)

    def test_a_pool_that_cannot_be_paired_is_refused(self):
        for heads, dtype in ((dict(H=8, G=4, D=128), jnp.bfloat16), (dict(H=2, G=2, D=256), jnp.bfloat16), (HEADS, jnp.float32)):
            with self.subTest(**heads, dtype=dtype.__name__):
                requests, shared = CASES["a prompt alone"]
                args = step(requests, shared, dtype, **heads, **SMALL)
                q, pool, *tables = args
                new = jnp.zeros((q.shape[0], heads["G"], heads["D"]), dtype)
                for function, given in ((kernel.attend_paged_read, args), (kernel.attend_paged, (q, new, new, pool, *tables))):
                    with self.assertRaisesRegex(ValueError, "beside its value for two key heads"):
                        function(*given, **BLOCKS, **CORALS)

    def test_the_two_orders_have_other_constants(self):
        """With two key heads both orders have one shape, so a caller tells them apart by the constant alone."""
        found = pins.kernels()
        asked = {k.name: k for k in found if any(a.shape[2:4] == (2, 2) for a in k.arguments)}
        wanted = {f"attend_paged_read_{s.name}": s for s in pins.GEMMA} | {f"attend_paged_{s.name}": s for s in pins.GEMMA_STORES} | {f"attend_runs_read_{s.name}": s for s in pins.GEMMA_PICTURES}
        self.assertEqual(asked.keys(), wanted.keys())
        self.assertEqual((len(pins.GEMMA), len(pins.GEMMA_STORES), len(pins.GEMMA_PICTURES)), (18, 8, 4))
        for name, s in wanted.items():
            k = asked[name]
            memory = kernel.CALL_MEMORY if k.role != "attend_paged" or s.window else 17 << 20
            self.assertEqual((k.generation, k.function.keywords["vector_memory"]), ("v6e", memory))
            self.assertEqual({n: (c.numerator, c.denominator) for n, c in k.constants.items()},
                             {"score_scale_squared": (1, 168), "window": (s.window, 1), "keys_before_values": (1, 1)})
            self.assertEqual(k.function.keywords.get("pictures"), pins.PICTURE if k.role == "attend_runs_read" else None)
            self.assertEqual({n: v for n, v in k.function.keywords.items() if n not in s.blocks and n != "pictures"}, {n: v for n, v in dataclasses.asdict(s).items() if n in s.told and n not in s.blocks and v})
        self.assertTrue(all(set(k.constants) == {"score_scale_squared"} for k in found if k.role.startswith("attend") and k.name not in asked))


if __name__ == "__main__":
    unittest.main()
