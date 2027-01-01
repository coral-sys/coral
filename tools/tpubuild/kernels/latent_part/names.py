"""What a page table may name, and a sick row beside healthy ones of its request: `JAX_PLATFORMS=tpu env/run.sh -m kernels.latent_part.names`, one chip that plays all, one step a size. The last line is the verdict; exit 0 if all is right.

The proof's premise about the pinned kernel (`kernel_hands`) allows five things that no load of `on_chip.py` has:
- page 0 stands within a request;
- requests have a common beginning of several pages on several chips, and one names these pages in another order among its own;
- one page stands at two places of one list;
- behind a request's length its list names pages of others;
- one row of a prompt has a query that is no number, and the rows beside it are healthy.
All are in one step, whose answer and parts are held against the operator in 64 bits. The planted faults are changed operands, so that the pinned file itself is asked."""
import argparse
import dataclasses
import itertools
import sys
import time
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from jax._src import tpu_custom_call

from kernels.latent.cases import SICK, Step, _promised, bits, furthest, numbers, same
from kernels.latent.on_chip import Tally
from kernels.latent_part import pins
from kernels.latent_part.on_chip import Dealt, Played, check_parts, in_turn
from tpubuild.lower import BODY_VERSION

#: a case -> the requests that show it
SHOWN = {
    "page 0 within a request": [0],
    "a beginning of four pages on four chips, that two requests share": [1, 2],
    "the same pages in another order among a request's own": [3],
    "one page at two places of a list": [4],
    "pages of others named behind the length": [5],
}
SICK_ONE = 6


def drawn(size, seed: int = 0) -> tuple[Step, list[int]]:
    """The step, and the four pages that three requests share."""
    draw, waste = np.random.default_rng((seed, 5)), np.random.default_rng((seed, 6))
    C, width = size.C, size.L + -(-size.E // 128) * 128
    new = iter(in_turn(size))
    take = lambda n: list(itertools.islice(new, n))
    many, common = (size.R - 3) // 4, take(4)
    a, b, x, y, z = *take(2), *take(3)
    requests = [
        (1, 2 * C + C // 2 + 1, [a, 0, b]),
        (1, 4 * C + C // 3, [*common, *take(1)]),
        (many, 5 * C + 5, [*common, *take(2)]),
        (1, 4 * C + C // 2, [common[2], common[0], *take(1), common[3], common[1]]),
        (many, 4 * C + C // 2, [x, y, x, z, y]),
        (min(many, C + 3), C + 3, take(2)),
        (many, 3 * C + 7, take(4)),
    ]
    pages, lens, starts = np.zeros((size.Q, size.M), np.int32), np.zeros(size.Q, np.int32), np.zeros(size.Q + 1, np.int32)
    for r, (rows, length, own) in enumerate(requests):
        pages[r, : len(own)], lens[r], starts[r + 1] = own, length, starts[r] + rows
    starts[len(requests) + 1 :] = starts[len(requests)]
    pages[5, 2:] = np.resize([common[0], y, 0, common[3], x, pages[6, 0]], size.M - 2)
    named = np.unique(np.concatenate([own for _, _, own in requests])).astype(np.int32)
    garbage = lambda *shape: waste.integers(0, 1 << 16, shape, np.uint16)
    q = garbage(size.R, size.H, size.N + size.E)
    q[: starts[-1]] = bits(2 * draw.standard_normal((int(starts[-1]), size.H, size.N + size.E), np.float32))
    weight = bits(draw.standard_normal((size.H * (size.N + size.V), size.L), np.float32) * size.L**-0.5)
    s = Step(q, weight, named, garbage(len(named), C, width), garbage(16, C, width), size.P, pages, lens, starts)
    held = _promised(s, range(len(requests)))
    s.cells[held, : size.L + size.E] = bits(draw.standard_normal((int(held.sum()), size.L + size.E), np.float32))
    return s, common


def check(size, tally: Tally, compiled, subject=Dealt, seed: int = 0):
    s, common = drawn(size, seed)
    kernel, what = subject.program(size, compiled), f"{size.R} rows, {size.Q} requests"
    want, limit = Dealt.limits(s, size.meaning)
    got, live = kernel(*s.arguments()), np.arange(s.starts[-1])
    check_parts(size, f"{what} | all five", s, got, tally)
    far = lambda given, requests: furthest(Dealt.answer(given), want, limit, s, requests)
    everyone = range(len(SHOWN) + 1)
    for case, requests in SHOWN.items():
        off = far(got, requests)
        tally(off <= 1, f"{what} | {case}: {off:.3f} of the limit")

    nobody = size.P  # a page of the chip behind the last one
    first = s.pages.copy()
    first[2:4][np.isin(first[2:4], common)] = nobody
    once = s.pages.copy()
    once[4, [2, 4]] = nobody
    behind = s.pages.copy()
    behind[5, 0] = behind[5, 2]  # the first page is full: of the last one 3 positions count, too few to be sure of
    for fault, table, reached in (
        ("page 0 is taken for nobody's", np.where(s.pages == 0, nobody, s.pages), [0]),
        ("a page counts for the first request that names it", first, [2, 3]),
        ("a page counts once in a list", once, [4]),
        ("the page behind the length stands in the first one's place", behind, [5]),
    ):
        wrong = kernel(*dataclasses.replace(s, pages=table).arguments())
        off, spared = [far(wrong, [r]) for r in reached], far(wrong, [r for r in everyone if r not in reached])
        tally(min(off) > 1 >= spared, f"{what} | planted, {fault}: {len(off)} requests wrong by {min(off):.1f} to {max(off):.1f} limits, others {spared:.3f}")

    none = s.pages.copy()
    none[5, 2:] = 0
    tally(same(got, kernel(*dataclasses.replace(s, pages=none).arguments()), live), f"{what} | the same bits whether pages of others or page 0 stand behind the length")

    row = int(s.starts[SICK_ONE] + s.starts[SICK_ONE + 1]) // 2
    others = np.setdiff1d(live, [row])
    for name, words in SICK.items():
        q = s.q.copy()
        q[row] = np.resize(np.array(words, np.uint16), q[row].shape)
        felt = kernel(*dataclasses.replace(s, q=q).arguments())
        tally(same(got, felt, others) and not same(got, felt, [row]), f"{what} | one row of a prompt with a query of {name}: all other rows have the same bits, those of its request too")
    q = s.q.copy()
    q[row - 1] = bits(numbers(q[row - 1]) + 0 * np.where(np.arange(q[row].size).reshape(q[row].shape) % 7, 1, np.nan))
    felt = kernel(*dataclasses.replace(s, q=q).arguments())
    tally(not same(got, felt, others), f"{what} | planted, a row takes 0 times the sick query beside it: other bits")


def main() -> int:
    parser = argparse.ArgumentParser(prog="kernels.latent_part.names", description=__doc__)
    sizes = pins.asked_for(parser)
    chip = jax.devices()[0]
    print(f"{chip.device_kind}, jax {jax.__version__}", flush=True)
    if chip.device_kind != pins.CHIP:
        raise SystemExit("another chip than the texts are for")
    tally = Tally()
    for size in sizes:
        start = time.perf_counter()
        check(size, tally, jax.jit, Played)
        Played.made.clear()
        print(f"{size.name}: {time.perf_counter() - start:.0f} s", flush=True)
    print(f"attend_latent_part, what a table may name, steps of {[(s.R, s.Q) for s in sizes]} rows and requests: {tally.right} of {tally.cases} right")
    return 0 if tally.right == tally.cases > 0 else 1


if __name__ == "__main__":
    with mock.patch.object(tpu_custom_call, "ir_version_override", lambda: BODY_VERSION):
        sys.exit(main())
