"""Kernel and twin on one chip at the pinned sizes: `JAX_PLATFORMS=tpu env/run.sh -m kernels.latent.on_chip`. The last line is the verdict; exit 0 if all is right.

Every step has random bits, NaN and infinities among them, wherever the contract promises nothing: in the numbers behind every cell's turned key, behind each length, in pages of nobody and in rows past the live ones.
A case is one of:
- a load: every live row within its limit of the operator's answer in 64 bits, the twin too, and the pool as it was;
- the same step ten times in all, and once with other garbage: every bit the same;
- one request kept and the data, lengths and pages of all others changed: every bit of its rows stays, and the others' do not;
- one request full of `SICK` words, and all that nobody promises with it: every bit of the others stays, and its own do not;
- a planted fault: the requests that it reaches are wrong, no other is, and the twin with the same fault gives the kernel's wrong answer."""
import argparse
import dataclasses
import functools
import sys
import time
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from jax._src import tpu_custom_call

from kernels.latent import pins, twin
from kernels.latent.cases import SICK, faults, furthest, limits, one_number_too_wide, others_changed, same, sick, step
from tpubuild.lower import BODY_VERSION

#: rows of the step -> loads: rows and positions of each request, and whether they share their first page. A page has 128 positions.
LOADS = {
    32: {
        "one of 131,072 positions, 8 running": ([(1, 131_072)] + [(1, 1000 + 333 * i) for i in range(8)], False),
        "32 running, 100 to 2,000 long": ([(1, 100 + 61 * i) for i in range(32)], False),
        **{f"{n} running, 90 to {90 + 113 * (n - 1)} long": ([(1, 90 + 113 * i) for i in range(n)], False) for n in (17, 20, 24)},
        "7 running, 8,192 long": ([(1, 8192)] * 7, False),
        "20 running, a prompt's last 12 rows, three without rows": ([(1, 700 + i) for i in range(10)] + [(0, 300), (0, 0)] + [(1, 1200)] * 10 + [(12, 1500), (0, 128)], False),
        "running at a page's end, middle and first place, one page shared": ([(1, n) for n in (128, 129, 192, 255, 256, 257, 1023, 1024, 1025, 2048)] * 2, True),
    },
    512: {
        "a full step, 31 running and the last 481 rows of 131,072": ([(1, 700 + 50 * i) for i in range(31)] + [(481, 131_072)], False),
        "one prompt of 512 rows": ([(512, 512)], False),
        "the last 512 rows of 8,192": ([(512, 8192)], False),
        "20 running, prompts of 300 and 150, 8 running, one page shared": (
            [(1, 900 + 7 * i) for i in range(20)] + [(300, 300), (150, 2000)] + [(1, 129 + i) for i in range(8)], True,
        ),
        "prompts in pieces that end at a page's end, middle and first place, three without rows": (
            [(100, 1024), (0, 700), (100, 1100), (1, 256), (0, 0), (100, 1025), (120, 128), (0, 128), (57, 4000)], False,
        ),
    },
}


class Whole:
    """The kernel that answers in one call: how it is called, its answer in what the call gives, and the limits for it."""

    @staticmethod
    def program(size, compiled):
        return compiled(size.call())

    @staticmethod
    def answer(given):
        return given

    @staticmethod
    def limits(s, meaning):
        return limits(s, **meaning)

    too_wide = staticmethod(one_number_too_wide)


class Tally:
    def __init__(self, say: bool = True):
        self.right = self.cases = 0
        self.say = say

    def __call__(self, right: bool, what: str):
        self.right += bool(right)
        self.cases += 1
        if self.say:
            print(f"{'right' if right else 'WRONG'} | {what}", flush=True)


def with_rows(requests, at: int) -> int:
    """The last request up to `at` that has a row."""
    return max(r for r in range(at + 1) if requests[r][0])


def short(pages, lens, starts, page: int):
    """The tables without the requests and the pages of a request that this step has none of, up to a power of two: a twin takes the time and the memory of a whole table."""
    needed = lambda n: 1 << (max(int(n), 1) - 1).bit_length()
    requests = needed(jnp.sum(starts[:-1] < starts[-1]))
    return pages[:requests, : needed(-(-lens.max() // page))], lens[:requests], starts[: requests + 1]


def plain(meaning: dict, compiled):
    """The twin over no more of the tables than it needs."""
    call = compiled(functools.partial(twin.attend_latent_read, **meaning))

    def run(q, weight, pool, pages, lens, starts):
        return call(q, weight, pool, *short(pages, lens, starts, pool.shape[1] * pool.shape[2]))

    return run


def check_load(size, load, requests, shared, seed: int, tally: Tally, compiled, repeats: int, subject=Whole, order=None):
    """The first four kinds of case for one load, and what the kernel gave. `compiled` makes a program of a call."""
    kernel, by_text = subject.program(size, compiled), plain(size.meaning, jax.jit)
    keys, what = size.L + size.E, f"{size.R} rows | {load}"
    s = step(requests, shared, seed=seed, order=order, **size.sizes)
    live = np.arange(s.starts[-1])
    want, limit = subject.limits(s, size.meaning)
    given = s.arguments()
    got = np.asarray(kernel(*given))
    far, off = furthest(subject.answer(got), want, limit, s), furthest(by_text(*given), want, limit, s)
    tally(far <= 1 and off <= 1, f"{what} | kernel at most {far:.3f} of its limit away, twin {off:.3f}")
    again = sum(same(got, kernel(*given), live) for _ in range(repeats))
    tally(again == repeats and bool(jnp.array_equal(given[2], s.pool())), f"{what} | once more: {again} of {repeats} repeats have the same bits, the pool as it was")
    other = step(requests, shared, seed=seed, garbage=1, order=order, **size.sizes)
    tally(not np.array_equal(other.cells, s.cells) and not np.array_equal(other.rest, s.rest) and same(got, kernel(*other.arguments()), live), f"{what} | other garbage where nothing is promised")
    for one in sorted({with_rows(requests, at) for at in (0, len(requests) // 2, len(requests) - 2)}) if len(requests) > 2 else ():
        mine = live[s.rows(one)]
        moved, left = kernel(*others_changed(s, one, seed, keys).arguments()), np.setdiff1d(live, mine)
        tally(same(got, moved, mine) and not same(got, moved, left), f"{what} | request {one} kept, all others changed")
        for name, words in SICK.items():
            ill, others = sick(s, one, words, keys)
            felt = kernel(*ill.arguments())
            tally(same(got, felt, others) and not same(got, felt, mine), f"{what} | request {one}, the padding and all that nobody promises full of {name}: the others kept")
    return s, got


def check_faults(size, load, requests, seed: int, tally: Tally, compiled, subject=Whole):
    """The planted faults in one load, whose requests share no page."""
    kernel, keys, rows = subject.program(size, compiled), size.L + size.E, f"{size.R} rows | {load}"
    s = step(requests, False, seed=seed, **size.sizes)
    got = kernel(*s.arguments())
    want, limit = subject.limits(s, size.meaning)
    one = max(range(len(requests)), key=lambda r: requests[r][0] * bool(requests[r][1] % size.C))
    other = next(r for r, (n, _) in enumerate(requests) if n and r != one)
    for name, fault in faults(s, one, other, size.meaning).items():
        wrong = kernel if fault.meaning == size.meaning else subject.program(dataclasses.replace(size, gain=type(size.gain)(fault.meaning["gain"])), compiled)
        found = subject.answer(wrong(*fault.step.arguments()))
        its_own, its_limit = subject.limits(fault.step, fault.meaning)
        reached = [furthest(found, want, limit, s, [r]) for r in fault.reached]
        spared = furthest(found, want, limit, s, [r for r in range(len(s.lens)) if r not in fault.reached])
        explained = furthest(found, its_own, its_limit, fault.step)
        tally(min(reached) > 1 >= max(spared, explained), f"{rows} | planted, {name}: {len(reached)} requests wrong by {min(reached):.1f} to {max(reached):.1f} limits, others {spared:.3f}; {explained:.3f} from the operator with that fault")
    ill, others = sick(s, one, SICK["NaN, infinities, the largest"], keys)
    healthy = same(got, kernel(*ill.arguments()), others)
    with subject.too_wide():
        wide = subject.program(size, compiled)
        reached = wide(*ill.arguments())
    tally(healthy and not same(reached, got, others), f"{rows} | planted, a kernel that takes one number of the padding into the score: what is no number there reaches healthy requests")


def check(size, loads, tally: Tally, compiled, repeats: int):
    for seed, (load, (requests, shared)) in enumerate(loads.items()):
        check_load(size, load, requests, shared, seed, tally, compiled, repeats)
    seed, (load, (requests, _)) = [(i, x) for i, x in enumerate(loads.items()) if len(x[1][0]) > 6 and not x[1][1]][-1]
    check_faults(size, load, requests, seed, tally, compiled)


def main() -> int:
    parser = argparse.ArgumentParser(prog="kernels.latent.on_chip", description=__doc__)
    parser.add_argument("--dry", action="store_true", help="without a chip: the twin stands in the kernel's place, one repeat. Only the cases that plant a fault in the kernel have to be wrong")
    dry = parser.parse_args().dry
    chip = jax.devices()[0]
    print(f"{chip.device_kind}, jax {jax.__version__}{', DRY: the twin in the place of the kernel' if dry else ''}", flush=True)
    if chip.device_kind != ("cpu" if dry else pins.CHIP):
        raise SystemExit("another chip than the texts are for, or a chip and a dry run")
    stand_in = lambda call: plain({n: call.keywords[n] for n in ("nope", "gain")}, jax.jit)
    tally = Tally()
    for size in pins.SIZES:
        start = time.perf_counter()
        # processors take minutes for a plain pass over the longest request
        loads = {n: load for n, load in LOADS[size.R].items() if not dry or max(length for _, length in load[0]) < 10_000}
        print(f"{size.R} rows: {len(loads)} of {len(LOADS[size.R])} loads", flush=True)
        check(size, loads, tally, stand_in if dry else jax.jit, repeats=1 if dry else 9)
        print(f"{size.name}: {time.perf_counter() - start:.0f} s", flush=True)
    print(f"attend_latent_read {'DRY, no kernel' if dry else 'on the chip'}: {tally.right} of {tally.cases} right")
    return 0 if tally.right == tally.cases - (len(pins.SIZES) if dry else 0) > 0 else 1


if __name__ == "__main__":
    # the form of a Pallas body that the pinned libtpu reads, as in the pinned texts
    with mock.patch.object(tpu_custom_call, "ir_version_override", lambda: BODY_VERSION):
        sys.exit(main())
