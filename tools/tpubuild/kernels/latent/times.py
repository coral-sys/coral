"""What one call costs inside a program, for a few block sizes: `JAX_PLATFORMS=tpu env/run.sh -m kernels.latent.times`, one chip. A call alone also pays for its launch.

A program calls the kernel 64 times, each on the answer of the one before; the same loop without the kernel is taken off. The forms run in the order A B .. B A, five rounds, and the median counts.
Before that each form is held to its limit, and what its loop gives is compared with 64 calls one by one, bit for bit: so no call was simplified away."""
import argparse
import dataclasses
import functools
import statistics
import sys
import time
from concurrent import futures
from unittest import mock

import jax
import numpy as np
from jax._src import tpu_custom_call

from kernels.latent import kernel, pins, twin
from kernels.latent.cases import furthest, limits, step
from tpubuild.lower import BODY_VERSION

CALLS, ROUNDS = 64, 5

#: rows of the step -> (rows of queries, pages) at once, for requests of one row and for prompts
FORMS = {
    32: [dict(running=(1, pages)) for pages in (2, 4, 8, 16)],
    512: [dict(prompts=blocks) for blocks in ((64, 8), (128, 4), (128, 8), (256, 8))],
}
LENGTHS = {"100 to 2,000 long": [100 + 61 * i for i in range(32)], "4,000 long": [4000] * 32}


def requests_of(rows: int, lengths):
    """32 requests: all of one row, or 24 of them, and prompts that fill the step."""
    each = [1] * 32 if rows == 32 else [1] * 24 + [(rows - 24) // 8] * 8
    return [(r, n) for r, n in zip(each, lengths, strict=True)]


def fed(call):
    """The queries, with the answer in the place of their first numbers."""

    def run(q, *rest):
        out = call(q, *rest)
        return q.at[..., : out.shape[2]].set(out)

    return run


def repeated(call, times: int):
    def run(q, *rest):
        return jax.lax.fori_loop(0, times, lambda _, x: jax.lax.optimization_barrier(call(x, *rest)), q)

    return jax.jit(run)


def compiled(programs: dict, size) -> dict:
    """All of them, made at the same time: a compile leaves most of the machine idle."""
    lowered = {n: p.lower(*kernel.shapes(**size.sizes)) for n, p in programs.items()}
    with futures.ThreadPoolExecutor(8) as threads:
        return dict(zip(lowered, threads.map(lambda x: x.compile(), lowered.values()), strict=True))


def main() -> int:
    parser = argparse.ArgumentParser(prog="kernels.latent.times", description=__doc__)
    parser.add_argument("--dry", action="store_true", help="without a chip: the twin stands in the kernel's place, and no time means anything")
    dry = parser.parse_args().dry
    calls_made, rounds = (2, 1) if dry else (CALLS, ROUNDS)
    chip = jax.devices()[0]
    print(f"{chip.device_kind}, jax {jax.__version__}, {calls_made} calls in a program{', DRY: the twin in the place of the kernel' if dry else ''}", flush=True)
    if chip.device_kind != ("cpu" if dry else pins.CHIP):
        raise SystemExit("another chip than the texts are for, or a chip and a dry run")
    right = checked = 0
    for size in pins.SIZES:
        forms = FORMS[size.R]
        if dry:  # the twin takes the time of the whole table, and has no block sizes
            size, forms = dataclasses.replace(size, M=64), forms[:2]
        name = lambda form: ", ".join(f"{k} {v}" for k, v in form.items()) + (" (pinned)" if all(getattr(size, k) == v for k, v in form.items()) else "")
        calls = {name(form): functools.partial(twin.attend_latent_read, **size.meaning) if dry else size.call(**form) for form in forms}
        single = compiled({n: jax.jit(fed(c)) for n, c in calls.items()}, size)
        programs = compiled({n: repeated(fed(c), calls_made) for n, c in calls.items()} | {"empty": repeated(lambda q, *_: q, calls_made)}, size)
        for seed, (load, lengths) in enumerate(LENGTHS.items()):
            s = step(requests_of(size.R, lengths), False, seed=seed, **size.sizes)
            args, live = s.arguments(), int(s.starts[-1])
            want, limit = limits(s, **size.meaning)
            programs["empty"](*args).block_until_ready()
            for form, call in single.items():
                one = call(*args)
                far = furthest(np.asarray(one)[..., :size.V], want, limit, s)
                for _ in range(calls_made - 1):
                    one = call(one, *args[1:])
                same = np.array_equal(*(np.asarray(x[:live]).view(np.uint16) for x in (one, programs[form](*args))))
                checked += 1
                right += far <= 1 and same
                print(f"{size.R} rows | 32 requests, {load} | {form} | {far:.3f} of its limit | the loop is {calls_made} calls: {same}", flush=True)
            took = {n: [] for n in programs}
            for _ in range(rounds):
                for form in [*programs, *reversed(programs)]:
                    start = time.perf_counter()
                    programs[form](*args).block_until_ready()
                    took[form].append((time.perf_counter() - start) * 1e6)
            empty = statistics.median(took.pop("empty"))
            us = lambda t: (t - empty) / calls_made
            for form, t in took.items():
                print(f"{size.R} rows | 32 requests, {load} | us a call: {form} {us(statistics.median(t)):.1f} ({us(min(t)):.1f} to {us(max(t)):.1f})", flush=True)
    print(f"times: {right} of {checked} right")
    return 0 if right == checked > 0 else 1


if __name__ == "__main__":
    with mock.patch.object(tpu_custom_call, "ir_version_override", lambda: BODY_VERSION):
        sys.exit(main())
