"""What one call costs inside a program: `JAX_PLATFORMS=tpu env/run.sh -m kernels.attention.times`, one chip. A call alone also pays for its launch.

A program calls the kernel 64 times, each on the answer of the one before; the same loop without the kernel is taken off. The tilings run in the order A B B A, five rounds, and the median counts.
Before that each tiling is compared with the twin, and what its loop gives with 64 calls one by one, bit for bit: so no call was simplified away.
"""
import argparse
import functools
import statistics
import sys
import time
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from jax._src import tpu_custom_call

from kernels.attention import kernel, pins, twin
from kernels.attention.cases import furthest, limits, step
from kernels.attention.on_chip import LOADS
from tpubuild.lower import BODY_VERSION

CALLS = 64
ROUNDS = 5


def repeated(call):
    def run(q, *rest):
        return jax.lax.fori_loop(0, CALLS, lambda _, x: jax.lax.optimization_barrier(call(x, *rest)), q)

    return jax.jit(run)


def main() -> int:
    parser = argparse.ArgumentParser(prog="kernels.attention.times", description=__doc__)
    parser.add_argument("--pages", type=int, help="only the pinned sizes with a pool of so many pages")
    pages = parser.parse_args().pages
    chip = jax.devices()[0]
    print("the pinned one of two: " + ", ".join(f"{s.name} {'wide' if s.running == pins.WIDE else 'formula'}" for s in pins.SIZES))
    print(f"{chip.device_kind}, jax {jax.__version__}, {CALLS} calls in a program", flush=True)
    if chip.platform != "tpu":
        raise SystemExit("no TPU")
    right = checked = 0
    plain = jax.jit(twin.attend_paged_read)
    for size in (s for s in pins.SIZES if pages in (None, s.P) and s.R in LOADS):
        pinned = dict(running=size.running, prompts=size.prompts)
        forms = {"upstream's formula": pinned | dict(running=pins.FORMULA), "wide for running": pinned | dict(running=pins.WIDE)}
        single = {n: jax.jit(functools.partial(kernel.attend_paged_read, **b)) for n, b in forms.items()}
        programs = {n: repeated(functools.partial(kernel.attend_paged_read, **b)) for n, b in forms.items()}
        programs["empty"] = repeated(lambda q, *_: q)
        for seed, (load, (requests, shared)) in enumerate(LOADS[size.R].items()):
            args = step(requests, shared, jnp.bfloat16, seed=seed, **{n: getattr(size, n) for n in "HGDCRQMP"})
            took = {n: [] for n in programs}
            programs["empty"](*args).block_until_ready()
            want, live = plain(*args), int(args[-1][-1])
            for name, call in single.items():
                far, one = furthest(call(*args), want, limits(*args, **forms[name], chip=True), args[-1]), args[0]
                for _ in range(CALLS):
                    one = call(one, *args[1:])
                looped = programs[name](*args)
                same = np.array_equal(*(np.asarray(x[:live]).view(np.uint16) for x in (one, looped)))
                checked += 1
                right += far <= 1 and same
                print(f"{size.name} | {load} | {name} | furthest {far:.2f} of its limit | the loop is {CALLS} calls: {same}", flush=True)
            for _ in range(ROUNDS):
                for name in [*programs, *reversed(programs)]:
                    start = time.perf_counter()
                    programs[name](*args).block_until_ready()
                    took[name].append((time.perf_counter() - start) * 1e6)
            empty = statistics.median(took.pop("empty"))
            us = lambda t: (t - empty) / CALLS
            found = ", ".join(f"{n} {us(statistics.median(t)):.1f} ({us(min(t)):.1f} to {us(max(t)):.1f})" for n, t in took.items())
            print(f"{size.name} | {load} | us a call: {found} | empty loop {empty:.0f} in all", flush=True)
    print(f"times: {right} of {checked} right")
    return 0 if right == checked > 0 else 1


if __name__ == "__main__":
    with mock.patch.object(tpu_custom_call, "ir_version_override", lambda: BODY_VERSION):
        sys.exit(main())
