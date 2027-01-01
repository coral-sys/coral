"""Kernel and twin on one chip at the pinned sizes: `JAX_PLATFORMS=tpu env/run.sh -m kernels.attention.on_chip`. The last line is the verdict; exit 0 if all is right.

For each load: how far the kernel is from the twin, whether the pool kept every bit, and the median of 20 warm calls of both, launches included. `times.py`
says what a call costs inside a program.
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
from kernels.attention.cases import SICK, apart, furthest, limits, step
from tpubuild.lower import BODY_VERSION

#: rows of the step -> loads: rows and positions of each request, and whether they share their first page
LOADS = {
    32: {
        "32 running, 100 to 2,000 long": ([(1, 100 + 61 * i) for i in range(32)], False),
        "7 running, 8,192 long": ([(1, 8192)] * 7, False),
        "20 running, a prompt's last 12 rows": ([(1, 700)] * 20 + [(12, 1500)], False),
    },
    512: {
        "one prompt of 512 rows": ([(512, 512)], False),
        "the last 512 rows of 8,192": ([(512, 8192)], False),
        "20 running, prompts of 300 and 150, 8 running, one page shared": (
            [(1, 900 + 7 * i) for i in range(20)] + [(300, 300), (150, 2000)] + [(1, 129 + i) for i in range(8)], True,
        ),
    },
}


def median(call, args) -> float:
    took = []
    for _ in range(22):
        start = time.perf_counter()
        call(*args).block_until_ready()
        took.append(time.perf_counter() - start)
    return statistics.median(took[2:]) * 1e6


def main() -> int:
    parser = argparse.ArgumentParser(prog="kernels.attention.on_chip", description=__doc__)
    parser.add_argument("--pages", type=int, help="only the pinned sizes with a pool of so many pages")
    pages_asked = parser.parse_args().pages
    sizes_asked = [s for s in pins.SIZES if pages_asked in (None, s.P) and s.R in LOADS]
    chip = jax.devices()[0]
    print(f"{chip.device_kind}, jax {jax.__version__}", flush=True)
    if chip.platform != "tpu":
        raise SystemExit("no TPU")
    right = checked = 0
    plain = jax.jit(twin.attend_paged_read)
    for size in sizes_asked:
        call = jax.jit(functools.partial(kernel.attend_paged_read, running=size.running, prompts=size.prompts))
        sizes = {n: getattr(size, n) for n in "HGDCRQMP"}
        for seed, (load, (requests, shared)) in enumerate(LOADS[size.R].items()):
            args = last = step(requests, shared, jnp.bfloat16, seed=seed, **sizes)
            before, want = np.asarray(args[1]), plain(*args)
            limit = limits(*args, running=size.running, prompts=size.prompts, chip=True)
            got = call(*args)
            far = furthest(got, want, limit, args[-1])
            kept = np.array_equal(before, np.asarray(args[1]))
            checked += 1
            right += far <= 1 and kept
            print(f"{size.name} | {load} | furthest {far:.2f} of its limit | {'pool kept' if kept else 'POOL CHANGED'}"
                  f" | median us: kernel {median(call, args):.0f}, twin {median(plain, args):.0f}", flush=True)
        one = 3 if size.R == 32 else 20  # a running request, a prompt
        for name, (requests, shared) in LOADS[size.R].items():
            if len(requests) > one:
                args = step(requests, shared, jnp.bfloat16, **sizes)
                for words, sick in SICK.items():
                    clean, dirty, others = apart(args, one, sick)
                    a, b = (np.asarray(call(*x)).view(np.uint16) for x in (clean, dirty))
                    mine = slice(int(args[-1][one]), int(args[-1][one + 1]))
                    same, felt = np.array_equal(a[others], b[others]), not np.array_equal(a[mine], b[mine])
                    checked += 1
                    right += same and felt
                    print(f"{size.name} | {name} | request {one} full of {words} | the others' rows: {'the same bits' if same else 'CHANGED'}", flush=True)
    q, pool, pages, lens, starts = last
    planted = furthest(call(q, pool, pages.at[20, 0].set(pages[21, 5]), lens, starts), want, limit, starts)
    caught = planted > 1
    print(f"planted, a page of another request: furthest {planted:.1f} of its limit")
    print(f"attend_paged_read on the chip: {right} of {checked} right, planted fault {'found' if caught else 'NOT FOUND'}")
    return 0 if right == checked > 0 and caught else 1


if __name__ == "__main__":
    # the form of a Pallas body that the pinned libtpu reads, as in the pinned texts
    with mock.patch.object(tpu_custom_call, "ir_version_override", lambda: BODY_VERSION):
        sys.exit(main())
