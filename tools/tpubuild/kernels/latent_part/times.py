"""What one chip's part costs inside a program, for a few block sizes: `JAX_PLATFORMS=tpu env/run.sh -m kernels.latent_part.times`, one chip, with the pages dealt in turn to 8. The exchange between the chips is not in it.

A program calls the kernel 32 times, each on what the one before gave; the same loop without the kernel is taken off. The forms run in the order A B .. B A, five rounds, and the median counts.
Before that, what each loop gives is compared with 32 calls one by one, bit for bit, so no call was simplified away. That the kernel is right is `on_chip.py`'s to say."""
import argparse
import statistics
import sys
import time
from concurrent import futures
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from jax._src import tpu_custom_call

from kernels.latent.cases import step
from kernels.latent.times import repeated
from kernels.latent_part import pins
from kernels.latent_part.on_chip import in_turn
from tpubuild.lower import BODY_VERSION

CALLS, ROUNDS = 32, 5

#: rows of the step -> (rows of queries, pages) at once, for requests of one row and for prompts, beside the pinned ones
FORMS = {
    32: [dict(running=(1, 2)), dict(prompts=(64, 2))],
    **{rows: [dict(running=(1, 2)), dict(prompts=(64, 2)), dict(running=(1, 2), prompts=(64, 2))] for rows in (64, 128, 256)},
    **{rows: [dict(prompts=(64, 2)), dict(prompts=(64, 3)), dict(running=(1, 2), prompts=(64, 2))] for rows in (512, 1024, 2048)},
}
#: rows of the step -> loads: rows and positions of each request
LOADS = {
    32: {"32 running, 20,000 long": [(1, 20_000)] * 32, "32 running, 1,000 to 7,200 long": [(1, 1000 + 200 * i) for i in range(32)], "16 running and 16 rows of a prompt, 20,000 long": [(1, 20_000)] * 16 + [(16, 20_000)]},
    64: {"64 running, 1,000 to 7,300 long": [(1, 1000 + 100 * i) for i in range(64)], "31 running and 33 rows of a prompt, 20,000 long": [(1, 20_000)] * 31 + [(33, 20_000)]},
    128: {"128 running, 1,000 to 7,350 long": [(1, 1000 + 50 * i) for i in range(128)], "31 running and 97 rows of a prompt, 20,000 long": [(1, 20_000)] * 31 + [(97, 20_000)]},
    256: {"256 running, 1,000 to 6,100 long": [(1, 1000 + 20 * i) for i in range(256)], "31 running and 225 rows of a prompt, 20,000 long": [(1, 20_000)] * 31 + [(225, 20_000)]},
    512: {"31 running and 481 rows of a prompt of 20,000": [(1, 4000)] * 31 + [(481, 20_000)], "31 running and 481 rows of a prompt, 20,000 long": [(1, 20_000)] * 31 + [(481, 20_000)]},
    1024: {"31 running and 993 rows of a prompt of 20,000": [(1, 4000)] * 31 + [(993, 20_000)], "one prompt's 1,024 rows, 20,000 long": [(1024, 20_000)]},
    2048: {"8 prompts of 256 rows, 20,000 long": [(256, 20_000)] * 8, "one prompt's 2,048 rows, 20,000 long": [(2048, 20_000)]},
}


def fed(call):
    """The queries, with what one chip found in the place of their first numbers."""

    def run(q, *rest):
        _, total, values = call(q, *rest)
        return q.at[..., : values.shape[2]].set((values / (1 + total[..., None])).astype(q.dtype))

    return run


def compiled(lowered):
    """The program, or None if the form needs more fast memory than there is."""
    try:
        return lowered.compile()
    except Exception as e:
        if "Vmem" not in str(e):
            raise
        return None


def main() -> int:
    parser = argparse.ArgumentParser(prog="kernels.latent_part.times", description=__doc__)
    sizes = pins.asked_for(parser)
    chip = jax.devices()[0]
    print(f"{chip.device_kind}, jax {jax.__version__}, {CALLS} calls in a program", flush=True)
    if chip.device_kind != pins.CHIP:
        raise SystemExit("another chip than the texts are for")
    right = checked = 0
    for size in sizes:
        here = size.P // size.chips
        calls = {f"running {size.running}, prompts {size.prompts} (pinned)": size.call()} | {str(form): size.call(**form) for form in FORMS[size.R]}
        lowered = {(n, looped): (repeated(fed(c), CALLS) if looped else jax.jit(fed(c))).lower(*size.shapes()) for n, c in calls.items() for looped in (False, True)}
        lowered["empty", True] = repeated(lambda q, *_: q, CALLS).lower(*size.shapes())
        with futures.ThreadPoolExecutor(8) as threads:
            made = dict(zip(lowered, threads.map(compiled, lowered.values()), strict=True))
        for form in [n for n in calls if made[n, True] is None or made[n, False] is None]:
            print(f"{size.R} rows, {size.Q} requests | {form} does not fit into the fast memory", flush=True)
            del calls[form], made[form, True], made[form, False]
        for seed, (load, requests) in enumerate(LOADS[size.R].items()):
            q, weight, pool, *tables = step(requests, False, seed=seed, order=in_turn(size), **size.sizes).arguments()
            args = (q, weight, pool[:here], *tables, jnp.int32(0))
            live, looped = int(tables[-1][-1]), [n for n, loop in made if loop]
            made["empty", True](*args).block_until_ready()
            for form in calls:
                one = q
                for _ in range(CALLS):
                    one = made[form, False](one, *args[1:])
                same = np.array_equal(*(np.asarray(x[:live]).view(np.uint16) for x in (one, made[form, True](*args))))
                checked += 1
                right += same
            took = {n: [] for n in looped}
            for _ in range(ROUNDS):
                for form in [*looped, *reversed(looped)]:
                    start = time.perf_counter()
                    made[form, True](*args).block_until_ready()
                    took[form].append((time.perf_counter() - start) * 1e6)
            empty = statistics.median(took.pop("empty"))
            us = lambda t: (t - empty) / CALLS
            for form, t in took.items():
                print(f"{size.R} rows, {size.Q} requests | {load} | us a call: {form} {us(statistics.median(t)):.1f} ({us(min(t)):.1f} to {us(max(t)):.1f})", flush=True)
    print(f"times: {right} of {checked} loops give what the calls give one by one")
    return 0 if right == checked > 0 else 1


if __name__ == "__main__":
    with mock.patch.object(tpu_custom_call, "ir_version_override", lambda: BODY_VERSION):
        sys.exit(main())
