"""What it costs to do Qwen 3.6's whole attention on each of 8 chips: `JAX_PLATFORMS=tpu env/run.sh -m kernels.attention.whole`, one chip.

All 16 query heads and both key heads, in two calls with a pool for each key head, against today's part of a chip, 2 query heads and the key head that they read, on the same numbers. A call inside a program, 64 of them one
after another, each on the answer of the one before; the same loop without the kernel is taken off. The order is A B B A, five rounds, and the median counts. Before that both are held against the twin,
the part's answers against the same heads of the two calls, and the loop against 64 calls one by one, bit for bit. `--small` rehearses it on the CPU in Pallas's interpret mode.
"""
import argparse
import contextlib
import dataclasses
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
from tpubuild.lower import BODY_VERSION

LAYERS = 10


def loads(rows: int, long: int) -> dict[str, list[tuple[int, int]]]:
    if rows == 32:
        return {"32 running": [(1, long)] * 32}
    one = {"the last 512 rows of one prompt": [(512, long)], "31 running and 481 rows of a prompt": [(1, long)] * 31 + [(481, long)]}
    return one if long <= 4000 else dict(list(one.items())[:1])


def repeated(call, calls):
    return jax.jit(lambda q, *rest: jax.lax.fori_loop(0, calls, lambda _, x: jax.lax.optimization_barrier(call(x, *rest)), q))


def halves(q, pools, pages, lens, starts, **blocks):
    """Two calls, one for each key head with its own pool. In a server the graph has cut the queries before."""
    each = q.shape[1] // 2
    return jnp.concatenate([kernel.attend_paged_read(q[:, i * each : (i + 1) * each], pool, pages, lens, starts, **blocks) for i, pool in enumerate(pools)], axis=1)


def compared(whole, part, load, requests, calls, rounds, sizes) -> tuple[int, dict[str, float]]:
    """(how many of 5 checks are right, microseconds a call by form)"""
    q, pool, *tables = step(requests, False, jnp.bfloat16, **sizes)
    args = {"two calls": (q, [jnp.array(pool[:, :, i : i + 1]) for i in range(2)], *tables), "part": (q[:, : part.H], jnp.array(pool[:, :, : part.G]), *tables)}
    want, limit = {}, {}
    for name, size, held in (("two calls", whole, pool), ("part", part, args["part"][1])):
        given = (args[name][0], held, *tables)
        want[name] = jax.jit(twin.attend_paged_read)(*given)
        limit[name] = limits(*given, running=size.running, prompts=size.prompts, chip=True)
    live, right, first, programs = int(tables[-1][-1]), 0, {}, {}
    for name, size, function in (("two calls", whole, halves), ("part", part, kernel.attend_paged_read)):
        function = functools.partial(function, running=size.running, prompts=size.prompts)
        call = jax.jit(function)
        programs[name] = repeated(function, calls)
        first[name] = one = jax.block_until_ready(call(*args[name]))
        far = furthest(one, want[name], limit[name], tables[-1])
        for _ in range(calls - 1):
            one = call(one, *args[name][1:])
        same = np.array_equal(*(np.asarray(x[:live]).view(np.uint16) for x in (one, programs[name](*args[name]))))
        right += (far <= 1) + same
        print(f"{load} | {name} | furthest {far:.2f} of its limit | the loop is {calls} calls: {same}", flush=True)
    same = furthest(first["two calls"][:, : part.H], first["part"], 2 * limit["part"], tables[-1])
    right += same <= 1
    print(f"{load} | the part against the same heads of the two calls: {same:.2f} of both limits", flush=True)
    empty = repeated(lambda x, *_: x, calls)
    run = {n: (p, args[n]) for n, p in programs.items()} | {f"none, {n}": (empty, args[n]) for n in programs}
    took = {n: [] for n in run}
    for call, given in run.values():
        jax.block_until_ready(call(*given))
    for _ in range(rounds):
        for name in [*run, *reversed(run)]:
            start = time.perf_counter()
            jax.block_until_ready(run[name][0](*run[name][1]))
            took[name].append((time.perf_counter() - start) * 1e6)
    middle = {n: statistics.median(t) for n, t in took.items()}
    us = {n: (middle[n] - middle[f"none, {n}"]) / calls for n in programs}
    spread = ", ".join(f"{n} {us[n]:.1f} us ({(min(took[n]) - middle[f'none, {n}']) / calls:.1f} to {(max(took[n]) - middle[f'none, {n}']) / calls:.1f})" for n in us)
    print(f"{load} | a call: {spread} | over {LAYERS} layers the two calls cost {(us['two calls'] - us['part']) * LAYERS / 1000:.2f} ms more", flush=True)
    return right, us


def main() -> int:
    parser = argparse.ArgumentParser(prog="kernels.attention.whole", description=__doc__)
    parser.add_argument("--small", action="store_true", help="small sizes on the CPU: a rehearsal, whose times say nothing")
    small = parser.parse_args().small
    chip = jax.devices()[0]
    print(f"{chip.device_kind}, jax {jax.__version__}", flush=True)
    if not small and chip.platform != "tpu":
        raise SystemExit("no TPU")
    right = checked = 0
    how = contextlib.nullcontext()
    if small:
        from jax._src.pallas.mosaic.interpret.interpret_pallas_call import InterpretParams, force_tpu_interpret_mode

        from tpubuild.pallas_views import views

        how = contextlib.ExitStack()
        how.enter_context(views())
        how.enter_context(force_tpu_interpret_mode(InterpretParams()))
    with how:
        for rows in (32, 512):
            whole, part = (next(s for s in pins.SIZES if (s.H, s.G, s.D, s.R) == (h, g, 256, rows)) for h, g in ((8, 1), (2, 1)))
            whole = dataclasses.replace(whole, P=part.P)  # 32 requests of 4,000 tokens do not fit into the 1,024 pages of the pinned one
            for long in (1000, 4000, *([8000] if rows == 512 else [])):
                for load, requests in loads(rows, long).items():
                    calls, rounds = 64, 5
                    if small:
                        shape = dict(C=16, R=40, Q=8, M=4, P=40)
                        blocks = dict(running=(1, 64, 1, 64), prompts=(8, 32, 4, 16))
                        whole, part = (dataclasses.replace(s, **shape, **blocks) for s in (whole, part))
                        requests = [(min(n, 9), 20 + long // 200) for n, _ in requests[-3:]]
                        calls, rounds = 2, 1
                    done, _ = compared(whole, part, f"{rows} rows, {long} tokens, {load}", requests, calls, rounds, {n: getattr(whole, n) for n in "DCRQMP"} | {"H": 2 * whole.H, "G": 2})
                    right, checked = right + done, checked + 5
    print(f"two calls against part: {right} of {checked} checks right")
    return 0 if right == checked > 0 else 1


if __name__ == "__main__":
    with mock.patch.object(tpu_custom_call, "ir_version_override", lambda: BODY_VERSION):
        sys.exit(main())
