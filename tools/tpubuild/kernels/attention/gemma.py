"""Gemma 3's pinned attention on one v6e chip: `JAX_PLATFORMS=tpu env/run.sh -m kernels.attention.gemma [rest]`. The last line is the verdict; exit 0 if all is right and every planted fault was seen, 1 if something is wrong, 2 if something was not shown.

The steps of 32 and 512 rows by default, with `rest` those of 64, 128, 256 and 1,024, of both stores. For each size, with all rows live and with some of the 64 requests running: ten calls give the same bits and the pool keeps its own; the answers against the twin;
a sick request changes no other, and a request keeps every bit when all others are changed; the edges of the window; how far a request of 30,000 tokens is off; planted faults; and the time of a call inside a program.
`--cpu` is a rehearsal with a stand-in in numpy in the kernel's place, and in the twin's too without `--twin`; `--compile` compiles every program of the run for the chip without one. Numbers, 0 to 11, ask for those sizes alone, so that a rehearsal of all runs side by side.
"""
import contextlib
import dataclasses
import functools
import os
import statistics
import sys
import time
from concurrent import futures
from unittest import mock

CPU, COMPILE = "--cpu" in sys.argv, "--compile" in sys.argv
if CPU or COMPILE:
    os.environ["JAX_PLATFORMS"] = "cpu"
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax._src import tpu_custom_call  # noqa: E402
from jax.sharding import make_single_device_sharding  # noqa: E402

from kernels.attention import kernel, pins, twin  # noqa: E402
from kernels.attention.cases import SICK, apart, furthest, limits, loud, step  # noqa: E402
from tpubuild.lower import BODY_VERSION  # noqa: E402
from tpubuild.targets import TARGETS, seen_as  # noqa: E402

BEGIN = time.monotonic()
KIND, TARGET = "TPU v6 lite", "v6e-1"
FIRST = (32, 512)
#: calls of one program with the same arguments; calls inside a program, and rounds A B B A, for its time
REPEATS, CALLS, ROUNDS = 3 if CPU else 10, 1 if CPU else 64, 1 if CPU else 5
#: tokens of most requests, of one more and of the two longest
USUAL, MORE, LONGEST = 1000, 1500 if CPU else 8000, 2000 if CPU else 30000
FULL, LONG, CROSSING = "all rows live", "all rows live, long requests", "a request that crosses the window's length"


def asked() -> list[pins.Size]:
    numbers = [int(word) for word in sys.argv[1:] if word.isdigit()]
    return [pins.GEMMA[i] for i in numbers] or [s for s in pins.GEMMA if (s.R in FIRST) != ("rest" in sys.argv)]


def say(text: str) -> None:
    print(f"{time.monotonic() - BEGIN:5.0f} s | {text}", flush=True)


def loads(s: pins.Size) -> dict[str, list[tuple[int, int]]]:
    """Name -> the step: rows and listed positions of each of 64 requests. Those without a row stand between the others, and prompts behind the running ones end inside a block of queries.
    A request of the window's store lists what its pages hold, up to a page more than the window."""

    def listed(i, rows, tokens):
        return max(rows, min(tokens - 7 * i, s.window + rows - 1 + 37 * i % 128 if s.window else tokens))

    def of(rows, tokens=lambda i: USUAL + 200):
        return [(n, listed(i, n, tokens(i))) for i, n in enumerate(rows)]

    def some(live):
        """64 marks, `live` of them 1, all over the place."""
        return [int((i + 1) * live // s.Q > i * live // s.Q) for i in range(s.Q)]

    prompt = s.R > s.Q
    full = [1] * (s.Q - 1) + [s.R - s.Q + 1] if prompt else [1] * s.R
    last = len(full) - 1
    far = {1: MORE, 2: LONGEST, last: LONGEST}
    found = {FULL: of(full, lambda i: USUAL), LONG: of(full, lambda i: LONGEST if s.window else far.get(i, USUAL + 200) + 7 * i)}
    if prompt:
        for live in (17, 20, 24, 32):
            rest = s.R - live
            a, b = rest * 3 // 5 + 1, rest // 4 + 2
            found[f"{live} of {s.Q} running, prompts of {a} and {b} rows"] = of(some(live)[:-2] + [a, b])
    else:
        found |= {f"{live} of {s.Q} running": of(some(live)) for live in ((17, 19, 20, 21, 24) if s.R == 32 else (17, 20, 24, 32))}
        a, b = s.R // 4 + 1, s.R // 8 + 1
        found[f"17 of {s.Q} running, prompts of {a} and {b} rows"] = of(some(17)[:-2] + [a, b])
    if s.window:
        rows = s.R // 2 + 3
        found[CROSSING] = [(1, s.window - 1), (1, s.window), (1, s.window + 1), (0, 5), (1, s.window + 127), (rows, s.window + rows - rows // 2)]
    for name, requests in found.items():
        assert sum(n for n, _ in requests) <= s.R and all(p <= s.M * s.C for _, p in requests), (s.name, name)
    return found


@functools.partial(jax.jit, static_argnames="total")
def _spread(small, at, rest, total):
    return jnp.full((total, *small.shape[1:]), rest, jnp.uint16).at[at].set(small)


class Draw:
    """Drawn numbers in no time: each call gives a piece of one table of 2^24 + 1 of them, from a drawn place on. The table is longer than the longest request, so no two positions of a request are alike."""

    TABLE = np.random.default_rng(0).standard_normal((1 << 24) + 1, np.float32)

    def __init__(self, seed: int):
        self.places = np.random.default_rng(seed)
        self.permutation = self.places.permutation

    def normal(self, size) -> np.ndarray:
        count, at = int(np.prod(size)), int(self.places.integers(len(self.TABLE)))
        assert count <= len(self.TABLE), "a request is longer than the table"
        return np.concatenate([self.TABLE[at : at + count], self.TABLE[: max(at + count - len(self.TABLE), 0)]]).reshape(size)


def placed(s: pins.Size, args, rest: int = 0x7FC0, seed: int = 1):
    """The step `args`, drawn over few pages, in a pool of the pinned size: its pages stand all over it, and every number of the others is the word `rest`. The pool is made on the chip."""
    q, small, pages, *tables = args
    at = np.random.default_rng(seed).permutation(s.P)[: small.shape[0]].astype(np.int32)
    return q, _spread(small, at, jnp.uint16(rest), s.P), jnp.asarray(at[np.asarray(pages)]), *tables


def made(s: pins.Size, load: str):
    """The step of a load, drawn over a pool of 512 pages or a multiple: few shapes, so few programs."""
    requests = loads(s)[load]
    needed = 2 + sum(-(-n // s.C) for _, n in requests)  # `drawn` keeps one page for nobody and one to be shared
    return jax.block_until_ready(step(requests, False, jnp.bfloat16, draw=Draw(s.R), **s.sizes | {"P": min(-(-needed // 512) * 512, s.P)}, keys_before_values=True))


def beside_others(s: pins.Size, requests, kept: int, args, seed: int):
    """Another step in which request `kept` is as in `args`, and all others are not: their numbers, pages, lengths and rows, which of them run, and so where the rows of `kept` stand. It stays a request of one row before the prompts, or a prompt.
    And the same step with one page of `kept` taken from another request: the planted mix."""
    others = [i for i in range(len(requests)) if i != kept]
    single, prompts = ([i for i in others if (requests[i][0] > 1) == prompt] for prompt in (False, True))
    turned = list(requests)
    for i, j in [*zip(single, single[1:] + single[:1]), *zip(prompts, prompts[::-1])]:
        rows, length = requests[j]
        turned[i] = rows, rows + (length - rows) * 3 // 5
    q, pool, pages, lens, starts = (np.asarray(a) for a in args)
    new = step(turned, False, jnp.bfloat16, draw=Draw(seed), **s.sizes | {"P": pool.shape[0]}, keys_before_values=True)
    q2, pool2, pages2, lens2, starts2 = (np.array(a) for a in new)
    mine = slice(int(starts2[kept]), int(starts2[kept + 1]))
    q2.view(np.uint16)[mine] = q.view(np.uint16)[starts[kept] : starts[kept + 1]]
    n = -(-int(lens[kept]) // s.C)
    pool2[pages2[kept, :n]] = pool[pages[kept, :n]]
    neighbour = next(i for i in single if turned[i][1] >= s.C)
    mixed = pages2.copy()
    mixed[kept, n // 2] = pages2[neighbour, 0]
    of = lambda table: (jnp.asarray(q2), jnp.asarray(pool2), jnp.asarray(table), jnp.asarray(lens2), jnp.asarray(starts2))
    return of(pages2), of(mixed), mine


def crossing(args, r: int, window: int):
    """The step `args` with one query for all rows of request `r`, and the same with its position 0 made loud for that query. And the rows of `r` that see position 0: those up to position `window` - 1."""
    q, first, last = np.asarray(args[0]), int(args[-1][r]), int(args[-1][r + 1])
    q = q.copy()
    q.view(np.uint16)[first:last] = q.view(np.uint16)[first]
    alike = (jnp.asarray(q), *args[1:])
    before = int(args[3][r]) - (last - first)
    marked, rows = loud(alike, before)  # position 0 of `r`; other requests have marks of their own as far back
    pool, theirs = np.asarray(args[1]).copy(), np.asarray(args[2])[r, 0]
    pool[theirs] = np.asarray(marked[1])[theirs]
    assert first in rows and before < window < before + last - first, "no row on each side of the window's length"
    return alike, (alike[0], jnp.asarray(pool), *args[2:]), list(range(first, first + window - before))


def repeated(call):
    if CPU:
        return call
    return lambda q, *rest: jax.lax.fori_loop(0, CALLS, lambda _, x: jax.lax.optimization_barrier(call(x, *rest)), q)


def turned(args):
    """The same step over a pool in upstream's order."""
    return args[0], args[1].swapaxes(2, 3), *args[2:]


def by_request(q, pool, pages, lens, starts, *, divisor=None, window=0, keys_before_values=False):
    """The twin's answers in numpy, over the pages that a request has and no more: a processor is through with it in a moment. For the rehearsal alone."""
    q, pool, pages, lens, starts = (np.asarray(a) for a in (q, pool, pages, lens, starts))
    pool = pool.view(q.dtype)
    out, (_, heads, dim) = np.zeros(q.shape, np.float32), q.shape
    for r, (first, last, n) in enumerate(zip(starts[:-1], starts[1:], lens)):
        if first == last:
            continue
        held = pool[pages[r, : -(-n // pool.shape[1])]]
        held = held.swapaxes(2, 3) if keys_before_values else held
        held = held.reshape(-1, held.shape[2], 2, held.shape[4])[:n, :, :, :dim].astype(np.float32)
        own, position = np.arange(n - (last - first), n)[:, None], np.arange(n)
        seen = (position <= own) & ((position > own - window) if window else True)
        for h in range(heads):
            key, value = held[:, h * held.shape[1] // heads].swapaxes(0, 1)
            with np.errstate(all="ignore"):
                score = np.where(seen, q[first:last, h].astype(np.float32) @ key.T * (divisor or dim) ** -0.5, -np.inf)
                weight = np.exp(score - score.max(axis=1, keepdims=True))
                out[first:last, h] = weight / weight.sum(axis=1, keepdims=True) @ value
    return jnp.asarray(out.astype(q.dtype))


def programs(s: pins.Size) -> dict:
    """Every program of a size, by name."""
    of = lambda **other: functools.partial(by_request, **s.form | {n: w for n, w in other.items() if n in s.form}) if CPU else functools.partial(kernel.attend_paged_read, **s.told | other)
    found = {"pinned": of()}
    if s.R in FIRST:
        found["upstream's order"] = of(keys_before_values=False)
    found |= {f"loop, {n}": repeated(f) for n, f in found.items()} | {"loop, empty": repeated(lambda q, *_: q)}
    if s.R == 32 and not s.window and not CPU:
        # for its time alone: the pinned blocks were measured for one key head, on another chip
        found["loop, upstream's blocks"] = repeated(of(running=pins.FORMULA_OF_TWO, vector_memory=kernel.VECTOR_MEMORY))
    if s.R == 32:
        found["divisor 128"] = of(divisor=128)
    if s.window:
        found |= {f"a window of {w}": of(window=w) for w in ((s.window + 1, s.window - 1) if s.R in FIRST else (s.window - 1,))}
    return found


def compiled(sizes, device) -> list[dict]:
    """The programs of the sizes, compiled side by side. A rehearsal has none: its stand-in is no program."""
    if CPU:
        return [programs(s) for s in sizes]
    at = make_single_device_sharding(device)
    lowered = [
        {n: jax.jit(f).lower(*(jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=at) for a in s.shapes())) for n, f in programs(s).items()} for s in sizes
    ]
    with futures.ThreadPoolExecutor(12) as threads:
        made = [{n: threads.submit(x.compile) for n, x in of.items()} for of in lowered]
        return [{n: x.result() for n, x in of.items()} for of in made]


def bits(x) -> np.ndarray:
    return np.asarray(x).view(np.uint16)


def alike(a, b) -> bool:
    """Every bit. In a rehearsal a processor may add a row's numbers in another order at another place, so there one last bit is let go."""
    return bool((np.abs(a.astype(np.int32) - b.astype(np.int32)) <= int(CPU)).all())


same_pool = jax.jit(lambda a, b: (a == b).all())


def judged(s: pins.Size, run: dict, load: str, check, plant) -> None:
    requests = loads(s)[load]
    form = f"{'window of ' + str(s.window) if s.window else 'whole text'}, {s.R} rows"
    of_twin = functools.partial(twin.attend_paged_read, **s.form)
    pinned = lambda args, rest=0x7FC0, seed=1, by="pinned": run[by](*placed(s, args, rest, seed))
    name, full = f"{form}, {load}", load in (FULL, LONG)
    args = made(s, load)
    q, pool, pages, lens, starts = args
    live = int(starts[-1])
    assert not full or live == s.R, "a row is not live"
    short = slice(0, min(-(-max(n for _, n in requests) // (16 * s.C)) * 16, s.M))  # the twin goes over every page that the table has room for
    plain = lambda a: of_twin(*a[:2], a[2][:, short], *a[3:])
    limit = lambda a: limits(*a[:2], a[2][:, short], *a[3:], **s.blocks, **s.form, chip=not CPU)
    given = placed(s, args)
    first = run["pinned"](*given)
    want, allowed, got = plain(args), limit(args), bits(first)[:live].copy()
    other = [i for i in range(1, REPEATS) if not np.array_equal(bits(run["pinned"](*given))[:live], got)]
    again = placed(s, args)[1]
    check(f"{name}: {REPEATS} calls give the same bits, and the pool keeps its own", not other and bool(same_pool(given[1], again)), f"other bits in calls {other}" if other else "")
    far = furthest(first, want, allowed, starts)
    check(f"{name}: against the twin", far <= 1, f"furthest {far:.2f} of its limit")
    if load == LONG and not s.window:
        told = []
        for r in (0, 1, 2, len(requests) - 1):
            rows = slice(int(starts[r]), int(starts[r + 1]))
            a, b = np.asarray(first, np.float64)[rows], np.asarray(want, np.float64)[rows]
            told.append(f"{int(lens[r])} tokens, {rows.stop - rows.start} rows: {100 * np.sqrt(((a - b) ** 2).sum() / (b**2).sum()):.2f} % (factor {(a * b).sum() / (b * b).sum():.4f})")
        say(f"LENGTH | {name}: off the twin, of an answer's size: {'; '.join(told)}")
    if full and "upstream's order" in run:
        theirs = placed(s, turned(args))
        second = run["upstream's order"](*theirs)
        far = furthest(second, want, allowed, starts)
        check(f"{name}: the kernel over upstream's order against the twin", far <= 1, f"furthest {far:.2f} of its limit; {'the same bits' if np.array_equal(bits(second)[:live], got) else 'OTHER BITS'} as the pinned one")

    running = [r for r, (n, _) in enumerate(requests) if n == 1]
    last = max(r for r, (n, _) in enumerate(requests) if n)
    for words, sick in SICK.items():
        one = last if requests[last][0] > 1 else running[3]
        clean, dirty, others = apart(args, one, sick)
        a, b = bits(pinned(clean, 0)), bits(pinned(dirty, sick[0]))
        mine = slice(int(starts[one]), int(starts[one + 1]))
        check(f"{name}: request {one} full of {words} changes no other", np.array_equal(a[others], b[others]) and not np.array_equal(a[mine], b[mine]))
    if load != LONG:
        for seed, kept in enumerate((running[0], running[-1], last) if requests[last][0] > 1 else (running[0], running[-1])):
            new, mixed, mine = beside_others(s, requests, kept, args, 1000 + seed)
            was = got[int(starts[kept]) : int(starts[kept + 1])]
            check(f"{name}: request {kept} ({len(was)} rows) keeps every bit when all others are changed", alike(bits(pinned(new, 0, 2 + seed))[mine], was))
            plant(f"{name}: a page of another in request {kept}, all others changed", not alike(bits(pinned(mixed, 0, 2 + seed))[mine], was))
    if s.window and load == LONG:
        outside, rows = loud(args, s.window)
        within = sum((int(lens[r]) - int(starts[r + 1] - starts[r]) - s.window + 1) % s.C != 0 for r in range(len(requests)) if int(starts[r]) in rows)
        check(f"{name}: the position {s.window} before a row changes no bit ({len(rows)} requests, the window of {within} begins inside a page)", within > 16 and np.array_equal(bits(pinned(outside))[:live], got))
        inside, marked = loud(args, s.window - 1)
        seen, theirs_seen = pinned(inside), plain(inside)
        felt = [t for t in range(live) if not np.array_equal(bits(seen)[t], got[t])]
        far = furthest(seen, theirs_seen, limit(inside), starts)
        check(f"{name}: the position {s.window - 1} before a row is seen by that row and by no other ({len(marked)} requests)", len(marked) > 16 and felt == sorted(marked) and far <= 1, f"furthest {far:.2f} of its limit")
        for w, a, right in ((s.window + 1, outside, plain(outside)), (s.window - 1, inside, theirs_seen)):
            if f"a window of {w}" in run:
                far = furthest(pinned(a, by=f"a window of {w}"), right, limit(a), starts)
                plant(f"{name}: a window of {w}", far > 1, far)
    if load == CROSSING:
        quiet, marked, see = crossing(args, last, s.window)
        a, b, right = bits(pinned(quiet)), pinned(marked), plain(marked)
        felt = [t for t in range(live) if not np.array_equal(a[t], bits(b)[t])]
        far = furthest(b, right, limit(marked), starts)
        check(f"{name}: position 0 is seen by its rows up to position {s.window - 1}, {len(see)} of {requests[last][0]}, and by no later one", felt == see and far <= 1, f"furthest {far:.2f} of its limit")
        for w in (s.window + 1, s.window - 1):
            if f"a window of {w}" in run:
                a, b = (bits(pinned(x, by=f"a window of {w}")) for x in (quiet, marked))
                noticed = [t for t in range(live) if not np.array_equal(a[t], b[t])]
                plant(f"{name}: a window of {w}, position 0 is seen by {len(noticed)} rows", noticed != see)
    if load == FULL:
        changed = got.copy()
        changed[s.R // 2, 0, 0] ^= 1
        plant(f"{name}: one last bit of a call", not np.array_equal(changed, got))
        plant(f"{name}: one bit of the pool", not bool(same_pool(again.at[s.P // 2, 5, 1, 1, 7].set(again[s.P // 2, 5, 1, 1, 7] ^ 1), given[1])))
        faults = {
            "a page of another request": (q, pool, pages.at[20, 5].set(pages[21, 4]), lens, starts),
            "the two key heads exchanged": (q, pool[:, :, :, ::-1], pages, lens, starts),
            "keys taken for values": (q, pool[:, :, ::-1], pages, lens, starts),
        }
        found = {n: pinned(a) for n, a in faults.items()} | ({"divisor 128": run["divisor 128"](*given)} if s.R == 32 else {})
        for fault, answers in found.items():
            far = furthest(answers, want, allowed, starts)
            plant(f"{name}: {fault}", far > 1, far)


def timed(s: pins.Size, run: dict, load: str) -> None:
    """The time of a call. Nothing else runs beside it."""
    args = made(s, load)
    given, theirs = placed(s, args), placed(s, turned(args)) if "upstream's order" in run else None
    took = {n: [] for n in ("pinned", "upstream's order", "upstream's blocks", "empty") if f"loop, {n}" in run}
    for turn in range(ROUNDS + 1):  # the first one warms up
        for n in [*took, *reversed(took)]:
            args = theirs if n == "upstream's order" else given
            start = time.perf_counter()
            run[f"loop, {n}"](*args).block_until_ready()
            if turn:
                took[n].append((time.perf_counter() - start) / CALLS * 1e6)
    empty = statistics.median(took.pop("empty"))
    us = ", ".join(f"{n} {statistics.median(t) - empty:.1f} ({min(t) - empty:.1f} to {max(t) - empty:.1f})" for n, t in took.items())
    say(f"TIME | {'window of ' + str(s.window) if s.window else 'whole text'}, {s.R} rows, {load}: us a call: {us}")


def main() -> int:
    sizes = asked()
    if COMPILE:
        with seen_as(TARGETS[TARGET]) as devices, mock.patch.object(tpu_custom_call, "ir_version_override", lambda: BODY_VERSION):
            made = 0
            for s, run in zip(sizes, compiled(sizes, devices[0]), strict=True):
                for name, program in run.items():
                    say(f"compiled for {TARGET} | {s.name} | {name} | {program.memory_analysis().temp_size_in_bytes / 2**20:.1f} MiB temporary")
                    made += 1
        print(f"{made} programs of {len(sizes)} sizes compiled for {TARGET}")
        return 0
    chip = jax.devices()[0]
    say(f"{chip.device_kind}, jax {jax.__version__}{', A REHEARSAL: a twin stands for the kernel' if CPU else ''}")
    if not CPU and chip.device_kind != KIND:
        say(f"NOT SHOWN: no {KIND}")
        return 2
    checks, unseen, planted = [], [], []

    def check(what, good, told=""):
        checks.append(bool(good))
        say(f"{'right' if good else 'WRONG'} | {what}{'; ' + told if told else ''}")

    def plant(what, seen, far=None):
        planted.append(what)
        unseen.extend([] if seen else [what])
        say(f"{'seen' if seen else 'NOT SEEN'} | planted: {what}{'' if far is None else f', furthest {far:.1f} of its limit'}")

    # the form of a Pallas body that the pinned libtpu reads, as in the pinned texts; it is asked for while a kernel is traced
    body = contextlib.nullcontext() if CPU else mock.patch.object(tpu_custom_call, "ir_version_override", lambda: BODY_VERSION)
    # one function for the whole run, also for `limits`: it is compiled once a shape
    quick = mock.patch.object(twin, "attend_paged_read", by_request if CPU and "--twin" not in sys.argv else jax.jit(twin.attend_paged_read, static_argnames=("divisor", "window", "keys_before_values")))
    done = 0
    sizes = sizes[::-1]  # the window first, so that a stop by the clock leaves the most behind it
    if CPU:  # a pool and a table with room for the longest request here
        sizes = [dataclasses.replace(s, M=32, P=2048) for s in sizes]
    with body:
        runs = compiled(sizes, chip)
    say(f"{sum(map(len, runs))} programs compiled")

    def one(s, run, load):
        # a chip multiplies f32 numbers in 16 bits unless it is told otherwise: the twin is told
        with jax.default_matmul_precision("highest"):
            judged(s, run, load, check, plant)

    # The host's part of a step is seconds, the chip's is none: three steps are judged side by side. More have no room for their pools on a chip.
    with quick, futures.ThreadPoolExecutor(3) as threads:
        for s, parts in [(s, [threads.submit(one, s, run, load) for load in loads(s)]) for s, run in zip(sizes, runs, strict=True)]:
            for part in parts:
                part.result()
            done += 1
            say(f"judged | {s.name}, {len(parts)} steps")
        for s, run in zip(sizes, runs, strict=True):
            for load in (FULL, LONG):
                timed(s, run, load)
    print(f"Gemma's attention on the chip: {sum(checks)} of {len(checks)} right, {len(planted) - len(unseen)} of {len(planted)} planted faults seen, {done} of {len(sizes)} sizes{'; A REHEARSAL' if CPU else ''}")
    if not all(checks):
        return 1
    return 0 if checks and planted and not unseen and done == len(sizes) else 2


if __name__ == "__main__":
    sys.exit(main())
