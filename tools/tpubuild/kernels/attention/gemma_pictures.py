"""Gemma 3's attention in a step that holds pictures (`kernel.attend_runs_read`): right against the authors' rule, which is worked out here from the requests and their pictures and not from the runs that the kernel is told.

    python -m kernels.attention.gemma_pictures [512 | 1024] [window | whole]     on one v6e chip: the pinned sizes, by the checks below, then the time of a call beside the text's own
    python -m kernels.attention.gemma_pictures --small [window | whole]          without a chip: the kernel itself in Pallas's interpret mode, pictures of 16 rows
    python -m kernels.attention.gemma_pictures --compile                          without a chip: the pinned sizes compile for v6e

The authors' rule: a row sees the positions up to its own, with a window the last `window` of them, and besides every row of its own picture.
The call makes its runs of the requests' tables itself (`kernel.runs_of`); they are held against those that are laid here.
Planted: a picture's rows see as text does; a picture cut in two; two pictures taken for one; a row of a picture that is stored after the read; a page of another request."""
import dataclasses
import functools
import statistics
import sys
import time
from unittest import mock

SMALL, COMPILE = "--small" in sys.argv, "--compile" in sys.argv
if SMALL:
    sys.argv.append("--cpu")  # `gemma.py` reads it: no chip is asked for
from kernels.attention import gemma  # noqa: E402  says to JAX what it runs on
from kernels.attention.gemma import say  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax._src import tpu_custom_call  # noqa: E402
from jax.sharding import make_single_device_sharding  # noqa: E402

from kernels.attention import cases, kernel, pins, twin  # noqa: E402
from tpubuild.lower import BODY_VERSION  # noqa: E402
from tpubuild.targets import TARGETS, seen_as  # noqa: E402

TEXT, PICTURE = 0, 1


@dataclasses.dataclass(frozen=True)
class Request:
    """`before` tokens are kept, `old` the pictures among them, (first position, rows). `rows`: the step's own, (kind, count) one after another."""

    before: int
    rows: tuple[tuple[int, int], ...]
    old: tuple[tuple[int, int], ...] = ()

    @property
    def end(self) -> int:
        return self.before + sum(n for _, n in self.rows)

    def pictures(self) -> np.ndarray:
        """For each position 0 or the number of its picture."""
        found, at = np.zeros(self.end, np.int32), self.before
        spans = list(self.old)
        for kind, n in self.rows:
            spans += [(at, n)] if kind == PICTURE else []
            at += n
        for i, (first, n) in enumerate(spans):
            found[first : first + n] = i + 1
        return found


one = lambda before: Request(before, ((TEXT, 1),))  # noqa: E731
IDLE = Request(0, ())


def steps(s: pins.Size, p: int) -> dict[str, list[Request]]:
    """`p`: the rows of a picture. The lengths say themselves by the window and a page."""
    w, c = 3 * p if SMALL else 1024, s.C
    long = (s.M * c - 4 * p if SMALL else 24_600) if not s.window else 3 * w
    found = {
        "a picture between text, behind a long text": [one(w + 9), one(5), Request(w + w // 2 + 7, ((TEXT, 5), (PICTURE, p), (TEXT, 9))), IDLE, one(long)],
        "a picture alone, before and behind running requests": [one(w + 1), one(2 * w), Request(w + c // 2 + 3, ((PICTURE, p),)), one(w + c), one(2 * w + 3)],
        "a picture that crosses the window's length": [Request(w - p // 2, ((PICTURE, p),)), one(7)],
        "a text that begins with a picture": [Request(0, ((TEXT, 4), (PICTURE, p), (TEXT, 1))), one(1), Request(0, ((PICTURE, p // 2),)) if SMALL else one(3)],
        "a picture behind an older one": [one(c), Request(3 * p, ((TEXT, 11), (PICTURE, p)), ((c // 2, p),))],
        "text behind a picture of the step before": [Request(p + 20, ((TEXT, p // 2 + 3),), ((20, p),)), Request(p + 4, ((TEXT, 1),), ((3, p),)), IDLE, Request(9, ((PICTURE, p),)), one(3)],
        "a picture that ends a full step": [one(c), Request(w - 9, ((TEXT, s.R - p - 1), (PICTURE, p)))],
        "a picture that begins a full step": [Request(w + 3, ((PICTURE, p), (TEXT, s.R - p - 2))), one(c), one(w + 2)],
        "text alone": [one(c), Request(w, ((TEXT, p + 3),)), one(w + 5)],
    }
    if s.R >= 3 * p + 30:
        found["two pictures back to back and one elsewhere"] = [Request(w + 5, ((TEXT, 2), (PICTURE, p), (PICTURE, p), (TEXT, 3))), one(w), Request(2 * c, ((PICTURE, p),)), one(4)]
    if not SMALL:
        found["many running, long texts"] = [*(one(20_000 + 37 * i if not s.window else 2 * w + 5 * i) for i in range(17)), Request(long, ((TEXT, 40), (PICTURE, p), (TEXT, 30)))]
    for name, requests in found.items():
        assert sum(n for r in requests for _, n in r.rows) <= s.R and all(r.end <= s.M * c for r in requests), name
    return found


def made(s: pins.Size, requests: list[Request], seed: int, joined: bool = False, small: int | None = None):
    """(q, pool, pages, lens, starts, high) as the host lays them, the same with the tables of the runs and `picture`, and the row numbers of each request with the pages that have left its list. `joined`: neighbouring pictures
    of a request have one end, which is wrong. The pool has `small` pages."""
    draw, pages_of = gemma.Draw(seed), small or s.P
    word = lambda *shape: np.array(jnp.asarray(draw.normal(shape), jnp.bfloat16)).view(np.uint16)
    pool = np.full((pages_of, s.C, 2, 2, 128), 0x7FC0, np.uint16)
    free = list(1 + draw.permutation(pages_of - 1))
    tables = lambda n: (np.zeros((n, s.M), np.int32), np.zeros(n, np.int32), np.zeros(n + 1, np.int32))  # noqa: E731
    pages, lens, starts = tables(s.Q)
    (run_pages, run_lens, run_starts), picture = tables(s.Q + kernel.RUNS_MORE), np.zeros(s.Q + kernel.RUNS_MORE, bool)
    high = draw.places.integers(0, 5, s.R).astype(np.int32)  # rows of nobody hold anything
    run = row = 0
    where, gone = [], []
    for i_, r in enumerate(requests):
        dropped = max(0, r.before + 1 - s.window) // s.C if s.window and r.rows else 0
        have = np.arange(dropped * s.C, r.end)
        own = np.array([free.pop() for _ in range(-(-r.end // s.C) - dropped)], np.int32)
        if len(have):
            pool[own[have // s.C - dropped], have % s.C] = word(len(have), 2, 2, 128)
        pages[i_, : len(own)], lens[i_], starts[i_ + 1] = own, r.end - dropped * s.C, row + r.end - r.before
        cut = [list(x) for x in r.rows]
        if joined:
            for i in range(len(cut) - 1, 0, -1):
                if cut[i][0] == cut[i - 1][0] == PICTURE:
                    cut[i - 1][1] += cut.pop(i)[1]
        at = r.before
        where.append(np.arange(row, row + r.end - r.before))
        gone.append(dropped)
        for kind, n in cut:
            at += n
            run_pages[run, : len(own)], run_lens[run], picture[run] = own, at - dropped * s.C, kind == PICTURE
            high[row : row + n] = at if kind == PICTURE else np.arange(at - n, at) + 1
            run, row = run + 1, row + n
            run_starts[run] = row
    run_starts[run:] = starts[len(requests) :] = row
    q = 2 * draw.normal((s.R, 4, 128))
    q[row:] = np.nan
    both = jnp.asarray(q, jnp.bfloat16), jnp.asarray(pool)
    return (*both, *map(jnp.asarray, (pages, lens, starts, high))), (*both, *map(jnp.asarray, (run_pages, run_lens, run_starts, picture))), where, gone


def by_authors(s: pins.Size, requests, where, gone, args) -> np.ndarray:
    """The answers, request by request, by the authors' mask. In numpy, with 32 bits."""
    q, pool, pages = (np.asarray(a) for a in args[:3])
    out = np.zeros(q.shape, np.float32)
    for run, (r, rows, dropped) in enumerate(zip(requests, where, gone)):
        if not len(rows):
            continue
        at = np.arange(dropped * s.C, r.end)
        held = pool[pages[run][at // s.C - dropped], at % s.C].view(jnp.bfloat16).astype(np.float32)
        ids = r.pictures()
        own = np.arange(r.before, r.end)
        seen = at[None] <= own[:, None]
        if s.window:
            seen &= at[None] > own[:, None] - s.window
        seen |= (ids[own][:, None] == ids[at][None]) & (ids[own][:, None] > 0)
        for h in range(4):
            score = np.where(seen, q[rows, h].astype(np.float32) @ held[:, 0, h // 2].T * s.divisor**-0.5, -np.inf)
            weight = np.exp(score - score.max(axis=1, keepdims=True))
            out[rows, h] = weight / weight.sum(axis=1, keepdims=True) @ held[:, 1, h // 2]
    return out


def judged(s: pins.Size, run, blocks: dict, p: int, check, plant) -> None:
    store = f"{'window' if s.window else 'whole text'}, {s.R} rows"
    bits = lambda x: np.asarray(x).view(np.uint16)
    for i, (name, requests) in enumerate(steps(s, p).items()):
        needed = 2 + sum(-(-r.end // s.C) for r in requests)
        few = s.P if SMALL else min(-(-needed // 512) * 512, s.P)
        args, told, where, gone = made(s, requests, 100 + i, small=few)
        live, starts, flags = int(args[4][-1]), told[4], np.asarray(told[5])
        made_runs, there = tuple(map(np.asarray, kernel.runs_of(*args[2:]))), np.diff(starts) > 0
        alike = lambda mine: np.array_equal(mine[2], starts) and all(np.array_equal(a[there], np.asarray(b)[there]) for a, b in zip((mine[0], mine[1], mine[3]), (told[2], told[3], told[5])))  # noqa: E731, B023
        check(f"{store}, {name}: the call's own runs are those that are laid here, {int(there.sum())} runs, {int(flags.sum())} of them pictures", alike(made_runs))
        if flags.any():
            for word, at in (("first", int(starts[np.flatnonzero(flags)[0]])), ("last", int(starts[np.flatnonzero(flags)[-1] + 1]) - 1)):
                torn = args[5].at[at].add(1 if word == "last" else -1)
                plant(f"{store}, {name}: the {word} row of a picture has another end than the rest", not alike(tuple(map(np.asarray, kernel.runs_of(*args[2:5], torn)))))
        span = slice(0, max(1, min(-(-int(args[3].max()) // (16 * s.C)) * 16, s.M)))
        short = lambda a: (*a[:2], a[2][:, span], *a[3:])  # noqa: E731, B023
        put = (lambda a: a) if SMALL else (lambda a: gemma.placed(s, a))  # noqa: E731
        want, got = by_authors(s, requests, where, gone, args), run(*put(args))
        limit = cases.limits(*short(told), **blocks, divisor=s.divisor, window=s.window, keys_before_values=True, chip=not SMALL)
        far = cases.furthest(got, want, limit, starts)
        check(f"{store}, {name}: {live} rows, {int(there.sum())} runs, against the authors' rule: furthest {far:.2f} of its limit", far <= 1)
        plain = twin.attend_paged_read(*short(told), divisor=s.divisor, window=s.window, keys_before_values=True)
        far = cases.furthest(plain, want, limit, starts)
        check(f"{store}, {name}: the twin that is told the runs, too: {far:.2f}", far <= 1)
        same = np.array_equal(bits(run(*put(args)))[:live], bits(got)[:live])
        check(f"{store}, {name}: twice the same bits", same)
        if not flags.any():
            continue
        far = cases.furthest(run(*put((*args[:5], jnp.arange(s.R, dtype=jnp.int32)))), want, limit, starts)
        plant(f"{store}, {name}: a picture's rows see as text does: {far:.0f} times the limit", far > 1)
        first = int(np.flatnonzero(flags)[0])
        # A picture that a step holds in part: its first rows see up to the cut, and nothing says so. A scheduler has to make that impossible.
        a, b = int(starts[first]), int(starts[first + 1])
        cut = args[5].at[a : (a + b) // 2].add((a + b) // 2 - b)
        far = cases.furthest(run(*put((*args[:5], cut))), want, limit, starts)
        plant(f"{store}, {name}: a picture cut in two: {far:.0f} times the limit", far > 1)
        owner = next(j for j, rows in enumerate(where) if len(rows) and rows[0] <= int(starts[first]) <= rows[-1])
        neighbour = next((j for j, rows in enumerate(where) if len(rows) and j != owner), None)
        if neighbour is not None:
            mixed = args[2].at[owner, max((int(told[3][first]) - 1) // s.C - 1, 0)].set(args[2][neighbour, 0])  # a full page that the picture's rows see
            far = cases.furthest(run(*put((*args[:2], mixed, *args[3:]))), want, limit, starts)
            plant(f"{store}, {name}: a page of another request: {far:.0f} times the limit", far > 1)
        # The last row of the picture is made loud for its first one: the first sees it, and an old row in its place is told.
        a, b = int(starts[first]), int(told[3][first]) - 1
        q, pool = np.asarray(args[0]), np.asarray(args[1]).copy()
        place = int(told[2][first, b // s.C]), b % s.C
        pool[*place, 0], pool[*place, 1] = np.array(jnp.asarray(2 * q[a, ::2].astype(np.float32), jnp.bfloat16)).view(np.uint16), np.array(jnp.asarray(100, jnp.bfloat16)).view(np.uint16)
        loud = (args[0], jnp.asarray(pool), *args[2:])
        right, seen = by_authors(s, requests, where, gone, loud), run(*put(loud))
        allowed = cases.limits(*short((*loud[:2], *told[2:])), **blocks, divisor=s.divisor, window=s.window, keys_before_values=True, chip=not SMALL)
        far = cases.furthest(seen, right, allowed, starts)
        check(f"{store}, {name}: the picture's first row sees its last one: {far:.2f} of the limit, answers of {np.abs(np.asarray(seen)[a].astype(np.float32)).max():.0f}", far <= 1 and np.abs(right[a]).max() > 50)
        far = cases.furthest(got, right, allowed, starts)
        plant(f"{store}, {name}: that row stored after the read: {far:.0f} times the limit", far > 1)
        if name.startswith("two pictures"):
            wrong, *_ = made(s, requests, 100 + i, joined=True, small=few)
            far = cases.furthest(run(*put(wrong)), want, limit, starts)
            plant(f"{store}, {name}: the two taken for one: {far:.0f} times the limit", far > 1)
        if s.window and name.startswith("a picture alone"):
            outside, _ = cases.loud(args[:5], s.window)  # each request here has one run
            marked, rows = cases.loud(args[:5], s.window - 1)
            check(f"{store}, {name}: the position {s.window} before each run's first row changes no bit", np.array_equal(bits(run(*put((*outside, args[5]))))[:live], bits(got)[:live]))
            after = bits(run(*put((*marked, args[5]))))
            felt = [t for t in range(live) if not np.array_equal(after[t], bits(got)[t])]
            check(f"{store}, {name}: the position {s.window - 1} before is seen by that row alone, {len(rows)} runs", felt == sorted(rows))
        if s.window and name.startswith("a picture that crosses"):
            quiet, marked, see = gemma.crossing(args[:5], owner, s.window)
            a, b = (bits(run(*put((*x, args[5])))) for x in (quiet, marked))
            felt = [t for t in range(live) if not np.array_equal(a[t], b[t])]
            check(f"{store}, {name}: position 0 is seen by its rows up to position {s.window - 1}, {len(see)} of {p}, and by no later one", felt == see)


def timed(s: pins.Size, compiled_loop, text_loop) -> None:
    """A call with a picture beside the text's own call of the same rows, by turns."""
    long = 24_600 if not s.window else 2_500
    for name, runs in {"7 running, a request with a picture": [*(one(long + 9 * i) for i in range(7)), Request(long, ((TEXT, 90), (PICTURE, 256), (TEXT, 90)))],
                       "31 running, a request with a picture": [*(one(long + 9 * i - 200) for i in range(31)), Request(long, ((TEXT, 90), (PICTURE, 256), (TEXT, 90)))]}.items():
        args, *_ = made(s, runs, 5)
        whole = [dataclasses.replace(r, rows=((TEXT, r.end - r.before),)) for r in runs]
        text, *_ = made(s, whole, 5)  # the same tables, and no picture in `high`
        took = {"with a picture": [], "the text's call": []}
        for turn in range(5):
            for which in [*took, *reversed(took)]:
                call, given = (compiled_loop, args) if which == "with a picture" else (text_loop, text[:5])
                start = time.perf_counter()
                call(*given).block_until_ready()
                if turn:
                    took[which].append((time.perf_counter() - start) / gemma.CALLS * 1e6)
        say(f"TIME | {'window' if s.window else 'whole text'}, {s.R} rows, {name}: us a call: " + ", ".join(f"{n} {statistics.median(x):.1f} ({min(x):.1f} to {max(x):.1f})" for n, x in took.items()))


def main() -> int:
    good, seen = [], []

    def check(what, right):
        good.append(bool(right))
        say(f"{'right' if right else 'WRONG'} | {what}")

    def plant(what, there):
        seen.append(bool(there))
        say(f"{'seen' if there else 'NOT SEEN'} | planted: {what}")

    windows = [w for w, n in ((1024, "window"), (0, "whole")) if n in sys.argv] or [1024, 0]
    if SMALL:
        from tests.test_attention import interpreted

        for window in windows:
            for pictures in ((16, 32, 16, 16), (8, 32, 4, 16)):
                s = pins.Size("v6e", H=4, G=2, D=128, C=16, R=80, Q=16, M=12, P=160, running=(1, 64, 1, 64), prompts=(8, 32, 4, 16), divisor=168, window=48 if window else 0, keys_before_values=True)
                blocks = s.blocks | dict(pictures=pictures)
                say(f"the kernel itself, interpreted; pictures of 16 rows by {pictures}")
                judged(s, lambda *a: interpreted(kernel.attend_runs_read, *a, **blocks, **s.form), blocks, 16, check, plant)  # noqa: B023
        chip = "the kernel itself, interpreted at small sizes"
    else:
        numbers = [int(a) for a in sys.argv[1:] if a.isdigit()] or [512, 1024]
        sizes = [s for s in pins.GEMMA_PICTURES if s.R in numbers and s.window in windows]
        form = lambda s: functools.partial(kernel.attend_runs_read, pictures=pins.PICTURE, **{n: w for n, w in s.told.items() if w})  # noqa: E731
        text = lambda s: functools.partial(kernel.attend_paged_read, **{n: w for n, w in s.told.items() if w})  # noqa: E731
        with mock.patch.object(tpu_custom_call, "ir_version_override", lambda: BODY_VERSION):
            def compiled(device):
                at = make_single_device_sharding(device)
                shapes = lambda s: [jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=at) for a in (*s.shapes(), jax.ShapeDtypeStruct((s.R,), jnp.int32))]  # noqa: E731
                return {s: [jax.jit(f).lower(*a).compile() for f, a in ((form(s), shapes(s)), (gemma.repeated(form(s)), shapes(s)), (gemma.repeated(text(s)), shapes(s)[:5]))] for s in sizes}

            if COMPILE:
                with seen_as(TARGETS["v6e-1"]) as devices:
                    for s, (made_, *_) in compiled(devices[0]).items():
                        room = made_.memory_analysis().temp_size_in_bytes / 2**20
                        check(f"compiles for v6e | {s.name} | {room:.1f} MiB inside", room < 100)
                print(f"{sum(good)} of {len(sizes)} sizes compile for v6e")
                return 0 if all(good) else 1
            device = jax.devices()[0]
            say(f"{device.device_kind}, jax {jax.__version__}")
            if device.device_kind != gemma.KIND:
                say(f"NOT SHOWN: no {gemma.KIND}")
                return 1
            programs = compiled(device)
        say(f"{len(programs)} sizes compiled")
        quick = mock.patch.object(twin, "attend_paged_read", jax.jit(twin.attend_paged_read, static_argnames=("divisor", "window", "keys_before_values")))
        for s, (_, *loops) in programs.items():
            timed(s, *loops)
        for s, (call, *_) in programs.items():
            with quick, jax.default_matmul_precision("highest"):
                judged(s, call, s.blocks | dict(pictures=pins.PICTURE), 256, check, plant)
        chip = "on the chip"
    passed = good and seen and all(good) and all(seen)
    print(f"Gemma's attention with pictures, {chip}: {sum(good)} of {len(good)} right, {sum(seen)} of {len(seen)} planted faults seen: {'PASSED' if passed else 'FAILED'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
