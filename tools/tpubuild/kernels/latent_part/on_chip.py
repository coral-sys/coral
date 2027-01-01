"""All chips' parts, computed one after another on one chip and put together: `JAX_PLATFORMS=tpu env/run.sh -m kernels.latent_part.on_chip`. The last line is the verdict; exit 0 if all is right.

What is asked is the pinned file itself, the one that a served program holds, compared with its SHA-256 first. Only where a fault is planted in the kernel, and once to compare the bits, is the kernel made of its Python.

The cases of `kernels/latent/on_chip.py`, whose limits and garbage they have, where "the same bits" is said of every part of every chip. Beside them, for each load:
- each part of each chip by itself, the kernel's and the twin's, against the operator over that chip's pages: the largest score, the logarithm of the whole weight, and the values over it;
- every largest score that the kernel hands on is finite, whatever a chip sees;
and planted faults of the dealing and of the putting together."""
import argparse
import contextlib
import functools
import hashlib
import sys
import time
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from jax._src import tpu_custom_call
from jax._src.lib import _jax, xla_client
from jax.extend import backend

from kernels.latent.cases import exact, furthest, step
from kernels.latent.on_chip import Tally, check_faults, check_load, short
from kernels.latent_part import kernel, pins, twin
from tpubuild import calls
from tpubuild.lower import BODY_VERSION


def one_after_another(size, call):
    """What all chips give: `[rows, chips, heads, 2 + value]`, the largest score, the total and the values of each."""

    def run(q, weight, pool, pages, lens, starts):
        here = size.P // size.chips
        parts = [call(q, weight, pool[k * here:(k + 1) * here], pages, lens, starts, jnp.int32(k)) for k in range(size.chips)]
        return np.stack([np.concatenate([np.asarray(largest)[..., None], np.asarray(total)[..., None], np.asarray(values)], -1) for largest, total, values in parts], 1)

    return run


class Dealt:
    """What `check_load` and `check_faults` ask of a kernel."""

    @staticmethod
    def program(size, compiled):
        return one_after_another(size, compiled(size.call()))

    @staticmethod
    def answer(given):
        by_chip = jnp.moveaxis(jnp.asarray(given), 1, 0)
        return np.asarray(kernel.joined(by_chip[..., 0], by_chip[..., 1], by_chip[..., 2:]), np.float32)

    @staticmethod
    def limits(s, meaning):
        found = exact(s, **meaning, in_parts=True)
        return found.answer, found.far

    @staticmethod
    @contextlib.contextmanager
    def too_wide():
        used = kernel._used
        with mock.patch.object(kernel, "_used", lambda latent, rope: used(latent, rope) + 1):
            yield


def module_of(size, name: str, text: str) -> str:
    """A program that is one call of the function `name`, whose text is `text`."""
    words = {"bfloat16": "bf16", "int32": "i32", "uint16": "ui16"}
    ins = ["tensor<" + "x".join([*map(str, a.shape), words[np.dtype(a.dtype).name]]) + ">" for a in size.shapes()]
    outs = ", ".join([f"tensor<{size.R}x{size.H}xf32>"] * 2 + [f"tensor<{size.R}x{size.H}x{size.V}xf32>"])
    return (
        "module @step attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {\n"
        f"func.func public @main({', '.join(f'%a{i}: {t}' for i, t in enumerate(ins))}) -> ({outs}) {{\n"
        f"  %r0:3 = func.call @{name}({', '.join(f'%a{i}' for i in range(len(ins)))}) : ({', '.join(ins)}) -> ({outs})\n"
        f"  return %r0#0, %r0#1, %r0#2 : {outs}\n}}\n{text}}}\n"
    )


def played(size):
    """The pinned file of this size as a call on this process's first chip."""
    (name,) = [k.name for k, s in zip(pins.kernels(), pins.SIZES, strict=True) if s == size]
    text = calls.pinned()[name]
    print(f"asked: {name}, SHA-256 {hashlib.sha256(text.encode()).hexdigest()}", flush=True)
    options = xla_client.CompileOptions()
    options.num_replicas = options.num_partitions = 1
    options.executable_build_options.device_assignment = xla_client.DeviceAssignment.create(np.zeros((1, 1), np.int64))
    made = backend.get_backend().compile_and_load(module_of(size, name, text), _jax.DeviceList((jax.devices()[0],)), options)
    return lambda *args: [one for (one,) in made.execute_sharded(list(args)).disassemble_into_single_device_arrays()]


class Played(Dealt):
    """The same of the pinned files, and of the Python where a fault is planted."""

    planting = False
    made = {}

    @classmethod
    def program(cls, size, compiled):
        if size not in pins.SIZES or cls.planting:
            return Dealt.program(size, compiled)
        if size not in cls.made:
            cls.made[size] = played(size)
        return one_after_another(size, cls.made[size])

    @classmethod
    @contextlib.contextmanager
    def too_wide(cls):
        cls.planting = True
        try:
            with Dealt.too_wide():
                yield
        finally:
            cls.planting = False


def check_the_file(size, load, requests, seed: int, tally: Tally, compiled):
    """The pinned file and the kernel made of its Python, which `times.py` calls, give the same bits."""
    s = step(requests, False, seed=seed, **size.sizes)
    given, live = s.arguments(), np.arange(s.starts[-1])
    a, b = (subject.program(size, compiled)(*given) for subject in (Played, Dealt))
    tally(a.shape == b.shape and np.array_equal(a[live].view(np.uint32), b[live].view(np.uint32)), f"{size.R} rows | {load} | the pinned file and the kernel made of its Python give the same bits")


def by_chip(size, s, meaning):
    """What the operator gives over each chip's positions alone."""
    here = size.P // size.chips
    return [exact(s, **meaning, counts=s.pages // here == k, in_parts=True) for k in range(size.chips)]


def judged(wanted, s, given) -> tuple[bool, str]:
    """Whether all chips' parts are right, each by itself. Where a chip has nothing for a row, dead rows too, its total and its values have to be the number 0; its largest score says
    nothing there and may be minus infinity too. What the caller sums up has to be finite in every live row."""
    parts, worst, right, empty = given.astype(np.float64), 0.0, 0, 0
    for k, want in enumerate(wanted):
        largest, total, values = parts[:, k, :, 0], parts[:, k, :, 1], parts[:, k, :, 2:]
        none = np.isneginf(want.top)
        some = ~none
        empty += int(none.all(1).sum())
        neutral = bool((largest[none] < np.inf).all() and (total[none] == 0).all() and (values[none] == 0).all())
        off = (
            np.abs(largest[some] - want.top[some]) / want.moved[some],
            np.abs(largest[some] + np.log(total[some]) - want.whole[some]) / want.moved[some],
            np.abs(values[some] / total[some][:, None] - want.answer[some]) / want.far[some],
        )
        most = max(float(np.nan_to_num(x, nan=np.inf).max(initial=0)) for x in off)
        worst = max(worst, most)
        right += neutral and most <= 1
    chips = jnp.moveaxis(jnp.asarray(given[: int(s.starts[-1])], jnp.float32), 1, 0)
    finite = all(bool(jnp.isfinite(x).all()) for x in kernel.sums(chips[..., 0], chips[..., 1], chips[..., 2:]))
    return right == len(wanted) and finite, f"{right} of {len(wanted)} chips, at most {worst:.3f} of a limit, {empty} times a chip had nothing for a row"


def finite(given) -> tuple[bool, str]:
    """Whether every largest score that the kernel hands on is a finite number, for every row and head of every chip: dead rows and chips that see nothing too. The caller's text bears more
    (`judged`), but this is the kernel's own contract, and what is proved of the putting together rests on it."""
    largest = given[..., 0]
    count = int(np.isfinite(largest).sum())
    return count == largest.size > 0, f"largest scores finite: {count} of {largest.size}"


def check_parts(size, what: str, s, given, tally: Tally):
    """Each chip's parts by themselves, of the kernel and of the twin."""
    right, said = finite(given)
    tally(right, f"{what} | {said}")
    by_text = jax.jit(functools.partial(twin.attend_latent_part, **size.meaning))
    plain = one_after_another(size, lambda q, weight, pool, pages, lens, starts, chip: by_text(q, weight, pool, *short(pages, lens, starts, size.C), chip))
    wanted = by_chip(size, s, size.meaning)
    for who, parts in (("kernel", given), ("twin", plain(*s.arguments()))):
        right, said = judged(wanted, s, parts)
        tally(right, f"{what} | each chip's three parts, {who}: {said}")


def check_empty_parts(size, load, requests, seed: int, tally: Tally, compiled):
    """Planted: a kernel that hands on another number than 0 where a chip has nothing. A total is at least 1 where it has something."""
    s = step(requests, False, seed=seed, **size.sizes)
    given, wanted = Dealt.program(size, compiled)(*s.arguments()), by_chip(size, s, size.meaning)
    empty = np.stack([np.isneginf(x.top) for x in wanted], 1)
    if not empty.any() or not judged(wanted, s, given)[0]:
        tally(False, f"{size.R} rows | {load} | no empty part to plant in, or the parts are wrong already")
        return
    for name, column, word, passes in (
        ("a total of 1", slice(1, 2), 1.0, False),
        ("a total that is no number", slice(1, 2), np.nan, False),
        ("values of 1", slice(2, None), 1.0, False),
        ("values that are no numbers", slice(2, None), np.nan, False),
        ("a largest score of minus infinity, which is allowed", slice(0, 1), -np.inf, True),
    ):
        wrong = given.copy()
        wrong[..., column][empty] = word
        right, _ = judged(wanted, s, wrong)
        tally(right == passes, f"{size.R} rows | {load} | {'not a fault' if passes else 'planted'}, an empty part with {name}: {'taken' if right else 'refused'}, {int(empty.sum())} empty parts")


def check_minus_infinity(size, load, requests, seed: int, tally: Tally, compiled):
    """Planted: a kernel that hands on minus infinity where a chip has nothing. Only `finite` sees it: the caller's text bears it."""
    s = step(requests, False, seed=seed, **size.sizes)
    with mock.patch.object(kernel, "NOTHING", -np.inf):
        given = Dealt.program(size, compiled)(*s.arguments())
    right, said = finite(given)
    borne = judged(by_chip(size, s, size.meaning), s, given)[0]
    tally(not right and borne, f"{size.R} rows | {load} | planted, a kernel that gives minus infinity for an empty chip: {said}, {'refused' if not right else 'NOT SEEN'}")


def check_dealing(size, load, requests, seed: int, tally: Tally, compiled):
    """The planted faults of the dealing and of the putting together. The same parts put together rightly have to be right."""
    call = compiled(size.call())
    all_parts, here = one_after_another(size, call), size.P // size.chips
    s = step(requests, False, seed=seed, **size.sizes)
    want, limit = Dealt.limits(s, size.meaning)
    given = s.arguments()
    parts = all_parts(*given)
    far = functools.partial(furthest, want=want, limit=limit, s=s)
    right = far(Dealt.answer(parts))
    tally(right <= 1, f"{size.R} rows | {load} | the parts that the faults are planted in, put together: {right:.3f} of the limit")

    def planted(name, change):
        wrong = parts.copy()
        change(wrong)
        off = far(Dealt.answer(wrong))
        tally(off > 1, f"{size.R} rows | {load} | planted, {name}: {off:.1f} limits away")

    # the chip whose part decides most often, and another one
    one, other = np.argsort(np.bincount(parts[: s.starts[-1], :, :, 0].argmax(1).ravel(), minlength=size.chips))[::-1][:2]
    planted("the largest scores left out: each chip's weights as they are", lambda x: x[..., 0].fill(0))
    planted("one chip's total left out of the sum", lambda x: x[:, one, :, 1].fill(0))
    planted("one chip's values left out of the sum", lambda x: x[:, one, :, 2:].fill(0))

    def exchanged(x):
        x[:, [one, other], :, 0] = x[:, [other, one], :, 0]

    planted("two chips' largest scores exchanged", exchanged)

    def of_one(x):
        x[..., 0] = np.where(x[:, one, :, 1] == 0, 0, x[:, one, :, 0])[:, None]

    planted("one chip's largest score taken for all", of_one)

    # a page of the longest request, and an entry of another chip that nobody names, into which it is copied
    r = int(np.argmax(np.diff(s.starts) * (s.lens > size.C)))
    owner = int(s.pages[r, 0]) // here
    to = (owner + 1) % size.chips
    spare = next(p for p in range(to * here, (to + 1) * here) if p and p not in s.named)
    table = s.pages.copy()
    table[r, 0] = spare
    q, weight, pool, pages, lens, starts = given
    copied = pool.at[spare].set(pool[int(s.pages[r, 0])])
    others = [x for x in range(len(s.lens)) if x != r]
    # at whom the changed table says that the page lies: at `to` beside its owner, or for its owner alone, so at nobody
    for name, chip in (("a page dealt to two chips", to), ("a page dealt to no chip", owner)):
        wrong = parts.copy()
        part = call(q, weight, copied[chip * here:(chip + 1) * here], jnp.asarray(table), lens, starts, jnp.int32(chip))
        wrong[:, chip] = np.concatenate([np.asarray(part[0])[..., None], np.asarray(part[1])[..., None], np.asarray(part[2])], -1)
        answer = Dealt.answer(wrong)
        off, spared = far(answer, requests=[r]), far(answer, requests=others)
        tally(off > 1 >= spared, f"{size.R} rows | {load} | planted, {name}: its request {off:.1f} limits away, the others {spared:.3f}")


def in_turn(size) -> list[int]:
    """The pages in the order in which new ones are dealt: to one chip after another."""
    here = size.P // size.chips
    return [k * here + e for e in range(here) for k in range(size.chips) if k or e]


def on_one_chip(size) -> list[int]:
    """The pages of the fourth chip alone: all others have none."""
    here = size.P // size.chips
    return list(range(3 * here, 4 * here))


#: rows of the step -> loads: rows and positions of each request, whether they share their first page, and how the pages are dealt. A page has 256 positions.
LOADS = {
    32: {
        "one of 131,072 positions, 8 running": ([(1, 131_072)] + [(1, 1000 + 333 * i) for i in range(8)], False, in_turn),
        **{f"{n} running, 90 to {90 + 113 * (n - 1)} long": ([(1, 90 + 113 * i) for i in range(n)], False, in_turn) for n in (17, 20, 24, 32)},
        "20 running, a prompt's last 12 rows, three without rows": ([(1, 700 + i) for i in range(10)] + [(0, 300), (0, 0)] + [(1, 1200)] * 10 + [(12, 1500), (0, 128)], False, None),
        "at a page's end and first place, one page shared, all on one chip": ([(1, n) for n in (1, 255, 256, 257, 511, 512, 513, 2047, 2048, 2049)] * 2, True, on_one_chip),
    },
    64: {
        "64 running, 100 to 3,880 long": ([(1, 100 + 60 * i) for i in range(64)], False, in_turn),
        "40 running and the last 24 rows of a prompt": ([(1, 300 + 70 * i) for i in range(40)] + [(24, 5000)], False, None),
    },
    128: {
        "128 running, 100 to 2,640 long": ([(1, 100 + 20 * i) for i in range(128)], False, in_turn),
        "60 running and prompts of 40 and 28 rows": ([(1, 300 + 70 * i) for i in range(60)] + [(40, 1024), (28, 4000)], False, None),
    },
    256: {"256 running, 100 to 1,375 long": ([(1, 100 + 5 * i) for i in range(256)], False, in_turn)},
    512: {
        "a full step, 31 running and the last 481 rows of 30,000": ([(1, 700 + 50 * i) for i in range(31)] + [(481, 30_000)], False, in_turn),
        "one prompt of 512 rows": ([(512, 512)], False, in_turn),
        "20 running, prompts of 300 and 150, 8 running, one page shared": (
            [(1, 900 + 7 * i) for i in range(20)] + [(300, 300), (150, 2000)] + [(1, 129 + i) for i in range(8)], True, None,
        ),
        "prompts in pieces that end at a page's end, middle and first place, three without rows": (
            [(100, 1024), (0, 700), (100, 1100), (1, 256), (0, 0), (100, 1025), (120, 128), (0, 128), (57, 4000)], False, None,
        ),
    },
    1024: {
        "a full step, 31 running and the last 993 rows of 12,000": ([(1, 700 + 50 * i) for i in range(31)] + [(993, 12_000)], False, in_turn),
        "24 running and prompts of 125 rows": ([(1, 1000 + 200 * i) for i in range(24)] + [(125, 125 + 1000 * i) for i in range(8)], False, None),
    },
    2048: {"24 running and prompts of 253 rows": ([(1, 1000 + 200 * i) for i in range(24)] + [(253, 253 + 1000 * i) for i in range(8)], False, in_turn)},
}


def check(size, loads, tally: Tally, compiled, repeats: int, subject=Dealt, only=None):
    """All loads and the planted faults, or those of `only`: the numbers of loads, and "planted"."""
    for seed, (load, (requests, shared, deal)) in enumerate(loads.items()):
        if only and str(seed) not in only:
            continue
        s, given = check_load(size, load, requests, shared, seed, tally, compiled, repeats, subject, deal(size) if deal else None)
        check_parts(size, f"{size.R} rows | {load}", s, given, tally)
    plants = [(i, load, requests) for i, (load, (requests, shared, _)) in enumerate(loads.items()) if "three without rows" in load]
    for seed, load, requests in plants if not only or "planted" in only else ():
        check_faults(size, load, requests, seed, tally, compiled, subject)
        check_dealing(size, load, requests, seed, tally, compiled)
        check_empty_parts(size, load, requests, seed, tally, compiled)
        check_minus_infinity(size, load, requests, seed, tally, compiled)


def main() -> int:
    parser = argparse.ArgumentParser(prog="kernels.latent_part.on_chip", description=__doc__)
    parser.add_argument("--only", action="append", help="only the load of this number, from 0, or `planted`: the planted faults, and the pinned file beside the Python's kernel; may be given more than once")
    sizes = pins.asked_for(parser)
    only = parser.parse_args().only
    chip = jax.devices()[0]
    print(f"{chip.device_kind}, jax {jax.__version__}", flush=True)
    if chip.device_kind != pins.CHIP:
        raise SystemExit("another chip than the texts are for")
    tally = Tally()
    for size in sizes:
        start = time.perf_counter()
        check(size, LOADS[size.R], tally, jax.jit, repeats=9, subject=Played, only=only)
        if not only or "planted" in only:
            load, (requests, shared, _) = [x for x in LOADS[size.R].items() if not x[1][1]][-1]
            check_the_file(size, load, requests, 0, tally, jax.jit)
        print(f"{size.name}: {time.perf_counter() - start:.0f} s{', only ' + ' '.join(only) if only else ''}", flush=True)
    print(f"attend_latent_part on the chip, steps of {[(s.R, s.Q) for s in sizes]} rows and requests: {tally.right} of {tally.cases} right")
    return 0 if tally.right == tally.cases > 0 else 1


if __name__ == "__main__":
    with mock.patch.object(tpu_custom_call, "ir_version_override", lambda: BODY_VERSION):
        sys.exit(main())
