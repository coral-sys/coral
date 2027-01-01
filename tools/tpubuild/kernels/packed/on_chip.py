"""`python -m kernels.packed.on_chip prepare DIR REAL`: the experts' cases and the twin's answers into DIR, without a chip. REAL is a folder with the
published bytes of one expert and one FP8 weight.
`python -m kernels.packed.on_chip run DIR`: every text of DIR on one chip: first right or wrong, N of M numbers within limits that stand in
`wanted.npz` or come from `twin.py`, then the planted faults, then the times. `rehearse DIR`: the same on a CPU with few calls and, but for one form, 32 rows alone.
Exit 1 if anything is wrong, a fault is not found, or something was not run."""
import concurrent.futures
import functools
import hashlib
import json
import pathlib
import statistics
import sys
import time

import numpy as np
from ml_dtypes import bfloat16

from kernels.packed import cases, texts, twin

WIDE, INNER, COUNT, FIRST = texts.WIDE, texts.INNER, texts.COUNT, texts.FIRST
#: The place on the chip where the published expert stands among the drawn ones.
REAL_AT = 9
#: Seconds after which no further timing begins.
ENOUGH = 210


def real_expert(folder: pathlib.Path):
    get = lambda name, *shape: np.fromfile(folder / name, np.uint8).reshape(shape)
    up = [np.concatenate([get(f"w{n}.{kind}", INNER, size) for n in (1, 3)]) for kind, size in (("weight", WIDE // 2), ("scale", WIDE // 32))]
    return (*up, get("w2.weight", WIDE, INNER // 2), get("w2.scale", WIDE, INNER // 32))


def weights_of(kind: str, folder: pathlib.Path) -> list:
    """Whole numbers alone are drawn here, so every host draws the same bytes."""
    rng = np.random.default_rng(11 if kind == "one a row" else 12)
    if kind == "one a row":
        return [*cases.one_a_row(rng, COUNT, 2 * INNER, WIDE, range(COUNT)), *cases.one_a_row(rng, COUNT, WIDE, INNER, range(COUNT), 1)]
    made = [*cases.drawn_fp4(rng, COUNT, 2 * INNER, WIDE), *cases.drawn_fp4(rng, COUNT, WIDE, INNER)]
    for w, real in zip(made, real_expert(folder)):
        w[REAL_AT] = real
    return made


def digest(weights) -> str:
    return hashlib.sha256(b"".join(hashlib.sha256(w).digest() for w in weights)).hexdigest()


#: name -> rows, weights, choice
CASES = {
    "one-a-row-32": (32, "one a row", "here"),
    "even-32": (32, "drawn", "even"),
    "here-32": (32, "drawn", "here"),
    "even-512": (512, "drawn", "even"),
    "here-512": (512, "drawn", "here"),
}


def rows_and_choice(name: str) -> list:
    rows, kind, choice = CASES[name]
    rng = np.random.default_rng([rows, len(kind), len(choice)])
    x = cases.rows_of(rng, rows, WIDE, size=(-2, 2) if kind == "one a row" else (-7, 1))
    ids, shares = cases.choices(rng, rows, choice, count=COUNT, experts=texts.EXPERTS, first=FIRST, chosen=texts.CHOSEN)
    if name == "here-32":
        # From row 16 on the published expert alone, the other choices on other chips; before it, among others.
        ids[8:16, 0] = FIRST + REAL_AT
        ids[16:] = (FIRST + COUNT + np.arange(6 * 16) % 64).reshape(16, 6)
        ids[16:, 3] = FIRST + REAL_AT
    return [x, ids, shares]


def prepare(folder: pathlib.Path, real: pathlib.Path) -> int:
    weights = {kind: weights_of(kind, real) for kind in ("one a row", "drawn")}
    kept = {f"digest {kind}": np.array(digest(w)) for kind, w in weights.items()}

    def one(name):
        begin, given = time.time(), rows_and_choice(name)
        for pieces in (1, 2) if CASES[name][0] == 512 and "even" in name or name == "here-32" else (1,):
            want, off = twin.experts(*given, *weights[CASES[name][1]], first=FIRST, pieces=pieces)
            near = want.astype(np.float32)
            # The limit in 16 bits, never above it but by its last digit, and with what the 32 bits of the answer took.
            kept[f"{name} want"], kept[f"{name} off{pieces}"] = near, (off + np.abs(near - want)).astype(np.float32).astype(bfloat16).view(np.uint16)
        kept[f"{name} x"], kept[f"{name} ids"], kept[f"{name} shares"] = given[0].view(np.uint16), given[1], given[2]
        here = (given[1] >= FIRST) & (given[1] < FIRST + COUNT)
        print(f"{name}: {here.sum()} choices on this chip, {len(np.unique(given[1][here]))} experts, median limit {np.median(off[8:] / np.maximum(np.abs(want[8:]).max(1, keepdims=True), 1e-300)):.1e} of a row's largest, {time.time() - begin:.0f} s", flush=True)

    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        list(pool.map(one, CASES))
    np.savez_compressed(folder / "wanted.npz", **kept)
    return 0


class Chip:
    """Loads texts and calls them."""

    def __init__(self, folder: pathlib.Path):
        import jax
        from jax.extend import backend
        from jaxlib import _jax, xla_client

        self.jax, self.folder, self.device = jax, folder, jax.devices()[0]
        self.client, self.devices = backend.get_backend(), _jax.DeviceList((self.device,))
        options = xla_client.CompileOptions()
        options.num_replicas = options.num_partitions = 1
        options.executable_build_options.device_assignment = xla_client.DeviceAssignment.create(np.array([[self.device.id]]))
        self.options, self.programs = options, {}

    def load(self, names) -> dict:
        """Compiles the texts side by side; name -> why not."""
        failed = {}

        def one(name):
            try:
                self.programs[name] = self.client.compile_and_load((self.folder / f"{name}.mlir").read_text(), self.devices, self.options)
            except Exception as e:
                failed[name] = f"{type(e).__name__}: {str(e)[:300]!r}"

        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            list(pool.map(one, names))
        return failed

    def put(self, arrays) -> list:
        return [self.jax.device_put(a, self.device) for a in arrays]

    def call(self, name, operands):
        return self.programs[name].execute_sharded(operands).disassemble_into_single_device_arrays()[0][0].block_until_ready()


class Told:
    def __init__(self):
        self.right = self.asked = self.found = self.planted = self.unrun = 0

    def judge(self, what, got, want, off):
        right, of, far = cases.judged(got, want, off)
        self.asked, self.right = self.asked + 1, self.right + (right == of)
        print(f"{'RIGHT' if right == of else 'WRONG'} {what}: {right} of {of} numbers within their limits, farthest {far:.1e} of a row's largest", flush=True)

    def fault(self, what, got, want, off):
        right, of, _ = cases.judged(got, want, off)
        self.planted, self.found = self.planted + 1, self.found + (right < of)
        print(f"{'FOUND' if right < of else 'NOT FOUND'} planted, {what}: {of - right} of {of} numbers outside their limits", flush=True)

    def not_run(self, what, why):
        self.unrun += 1
        print(f"NOT RUN {what}: {why}", flush=True)


def fp8_given(rows, outs, ins, least, kind, folder):
    rng = np.random.default_rng([rows, outs, ins, least])
    x = cases.rows_of(rng, rows, ins, least=least)
    if kind == "published":
        return [x, np.fromfile(folder / "wkv.weight", np.uint8).reshape(outs, ins), np.fromfile(folder / "wkv.scale", np.uint8).reshape(outs // 128, ins // 128)]
    return [x, *(cases.fp8_one_a_row if kind == "one a row" else cases.drawn_fp8)(rng, outs, ins)]


def run(folder: pathlib.Path, rehearse: bool) -> int:
    began, told, chip = time.time(), Told(), Chip(folder)
    say = lambda *a: print(*a, flush=True)
    names = list(json.loads((folder / "texts.json").read_text()))
    if rehearse:
        names = [n for n in names if "-r32" in n and ("-again" not in n or "512x4096" in n) or n == "experts-sorted-64-turned-r512"]
    elif chip.device.platform != "tpu":
        sys.exit(f"on_chip: the device is {chip.device}, no chip")
    say(f"chip {chip.device.device_kind}, jax {chip.jax.__version__}, {len(names)} texts")
    wanted = np.load(folder / "wanted.npz")
    with concurrent.futures.ThreadPoolExecutor(12) as pool:
        made = {kind: pool.submit(weights_of, kind, folder) for kind in ("one a row", "drawn")}
        fp8 = {}
        for outs, ins, least in texts.FP8:
            for rows in (32,) if rehearse else texts.ROWS:
                for kind in ("one a row", "drawn", *(["published"] if (outs, ins) == (512, 4096) else [])):

                    def one(rows=rows, outs=outs, ins=ins, least=least, kind=kind):
                        given = fp8_given(rows, outs, ins, least, kind, folder)
                        return given, *twin.fp8(*given, least=least)

                    fp8[rows, outs, ins, least, kind] = pool.submit(one)
        failed = chip.load(names)
        for name, why in failed.items():
            told.not_run(name, why)
        say(f"compiled {len(chip.programs)} of {len(names)} texts at {time.time() - began:.0f} s")
        weights = {}
        for kind, w in made.items():
            if digest(w.result()) != str(wanted[f"digest {kind}"]):
                sys.exit(f"the weights '{kind}' are not those of the twin's answers")
            weights[kind] = {False: chip.put(w.result()), True: chip.put(cases.turned(w.result()))}
        fp8 = {k: v.result() for k, v in fp8.items()}
    say(f"cases ready at {time.time() - began:.0f} s\n== right or wrong")

    of_case = functools.cache(lambda name: chip.put([wanted[f"{name} x"].view(bfloat16), wanted[f"{name} ids"], wanted[f"{name} shares"]]))
    answer = lambda name, pieces=1: (wanted[f"{name} want"].astype(np.float64), wanted[f"{name} off{pieces}"].view(bfloat16).astype(np.float64))
    for case, (rows, kind, _) in CASES.items():
        for form in texts.AT[rows]:
            name, pieces = f"experts-{form}-r{rows}", 2 if form.endswith("exact") else 1
            if form.endswith("ties") or name not in chip.programs or f"{case} off{pieces}" not in wanted:
                continue
            told.judge(f"{name}, case {case}", chip.call(name, [*of_case(case), *weights[kind]["-turned" in form]]), *answer(case, pieces))
    put = {}
    for (rows, outs, ins, least, kind), (given, want, off) in fp8.items():
        put[rows, outs, ins, least, kind] = on = chip.put(given)
        for way in texts.FP8_WAYS:
            name = f"fp8-{outs}x{ins}-l{least}-{way}-r{rows}"
            if name in chip.programs:
                told.judge(f"{name}, {kind}", chip.call(name, on), want, off)
    x = {least: cases.rows_of(np.random.default_rng(least), 32, WIDE, least=least) for least in (33, 42)}
    v = cases.between_of(np.random.default_rng(4), 32, INNER)
    alone = [(f"rounded-l{least}", x[least], twin.mx_row(x[least], least)) for least in x]
    for name, given, want in alone:
        told.judge(f"{name}, the rounding alone", chip.call(f"{name}-even-r32", chip.put([given])), want, 0)
    # A chip's f32 division is not promised to be the nearest number, so a number right on a border may fall either way inside an expert: the limit
    # allows that, and how many fall as the operator says is told apart. In every second row the scale is a power of two and the borders are exact.
    want, off = twin.exact_row(v.astype(np.float64), np.zeros(v.shape))
    off += twin.STORED * (np.abs(want) + off)
    even, away = (chip.call(f"between-{ties}-r32", chip.put([v])) for ties in ("even", "away"))
    told.judge("between, the rounding alone", even, want, off)
    kept = [cases.judged(np.asarray(y)[0::2], want[0::2], 0)[0] for y in (even, away)]
    say(f"BORDERS between, rows with a scale that is a power of two: {kept[0]} of {want[0::2].size} numbers as the operator says, with ties the other way {kept[1]}")

    say("== planted faults")
    for name, given, want in alone:
        told.fault(f"{name}, ties the other way", chip.call(f"{name}-away-r32", chip.put([given])), want, 0)
    told.fault("experts, ties the other way", chip.call("experts-taken-turned-ties-r32", [*of_case("one-a-row-32"), *weights["one a row"][True]]), *answer("one-a-row-32"))
    for case in ("one-a-row-32", "even-32"):
        for way in cases.WAYS:
            bad = cases.planted([None] * 3 + [np.asarray(w) for w in made[CASES[case][1]].result()], way)[3:]
            for form in ("taken", "taken-turned"):
                told.fault(f"experts-{form}, case {case}, {way}", chip.call(f"experts-{form}-r32", [*of_case(case), *chip.put(cases.turned(bad) if "-turned" in form else bad)]), *answer(case))
    for (rows, outs, ins, least, kind), (given, want, off) in fp8.items():
        if rows == 32 and kind != "published":
            # By a block of outputs, for two of these weights are few blocks of inputs wide.
            bad = chip.put([given[0], given[1], np.roll(given[2], 1, axis=0)])
            for way in texts.FP8_WAYS:
                name = f"fp8-{outs}x{ins}-l{least}-{way}-r32"
                told.fault(f"{name}, {kind}, scale one block over", chip.call(name, bad), want, off)
    given, want, off = fp8[32, *texts.FP8[0], "one a row"]
    told.fault("fp8, ties the other way", chip.call("fp8-512x4096-l33-ties-r32", chip.put(given)), want, off)

    say(f"== times, from {time.time() - began:.0f} s on: median ms of a round, each form in two rounds that go through the forms in opposite orders")
    calls = 1 if rehearse else 8
    plans = []
    for rows in (32,) if rehearse else texts.ROWS:
        forms = [f"experts-{f}-r{rows}" for f in ("none", *texts.AT[rows]) if not f.endswith("ties")]
        for choice in ("even", "here"):
            on = {t: [*of_case(f"{choice}-{rows}"), *w] for t, w in weights["drawn"].items()}
            plans.append((f"{choice}-{rows}", [(n, on["-turned" in n]) for n in forms], 1))
    for rows in (32,) if rehearse else texts.ROWS:
        for outs, ins, least in texts.FP8:
            forms = [f"fp8-{outs}x{ins}-{f}-r{rows}-again" for f in ("none", *(f"l{least}-{w}" for w in texts.FP8_WAYS))]
            if least == 33:
                plans.append(("drawn", [(n, put[rows, outs, ins, least, "drawn"]) for n in forms if not rehearse or n in names], texts.TURNS))
    timed = 0
    for what, forms, turns in plans:
        forms = [(n, on) for n, on in forms if n in chip.programs]
        if len(forms) < 2 and rehearse:
            continue
        took = {n: [] for n, _ in forms}
        if time.time() - began > ENOUGH and not rehearse:
            told.not_run(f"times {what} {[n for n, _ in forms]}", f"{ENOUGH} s are over")
            continue
        for order in (forms, forms[::-1]):
            for name, on in order:
                chip.call(name, on)
                times = []
                for _ in range(calls):
                    begin = time.perf_counter()
                    chip.call(name, on)
                    times.append((time.perf_counter() - begin) * 1e3)
                took[name].append(statistics.median(times))
        none = statistics.mean(took[forms[0][0]])
        for name, (one, two) in took.items():
            timed += 1
            say(f"TIME {what} {name}: {one / turns:.4f} {two / turns:.4f} ms, less the call or loop alone {((one + two) / 2 - none) / turns:.4f} ms")
    bad = told.asked - told.right + told.planted - told.found + told.unrun
    say(f"on_chip: {told.right} of {told.asked} comparisons right, {told.found} of {told.planted} planted faults found, {timed} programs timed, {told.unrun} things not run, {time.time() - began:.0f} s")
    return int(bad > 0 or not told.asked or not timed)


if __name__ == "__main__":
    command, folder, *rest = sys.argv[1:]
    folder = pathlib.Path(folder)
    sys.exit(prepare(folder, pathlib.Path(rest[0])) if command == "prepare" else run(folder, command == "rehearse"))
