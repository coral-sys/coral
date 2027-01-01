"""The picture encoder of Gemma 3 27B that the plan cuts by its patches, beside other programs of it, by numbers and by time: the same pictures and the same weights, and each beside the authors' pass in 32 bits.

    two.py CUT OTHER.. --made-up 2         made-up weights of the real shapes, two layers
    two.py CUT OTHER.. --weights FOLDER    all 27 layers with the checkpoint's weights

Each of CUT and OTHER has `encoder-<layers>.mlir` and `.args`. In CUT the plan says which chip has which patches (`tests/plans/tests/picture_cut_declared.rs`): each chip is given its own run of the positions' rows. In the others all chips are given the same arrays.
Asked: are the eight copies of CUT's rows the same bits; is it as near to the 32-bit pass as `run.py` lets pass; is each fault planted in its arguments farther. How far it is from each other program, and how many numbers are the same bits, is said and not judged, and so are the times.
Exit code: 0 right, 1 WRONG, 2 NOT SHOWN."""
import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from hw.gemma_picture import plain, run
from hw.gemma_picture.drawn import pictures_of

POSITIONS = plain.VISION + "embeddings.position_embedding.weight"
LAYER = plain.VISION + "encoder.layers.0.self_attn."


def laid(program, weights, names=None, runs=lambda chip: chip):
    """The weights `names`, or all, on each chip. Of a weight of which a chip has a run of the rows, chip `c` is given run `runs(c)`."""
    out = {}
    for name, _, shape in program.takes:
        if name in run.GIVEN or names is not None and name not in names:
            continue
        whole = weights[name]
        parts = whole.size // int(np.prod(shape))
        if parts not in (1, run.CHIPS):
            raise SystemExit(f"NOT SHOWN: a chip has 1 of {parts} parts of {name}")
        split = whole.reshape(parts, *shape)
        each = [jax.device_put(split[runs(c) if parts > 1 else 0], d) for c, d in enumerate(program.devices)]
        out[name] = jax.make_array_from_single_device_arrays(shape, program.everywhere, each)
    return out


def times(program, there, pixels, calls):
    """The milliseconds of `calls` calls behind one that is not counted, in order of size."""
    picture = jax.device_put(pixels.reshape([s for n, _, s in program.takes if n == "picture"][0]), program.everywhere)
    out = []
    for kept in jax.block_until_ready([program.place() for _ in range(1 + calls)]):
        begin = time.perf_counter()
        jax.block_until_ready(program.start(there, picture, kept))
        out.append(1000 * (time.perf_counter() - begin))
    return sorted(out[1:])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("texts", type=Path, nargs="+")
    p.add_argument("--weights")
    p.add_argument("--made-up", type=int, default=0)
    p.add_argument("--pictures", type=int, default=2)
    a = p.parse_args()
    if bool(a.weights) == bool(a.made_up) or len(a.texts) < 2:
        raise SystemExit("NOT SHOWN: --weights FOLDER or --made-up LAYERS, and two texts or more")
    begin = time.monotonic()
    said = lambda s: print(f"{time.monotonic() - begin:6.1f} s  {s}", flush=True)
    host = jax.devices("cpu")[0]
    jax.config.update("jax_default_device", host)
    layers = a.made_up or 27
    names = [t.name for t in a.texts]
    takes = [run.held(t / f"encoder-{layers}.args") for t in a.texts]
    if len({frozenset(n for n, _, _ in t) for t, _ in takes}) != 1:
        raise SystemExit("NOT SHOWN: the programs do not take the same weights")
    has = [dict((n, s) for n, _, s in t)[POSITIONS] for t, _ in takes]
    if any(np.prod(has[0]) * run.CHIPS != np.prod(s) for s in has[1:]):
        raise SystemExit("NOT SHOWN: the first text does not give each chip its own positions, or another one does")
    shape = takes[0][1][2]
    weights = run.from_files(a.weights, takes[1][0]) if a.weights else run.made_up(takes[1][0])
    half = {n: jax.device_put(w, host) for n, w in weights.items()}
    full = {n: w.astype(jnp.float32) for n, w in half.items()}
    pictures = pictures_of(a.pictures)
    said(f"{len(weights)} weights, {sum(w.nbytes for w in weights.values())} bytes, {'of the checkpoint' if a.weights else 'made up'}; {len(pictures)} pictures")

    def plainly(pixels, by):
        return np.asarray(plain.encode(jax.device_put(pixels, host), by, layers, "").astype(jnp.float32), np.float64)

    # The host's own passes need no chip, so they go on while the programs are compiled.
    beside, compiling = ThreadPoolExecutor(1), ThreadPoolExecutor(len(a.texts))
    rights = {(name, bits): beside.submit(plainly, pixels, by) for name, pixels in pictures for bits, by in ((32, full), (16, half))}
    made = lambda t: run.Program((a.texts[t] / f"encoder-{layers}.mlir").read_text(), takes[t][0], run.CHIPS)
    programs = list(compiling.map(made, range(len(a.texts))))
    said(f"{len(programs)} programs of {layers} layers are compiled ({', '.join(f'{n} {p.compiled:.0f} s' for n, p in zip(names, programs))}) for {run.CHIPS} chips of {programs[0].devices[0].device_kind}")
    # The others are given the same arrays, so they lie on the chips once.
    there = [laid(programs[0], weights), laid(programs[1], weights)]
    there += there[1:] * (len(programs) - 2)
    said("the weights lie on the chips")
    bad, checks = 0, 0

    def ask(good, what):
        nonlocal bad, checks
        checks += 1
        bad += not good
        said(("ok    " if good else "WRONG ") + what)

    calls = 20 if a.weights else 2
    order = [*range(len(programs)), *reversed(range(len(programs)))]
    for t in order:
        ms = times(programs[t], there[t], pictures[0][1], calls)
        said(f"TIME of one picture, {names[t]}, on each of {run.CHIPS} chips at once, without its upload: median {ms[calls // 2]:.2f} ms, {ms[0]:.2f} to {ms[-1]:.2f}, {calls} runs")
    # All rows of the chips first: they are what needs the chips.
    rows = {name: [p.rows(w, pixels, shape) for p, w in zip(programs, there)] for name, pixels in pictures}
    turned = dict(weights)
    for end in ("weight", "bias"):
        k, v = (f"{LAYER}{x}_proj.{end}" for x in "kv")
        turned[k], turned[v] = weights[v], weights[k]
    first = programs[0]
    planted = {
        "each chip the next one's positions": laid(first, weights, [POSITIONS], lambda c: (c + 1) % run.CHIPS),
        "all chips the first one's positions": laid(first, weights, [POSITIONS], lambda c: 0),
        "keys for values in the first layer": laid(first, turned, [n for n in weights if n.startswith((LAYER + "k_proj", LAYER + "v_proj"))]),
    }
    faulty = {f: run.numbers(first.rows(dict(there[0], **change), pictures[0][1], shape)[0]) for f, change in planted.items()}
    said("the chips have done their part")
    for name, _ in pictures:
        copies = rows[name][0]
        ours = run.numbers(copies[0])
        ask(all(np.array_equal(copies[0], c) for c in copies[1:]), f"{name}: the {len(copies)} copies are the same bits")
        for other, theirs in zip(names[1:], rows[name][1:]):
            d, same = run.distance(ours, run.numbers(theirs[0])), int((copies[0] == theirs[0]).sum())
            said(f"BESIDE {other}, {name}: {same} of {copies[0].size} numbers are the same bits; largest {d[0]:.4g}, mean {d[1]:.4g}")
        right = rights[name, 32].result()
        of, own = run.distance(rights[name, 16].result(), right), run.distance(ours, right)
        rest = "; ".join("{} {:.4g}, {:.4g}".format(n, *run.distance(run.numbers(r[0]), right)) for n, r in zip(names[1:], rows[name][1:]))
        ask(np.isfinite(ours).all() and not run.wrong(own, of), f"{name}: DISTANCE from 32 bits, largest and mean: {names[0]} {own[0]:.4g}, {own[1]:.4g}; {rest}; the authors' 16 bits {of[0]:.4g}, {of[1]:.4g}")
        if name == pictures[0][0]:
            for fault, x in faulty.items():
                d = run.distance(x, right)
                ask(run.wrong(d, of), f"planted, {fault}: largest {d[0]:.4g}, mean {d[1]:.4g}")
    said(f"{checks - bad} of {checks} right, {len(planted)} faults planted")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
