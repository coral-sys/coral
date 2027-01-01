"""Coral's program of Gemma 3 27B's picture encoder beside the authors' pass in 32 bits.

    run.py TEXTS --weights FOLDER       all 27 layers with the checkpoint's weights, on eight chips
    run.py TEXTS --made-up 2            two layers with made-up weights of the real shapes
    run.py TEXTS --weights FOLDER --beside OTHER --pictures 4    the same, and the time of OTHER's text by turns with that of TEXTS
    run.py TEXTS --compile              the text of 27 layers for v6e, without a chip: its memory and its time to compile

TEXTS has `encoder-<layers>.mlir` and `encoder-<layers>.args`, of a program to which all chips are given the same arrays. No test of this tree writes one: the target's encoder is cut by the plan, and `two.py` asks it by the limits and the passes that stand here.
Two drawn pictures or more (`pictures.py`), made 896 x 896. Asked, for each: are the eight copies the same bits; is a second run; how far are the 256 rows from the 32-bit pass, beside the same pass in 16 bits; is every planted fault farther than what is let pass.

**What is let pass, fixed before any run.** The program rounds to 16 bits where the authors' 16-bit pass does, behind each operator, so its distance is of the same kind and no smaller or larger by design. Two passes that round apart differ by chance: the mean distance over 1.4 million numbers hardly, the largest one more. So: the mean distance at most 1.5 times that of the 16-bit pass, the largest at most 3 times.
No fixed limit beside it: one of 1/32 of the rows' root mean square refused the authors' own 16-bit pass on two pictures of two, on eight chips.
The authors' passes run on the host's processors, so Coral's program is the only one that a chip runs: the compiler for v6e makes a kernel of its own (`online-softmax`) of the plain attention and cannot build it for 16-bit numbers.
Exit code: 0 right, 1 WRONG, 2 NOT SHOWN."""
import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from hw.gemma_picture import plain
from hw.gemma_picture.drawn import pictures_of

MEAN, MOST = 1.5, 3.0
#: The arguments that are no weights: the bytes, and the place for the rows, which goes in for good and comes back.
GIVEN = ("picture", "kept")
CHIPS = 8


def held(path):
    """For each argument in the text's order (chip 0's): what it holds, its element and shape."""
    takes, gives = [], []
    for line in path.read_text().splitlines():
        does, _, chip, holds, element, shape = line.split(" ")
        if chip in ("0", "all"):
            (takes if does == "takes" else gives).append((holds, element, tuple(map(int, shape.split(",")))))
    if len(gives) != 1 or gives[0][0] != "rows" or [t[0] for t in takes].count("picture") != 1:
        raise SystemExit(f"NOT SHOWN: {path.name} does not take one picture and give its rows")
    return takes, gives[0]


def made_up(takes, seed=7):
    """Weights of the real shapes as bf16, spread so that a layer keeps the size of its rows and an attention is neither flat nor a choice of one."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, _, shape in takes:
        if name in GIVEN:
            continue
        x = rng.standard_normal(shape, np.float32)
        if name.endswith("norm.weight") or "layer_norm" in name and name.endswith("weight"):
            x = 0.2 * x + (0.0 if "soft_emb" in name else 1.0)
        elif name.endswith("bias"):
            x = 0.3 * x
        elif "position" in name:
            x = 0.5 * x
        else:
            # A product of n numbers of size 1 has size 1; that of q and k over root(72) then has 1 too.
            x = x / np.sqrt(np.prod(shape[1:]) if "projection" not in name else shape[0])
        # The files have the patches' weight by channel, row and column.
        whole = (shape[0], 3, plain.PATCH, plain.PATCH) if "patch_embedding.weight" in name else shape
        out[name] = np.asarray(jnp.asarray(x.reshape(whole), jnp.bfloat16))
    return out


def from_files(folder, takes):
    from hw.gemma_first.runner import Checkpoint

    have, out = Checkpoint(folder), {}
    for name, _, shape in takes:
        if name not in GIVEN:
            whole = have.at[name][1] if name in have.at else shape
            bits = have.slice({"weight": name, "shape": whole, "cut": None}, whole)
            out[name] = bits.view(jnp.bfloat16.dtype)
    return out


def distance(x, right):
    off = np.abs(np.asarray(x, np.float64) - right)
    return float(off.max()), float(off.mean())


def wrong(d, of):
    """Whether the distance `d` is more than is let pass beside `of`, that of the 16-bit pass. A distance that is no number is."""
    return not (d[0] <= MOST * of[0] and d[1] <= MEAN * of[1])


class Program:
    def __init__(self, text, takes, chips):
        from jax.extend import backend
        from jaxlib import _jax, xla_client

        self.devices = sorted(jax.devices(), key=lambda d: d.id)[:chips]
        if len(self.devices) != chips:
            raise SystemExit(f"NOT SHOWN: {len(self.devices)} chips, wanted {chips}")
        o = xla_client.CompileOptions()
        o.num_replicas, o.num_partitions = chips, 1
        o.executable_build_options.device_assignment = xla_client.DeviceAssignment.create(np.arange(chips).reshape(chips, 1))
        begin = time.monotonic()
        self.made = backend.get_backend().compile_and_load(text, _jax.DeviceList(tuple(self.devices)), o)
        self.compiled = time.monotonic() - begin
        self.everywhere = jax.sharding.NamedSharding(jax.sharding.Mesh(np.array(self.devices), ("chip",)), jax.sharding.PartitionSpec())
        self.takes = takes

    def lay(self, weights):
        """The weights, on each chip."""
        return {n: jax.device_put(weights[n].reshape(s), self.everywhere) for n, _, s in self.takes if n not in GIVEN}

    def place(self):
        """A new place for the rows on each chip, with other bits in it each time: nothing of them may be seen in what comes back. `None`: the program takes none."""
        self.filled = (getattr(self, "filled", 0) * 31 + 12345) % 65536
        shapes = [s for n, _, s in self.takes if n == "kept"]
        return jax.device_put(np.full(shapes[0], self.filled, np.uint16), self.everywhere) if shapes else None

    def start(self, laid, picture, kept):
        given = [{"picture": picture, "kept": kept}.get(n, laid.get(n)) for n, _, _ in self.takes]
        return self.made.execute_sharded(given).disassemble_into_single_device_arrays()[0]

    def rows(self, laid, pixels, shape):
        """What each chip gives, as the bits of 16-bit numbers."""
        picture = jax.device_put(pixels.reshape([s for n, _, s in self.takes if n == "picture"][0]), self.everywhere)
        return [np.asarray(x).reshape(shape) for x in self.start(laid, picture, self.place())]


def numbers(bits):
    return np.asarray(jnp.asarray(bits.view(jnp.bfloat16.dtype), jnp.float32), np.float64)


def compile_alone(folder):
    from hw.gemma_picture import speed
    from tpubuild import compiler, targets

    begin = time.monotonic()
    made = compiler.compile_text((folder / "encoder-27.mlir").read_text(), targets.TARGETS["v6e-8"])
    print(f"CYCLES by libtpu's own estimate: {speed.cycles(made.hlo)[0]}")
    print(f"COMPILED for v6e-8 in {time.monotonic() - begin:.0f} s: arguments {made.arguments} bytes, besides {made.temporary}, code {made.code}, a chip")
    return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("texts", type=Path)
    p.add_argument("--weights")
    p.add_argument("--made-up", type=int, default=0)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--beside", type=Path)
    p.add_argument("--pictures", type=int, default=2)
    a = p.parse_args()
    if a.compile:
        return compile_alone(a.texts)
    if bool(a.weights) == bool(a.made_up):
        raise SystemExit("NOT SHOWN: --weights FOLDER or --made-up LAYERS")
    begin = time.monotonic()
    said = lambda s: print(f"{time.monotonic() - begin:6.1f} s  {s}", flush=True)
    # What names no chip runs on the host, the small conversions too.
    host = jax.devices("cpu")[0]
    jax.config.update("jax_default_device", host)
    layers = a.made_up or 27
    takes, (_, _, shape) = held(a.texts / f"encoder-{layers}.args")
    weights = from_files(a.weights, takes) if a.weights else made_up(takes)
    said(f"{len(weights)} weights, {sum(w.nbytes for w in weights.values())} bytes")
    half = {n: jax.device_put(w, host) for n, w in weights.items()}
    full = {n: w.astype(jnp.float32) for n, w in half.items()}
    pictures = pictures_of(a.pictures)

    def plainly(pixels, by, fault=""):
        started = time.monotonic()
        rows = np.asarray(plain.encode(jax.device_put(pixels, host), by, layers, fault).astype(jnp.float32), np.float64)
        return rows, time.monotonic() - started

    # The host's own passes need no chip, so they go on while the program is compiled.
    beside = ThreadPoolExecutor(1)
    rights = {(name, bits): beside.submit(plainly, pixels, by) for name, pixels in pictures for bits, by in ((32, full), (16, half))}
    program = Program((a.texts / f"encoder-{layers}.mlir").read_text(), takes, CHIPS)
    laid = program.lay(weights)
    said(f"the program of {layers} layers is compiled ({program.compiled:.0f} s) and has its weights on {CHIPS} chips of {program.devices[0].device_kind}")

    bad, checks = [], 0

    def ask(good, what):
        nonlocal checks
        checks += 1
        said(("ok    " if good else "WRONG ") + what)
        if not good:
            bad.append(what)

    faults_seen = 0
    for name, pixels in pictures:
        copies = program.rows(laid, pixels, shape)
        ask(all(np.array_equal(copies[0], c) for c in copies[1:]), f"{name}: the {len(copies)} copies are the same bits")
        ask(np.array_equal(copies[0], program.rows(laid, pixels, shape)[0]), f"{name}: a second run gives the same bits")
        ours = numbers(copies[0])
        right, took = rights[name, 32].result()
        said(f"{name}: the 32-bit pass of {layers} layers took {took:.1f} s, its rows have a root mean square of {np.sqrt(np.mean(right**2)):.4g}")
        own = distance(ours, right)
        said(f"{name}: DISTANCE of ours from 32 bits: largest {own[0]:.4g}, mean {own[1]:.4g}")
        # Before the 16-bit pass and the planted faults, so that a run that stops there has it.
        if (a.weights or a.beside) and name == pictures[0][0]:
            picture = jax.device_put(pixels.reshape([s for n, _, s in takes if n == "picture"][0]), program.everywhere)
            calls = 20 if a.weights else 2
            two = [("TIME", program)]
            if a.beside:
                other = Program((a.beside / f"encoder-{layers}.mlir").read_text(), takes, CHIPS)
                two = [("TIME", program), ("TIME of the other text", other), ("TIME of the other text", other), ("TIME", program)]
            for what, timed in two:
                times = []
                for kept in jax.block_until_ready([timed.place() for _ in range(1 + calls)]):
                    t = time.perf_counter()
                    jax.block_until_ready(timed.start(laid, picture, kept))
                    times.append(1000 * (time.perf_counter() - t))
                times = sorted(times[1:])
                said(f"{what} of one picture, on each of {CHIPS} chips at once, without its upload: median {times[calls // 2]:.2f} ms, {times[0]:.2f} to {times[-1]:.2f}, {calls} runs")
            stats = program.devices[0].memory_stats() or {}
            said(f"MEMORY of chip 0: {stats.get('peak_bytes_in_use')} bytes at the most")
        sixteen, took = rights[name, 16].result()
        of = distance(sixteen, right)
        ask(np.isfinite(ours).all() and not wrong(own, of), f"{name}: DISTANCE from 32 bits: ours largest {own[0]:.4g}, mean {own[1]:.4g}; the authors' pass in 16 bits largest {of[0]:.4g}, mean {of[1]:.4g} ({took:.1f} s)")
        if name != pictures[0][0]:
            continue
        # Planted in the program's own arguments, so it is the program that goes wrong and not a stand-in.
        for fault, change in planted(weights).items():
            there = dict(laid, **program_part(program, change))
            shown = np.ascontiguousarray(pixels.transpose(0, 2, 1)) if fault == "axes exchanged" else pixels
            d = distance(numbers(program.rows(there, shown, shape)[0]), right)
            seen = wrong(d, of)
            faults_seen += seen
            ask(seen, f"planted in the program, {fault}: largest {d[0]:.4g}, mean {d[1]:.4g}")
        # The others are no argument of the program: the plain pass has them, and is held against ours.
        for fault in ("another epsilon", "means of rows", "causal mask") if a.made_up else ():
            d = distance(plainly(pixels, half, fault)[0], right)
            seen = wrong(d, of)
            faults_seen += seen
            ask(seen, f"planted in the plain pass, {fault}: largest {d[0]:.4g}, mean {d[1]:.4g}")
    said(f"{checks - len(bad)} of {checks} right, {faults_seen} planted faults seen")
    return 1 if bad else 0


def planted(weights):
    """The faults that an argument of the program can have, each with the weights that it changes."""
    v = plain.VISION
    bias, positions = v + "encoder.layers.0.mlp.fc1.bias", v + "embeddings.position_embedding.weight"
    return {
        "axes exchanged": {},
        "no bias": {bias: np.zeros_like(weights[bias])},
        "positions one off": {positions: np.roll(weights[positions], 1, 0)},
    }


def program_part(program, change):
    shapes = {n: s for n, _, s in program.takes}
    return {n: jax.device_put(w.reshape(shapes[n]), program.everywhere) for n, w in change.items()}


if __name__ == "__main__":
    sys.exit(main())
