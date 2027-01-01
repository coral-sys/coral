"""Cosine and sine of position times frequency as the emitter writes them (src/emit/dense/turn.rs), at every position that DeepSeek-V2-Lite takes and all its 32 frequencies, on one device: a chip, or the CPU
for a rehearsal.

    angles.py FOLDER

FOLDER is what the crate's tests write: `text-turn-32` and `text-turn-512` are the programs, for 32 and for 512 rows, and the frequencies are the numbers of `dense-turn-cos-model-i64`.

What is right: the cosine in f64 of the product, which f64 has exactly (18 and 24 digits). The limit is worked out in turn.rs, operation by operation, before any run: 4 x 2^-24 where each f32 operation
is rounded to nearest. A chip that misses it rounds in another way, or does not do what the text says. Neither is mended by a larger limit.

The planted fault is the same program with the last bit of the upper word of 1 / pi changed. It moves an angle by its size times 2^-32 x pi, so the first positions stay right and the far ones are wrong: a
check of few or small positions would pass it.

For information alone it prints how far the device's own cosine and sine are, of the product in f32.

Exit code 0: every position right by both programs, and the planted fault found."""
import re
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jaxlib import _jax, xla_client
from jax.extend import backend

jax.config.update("jax_enable_x64", True)

POSITIONS = 163_840
STEP = 2.0**-24
LIMIT = 4 * STEP
ONE_OVER_PI = 0x517CC1B7


def frequencies(folder):
    line = next(l for l in (folder / "dense-turn-cos-model-i64" / "io.txt").read_text().splitlines() if l.startswith("in 1 "))
    name, shape, *words = line.split(" ")[3:]
    f = np.array([float(w) for w in words])
    if (name, shape, len(f)) != ("float32", "[32]", 32) or not np.array_equal(f, f.astype(np.float32)):
        raise ValueError(f"not 32 frequencies in f32: {line[:80]}")
    return f.astype(np.float32)


def program(text):
    options = xla_client.CompileOptions()
    options.num_replicas = options.num_partitions = 1
    options.executable_build_options.device_assignment = xla_client.DeviceAssignment.create(np.zeros((1, 1), int))
    return backend.get_backend().compile_and_load(text, _jax.DeviceList((jax.devices()[0],)), options)


def rows_of(text):
    return int(re.search(r"tensor<(\d+)x1xi64>", text)[1])


def run(text, f):
    """`[2, POSITIONS, 32]`: cosines and sines of all positions, by as many rows at a time as the program has."""
    made, rows = program(text), rows_of(text)
    if POSITIONS % rows:
        raise ValueError(f"{rows} rows do not divide the positions")
    device = jax.devices()[0]
    f = jax.device_put(f, device)
    given = [jax.device_put(np.arange(at, at + rows, dtype=np.int64).reshape(rows, 1), device) for at in range(0, POSITIONS, rows)]
    left = [made.execute_sharded([p, f]).disassemble_into_single_device_arrays() for p in given]
    return np.stack([np.concatenate([np.asarray(step[k][0]) for step in left]) for k in range(2)])


def off_of(found, right):
    """The farthest of each position, over both functions and all frequencies; a NaN is infinitely far."""
    off = np.abs(found.astype(np.float64) - right)
    return np.where(np.isnan(off), np.inf, off).max(axis=(0, 2))


def main():
    begin, folder = time.monotonic(), Path(sys.argv[1])
    f = frequencies(folder)
    angles = np.arange(POSITIONS, dtype=np.float64)[:, None] * f.astype(np.float64)
    right = np.stack([np.cos(angles), np.sin(angles)])
    print(f"on {jax.devices()[0].device_kind}, limit {LIMIT:.3e}, 4 steps of 2^-24", flush=True)
    good, texts = True, {rows: (folder / f"text-turn-{rows}" / "module.mlir").read_text() for rows in (32, 512)}
    found = {}
    for rows, text in texts.items():
        if rows_of(text) != rows:
            raise ValueError(f"text-turn-{rows} is for {rows_of(text)} rows")
        found[rows] = run(text, f)
        if found[rows].shape != right.shape or found[rows].dtype != np.float32:
            raise ValueError(f"{found[rows].dtype} {found[rows].shape}")
        off = off_of(found[rows], right)
        held = int((off <= LIMIT).sum())
        good &= held == POSITIONS
        print(f"{rows} rows at a time: {held} of {POSITIONS} positions right at all 32 frequencies, cosine and sine; farthest {off.max() / STEP:.2f} steps, at position {off.argmax()}", flush=True)
    print(f"the two programs differ in {int((found[32] != found[512]).sum())} of {right.size} numbers")

    if texts[512].count(f"dense<{ONE_OVER_PI}>") != 2:
        raise ValueError("the text does not have 1 / pi once for the cosine and once for the sine")
    off = off_of(run(texts[512].replace(f"dense<{ONE_OVER_PI}>", f"dense<{ONE_OVER_PI ^ 1}>"), f), right)
    wrong = np.flatnonzero(off > LIMIT)
    # At position 128 and frequency 1 the angle is off by 128 x pi x 2^-32, or 1.6 steps, and at 163,839 by 2,010.
    seen = len(wrong) > POSITIONS // 2 and wrong[0] > 64 and off.max() > 1000 * STEP
    good &= seen
    print(f"planted fault, 1 / pi off by 2^-32: {'found' if seen else 'NOT FOUND'}, {len(wrong)} positions wrong, the first {wrong[0] if len(wrong) else 'none'}, farthest {off.max() / STEP:.0f} steps")

    at = jnp.arange(POSITIONS, dtype=jnp.float32)[:, None] * f
    off = off_of(np.stack([np.asarray(jax.jit(g)(at)) for g in (jnp.cos, jnp.sin)]), right)
    print(f"for information: the device's own functions of the product in f32 are off by up to {off.max():.2e}, {off.max() / STEP:.0f} steps, at position {off.argmax()}; below position 128 by {off[:128].max() / STEP:.0f}")
    print(f"angles on the device: {'RIGHT' if good else 'WRONG'}, in {time.monotonic() - begin:.0f} s")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
