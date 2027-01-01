"""Drawn pictures of the benchmark (`tests/hardware/bench/repro/lib/pictures.py`), 896 x 896, as bytes by channel, row and column."""
import random
import struct
import zlib

import jax
import numpy as np

SEED = 20261231


def pixels(png):
    """The bytes `[rows, columns, 3]` of a PNG as `pictures.py` writes it: a palette, one byte a pixel, no filter."""
    at, parts = 8, {}
    while at < len(png):
        n, kind = struct.unpack(">I4s", png[at : at + 8])
        parts[kind] = png[at + 8 : at + 8 + n]
        at += 12 + n
    width, height = struct.unpack(">II", parts[b"IHDR"][:8])
    lines = np.frombuffer(zlib.decompress(parts[b"IDAT"]), np.uint8).reshape(height, width + 1)
    if lines[:, 0].any():
        raise ValueError("a line with a filter")
    return np.frombuffer(parts[b"PLTE"], np.uint8).reshape(-1, 3)[lines[:, 1:]]


def pictures_of(count):
    """`(name, bytes [3, 896, 896])` of `count` pictures, a wide and a tall one by turns, the same first ones for every count, by linear interpolation as the authors' processor asks (`resample` 2)."""
    import pictures

    rng, out = random.Random(SEED), []
    for size in (pictures.SIZES[i % 2] for i in range(count)):
        png, number = pictures.draw(rng, size)
        with jax.default_device(jax.devices("cpu")[0]):
            small = jax.image.resize(pixels(png).astype(np.float32), (896, 896, 3), "linear")
        whole = np.clip(np.rint(np.asarray(small)), 0, 255).astype(np.uint8).transpose(2, 0, 1)
        out.append((f"a picture of {size[0]} x {size[1]} with the number {number}", np.ascontiguousarray(whole)))
    return out
