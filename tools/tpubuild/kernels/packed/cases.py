"""Rows, choices and weights for the comparison with the twin, made anew by a seed, at any size of whole groups of 128.

What stands in the rows by number: 0 zeros; 1 a group of zeros; 2 and every fourth from 8 on: each number but the group's largest lies on the
border of two codes; 3 numbers so small that the least scale holds, borders again; 4 groups whose largest number is 1.75 times a power of two,
where the scale turns, and the next one above; 5 up to 10,000; the others drawn, each row with a size of its own."""
import numpy as np
from ml_dtypes import bfloat16

from kernels.packed import twin

WAYS = ("codes exchanged", "scale one block over", "gate and up exchanged")


def _borders(rng, groups, power):
    """Groups with 448 as the largest and all others on a border, times `2^power`."""
    v = twin.BORDERS[rng.integers(0, 126, (groups, 128))] * rng.choice((-1, 1), (groups, 128))
    v[np.arange(groups), rng.integers(0, 128, groups)] = 448 * rng.choice((-1, 1), groups)
    return v * 2.0 ** np.asarray(power)[:, None]


def rows_of(rng, rows: int, width: int, size=(-9, 1), least=33):
    x = rng.standard_normal((rows, width)) * 2.0 ** rng.uniform(*size, (rows, 1))
    groups = width // 128
    x[0], x[1, :128] = 0, 0
    for r in [2, *range(8, rows, 4)]:
        x[r] = _borders(rng, groups, rng.integers(-16, -8, groups)).reshape(-1)
    x[3] = (twin.BORDERS[rng.integers(0, 40, width)] * rng.choice((-1, 1), width)) * 2.0**-least
    for g in range(groups):
        x[4, 128 * g] = (1.75 if g % 2 else 1.7578125) * 2.0 ** rng.integers(-6, 3)
        x[4, 128 * g + 1 : 128 * g + 128] = np.clip(x[4, 128 * g + 1 : 128 * g + 128], -0.01, 0.01)
    x[5] *= 1e4 / np.abs(x[5]).max()
    return x.astype(np.float32).astype(bfloat16)


def between_of(rng, rows: int, width: int):
    """What the rounding inside an expert may get, in f32: borders with a scale that is a power of two; drawn; zeros; less than `448e-30`."""
    v = rng.standard_normal((rows, width)) * 2.0 ** rng.uniform(-8, 6, (rows, 1))
    groups = width // 128
    for r in range(0, rows, 2):
        v[r] = _borders(rng, groups, rng.integers(-14, -3, groups)).reshape(-1)
    v[1], v[3] = 0, v[3] * 1e-29 / np.abs(v[3]).max()
    return v.astype(np.float32)


def choices(rng, rows: int, kind: str, *, count: int, experts: int, first: int, chosen: int):
    """`even`: any of all experts. `here`: experts of this chip alone. Row 6 names none of them; row 7 names one twice."""
    if kind == "even":
        ids = np.argsort(rng.random((rows, experts)), axis=1)[:, :chosen]
    else:
        ids = first + np.argsort(rng.random((rows, count)), axis=1)[:, :chosen]
    outside = [e for e in range(experts) if not first <= e < first + count]
    if outside:
        ids[6] = rng.choice(outside, chosen, replace=len(outside) < chosen)
    ids[7, :2] = first + count - 1
    shares = rng.random((rows, chosen)) + 0.05
    return ids.astype(np.int32), (1.5 * shares / shares.sum(1, keepdims=True)).astype(np.float32)


def _packed(code):
    return (code[..., 0::2] | code[..., 1::2] << 4).astype(np.uint8)


def one_a_row(rng, count: int, outs: int, ins: int, used, shift: int = 0):
    """FP4 matrices with one number a row, in the experts `used`: all 16 codes with all twelve scales, in low and in high halves. The scales of the
    zeros around it are others, so a wrong block shows."""
    codes = np.zeros((count, outs, ins // 2), np.uint8)
    scales = np.full((count, outs, ins // 32), 118, np.uint8)
    for u, e in enumerate(used):
        n = np.arange(outs) + 7 * u + shift
        code = np.zeros((outs, ins), np.uint8)
        at = (n * 37 + n // 32) % ins
        code[np.arange(outs), at] = n % 16
        codes[e] = _packed(code)
        scales[e] = rng.integers(118, 130, scales[e].shape)
        scales[e][np.arange(outs), at // 32] = 118 + (n // 16) % 12
    return codes, scales


def drawn_fp4(rng, count: int, outs: int, ins: int):
    """All bytes and all twelve scales, those near the published ones (119 to 122) most often."""
    codes = np.frombuffer(rng.bytes(count * outs * ins // 2), np.uint8).reshape(count, outs, ins // 2).copy()
    near = np.array([118, 119, 120, 120, 120, 121, 121, 121, 121, 122, 122, 123, 124, 125, 126, 127, 128, 129], np.uint8)
    return codes, near[rng.integers(0, len(near), (count, outs, ins // 32))]


def fp8_one_a_row(rng, outs: int, ins: int):
    """One number a row: all 254 codes that are numbers, each block with a scale of its own."""
    good = np.array([c for c in range(256) if c % 128 != 127], np.uint8)
    codes, n = np.zeros((outs, ins), np.uint8), np.arange(outs)
    codes[n, (n * 37 + n // 128) % ins] = good[n % 254]
    return codes, rng.integers(100, 150, (outs // 128, ins // 128)).astype(np.uint8)


def drawn_fp8(rng, outs: int, ins: int):
    w = np.clip(rng.standard_normal((outs, ins)) * 100, -448, 448)
    code = np.searchsorted(twin.BORDERS, np.abs(w)).astype(np.uint8) | np.where(w < 0, 128, 0).astype(np.uint8)
    return code, rng.integers(110, 118, (outs // 128, ins // 128)).astype(np.uint8)


def planted(given: list, way: str) -> list:
    """The same operands with a fault, as a wrong program would read them. The operands stand as `products.every` takes them."""
    given = list(given)
    if way == "codes exchanged":
        for i in (3, 5):
            given[i] = given[i] >> 4 | given[i] << 4
    elif way == "scale one block over":
        for i in (4, 6):
            given[i] = np.roll(given[i], 1, axis=-1)
    elif way == "gate and up exchanged":
        inner = given[3].shape[1] // 2
        given[3], given[4] = (np.roll(given[i], inner, axis=1) for i in (3, 4))
    else:
        raise ValueError(way)
    return given


def turned(weights) -> list:
    """The same bytes, each matrix laid input by input."""
    return [np.ascontiguousarray(np.swapaxes(w, -1, -2)) for w in weights]


def judged(got, want, off):
    """How many numbers lie within their limits, of how many, and the largest distance as a part of its row's largest number."""
    got = np.asarray(got).astype(np.float64)
    apart = np.abs(got - want)
    right = int((apart <= off).sum())
    return right, got.size, float((apart.max(1) / np.maximum(np.abs(want).max(1), 1e-300)).max())
