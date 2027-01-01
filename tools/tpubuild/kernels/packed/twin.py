"""DeepSeek V4's products over packed weights in 64-bit NumPy, one expert after another, written from the operators' text
(`std/ops/quant/src`: `grid.rs`, `mx.rs`, `experts.rs`) and not from `products.py`. Beside each result stands how far a chip may be from it.

**Where a limit comes from**, for a number `y = sum of n products w q`:
- a chip multiplies 16-bit numbers without an error and adds in f32: `n` roundings of at most `2^-24` of a partial sum. Such roundings go
  both ways, so by Hoeffding's bound their sum stays below `7.5 sqrt(n) 2^-24 S`, `S` the sum of all sizes, but for one number in `10^12`.
  With `n` up to 4,096 that is below `ADDED S`;
- the row of an expert's down product is a code times a scale that is no power of two. In one piece it is rounded to 16 bits, by at most
  `2^-8` of each number: by the same bound `7.5 2^-8` times the root of the sum of the squares. In two pieces that is `2^-16` instead of `2^-8`;
- the chip's formula of the sigmoid is up to `1.5e-5` of the value off (measured, `emit/dense.rs`): `CURVE` of silu, and all f32 steps with it;
- a number inside an expert that may lie on either side of a border between two codes may get either: the limit counts the step, with the weight on it;
- the result is stored in 16 bits: `2^-8` of it."""
import numpy as np

SIZES = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])
#: The numbers of e4m3 by code, 0 to 126.
E4M3 = np.array([m / 512 for m in range(8)] + [(8 + c % 8) * 2.0 ** (c // 8 - 10) for c in range(8, 127)])
BORDERS = (E4M3[1:] + E4M3[:-1]) / 2
ADDED, CURVE, STORED = 2.0**-15, 2.0**-15, 2.0**-8
TOSSES = 7.5


def e4m3(v):
    """The nearest number of the format; of two equally near ones that with the even code. Above 448 it is 448."""
    code = np.searchsorted(BORDERS, np.abs(v), side="left")
    on_border = (code < 126) & (np.abs(v) == BORDERS[np.minimum(code, 125)])
    return np.copysign(E4M3[code + (on_border & (code % 2 == 1))], v)


def by_groups(x, group=128):
    return x.reshape(x.shape[0], x.shape[1] // group, group)


def mx_row(x, least: int):
    """Groups of 128, each with the least power of two from `2^-least` on by which 448 reaches the group's largest number."""
    groups = by_groups(np.asarray(x, np.float64))
    out = np.empty_like(groups)
    for r, row in enumerate(groups):
        for g, numbers in enumerate(row):
            largest, scale = np.abs(numbers).max(), 2.0**-least
            while scale * 448 < largest:
                scale *= 2
            out[r, g] = e4m3(numbers / scale) * scale
    return out.reshape(x.shape)


def exact_row(v, off):
    """Groups of 128 with the scale `largest / 448`, at least `10^-30`; and how far that may be for a `v` that is up to `off` away."""
    groups, off = by_groups(v), by_groups(off)
    scale = np.maximum(np.abs(groups).max(2, keepdims=True) / 448, 1e-30)
    scale_off = off.max(2, keepdims=True) / 448 + 2.0**-22 * scale
    y = groups / scale
    y_off = (off + np.abs(y) * scale_off) / scale + 2.0**-22 * np.abs(y)
    code = e4m3(y)
    jump = np.maximum(np.abs(e4m3(y + y_off) - code), np.abs(e4m3(y - y_off) - code))
    return (code * scale).reshape(v.shape), (jump * scale + (np.abs(code) + jump) * scale_off).reshape(v.shape)


def fp4_matrix(codes, scales):
    """Two codes a byte, the low half first; the fourth bit is the sign; a scale byte `b` stands for `2^(b - 127)`, for 32 codes of a row."""
    if not ((118 <= scales) & (scales <= 129)).all():
        raise ValueError("a scale outside 118 to 129")
    code = np.empty((codes.shape[0], 2 * codes.shape[1]), np.uint8)
    code[:, 0::2], code[:, 1::2] = codes % 16, codes // 16
    return np.where(code >= 8, -1, 1) * SIZES[code % 8] * np.repeat(2.0 ** (scales.astype(np.int64) - 127), 32, axis=1)


def fp8_matrix(codes, scales):
    """A code a byte, the top bit its sign; a scale byte for 128 x 128 codes."""
    if (codes % 128 == 127).any():
        raise ValueError("a code that is no number")
    return np.where(codes >= 128, -1, 1) * E4M3[codes % 128] * np.repeat(np.repeat(2.0 ** (scales.astype(np.int64) - 127), 128, 0), 128, 1)


def experts(x, ids, shares, gate_up, gate_up_scales, down, down_scales, *, first=0, pieces=1):
    """`coral/rounded-experts` with `count` experts from `first` on: the sums, and how far each may be."""
    count, twice = gate_up.shape[:2]
    inner, wide = twice // 2, down.shape[1]
    q = mx_row(x, 33)
    total, size, off = (np.zeros((x.shape[0], wide)) for _ in range(3))
    for e in range(count):
        rows, places = np.nonzero(ids == first + e)
        if not len(rows):
            continue
        w = fp4_matrix(gate_up[e], gate_up_scales[e]).T
        a, a_off = q[rows] @ w, ADDED * (np.abs(q[rows]) @ np.abs(w))
        gate, up = np.minimum(a[:, :inner], 10), np.clip(a[:, inner:], -10, 10)
        with np.errstate(over="ignore"):  # far below 0 the power is infinite and silu 0
            silu = gate / (1 + np.exp(-gate))
        v = silu * up
        # The slope of silu is at most 1.1. A cut number is no farther off than the number before the cut.
        v_off = 1.1 * a_off[:, :inner] * (np.abs(up) + a_off[:, inner:]) + np.abs(silu) * a_off[:, inner:] + CURVE * np.abs(v)
        p, p_off = exact_row(v, v_off)
        w = fp4_matrix(down[e], down_scales[e]).T
        y, y_size = p @ w, np.abs(p) @ np.abs(w)
        y_off = p_off @ np.abs(w) + ADDED * y_size + TOSSES * STORED**pieces * np.sqrt((p * p) @ (w * w))
        share = shares[rows, places].astype(np.float64)[:, None]
        np.add.at(total, rows, share * y)
        np.add.at(size, rows, share * np.abs(y))
        np.add.at(off, rows, share * y_off)
    off += 2.0**-20 * size
    return total, off + STORED * (np.abs(total) + off)


def fp8(x, codes, scales, *, least: int):
    """The row rounded, then the product: the results, and how far each may be. A sum of one number alone, with 4 digits a side, is exact."""
    q, w = mx_row(x, least), fp8_matrix(codes, scales).T
    y = q @ w
    alone = ((w != 0).sum(0) <= 1)[None, :]
    off = np.where(alone, 0, ADDED * (np.abs(q) @ np.abs(w)))
    return y, np.where(alone, 0, off + STORED * (np.abs(y) + off))
