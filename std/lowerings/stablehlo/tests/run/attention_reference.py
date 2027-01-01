"""The attention of one rank in numpy, and what its number formats may do to it. No JAX, so that a process of its own can compute it.

A result is y = sum of p v over the positions that a row sees, p the softmax of its scores. The texts compute the scores and p in f32 and round p to bf16 before the product (`src/emit/pages.rs`). [`attended`] gives six arrays:

exact     y with exact weights.
rounded   y with each weight rounded to bf16.
moved     how far the f32 steps may move y: each weight by `of`, sum of `of` p |v|. `of` is twice the scores' error and what the sums of J numbers lose.
rounding  how far the rounding of the weights may move y: 2^-8 p |v|, added up.
middle    a text rounds its own f32 weight, up to `of` p away from the exact one. Where the two ends of that way round to different numbers the text may have the other neighbour: |b(p (1 + of)) - b(p (1 - of))| |v|, b the rounding, added up. 0 for a row that has no such weight.
near      how many such weights there are."""
import multiprocessing

import numpy as np

U = 2.0**-8


def rounded(x):
    """f32 numbers from 0 up, rounded to bf16, ties to even."""
    whole = np.asarray(x, np.float32).view(np.uint32)
    down = whole >> 16
    rest = whole & 0xFFFF
    up = (rest > 0x8000) | ((rest == 0x8000) & (down & 1 == 1))
    return ((down + up).astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def numbers(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def attended(q, pool, table, lens, starts):
    """`q`, `pool` as the bits of bf16."""
    page, heads, width = pool.shape[1], pool.shape[3], pool.shape[4]
    q = numbers(q).reshape(q.shape[0], -1, width)
    made = np.zeros((6, *q.shape), np.float32)
    for r in range(len(lens)):
        n = int(lens[r])
        kv = numbers(pool[table[r, : (n + page - 1) // page]]).reshape(-1, 2, heads, width)[:n]
        for t in range(int(starts[r]), int(starts[r + 1])):
            seen = n - (int(starts[r + 1]) - t) + 1
            for h in range(q.shape[1]):
                g = h * heads // q.shape[1]
                k, v = kv[:seen, 0, g], kv[:seen, 1, g]
                size = np.abs(v)
                score = (k @ q[t, h]).astype(np.float64) / width**0.5
                p = np.exp(score - score.max())
                p /= p.sum()
                off = width * 2.0**-23 * float((np.abs(k) @ np.abs(q[t, h])).max()) / width**0.5 + 2.0**-20
                of = 2 * (off + seen * 2.0**-23)
                own, low, high = rounded(p), rounded(p * (1 - of)), rounded(p * (1 + of))
                made[0, t, h], made[1, t, h] = p @ v, own @ v
                made[2, t, h], made[3, t, h] = of * (p @ size), U * (p @ size)
                step = np.abs(high - low)
                if step.any():
                    made[4, t, h], made[5, t, h] = step @ size, np.count_nonzero(step)
    return made.reshape(6, len(q), -1)


def of_all(asked):
    """[`attended`] of each rank's arguments, a process a rank."""
    with multiprocessing.get_context("spawn").Pool(len(asked)) as pool:
        return pool.starmap(attended, asked)
