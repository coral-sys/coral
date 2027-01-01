"""V4's rounding to FP8 in several forms that differ in how a group's number comes to its 128 numbers: libtpu's own estimate for one v6e chip, no chip. Each form is held against the first, number by number, on this machine's processor.

    forms.py            rows of 4,096 numbers of bf16 in groups of 128, 1,024 and 32 of them"""
import sys

import jax
import jax.numpy as jnp
import numpy as np
from costs import cost
from jax import lax

BF, I32, U16, GROUP, LEAST = jnp.bfloat16, jnp.int32, jnp.uint16, 128, 33
DOUBLINGS = (60, 60, 32, 16, 8, 4, 2, 1)
number = lambda x: jnp.asarray(x, BF)


def far(size, rest):
    """Whether a scale has to be more than `rest` doublings over the least."""
    return size > number(448 * 2.0 ** (rest - LEAST))


def scales(most):
    """The scale, and 1 over it, by the emitter's chain."""
    scale, under, rest = jnp.full(most.shape, 2.0**-LEAST, BF), jnp.full(most.shape, 2.0**LEAST, BF), sum(DOUBLINGS)
    for k in DOUBLINGS:
        rest -= k
        on = far(most, rest)
        most, scale, under = most * jnp.where(on, number(2.0**-k), number(1)), scale * jnp.where(on, number(2.0**k), number(1)), under * jnp.where(on, number(2.0**-k), number(1))
    return scale, under


def power(most):
    """The scale's power of two as a whole number, by the same chain."""
    p, rest = jnp.full(most.shape, -LEAST, I32), sum(DOUBLINGS)
    for k in DOUBLINGS:
        rest -= k
        on = far(most, rest)
        most, p = most * jnp.where(on, number(2.0**-k), number(1)), p + jnp.where(on, k, 0)
    return p


def codes(y, size, under):
    r, unit, rest = size * under * number(256), jnp.where(y < 0, number(-(2.0**-8)), number(2.0**-8)), 15
    for k in (8, 4, 2, 1):
        rest -= k
        on = r >= number(8 * 2.0**rest)
        r, unit = r * jnp.where(on, number(2.0**-k), number(1)), unit * jnp.where(on, number(2.0**k), number(1))
    over = r - r.astype(I32).astype(BF)
    up = jnp.where(over >= number(0.75), number(1), jnp.where(over > number(0.25), number(0.5), number(0)))
    return (r + (up - over)) * unit


def parted(x):
    y = x.reshape(len(x), -1, GROUP)
    return y, jnp.maximum(y, -y)


spread = lambda a, like: lax.broadcast_in_dim(a, like.shape, tuple(range(a.ndim)))


def today(x):
    y, size = parted(x)
    scale, under = scales(jnp.max(size, -1))
    return codes(y, size, spread(under, y)) * spread(scale, y)


def flat_groups(x):
    y = x.reshape(-1, GROUP)
    size = jnp.maximum(y, -y)
    scale, under = scales(jnp.max(size, -1))
    return codes(y, size, spread(under, y)) * spread(scale, y)


def bits_once(x, flat=False):
    """One spread: the scale's bits, made from its power; what is behind the barrier the compiler does not move in front of the spread. 1 over the scale has the bits 254 * 128 less those."""
    y = x.reshape(-1, GROUP) if flat else x.reshape(len(x), -1, GROUP)
    size = jnp.maximum(y, -y)
    bits = ((power(jnp.max(size, -1)) + 127) * 128).astype(U16)
    bits = lax.optimization_barrier(spread(bits, y))
    number_of = lambda b: lax.bitcast_convert_type(b, BF)
    return codes(y, size, number_of(jnp.uint16(254 * 128) - bits)) * number_of(bits)


def by_a_matrix(x, flat=False, apart=False):
    """The spread as a matrix product: [rows, groups] times [groups, numbers], 1 where a number is of the group and else 0. Exact: one term of each sum is not 0."""
    groups = x.shape[1] // GROUP
    size = jnp.maximum(x, -x)
    if apart:  # the sizes once more for the largest ones, and not those that stand as whole rows
        y = lax.optimization_barrier(x).reshape(-1, GROUP)
        size_of = jnp.maximum(y, -y)
    else:
        size_of = size.reshape(-1, GROUP)
    most = jnp.max(size_of, -1).reshape(-1, groups) if flat else jnp.max(size.reshape(len(x), -1, GROUP), -1)
    scale, under = scales(most)
    of = (jnp.arange(x.shape[1], dtype=I32) // GROUP == jnp.arange(groups, dtype=I32)[:, None]).astype(BF)
    over = lambda a: jnp.dot(a, of, preferred_element_type=jnp.float32).astype(BF)
    return codes(x, size, over(under)) * over(scale)


def fetched(x, along=False, signed=False):
    """Each number fetches its group's, and with `along` one place a row and number, as the emitter's `take_along` has it."""
    groups = x.shape[1] // GROUP
    if along:
        at = jnp.broadcast_to(jnp.arange(x.shape[1], dtype=I32) // GROUP, x.shape)
        over = lambda a: jnp.take_along_axis(a, at, 1, mode="clip")
    else:
        at = jnp.arange(x.shape[1], dtype=jnp.uint32) // GROUP
        over = lambda a: a.at[..., at].get(mode="promise_in_bounds", indices_are_sorted=True)
    size = jnp.maximum(x, -x)
    y = x.reshape(-1, GROUP)
    most = jnp.max(jnp.maximum(y, -y), -1).reshape(-1, groups) if signed else jnp.max(size.reshape(len(x), -1, GROUP), -1)
    scale, under = scales(most)
    return codes(x, jnp.where(x < 0, -x, x) if signed else size, over(under)) * over(scale)


FORMS = {
    "A two spreads, today": today,
    "O flat groups": flat_groups,
    "K the bits once": bits_once,
    "L the bits once, flat": lambda x: bits_once(x, True),
    "J by a matrix": by_a_matrix,
    "M by a matrix, flat": lambda x: by_a_matrix(x, True),
    "N by a matrix, sizes apart": lambda x: by_a_matrix(x, True, True),
    "Q fetched": fetched,
    "R fetched, sizes apart": lambda x: fetched(x, False, True),
    "S fetched along, sizes apart": lambda x: fetched(x, True, True),
}


def main():
    every = np.arange(65536, dtype=np.uint16).view(BF.dtype)
    every = every[np.isfinite(every.astype(np.float32)) & (np.abs(every.astype(np.float32)) <= 448)]
    x = np.concatenate([every, np.zeros(-len(every) % 4064, BF.dtype)]).reshape(-1, 127)
    x = np.concatenate([x, np.full((len(x), 1), 448, BF.dtype)], 1)
    x = np.concatenate([x * np.array(2.0**k, BF.dtype) for k in (-40, -10, 0, 100)]).reshape(-1, 4096)
    first, bad = None, 0
    for name, form in FORMS.items():
        made = np.asarray(jax.jit(lambda x: form(x).reshape(x.shape))(x)).view(np.uint16)
        first = made if first is None else first
        off = int((made != first).sum())
        bad += off
        print(f"SAME {name}: {off} of {made.size} have other bits than the first form", flush=True)
    for rows in (1024, 32):
        given = jax.ShapeDtypeStruct((rows, 4096), BF)
        for name, form in list(FORMS.items())[6:]:
            cost(f"{name}, {rows}", str(jax.jit(lambda x: form(x).reshape(x.shape)).lower(given).compiler_ir("stablehlo")))
    return bad > 0


if __name__ == "__main__":
    sys.exit(main())
