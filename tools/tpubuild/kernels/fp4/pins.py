"""The routed experts of DeepSeek-V4-Flash on one of eight chips (kernels/fp4/chosen.py), 32 of 256 experts a layer.

THE BORDER: rows that are rounded already, a list of tiles, the shares, and the experts' four arrays WHOLE; back comes this chip's part of the sum. A tile is up to `TILE` choices of one expert: which expert of the arrays, where its choices begin in the order, how many.
The arrays hold one layer's experts. No choice is looked at here, so a row that is nobody's has to be left out of the list.
Of an expert that no tile names nothing is read. A tile past the last one that has choices has size 0 and is not run. The scales are read as they lie, and only bytes from `LOW` to `HIGH` are held exactly: the caller has to know that the weights have no others."""
import fractions
import math

import jax
import jax.numpy as jnp

from kernels.fp4 import chosen, kernel
from kernels.packed import products
from tpubuild.lower import Kernel

#: Rows of a step; experts in the arrays; choices of a row; pieces of down's inputs; how many times 512 outputs of gate or up a step of the kernel's walk computes.
ROWS, EXPERTS, TOP, PIECES, PARTS = (32, 1024), 32, 6, 2, 4


def tiles(rows: int) -> int:
    """How long the list is: each expert may have one tile that is not full, and one place more, since the block behind the last tile is asked for too."""
    return EXPERTS + rows * TOP // chosen.TILE + 1


def name(rows: int) -> str:
    return f"experts_tiled_e{EXPERTS}k{TOP}r{rows}t{chosen.TILE}p{PARTS}_fp4_v6e"


def tiled(rows, order, expert, begin, size, share, gate_up, gate_up_scales, down, down_scales):
    """`rows` `[R, 4096]` in bf16, numbers of FP8 with a power of two for 128 of them. `order` `[R x 6]`: the row of each choice, the choices of one expert behind one another; `share` the same order, f32. `expert`, `begin`, `size` `[tiles]`. `[R, 4096]` in f32."""
    q = kernel.rows_in_halves(rows).astype(jnp.float32)
    return chosen.call(q, [order, expert, begin, size], share, gate_up, gate_up_scales, down, down_scales, tile=chosen.TILE, pieces=PIECES, parts=PARTS, buffers=0, stacked=False)


def shapes(rows: int, experts: int = EXPERTS) -> list[jax.ShapeDtypeStruct]:
    of, wide, inner = jax.ShapeDtypeStruct, chosen.WIDE, chosen.INNER
    choices, listed = (rows * TOP,), (tiles(rows),)
    weights = [of((experts, *shape), jnp.uint8) for shape in ((2, inner, wide // 2), (2, inner, wide // 32), (wide, inner // 2), (wide, inner // 32))]
    return [of((rows, wide), jnp.bfloat16), of(choices, jnp.int32), *[of(listed, jnp.int32)] * 3, of(choices, jnp.float32), *weights]


def kernels() -> list[Kernel]:
    whole = {"limit": products.LIMIT, "pieces": PIECES, "tile": chosen.TILE, "parts": PARTS, "group": products.GROUP, "scale_low": chosen.LOW, "scale_high": chosen.HIGH}
    # The least scale between the products is a power of ten that no quotient of two 64-bit numbers is, so its zeros are said.
    zeros = round(-math.log10(products.LEAST_BETWEEN))
    if float(f"1e-{zeros}") != products.LEAST_BETWEEN:
        raise ValueError(f"the least scale {products.LEAST_BETWEEN} is no power of ten")
    constants = {k: fractions.Fraction(v) for k, v in (whole | {"tenths_in_least_between": zeros}).items()}
    return [Kernel("experts_tiled", name(rows), "v6e", tiled, shapes(rows), constants, served=True) for rows in ROWS]
