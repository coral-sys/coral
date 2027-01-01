"""V4's routed experts of one chip for any number of rows, over the published bytes as they lie: nothing is prepared at load. The pinned texts of `pins.py` are made of it. That it computes
what its contract says is believed, not proved (`trust/assumptions/xla-program-contract.md`); `tests/test_fp4_pins.py` asks it by Pallas's interpreter.

A row's numbers go only to the experts that it chose. The choices are sorted by expert and cut into tiles of at most `TILE` rows of one expert; the kernel walks over the tiles,
picks a tile's rows out of all rows in the fast memory, multiplies, and adds each result to its row. A tile is twelve steps of 1 MB of codes: eight for gate and up, 512 outputs
each, four for down, 1,024 outputs each. Pallas fetches a step's codes while the one before is computed; an expert that nobody chose is never fetched.

The bytes lie output by output here: a register holds 32 outputs times 128 bytes of a row, 8 blocks. So the table has no scale in it; the scales are spread over the lanes by a
lookup along the row and added to what the table gives, 32 numbers a lane at once, in `e5m2`."""
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from kernels.fp4 import kernel
from kernels.fp4.kernel import BF, F32, OUTPUTS, U32
from kernels.packed import products

I32, WIDE, INNER, GROUP, LANES, STEPS, FIRST_DOWN, TILE = jnp.int32, 4096, 2048, 128, 128, 12, 8, 64
#: What the kernel may take of the fast memory: all rows and all results lie in it, 32 KB a row.
FAST = 64 << 20
LOW, HIGH = kernel.SCALES


def _constants():
    """`[4, 8, 128]` words: the table, its mask, the block of a lane among its eight, and which number of 128 a lane takes to lay even ones before odd ones."""
    table, mask = np.broadcast_to(kernel.table()[:, :, None], (2, 8, LANES))
    lane = np.arange(LANES, dtype=np.uint32)
    return np.stack([table, mask, np.broadcast_to(lane // 16 * 0x01010101, (8, LANES)), np.broadcast_to(2 * lane % LANES, (8, LANES))]).astype(np.uint32)


def scale_words(scales):
    """`[n, blocks]` scale bytes, 114 to 140, as words `[n / 4, blocks]` whose bytes are added to the table's: no byte carries into the next."""
    return (pltpu.bitcast(scales, U32) - U32(0x71717171)) << U32(2)


def _look(table, index, axis):
    found = jnp.take_along_axis(pltpu.bitcast(table, jnp.int8), pltpu.bitcast(index, jnp.int8), axis, mode="promise_in_bounds", wrap_negative_indices=False)
    return found if axis == -1 else pltpu.bitcast(found, U32)


def unpack(codes, words, part, constants):
    """`[OUTPUTS, 128]` bytes and the `scale_words` `[OUTPUTS / 4, 128]` of their rows; `part`: which 128 bytes of a row these are. The weights of the low and of the high
    halves, each `[OUTPUTS, 128]` in e5m2."""
    table, mask, block, _ = constants
    many = OUTPUTS // 32
    apart = lambda w: w.reshape(many, 8, LANES)
    over = lambda w: jnp.broadcast_to(w, (many, 8, LANES))
    scale = pltpu.bitcast(_look(apart(words), over(block + U32(part * 0x08080808)), -1), U32)
    w, found = apart(pltpu.bitcast(codes, U32)), []
    for half in range(2):
        index = (w >> U32(4 * half)) & U32(0x0F0F0F0F)
        made = (_look(over(table), index, -2) + scale) & _look(over(mask), index, -2)
        found.append(lax.bitcast_convert_type(pltpu.bitcast(made.reshape(OUTPUTS // 4, LANES), jnp.uint8), jnp.float8_e5m2))
    return found


def _product(rows, inputs, codes, words, constants, base=0):
    """Rows (references to them in bf16, their numbers in halves; more than one if a row is a sum of pieces) times `[OUTPUTS, inputs / 2]` bytes; `[R, OUTPUTS]` in f32."""
    total = 0.0
    for t in range(inputs // 512):
        parts = [unpack(codes[:, 128 * (2 * t + k) : 128 * (2 * t + k) + 128], words, 2 * t + k, constants) for k in range(2)]
        for half in range(2):
            w = jnp.concatenate([parts[0][half], parts[1][half]], 1)
            begin = base + half * inputs // 2 + 256 * t
            for row in rows:
                total = total + lax.dot_general(row[:, begin : begin + 256], w, (((1,), (1,)), ((), ())), preferred_element_type=F32)
    return total


def _between(v, pieces: int):
    """`products.between` for one group: `[R, 128]`."""
    number = lambda field: lax.bitcast_convert_type(field << 23, F32)
    scale = jnp.broadcast_to(jnp.maximum(jnp.max(jnp.abs(v), -1, keepdims=True) / 448.0, products.LEAST_BETWEEN), v.shape)
    y = v / scale
    power = jnp.maximum(lax.bitcast_convert_type(jnp.abs(y), I32) >> 23, 121)
    whole = lax.round(y * number(257 - power), lax.RoundingMethod.TO_NEAREST_EVEN) * number(power - 3) * scale
    near = whole.astype(BF).astype(F32)
    return [near, whole - near][:pieces]


def tiles_of(ids, shares, first: int, count: int, tile: int):
    """The choices `[R, 6]` that name one of `count` experts from `first` on, sorted: `row` and `share` of each, and of each tile its expert, its first choice, how many. A tile without
    choices stands behind all others and names the expert of the last one that has some."""
    r, chosen = ids.shape
    most, span = count + r * chosen // tile + 1, 1 << max(r - 1, 1).bit_length()  # one place more than there can be tiles: the block of the step behind the last one is asked for too
    place = (ids - first).reshape(-1)
    key = jnp.where((place >= 0) & (place < count), place, count).astype(I32)
    row = lax.broadcasted_iota(I32, (r, chosen), 0).reshape(-1)
    # One sort of expert and row in one number, with the share beside it. All else is a few sums over 32 experts: a scatter, a search or a gather is an operation of its own each, and slower.
    packed, share = lax.sort((key * span + row, shares.reshape(-1).astype(F32)), num_keys=1)
    here = jnp.arange(count, dtype=I32)
    each = jnp.sum(key[:, None] == here, 0, dtype=I32)
    tiles = -(-each // tile)
    before = lambda x: jnp.sum(jnp.where(here[None, :] < here[:, None], x[None, :], 0), 1)
    begins, starts, total = before(each), before(tiles), jnp.sum(tiles)
    g = jnp.arange(most, dtype=I32)
    used = jnp.minimum(g, jnp.maximum(total - 1, 0))[:, None]
    mine = (starts <= used) & (used < starts + tiles)
    of = lambda x: jnp.sum(jnp.where(mine, x, 0), 1)
    at = of((used - starts) * tile)
    size = jnp.where(g < total, jnp.minimum(tile, of(each) - at), 0)
    return [packed & (span - 1), of(here), of(begins) + at, size], share


def call(q, tiles, share, gate_up, gate_up_scales, down, down_scales, *, tile, pieces=2, parts=1, buffers=0, stacked=False, still=False, interpret=False):
    """`stacked`: the pieces of down's row go through the matrix unit as more rows of one product, so that a block of weights is laid into it once and not once a piece. `buffers`: 0 leaves loads and waits to Pallas's own grid, which libtpu writes; 2 or 3 writes them into the kernel, with so many places for each block of weights. `parts`, 1, 2 or 4: how many times 512 outputs of gate or up, and 1,024 of down, a step fetches and computes. FOR TIMES ALONE `still`: every step takes the same block, so nothing is fetched and the answer is wrong; what is left is unpacking, product and rows.
    `q` `[R, 4096]` in f32, exact bf16 numbers laid by `rows_in_halves`. `[R, 4096]` in f32."""
    if parts not in (1, 2, 4):
        raise ValueError(f"parts {parts}")
    r, steps, first_down = q.shape[0], STEPS // parts, FIRST_DOWN // parts
    # As many tiles as have choices, and one if none has: it writes the zeros. The interpreter knows no such grid and walks over the empty ones too.
    grid = tiles[1].shape[0] if interpret else jnp.maximum(jnp.sum(tiles[3] > 0), 1).astype(I32)

    def body(row_ref, expert_ref, begin_ref, size_ref, share_ref, all_ref, up_ref, up_scales_ref, down_ref, down_scales_ref, constants_ref, out_ref, words_ref, q_ref, inside_ref, p_ref, y_ref):
        g, n = pl.program_id(0), pl.program_id(1)
        begin, size = begin_ref[g], size_ref[g]

        @pl.when((g == 0) & (n == 0))
        def _():
            out_ref[...] = jnp.zeros_like(out_ref)

        constants = lambda: [constants_ref[k] for k in range(4)]

        def first():
            @pl.when(n == 0)
            def _():
                def pick(i, _):
                    y_ref[pl.ds(i, 1), :] = all_ref[pl.ds(row_ref[begin + i], 1), :]
                    return 0

                lax.fori_loop(0, size, pick, 0)
                q_ref[...] = y_ref[...].astype(BF)

            for k in range(parts):
                here = slice(k * OUTPUTS, k * OUTPUTS + OUTPUTS)
                words_ref[...] = scale_words(up_scales_ref[0, 0, here])
                inside_ref[:, pl.ds((n * parts + k) * OUTPUTS, OUTPUTS)] = _product([q_ref], WIDE, up_ref[0, 0, here], words_ref[...], constants())

            @pl.when(n == first_down - 1)
            def _():
                even = jnp.broadcast_to(constants_ref[3, 0:1, :], (tile, LANES)).astype(I32)
                early = lax.broadcasted_iota(I32, (tile, LANES), 1) < 64
                for pair in range(INNER // (2 * GROUP)):
                    two = []
                    for at in (2 * GROUP * pair, 2 * GROUP * pair + GROUP):
                        gate = jnp.minimum(inside_ref[:, at : at + GROUP], products.LIMIT)
                        up = jnp.clip(inside_ref[:, INNER + at : INNER + at + GROUP], -products.LIMIT, products.LIMIT)
                        two.append(_between(gate * (1 / (1 + jnp.exp(-gate))) * up, pieces))
                    for p in range(pieces):
                        for half in range(2):
                            a, b = (jnp.take_along_axis(x[p], even + half, -1, mode="promise_in_bounds", wrap_negative_indices=False) for x in two)
                            at = half * INNER // 2 + GROUP * pair
                            p_ref[p, :, at : at + GROUP] = jnp.where(early, a, b).astype(BF)

        def last():
            m = n - first_down
            for part in range(2 * parts):
                at = part * OUTPUTS
                words_ref[:, : INNER // 32] = scale_words(down_scales_ref[0, :, at : at + OUTPUTS].T)
                lhs = [p_ref.reshape(pieces * tile, INNER)] if stacked else [p_ref[p] for p in range(pieces)]
                y = _product(lhs, INNER, down_ref[0, at : at + OUTPUTS], words_ref[...], constants())
                if stacked:
                    y = sum(y[p * tile : p * tile + tile] for p in range(pieces))
                y_ref[:, pl.ds((2 * parts * m + part) * OUTPUTS, OUTPUTS)] = y

            @pl.when(n == steps - 1)
            def _():
                def add(i, _):
                    by = lax.bitcast_convert_type(share_ref[begin + i], F32)
                    out_ref[pl.ds(row_ref[begin + i], 1), :] += y_ref[pl.ds(i, 1), :] * by
                    return 0

                lax.fori_loop(0, size, add, 0)

        @pl.when(size > 0)
        def _():
            pl.when(n < first_down)(first)
            pl.when(n >= first_down)(last)

    whole = lambda shape: pl.BlockSpec(shape, lambda *_: (0,) * len(shape))
    # A block that a step does not use stays the one before or is already the next one; behind the last tile nothing moves.
    up = lambda g, n: jnp.minimum(n, first_down - 1)
    behind = lambda size, g, n: jnp.where(size[g] > 0, n, steps - 1)
    if still:
        up_block = lambda width: pl.BlockSpec((1, 1, parts * OUTPUTS, width), lambda *_: (0, 0, 0, 0))
        down_block = lambda width: pl.BlockSpec((1, 2 * parts * OUTPUTS, width), lambda *_: (0, 0, 0))
    else:
        up_block = lambda width: pl.BlockSpec((1, 1, parts * OUTPUTS, width), lambda g, n, row, expert, begin, size, share: (expert[g], up(g, behind(size, g, n)) // (4 // parts), up(g, behind(size, g, n)) % (4 // parts), 0))
        down_block = lambda width: pl.BlockSpec((1, 2 * parts * OUTPUTS, width), lambda g, n, row, expert, begin, size, share: (expert[g], jnp.maximum(behind(size, g, n) - first_down, 0), 0))
    # The compiler lays an array of 4,096 x 64 bytes with the 4,096 along the lanes, and would turn all of it round for a kernel that wants it otherwise. Turned in name alone it is read as it lies.
    down_scales = down_scales.swapaxes(-1, -2)
    of_down = down_block(INNER // 32).index_map
    scale_block = pl.BlockSpec((1, INNER // 32, 2 * parts * OUTPUTS), lambda *a: (of_down(*a)[0], 0, of_down(*a)[1]))
    scalars = [*tiles, lax.bitcast_convert_type(share, I32)]
    in_specs = [whole((r, WIDE)), up_block(INNER), up_block(128), down_block(INNER // 2), scale_block, whole((4, 8, LANES))]
    scratch = [pltpu.VMEM((OUTPUTS // 4, LANES), U32), pltpu.VMEM((tile, WIDE), BF), pltpu.VMEM((tile, WIDE), F32), pltpu.VMEM((pieces, tile, INNER), BF), pltpu.VMEM((tile, WIDE), F32)]
    given = dict(out_shape=jax.ShapeDtypeStruct((r, WIDE), F32), interpret=interpret, name="v4_experts_chosen")
    operands = q, gate_up, gate_up_scales, down, down_scales, jnp.asarray(_constants())
    if not buffers:
        return pl.pallas_call(
            body,
            grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=len(scalars), grid=(grid, steps), in_specs=in_specs, out_specs=whole((r, WIDE)), scratch_shapes=scratch),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary", "arbitrary"), vmem_limit_bytes=FAST),
            **given,
        )(*scalars, *operands)
    if not interpret:
        scalars.append(grid[None])

    def outer(*refs):
        numbers, large, (out_ref, *own) = refs[: len(scalars)], refs[len(scalars) : len(scalars) + len(in_specs)], refs[len(scalars) + len(in_specs) :]
        tables = numbers[:5]

        def of(spec, places):
            return pl.BlockSpec(spec.block_shape, lambda *at: spec.index_map(*at, *tables), memory_space=pltpu.VMEM, pipeline_mode=pl.Buffered(places))

        # rows, constants and results stay where they are for the whole call: one place each
        places = [1, *[buffers] * 4, 1]
        pltpu.emit_pipeline(
            lambda *blocks: body(*tables, *blocks, *own),
            grid=(grid if interpret else numbers[5][0], steps),
            in_specs=[of(s, n) for s, n in zip(in_specs, places)],
            out_specs=[of(whole((r, WIDE)), 1)],
        )(*large, out_ref)

    in_memory = lambda space: pl.BlockSpec(memory_space=space)
    return pl.pallas_call(
        outer,
        grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=len(scalars), grid=(1,), in_specs=[in_memory(pltpu.HBM)] * len(in_specs), out_specs=in_memory(pltpu.HBM), scratch_shapes=scratch),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",), vmem_limit_bytes=FAST),
        **given,
    )(*scalars, *operands)


def experts(x, ids, shares, gate_up, gate_up_scales, down, down_scales, *, first=0, pieces=2, tile=TILE, parts=1, buffers=0, stacked=False, still=False, interpret=False):
    """The routed experts of one chip: rows `x` `[R, 4096]` in bf16 with their choices `ids` and `shares` `[R, 6]`, in f32. The weights as they are loaded: `gate_up` `[E, 2, 2048, 2048]`
    bytes and its scales `[E, 2, 2048, 128]`, `down` `[E, 4096, 1024]` and `[E, 4096, 64]`. `first`: the number of this chip's first expert. NOTHING HERE LOOKS AT THE SCALES: a byte outside
    114 to 140 gives wrong numbers, so the caller has to know that there is none."""
    q = kernel.rows_in_halves(products.rounded(x, least=33)).astype(F32)
    tiles, share = tiles_of(ids, shares, first, gate_up.shape[0], tile)
    return call(q, tiles, share, gate_up, gate_up_scales, down, down_scales, tile=tile, pieces=pieces, parts=parts, buffers=buffers, stacked=stacked, still=still, interpret=interpret)
