"""DeepSeek V4's products over the published bytes, in plain operations that become StableHLO text. No Pallas, no whole unpacked copy.

**What is exact.** A weight becomes one bf16 number, bit by bit, never by a rounding: an FP4 code has 2 digits and an FP8 code 4, bf16 has 8,
and a scale is a power of two. `rounded` gives exact numbers too. `between` gives a code times a scale that is no power of two: `pieces=1`
rounds that to bf16, `pieces=2` gives it as the sum of two bf16 numbers, for twice the down product.

**The two halves of a byte.** Codes 0, 2, 4, .. of a row lie in the low halves, the others in the high ones. Nothing brings them back
beside each other: the row's numbers are put into the order of the halves instead, which is far less to move.

**Two orders of the same bytes.** As published, a matrix lies output by output, and a chip's product wants the outputs innermost: the compiler turns each
matrix round before it multiplies. `turned` takes the bytes, with the same two codes in each, already so: `[.., inputs, outputs]`, a transpose at load."""
import jax
import jax.numpy as jnp
from jax import lax

U16, U32, I32, BF, F32 = jnp.uint16, jnp.uint32, jnp.int32, jnp.bfloat16, jnp.float32
GROUP, FP4_BLOCK, LIMIT = 128, 32, 10.0
LEAST_BETWEEN = 1e-30


def _bits(x):
    return lax.bitcast_convert_type(x, U16)


def _number(bits):
    return lax.bitcast_convert_type(bits.astype(U16), BF)


def _nearest(v, ties: str):
    return lax.round(v, lax.RoundingMethod.TO_NEAREST_EVEN if ties == "even" else lax.RoundingMethod.AWAY_FROM_ZERO)


def rounded(x, *, least: int, ties="even"):
    """`coral/quant-mx` for groups of 128 in FP8: `x` in bf16, the result exact in bf16. The scale is read from the bits of the group's largest
    number: 448 is `1.75 2^8`, so a number up to `1.75 2^e` takes `2^(e - 8)` and a larger one twice that."""
    groups = x.reshape(*x.shape[:-1], -1, GROUP)
    largest = jnp.max((_bits(groups) & 0x7FFF).astype(I32), axis=-1, keepdims=True)
    field = jnp.maximum((largest >> 7) - 8 + ((largest & 127) > 96), 127 - least)
    y = groups * _number((254 - field) << 7)
    # The format has 4 digits from 2^-6 on and one step below.
    power = jnp.maximum(((_bits(y) & 0x7FFF) >> 7).astype(I32), 121)
    code = _nearest(y * _number((257 - power) << 7), ties) * _number((power - 3) << 7)
    return (code * _number(field << 7)).reshape(x.shape)


def between(v, *, pieces=1, ties="even", factor=None):
    """The rounding inside an expert: `v` in f32, the scale of a group its largest number over 448. The result in `pieces` bf16 numbers.
    `factor` is multiplied in before those are made, so it costs no rounding of 16 bits of its own."""
    groups = v.reshape(*v.shape[:-1], -1, GROUP)
    scale = jnp.maximum(jnp.max(jnp.abs(groups), axis=-1, keepdims=True) / 448.0, LEAST_BETWEEN)
    y = groups / scale
    power = jnp.maximum((lax.bitcast_convert_type(jnp.abs(y), I32) >> 23), 121)
    number = lambda field: lax.bitcast_convert_type(field << 23, F32)
    whole = (_nearest(y * number(257 - power), ties) * number(power - 3) * scale).reshape(v.shape)
    whole = whole if factor is None else whole * factor
    made = []
    for _ in range(pieces):
        # Not a pair of conversions, which a compiler may take out.
        near = lax.reduce_precision(whole, exponent_bits=8, mantissa_bits=7)
        made.append(near.astype(BF))
        whole = whole - near
    return made


def _signed(size, sign):
    """`size` with the sign bit `sign`, as bf16: both are exact, so the conversion rounds nothing."""
    return lax.bitcast_convert_type(lax.bitcast_convert_type(size, U32) | sign, F32).astype(BF)


def _float(field):
    """`2^(field - 127)`."""
    return lax.bitcast_convert_type(field << 23, F32)


#: Twice the sizes of the eight FP4 codes, four bits each: 0, 1, 2, 3, 4, 6, 8, 12.
DOUBLED = 0xC8643210


def fp4_halves(codes, scales, turned: bool):
    """The numbers of the low and of the high halves of `[O, n]` bytes, each `[O, n]` in bf16, with a scale byte for 16 bytes of a row; `turned`: of
    `[n, O]` bytes. Arrays of such matrices go too. The two ways below give the same numbers; each is the cheaper one, by the compiler's guess, for its order."""
    before, after = (codes.shape[:-2], codes.shape[-1:]) if turned else (codes.shape[:-1], ())
    each = jnp.broadcast_to(jnp.expand_dims(scales, len(before) + 1), (*before, codes.shape[len(before)] // (FP4_BLOCK // 2), FP4_BLOCK // 2, *after))
    wide, each = codes.astype(U32), each.reshape(codes.shape).astype(U32)
    if turned:
        # The size out of one word that holds all eight, times half the scale.
        half = _float(each - 1)
        size = lambda at: ((U32(DOUBLED) >> at) & 15).astype(I32).astype(F32) * half
        sizes = size((wide & 7) << 2), size((wide >> 2) & 28)
    else:
        # The code's exponent and digit stand where f32 has them: right but for the codes 0 and 1, and the least of `g` and `2 g - 1` is right for all.
        one, half = _float(each), (each - 1) << 23

        def size(digits):
            g = lax.bitcast_convert_type(digits + half, F32)
            return jnp.minimum(g, g + g - one)

        sizes = size((wide & 7) << 22), size((wide & 0x70) << 18)
    return _signed(sizes[0], (wide & 8) << 28), _signed(sizes[1], (wide & 0x80) << 24)


def fp8_plain(codes):
    """Bytes of e4m3 as exact bf16. Below 8 a code has no leading 1; read with one it is `g`, and the least of `g` and `2 g - 2^-6` is right for all."""
    wide = codes.astype(U32)
    g = lax.bitcast_convert_type(((wide & 127) << 20) + U32(120 << 23), F32)
    return _signed(jnp.minimum(g, g + g - 2.0**-6), (wide & 128) << 24)


def _fp8_dot(q, codes, scales, way: str):
    """`q` times `[O, I]` bytes of e4m3 with a scale byte for 128 x 128 of them. `cast`: the compiler's own conversion of the format, and the scale on
    the weight. `row`: the scale on the row, one row for each block of outputs, which is exact too. `10 <= scale <= 246`, a scale of the row included."""
    (r, i), o = q.shape, codes.shape[0]
    if way == "cast":
        blocks = lax.bitcast_convert_type(codes, jnp.float8_e4m3fn).reshape(o // GROUP, GROUP, i // GROUP, GROUP)
        w = (blocks.astype(F32) * _float(scales[:, None, :, None].astype(U32))).astype(BF)
        return lax.dot_general(q.reshape(r, i // GROUP, GROUP), w, (((1, 2), (2, 3)), ((), ())), preferred_element_type=F32).reshape(r, o)
    rows = q.reshape(r, 1, i // GROUP, GROUP) * _number(scales[None, :, :, None].astype(U16) << 7)
    w = fp8_plain(codes).reshape(o // GROUP, GROUP, i)
    y = lax.dot_general(rows.reshape(r, o // GROUP, i), w, (((2,), (2,)), ((1,), (0,))), preferred_element_type=F32)
    return jnp.moveaxis(y, 0, 1).reshape(r, o)


def _dot(a, w, turned: bool):
    """`[R, I]` times `[O, I]`, or `[I, O]` if `turned`: exact products of bf16, sums in f32."""
    return lax.dot_general(a, w, (((1,), (0 if turned else 1,)), ((), ())), preferred_element_type=F32)


def fp8(x, codes, scales, *, least: int, ties="even", way="cast"):
    return _fp8_dot(rounded(x, least=least, ties=ties), codes, scales, way).astype(BF)


def _turned(q):
    """The numbers of the low halves, and those of the high ones."""
    pairs = q.reshape(*q.shape[:-1], -1, 2)
    return pairs[..., 0], pairs[..., 1]


def _fp4_dot(q, codes, scales, turned: bool):
    """`q` in two halves. By the compiler's guess a product a half is cheaper for turned bytes, and one over both, end to end, for the others."""
    halves = fp4_halves(codes, scales, turned)
    if turned:
        return _dot(q[0], halves[0], True) + _dot(q[1], halves[1], True)
    return _dot(jnp.concatenate(q, -1), jnp.concatenate(halves, -1), False)


def _expert(q, gate_up, down, *, turned, pieces, ties):
    """One expert for all rows of `q`: `down(P(silu(min(gate, 10)) * cut(up)))` in f32."""
    gate, up = jnp.split(_fp4_dot(q, *gate_up, turned), 2, axis=-1)
    gate = jnp.minimum(gate, LIMIT)
    inside = gate * (1 / (1 + jnp.exp(-gate))) * jnp.clip(up, -LIMIT, LIMIT)
    return sum(_fp4_dot(_turned(p), *down, turned) for p in between(inside, pieces=pieces, ties=ties))


def _at(weights, e):
    return tuple(lax.dynamic_index_in_dim(w, e, 0, keepdims=False) for w in weights)


def _table(ids, shares, count):
    """`[R, count]`: the share that a row gives to an expert, and whether it takes it at all."""
    at = ids[:, :, None] == jnp.arange(count, dtype=ids.dtype)
    return jnp.sum(jnp.where(at, shares[:, :, None], 0), axis=1), jnp.any(at, axis=1)


def every(x, ids, shares, gate_up, gate_up_scales, down, down_scales, *, first=0, turned=False, pieces=1, ties="even"):
    """All experts one after another, all rows through each; what a row did not take is left out."""
    count = gate_up.shape[0]
    q = _turned(rounded(x, least=33, ties=ties))
    share, takes = _table(ids - first, shares, count)

    def add(e, total):
        y = _expert(q, _at((gate_up, gate_up_scales), e), _at((down, down_scales), e), turned=turned, pieces=pieces, ties=ties)
        return total + jnp.where(takes[:, e, None], share[:, e, None] * y, 0)

    return lax.fori_loop(0, count, add, jnp.zeros(x.shape, F32)).astype(BF)


def at_once(x, ids, shares, gate_up, gate_up_scales, down, down_scales, *, first=0, turned=False, pieces=1, ties="even"):
    """All experts in one product, all rows through all."""
    count = gate_up.shape[0]
    share, takes = _table(ids - first, shares, count)
    ins = 1 if turned else 2
    wide = lambda q, w: lax.dot_general(q, w, (((1,), (ins,)), ((), ())), preferred_element_type=F32)
    a = sum(wide(q, w) for q, w in zip(_turned(rounded(x, least=33, ties=ties)), fp4_halves(gate_up, gate_up_scales, turned)))
    gate, up = jnp.split(a, 2, axis=-1)
    gate = jnp.minimum(gate, LIMIT)
    inside = gate * (1 / (1 + jnp.exp(-gate))) * jnp.clip(up, -LIMIT, LIMIT)
    # An expert that a row did not take gets zeros here, whatever its numbers are.
    total = 0
    for p in between(jnp.where(takes[:, :, None], inside, 0), pieces=pieces, ties=ties, factor=share[:, :, None]):
        for half, w in zip(_turned(p), fp4_halves(down, down_scales, turned)):
            total = total + lax.dot_general(half, w, (((1, 2), (0, ins)), ((), ())), preferred_element_type=F32)
    return total.astype(BF)


def taken(x, ids, shares, gate_up, gate_up_scales, down, down_scales, *, first=0, turned=False, pieces=1, ties="even"):
    """Only the experts that some row takes, one after another, all rows through each. The time depends on the choice."""
    count = gate_up.shape[0]
    q = _turned(rounded(x, least=33, ties=ties))
    share, takes = _table(ids - first, shares, count)
    some = jnp.any(takes, axis=0)
    order = jnp.argsort(~some, stable=True)

    def add(held):
        i, total = held
        e = order[i]
        y = _expert(q, _at((gate_up, gate_up_scales), e), _at((down, down_scales), e), turned=turned, pieces=pieces, ties=ties)
        of = lambda a: lax.dynamic_index_in_dim(a, e, 1)
        return i + 1, total + jnp.where(of(takes), of(share) * y, 0)

    many = jnp.sum(some)
    start = (jnp.zeros((), many.dtype), jnp.zeros(x.shape, F32))
    return lax.while_loop(lambda held: held[0] < many, add, start)[1].astype(BF)


def sorted_by_expert(x, ids, shares, gate_up, gate_up_scales, down, down_scales, *, tile: int, first=0, turned=False, pieces=1, ties="even"):
    """The choices that name an expert of this chip, sorted by it, up to `tile` choices of one expert at a time. An expert that more take
    is unpacked again for the next tile. The time depends on the choice."""
    count, chosen = gate_up.shape[0], ids.shape[1]
    q = _turned(rounded(x, least=33, ties=ties))
    place = (ids - first).reshape(-1)
    key = jnp.where((place >= 0) & (place < count), place, count)
    order = jnp.argsort(key, stable=True)
    many = jnp.sum(key < count)
    # Behind the last choice a tile finds no expert.
    key = jnp.pad(key[order], (0, tile), constant_values=count)
    row = jnp.pad((order // chosen).astype(I32), (0, tile))
    share = jnp.pad(shares.reshape(-1)[order], (0, tile))

    def add(held):
        at, total = held
        cut = lambda a: lax.dynamic_slice_in_dim(a, at, tile)
        e, rows, one = key[at], cut(row), cut(key) == key[at]
        y = _expert(tuple(h[rows] for h in q), _at((gate_up, gate_up_scales), e), _at((down, down_scales), e), turned=turned, pieces=pieces, ties=ties)
        total = total.at[rows].add(jnp.where(one[:, None], cut(share)[:, None] * y, 0))
        return at + jnp.sum(one).astype(at.dtype), total

    start = (jnp.zeros((), many.dtype), jnp.zeros(x.shape, F32))
    return lax.while_loop(lambda held: held[0] < many, add, start)[1].astype(BF)
