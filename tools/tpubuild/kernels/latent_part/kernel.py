# Upstream: https://github.com/vllm-project/tpu-inference @ 8c924ec10350d8503b83e3016ff22b49b22dc8f5 tpu_inference/kernels/mla/v1/kernel.py (Apache-2.0)
# Changes: A body of Coral's own for pages that are dealt to the chips. It keeps v1's arithmetic and its order of loads, waits and stores.
"""Attention over pages of latents that are dealt to the chips: what one chip adds, for all heads, over the positions whose pages it has.

Each chip gives three parts for a row's head: its largest score, the sum of exp(score - largest), and that sum with the values. The caller puts the
chips' parts together. The key rows of the weight go to the query and the value rows to what was attended, so no key and no value is made here.

No kernel of upstream's does this. `mla/v1`, which `kernels/latent` calls, counts the positions that a row sees on from its block's first row; here a request's pages on one chip
have gaps between them. The arithmetic and the order of loads, waits and stores are `v1`'s. The body is Coral's: one block of rows of one request a turn, and each
transfer is worked out from the block's number alone, so that a wait asks for just what was started."""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from kernels.latent.kernel import VECTOR_MEMORY, Blocks, score_scale

#: The score of a position that a row does not see. No weight is left of it beside a position that the row sees.
UNSEEN = -0.7 * float(jnp.finfo(jnp.float32).max)

#: The largest score that a chip hands on where it has no position for a row. It is finite: the call's contract says so of every row, and what is proved of the putting together rests on it.
NOTHING = float(jnp.finfo(jnp.float32).min)

#: A word of a chip's own list: the page's place in the request from bit 16 on, its place in the chip's pool below. A page that lies elsewhere has this bit too, so it is sorted behind.
ELSEWHERE = 1 << 30


def own_pages(pages, lens, chip, here: int, page: int):
    """(words, before, mine), each `[requests, pages]`: the words of the pages that lie on this chip, in the order of the text and in front;
    how many of them stand before a place of the common table; and whether that place's page is one. `here` pages lie on a chip."""
    place = jnp.arange(pages.shape[1], dtype=jnp.int32)
    mine = (place * page < lens[:, None]) & (pages // here == chip)
    words = jnp.where(mine, 0, ELSEWHERE) | place << 16 | pages % here
    return jnp.sort(words, axis=1), jnp.cumsum(mine, axis=1, dtype=jnp.int32) - mine, mine


def seen_here(rows: int, before, mine, lens, starts, page: int):
    """How many positions of this chip's own list each row sees: those up to its own, and they are the first ones. 0 for a row past the live ones."""
    row = jnp.arange(rows, dtype=jnp.int32)
    r = jnp.minimum(jnp.sum(starts[1:, None] <= row, axis=0, dtype=jnp.int32), lens.shape[0] - 1)
    position = lens[r] - starts[r + 1] + row
    place = jnp.clip(position // page, 0, before.shape[1] - 1)
    return jnp.where(row < starts[-1], before[r, place] * page + jnp.where(mine[r, place], position % page + 1, 0), 0)


def blocks_of(chosen, seen, lens, starts, rows: int, most: int, at_once: int):
    """The rows of the `chosen` requests in blocks of up to `rows` of one request: `[6, most]` with the request, the first row, how many, how many positions the last of them sees
    here, the first one's own position, and the turns over `at_once` positions that all blocks before it take. Then how many blocks see any position; those are in front."""
    count = jnp.where(chosen, starts[1:] - starts[:-1], 0)
    count = -(-count // rows)
    end = jnp.cumsum(count, dtype=jnp.int32)
    block = jnp.arange(most, dtype=jnp.int32)
    r = jnp.minimum(jnp.sum(end[:, None] <= block, axis=0, dtype=jnp.int32), lens.shape[0] - 1)
    first = starts[r] + (block - end[r] + count[r]) * rows
    size = jnp.clip(starts[r + 1] - first, 0, rows)
    need = jnp.where(block < end[-1], seen[jnp.clip(first + size - 1, 0, seen.shape[0] - 1)], 0)
    order = jnp.argsort(need == 0, stable=True)
    turns = -(-need // at_once)[order]
    table = jnp.stack([r, first, size, need, lens[r] - starts[r + 1] + first])[:, order]
    return jnp.concatenate([table, (jnp.cumsum(turns, dtype=jnp.int32) - turns)[None]]), jnp.sum(need > 0, dtype=jnp.int32)


def _used(latent: int, rope: int) -> int:
    """The numbers of a cell that somebody wrote: what stands behind them must not be multiplied, not even by 0."""
    return latent + rope


def _body(own, blocks, q_ref, pool_ref, *refs, heads: int, most_pages: int, block_pages: int, used: int, scale: float):
    """One turn: one block of rows over all positions that it sees here."""
    *_, out_ref, marks_ref, cells_x2, q_x2, out_x2, marks_x2, sems, top_ref, total_ref, sum_ref = refs
    here, page_pairs, _, width = pool_ref.shape
    rows, latent, page = q_x2.shape[1], out_ref.shape[3], 2 * page_pairs
    lines, at_once = rows * heads, block_pages * page
    pool_ref = pool_ref.reshape(here * page_pairs, 2, width)
    b, live = pl.program_id(0), pl.num_programs(0)

    def move(source, target, sem, wait):
        copy = pltpu.make_async_copy(source, target, sem)
        if wait:
            copy.wait()
        else:
            copy.start()

    def queries(b, wait=False):
        first, size = blocks[1, b], blocks[2, b]
        move(q_ref.at[pl.ds(first, size)], q_x2.at[b % 2].at[pl.ds(0, size)], sems.at[0, b % 2], wait)

    def cells(b, turn, wait=False):
        r, left, slot = blocks[0, b], blocks[3, b] - turn * at_once, (blocks[5, b] + turn) % 2

        def one(i, _):
            pairs = jnp.minimum(page_pairs, (left - i * page + 1) // 2)
            entry = own[r * most_pages + turn * block_pages + i] & 0xFFFF
            move(pool_ref.at[pl.ds(entry * page_pairs, pairs)], cells_x2.at[slot].at[pl.ds(i * page_pairs, pairs)], sems.at[1, slot], wait)

        lax.fori_loop(0, jnp.minimum((left + page - 1) // page, block_pages), one, None, unroll=False)

    def answers(b, wait=False):
        first, size = blocks[1, b], blocks[2, b]
        for k, (buffer, target) in enumerate(((out_x2, out_ref), (marks_x2, marks_ref))):
            move(buffer.at[b % 2].at[pl.ds(0, size)], target.at[pl.ds(first, size)], sems.at[2 + k, b % 2], wait)

    def numbers(buffer, slot, pairs, wide):
        return pltpu.bitcast(buffer.bitcast(jnp.uint32).at[slot].reshape(pairs, wide)[...], q_ref.dtype)

    def broadcast(x, wide):
        return jnp.concatenate([x] * -(-wide // 128), axis=1)[:, :wide]

    r, need, position, turns = blocks[0, b], blocks[3, b], blocks[4, b], -(-blocks[3, b] // at_once)

    def over(turn, _):
        last = turn + 1 == turns
        next_b, next_turn = lax.select(last, b + 1, b), lax.select(last, 0, turn + 1)

        @pl.when(next_b < live)
        def _():
            cells(next_b, next_turn)

        @pl.when(turn == 0)
        def _():
            queries(b, wait=True)

        cells(b, turn, wait=True)
        left = need - turn * at_once
        iota = functools.partial(lax.broadcasted_iota, jnp.int32)
        held = numbers(cells_x2, (blocks[5, b] + turn) % 2, at_once // 2, width)
        held = jnp.where((iota(held.shape, 0) < left) & (iota(held.shape, 1) < used), held, 0)
        score = jnp.einsum("nd,md->nm", numbers(q_x2, b % 2, lines // 2, width), held, preferred_element_type=jnp.float32) * scale
        # where each place of the block stands in the text: a request's pages here have gaps between them
        words = [own[r * most_pages + jnp.minimum(turn * block_pages + i, most_pages - 1)] for i in range(block_pages)]
        stands = jnp.concatenate([(word >> 16) * page + iota((lines, page), 1) for word in words], axis=1)
        unseen = (position + iota(score.shape, 0) // heads < stands) | (iota(score.shape, 1) >= left)
        score = jnp.where(unseen, UNSEEN, score)

        def before(ref, none):
            return jnp.where(turn == 0, jnp.full_like(ref, none), ref[...])

        top_before = before(top_ref, -jnp.inf)
        top = jnp.maximum(top_before, jnp.max(score, axis=1, keepdims=True))
        top_ref[...] = top
        share = jnp.exp(score - broadcast(top, at_once))
        less = jnp.exp(top_before - top)
        total_ref[...] = less * before(total_ref, 0.0) + jnp.sum(share, axis=1, keepdims=True)
        found = jnp.einsum("nm,md->nd", share, held[:, :latent], preferred_element_type=jnp.float32)
        sum_ref[...] = broadcast(less, latent) * before(sum_ref, 0.0) + found

    @pl.when(b == 0)
    def _():
        queries(0)
        cells(0, 0)

    @pl.when(b + 1 < live)
    def _():
        queries(b + 1)

    lax.fori_loop(0, turns, over, None, unroll=False)

    # a slot is written again only after what it held was stored
    @pl.when(b >= 2)
    def _():
        answers(b - 2, wait=True)

    out_x2.bitcast(jnp.uint32).at[b % 2].reshape(lines // 2, latent)[...] = pltpu.bitcast(sum_ref[...].astype(q_ref.dtype), jnp.uint32)
    marks_x2.at[b % 2].reshape(lines, 128)[...] = jnp.where(lax.broadcasted_iota(jnp.int32, (lines, 128), 1) == 0, top_ref[...], total_ref[...])
    answers(b)

    @pl.when(b == live - 1)
    def _():
        @pl.when(b >= 1)
        def _():
            answers(b - 1, wait=True)

        answers(b, wait=True)


def _parts(q, pool, own, table, live, before, blocks: Blocks, heads: int, latent: int, used: int, scale: float, name: str):
    """One Pallas call over the blocks of `table`. The pool is an input only. The results are the latents' sums in `bf16` and, for each head, its largest score and then its total 127 times over.
    `before` are these of another call, whose rows this one adds its own to."""
    (rows, block_pages), (_, pairs, two, width) = blocks, q.shape
    results = (jax.ShapeDtypeStruct((q.shape[0], pairs, two, latent), q.dtype), jax.ShapeDtypeStruct((q.shape[0], heads, 128), jnp.float32))

    def body(own, table, q_ref, pool_ref, *refs):
        _body(own, table, q_ref, pool_ref.bitcast(q.dtype), *refs, heads=heads, most_pages=own_shape[1], block_pages=block_pages, used=used, scale=scale)

    own_shape = own.shape
    line = pltpu.VMEM((rows * heads, 128), jnp.float32)
    return pl.pallas_call(
        body,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * (2 + len(before)),
            out_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 2,
            grid=(live,),
            scratch_shapes=[
                pltpu.VMEM((2, block_pages * pool.shape[1], 2, width), q.dtype),
                pltpu.VMEM((2, rows, pairs, two, width), q.dtype),
                pltpu.VMEM((2, rows, pairs, two, latent), q.dtype),
                pltpu.VMEM((2, rows, heads, 128), jnp.float32),
                pltpu.SemaphoreType.DMA((4, 2)),
                line,
                line,
                pltpu.VMEM((rows * heads, latent), jnp.float32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=VECTOR_MEMORY,
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),
        out_shape=results,
        input_output_aliases={4 + i: i for i in range(len(before))},
        name=name,
    )(own.reshape(-1), table, q, pool, *before)


def attend_latent_part(q, weight, pool, pages, lens, starts, chip, *, nope: int, gain: float, running: Blocks, prompts: Blocks):
    """(largest, total, values) of this chip: `[rows, heads]`, `[rows, heads]` and `[rows, heads, value]` in `f32`, over the positions up to a row's own whose pages lie here. A row
    that sees none, and one past the live ones, has `NOTHING`, 0 and 0.

    The contract: the largest score is a finite number for every row and head, also where the chip sees nothing; total and values are 0 there. It is said
    of steps whose own numbers are finite: a request with a NaN in its queries or cells gets one in its own rows, and in no other's.

    `pool` is the chip's own `S` pages, `[S, pairs of positions, 2, cell]` in `ui16`; page `p` of the common table `pages` lies on chip `p // S` at `p % S`. All else is as for
    `kernels/latent`. `running` are the blocks (rows, pages) of requests of one row, `prompts` those of all others."""
    (rows, heads, dim), (here, page_pairs, two, width), requests = q.shape, pool.shape, lens.shape[0]
    latent, rope, page = weight.shape[1], dim - nope, 2 * page_pairs
    if latent % 128 or heads % 2 or heads > 128 or two != 2 or width != latent + -(-rope // 128) * 128:
        raise ValueError(f"a pool {pool.shape} for {heads} heads, latents of {latent} and turned keys of {rope}")
    if pages.shape[1] > 1 << 14 or here > 1 << 16:
        raise ValueError(f"{pages.shape[1]} pages a request and {here} a chip: a word of the list has 14 and 16 bits for them")
    by_head = weight.reshape(heads, -1, latent)
    product = functools.partial(jnp.einsum, preferred_element_type=jnp.float32)
    fitted = product("rhn,hnl->rhl", q[..., :nope], by_head[:, :nope]).astype(q.dtype)
    wide = jnp.pad(jnp.concatenate([fitted, q[..., nope:]], axis=-1), ((0, 0), (0, 0), (0, width - latent - rope))).reshape(rows, heads // 2, 2, width)
    own, before, mine = own_pages(pages, lens, chip, here, page)
    seen = seen_here(rows, before, mine, lens, starts, page)
    count, parts = starts[1:] - starts[:-1], ()
    for name, chosen, blocks, most in (
        ("running", count == 1, running, min(requests, rows)),
        ("prompts", count > 1, prompts, rows // prompts[0] + min(requests, rows // 2)),
    ):
        table, live = blocks_of(chosen, seen, lens, starts, blocks[0], most, blocks[1] * page)
        parts = _parts(wide, pool, own, table, live, parts, blocks, heads, latent, _used(latent, rope), score_scale(gain, dim), f"attend_latent_part_{name}")
    latents, marks = parts
    some = (seen > 0)[:, None]
    values = product("rhl,hvl->rhv", latents.reshape(rows, heads, latent), by_head[:, nope:])
    return jnp.where(some, marks[..., 0], NOTHING), jnp.where(some, marks[..., 1], 0), jnp.where(some[..., None], values, 0)


def sums(largest, total, values):
    """What the caller computes of all chips' parts, stacked along the first axis, with one maximum and two sums over the chips: the total and the values."""
    less = jnp.exp(largest - jnp.max(largest, axis=0))
    return jnp.sum(total * less, axis=0), jnp.sum(values * less[..., None], axis=0)


def joined(largest, total, values):
    """The attention out of all chips' parts. A row past the live ones has a total of 0, and gets 0."""
    total, values = sums(largest, total, values)
    return jnp.where(total[..., None] == 0, 0, values / total[..., None]).astype(jnp.bfloat16)


def shapes(*, H, N, E, L, V, C, R, Q, M, P, chips):
    a = jax.ShapeDtypeStruct
    return (
        a((R, H, N + E), jnp.bfloat16), a((H * (N + V), L), jnp.bfloat16), a((P // chips, C // 2, 2, L + -(-E // 128) * 128), jnp.uint16),
        a((Q, M), jnp.int32), a((Q,), jnp.int32), a((Q + 1,), jnp.int32), a((), jnp.int32),
    )
