"""Attention over pages: Coral's tables around upstream's kernel (`ragged_paged_attention/v3`), whose file is not touched.

Coral's changes are all here. The pool is `ui16` for the program, since a chip changes bits of a `bf16` array that nobody wrote, and the
kernel's reference to it is cast to `bf16` inside the Pallas body: a cast argument is a second pool. A call that only reads has the pool
as an input alone; `attend_paged` stores the step's rows too. Requests without a row go behind the others. Two key heads may stand in the pool as
Coral stores them, both keys and then both values: `_Paired` puts a key beside its value after they are loaded."""
import dataclasses
import itertools
from collections.abc import Iterator
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from tpu_inference.kernels.ragged_paged_attention.v3 import kernel as upstream

#: (queries fetched, positions fetched, queries computed, positions computed) at once
Blocks = tuple[int, int, int, int]

#: memory for vectors on a chip of v5e or v6e
VECTOR_MEMORY = 128 << 20
#: The part of it that a call declares on v6e. The compiled call then has a region of just this size, and the compiler refuses a kernel that needs
#: more. libtpu keeps the region free while the kernel runs, so a small one leaves room for other arrays.
CALL_MEMORY = 16 << 20


@dataclasses.dataclass(frozen=True)
class _Words:
    """The 32-bit words of a buffer whose rows hold `(key 0, key 1), (value 0, value 1)`. What is read is what upstream looks for in the place of head
    `head`: `(key, value)` of that head, the key in the low half."""

    ref: Any
    head: int

    shape = property(lambda self: self.ref.shape)
    dtype = property(lambda self: self.ref.dtype)

    def reshape(self, *shape):
        return dataclasses.replace(self, ref=self.ref.reshape(*shape))

    def __getitem__(self, words):
        """`words` is upstream's: every `stride`-th word from that of the head on. Both words of the row are loaded, so each head loads twice what it needs."""
        keys, values = (self.ref[pl.ds(words.start - self.head + i, words.size, words.stride)] for i in range(2))
        if self.head == 0:
            return keys & jnp.uint32(0xFFFF) | values << 16
        return keys >> 16 | values & jnp.uint32(0xFFFF0000)


class _Seen:
    """`ref.at[i]` as upstream writes it, for words that are read by `_Words`."""

    def __init__(self, ref, head: int):
        self.ref, self.head = ref, head

    at = property(lambda self: self)

    def __getitem__(self, i) -> _Words:
        return _Words(self.ref.at[i], self.head)


@dataclasses.dataclass(frozen=True)
class _Paired:
    """The buffer that upstream's kernel loads keys and values into, for a pool with both keys and then both values. A word of 32 bits is two numbers of `bf16`, and
    upstream looks for a key and its value in one. It fills the buffer through `at`, which is the buffer's own, and reads it in `load_bkv` alone: that asks for the
    words once for each key head, in the order of the heads, whatever block it reads. No shape or number of the call says which head it is, so `heads` counts."""

    ref: Any
    heads: Iterator[int] = dataclasses.field(default_factory=lambda: itertools.cycle(range(2)))

    shape = property(lambda self: self.ref.shape)
    dtype = property(lambda self: self.ref.dtype)
    at = property(lambda self: self.ref.at)

    def bitcast(self, dtype) -> _Seen:
        return _Seen(self.ref.bitcast(dtype), next(self.heads))


def upstream_tables(pages: jax.Array, lens: jax.Array, starts: jax.Array):
    """Coral's tables as upstream wants them: (lens, pages, starts, distribution).

    Upstream waits for data that nobody fetches if a request in the middle has no row, so those go behind the others. The rows of
    the others still stand one after another. Its fast part takes the leading requests of one row, however many there are.
    """
    rows = starts[1:] - starts[:-1]
    order = jnp.argsort(rows == 0, stable=True)
    rows, lens, pages = rows[order], lens[order], pages[order]
    running = jnp.sum(jnp.cumprod(rows == 1), dtype=jnp.int32)
    live = jnp.sum(rows > 0, dtype=jnp.int32)
    starts = jnp.concatenate([jnp.zeros(1, jnp.int32), jnp.cumsum(rows, dtype=jnp.int32)])
    return lens, pages.reshape(-1), starts, jnp.stack([running, running, live])


def _call(q, new, pool, tables, blocks: Blocks, case: upstream.RpaCase, scale: float, window: int, keys_before_values: bool, vector_memory: int, causal: bool = True):
    """One Pallas call as upstream's `run_rpa_kernel` makes it. With `new`, the step's keys and values as the rows of the pool that they become, it is
    upstream's own mode: the kernel stores them beside its other work, and the pool comes back in its place. Without them the pool is an input only.

    Upstream's own call names the pool as an output that takes the input's place, also with `update_kv_cache=False`. XLA then copies
    a pool that the program does not give away. The body asks for a reference to write the pool by, which it does not use in this
    mode, and for the step's own keys and values, of which it fetches 0 rows. Both are references to the pool that is read.
    """
    bq, bkv, bq_compute, bkv_compute = blocks
    heads, _, *head = q.shape
    entries = pool.shape[0] * pool.shape[1]
    raw = pool.dtype != q.dtype
    stride = pool.shape[2] + upstream.has_bank_conflicts(pool.shape[2])
    per_head = bq * head[0] * head[1]
    # what the body keeps between its steps: which buffers are in use, what was sent, what was stored
    state = (jnp.zeros(3, jnp.int32), jnp.full(4, -1, jnp.int32), jnp.full(6, -1, jnp.int32))
    scalars = (*tables, *state)
    stores = new is not None
    given, back = ((q, new, pool), (q, pool)) if stores else ((q, pool), (q,))

    def body(*refs):
        prefetched, refs = refs[:7], refs[7:]
        cast = lambda ref: ref.bitcast(q.dtype) if raw else ref  # here and not before the call: there a cast argument becomes another pool
        if stores:
            (q_ref, new_ref, pool_ref, out_ref, kept_ref), scratch = refs[:5], refs[5:]
            pool_ref, kept_ref = cast(pool_ref), cast(kept_ref)
        else:
            (q_ref, pool_ref, out_ref), scratch = refs[:3], refs[3:]
            pool_ref = kept_ref = cast(pool_ref)
            new_ref = pool_ref.reshape(entries, *pool.shape[2:])
        if keys_before_values:
            scratch = (_Paired(scratch[0]), *scratch[1:])
        upstream._ragged_paged_attention_kernel(
            *prefetched, q_ref, new_ref, pool_ref, out_ref, kept_ref, *scratch,
            use_causal_mask=causal,
            update_kv_cache=stores,
            sm_scale=scale,
            sliding_window=window or None,
            mask_value=jnp.finfo(q.dtype).min,
            static_q_len=1 if case == upstream.RpaCase.DECODE else None,
            bq_sz=bq,
            bkv_sz=bkv,
            bq_csz=bq_compute,
            bkv_csz=bkv_compute,
            case=case,
        )

    queries = pltpu.VMEM((2, heads, bq, *head), q.dtype)
    softmax = pltpu.VMEM((heads, per_head, 128), q.dtype)
    return pl.pallas_call(
        body,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(scalars),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * len(given),
            out_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 2 if stores else pl.BlockSpec(memory_space=pltpu.HBM),
            grid=(1,),
            scratch_shapes=[
                pltpu.VMEM((2, bkv, stride, *pool.shape[3:]), q.dtype),
                queries,
                queries,
                pltpu.SemaphoreType.DMA((4, 2)),
                softmax,
                softmax,
                pltpu.VMEM((heads, per_head, head[2]), q.dtype),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vector_memory,
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),
        out_shape=[jax.ShapeDtypeStruct(a.shape, a.dtype) for a in back] if stores else jax.ShapeDtypeStruct(q.shape, q.dtype),
        input_output_aliases={len(scalars): 0} | ({len(scalars) + 2: 1} if stores else {}),
        name=f"attend_{'and_store_' if stores else ''}{case.name.lower() if causal else 'picture'}",
    )(*scalars, *given)


def score_scale(divisor: int) -> float:
    """What a query times a key is multiplied by, where the scores are divided by the root of `divisor`."""
    return divisor**-0.5


def _can_be_paired(q, pool, *new):
    """`_Paired` splits words of two `bf16` numbers, for two key heads of 128."""
    if pool.shape[2:] != (2, 2, 128) or q.dtype != jnp.bfloat16 or any(x.dtype != q.dtype for x in new):
        raise ValueError(f"a pool {pool.shape} for queries of {q.dtype}: a key is put beside its value for two key heads of 128 numbers of bf16 alone")


def attend_paged(
    q, k, v, pool, pages, lens, starts, *, running: Blocks, prompts: Blocks, divisor: int | None = None, window: int = 0, keys_before_values: bool = False,
    vector_memory: int = VECTOR_MEMORY,
) -> tuple[jax.Array, jax.Array]:
    """`attend_paged_read` of the pool that holds the step's keys and values, and that pool, in its own place. The place of a new row is that of its position in the
    list of its request; a request without a row stores nothing. No list may hold, up to its length, a position that ANOTHER request writes in this step: the requests go one after
    another, and the other would read what stood there before. With a `window` a request may have at most `window` rows in the step: the kernel stores in its last block of queries,
    which begins to read a window before itself, and new rows before that would be lost without a word."""
    _, heads, dim = q.shape
    shape, keys = pool.shape, pool.shape[2]
    if keys_before_values:
        _can_be_paired(q, pool, k, v)
    if pool.dtype == jnp.float32:  # as below
        pool = pool.reshape(*shape[:2], 2 * keys, 1, shape[4])
    tables = upstream_tables(pages, lens, starts)
    # The rows of a pool with both keys and then both values are laid here: upstream's `merge_kv` has the other order in the same shape. They stay the numbers
    # that they are: a cast to whole numbers in front of the call loses bits on a chip.
    paired = jnp.stack([k, v], axis=1) if keys_before_values else None
    q, new = upstream.prepare_inputs(q, k, v)
    new = paired if keys_before_values else new
    for blocks, case in ((running, upstream.RpaCase.DECODE), (prompts, upstream.RpaCase.MIXED)):
        q, pool = _call(q, new, pool, tables, blocks, case, score_scale(divisor or dim), window, keys_before_values, vector_memory)
    return upstream.prepare_outputs(q, heads // keys, dim), pool.reshape(shape)


def attend_paged_read(
    q, pool, pages, lens, starts, *, running: Blocks, prompts: Blocks, divisor: int | None = None, window: int = 0, keys_before_values: bool = False,
    vector_memory: int = VECTOR_MEMORY,
) -> jax.Array:
    """`attend_paged_read` of the contract. The pool is `ui16`, the bits of `bf16` numbers (or `f32`, for tests). `running` are the block
    sizes for requests of one row, `prompts` for all others.

    `divisor`: the scores are divided by its root; None is the width of a head. `window`: a row sees so many positions, the last of them its own; 0 is all of them.
    A request may then list only the pages from some position on, and `lens` counts from there. `keys_before_values`: the pool is `[page, position, kind, head, number]`,
    keys and then values, for two key heads; else `[page, position, head, kind, number]`. `vector_memory`: what a call may use of the memory for vectors; the compiler
    refuses one that needs more."""
    _, heads, dim = q.shape
    keys = pool.shape[2]
    if keys_before_values:
        _can_be_paired(q, pool)
    if pool.dtype == jnp.float32:  # upstream has a key and its value side by side in one word, or one after the other
        pool = pool.reshape(*pool.shape[:2], 2 * keys, 1, pool.shape[4])
    tables = upstream_tables(pages, lens, starts)
    unused = jnp.zeros((q.shape[0], keys, dim), q.dtype)
    q, _ = upstream.prepare_inputs(q, unused, unused)
    for blocks, case in ((running, upstream.RpaCase.DECODE), (prompts, upstream.RpaCase.MIXED)):
        q = _call(q, None, pool, tables, blocks, case, score_scale(divisor or dim), window, keys_before_values, vector_memory)
    return upstream.prepare_outputs(q, heads // keys, dim)


#: How many entries more than requests the tables of `attend_runs_read` have: a picture cuts its request's rows into two runs more at the most.
RUNS_MORE = 8


def runs_of(pages, lens, starts, high):
    """The runs of a step, from the tables of its requests and `high`: (pages, lens, starts, picture), an entry a run, in the order of the step's rows.

    A request's rows are cut into runs of text and whole pictures. `high[t]` is the end of what row t sees: for a row of text its own position + 1, for one of a picture the end of the picture. So neighbours
    of one request with the same `high` are rows of one picture, and no other rows are. Nothing else is asked of `high`: whether it counts from the request's first position or from its first listed page is
    the same here. The end of a run is that of its last row. A row of no request belongs to no run, whatever its `high` is."""
    rows, requests = high.shape[0], lens.shape[0]
    row, none = jnp.arange(rows, dtype=jnp.int32), jnp.zeros(1, bool)
    request = jnp.minimum(jnp.sum(row[:, None] >= starts[None, 1:], axis=1, dtype=jnp.int32), requests - 1)
    live = row < starts[-1]
    together = live[1:] & (request[1:] == request[:-1])
    alike = together & (high[1:] == high[:-1])
    picture = jnp.concatenate([none, alike]) | jnp.concatenate([alike, none])
    goes_on = jnp.concatenate([none, alike | together & ~picture[1:] & ~picture[:-1]])
    run = jnp.cumsum(live & ~goes_on, dtype=jnp.int32) - 1
    first = jnp.sum(live[:, None] & (run[:, None] < jnp.arange(requests + RUNS_MORE + 1, dtype=jnp.int32)[None]), axis=0, dtype=jnp.int32)
    last = jnp.maximum(first[1:] - 1, 0)
    of = request[last]
    return pages[of], lens[of] - starts[of + 1] + last + 1, first, picture[last]


def _by_kind(pages, lens, starts, picture, rows: int):
    """The runs in the order of the kernel's three passes: text of one row, other text, pictures, and those without a row. Their (lens, pages, starts), how many of the first three kinds there are,
    and for each of the step's rows its place in that order. A row of no run stays where it is."""
    size = starts[1:] - starts[:-1]
    kind = jnp.where(size == 0, 3, jnp.where(picture, 2, jnp.where(size == 1, 0, 1)))
    order = jnp.argsort(kind, stable=True)
    first = jnp.concatenate([jnp.zeros(1, jnp.int32), jnp.cumsum(size[order], dtype=jnp.int32)])
    row = jnp.arange(rows, dtype=jnp.int32)
    run = jnp.minimum(jnp.sum(row[:, None] >= starts[None, 1:], axis=1, dtype=jnp.int32), size.shape[0] - 1)
    to = jnp.where(row < starts[-1], first[jnp.argsort(order)[run]] + row - starts[run], row)
    counts = [jnp.sum(kind == k, dtype=jnp.int32) for k in range(3)]
    return lens[order], pages[order].reshape(-1), first, counts, to


def attend_runs_read(
    q, pool, pages, lens, starts, high, *, running: Blocks, prompts: Blocks, pictures: Blocks, divisor: int | None = None, window: int = 0, keys_before_values: bool = False,
    vector_memory: int = VECTOR_MEMORY,
) -> jax.Array:
    """`attend_paged_read` for a step that holds whole pictures, whose rows see one another. The tables are those of its requests, and `high` says for each row the end of what it sees (`runs_of`).
    All of the step's keys and values are in the pool. A row of text sees the positions up to its own, a row of a picture all up to the picture's end; with a `window` neither sees anything that lies
    `window` or more before its own position. It is upstream's kernel: each run is a request of its own there, and the passes over text and pictures set its switch `use_causal_mask`."""
    rows, heads, dim = q.shape
    keys = pool.shape[2]
    if not keys_before_values or pool.shape[2:] != (2, 2, 128) or q.dtype != jnp.bfloat16:
        raise ValueError(f"a pool {pool.shape} for queries of {q.dtype}: two key heads of 128 numbers of bf16, both keys and then both values, alone")
    lens, pages, first, (single, text, whole), to = _by_kind(*runs_of(pages, lens, starts, high), rows)
    q = q[jnp.argsort(to)]
    unused = jnp.zeros((rows, keys, dim), q.dtype)
    q, _ = upstream.prepare_inputs(q, unused, unused)
    texts, live = single + text, single + text + whole
    for blocks, case, begin, end, causal in (
        (running, upstream.RpaCase.DECODE, single, single, True), (prompts, upstream.RpaCase.MIXED, single, texts, True), (pictures, upstream.RpaCase.MIXED, texts, live, False),
    ):
        tables = lens, pages, first, jnp.stack([begin, begin, end])
        q = _call(q, None, pool, tables, blocks, case, score_scale(divisor or dim), window, keys_before_values, vector_memory, causal=causal)
    return upstream.prepare_outputs(q, heads // keys, dim)[to]


def shapes(*, H, G, D, C, R, Q, M, P):
    a = jax.ShapeDtypeStruct
    return (
        a((R, H, D), jnp.bfloat16), a((P, C, G, 2, -(-D // 128) * 128), jnp.uint16),
        a((Q, M), jnp.int32), a((Q,), jnp.int32), a((Q + 1,), jnp.int32),
    )
