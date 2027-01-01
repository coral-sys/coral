"""Attention over pages of latents: Coral's tables and the operator's two small products around upstream's kernel (`mla/v1`), whose file is not touched.

A page keeps one latent and one turned key a position, and one weight makes every head's key and value of the latent. No key or value is
made here: the key rows of the weight go to the query, the query attends over the latents, and the value rows of the weight go to what comes out.

Coral's changes are all here. The pool is `ui16` for the program and is cast to `bf16` inside the Pallas body alone. The call only reads it:
upstream stores in front of its Pallas call, which is left out. Requests without a row go behind the others. The numbers of a cell behind
the turned key belong to nobody, so what stands there is made 0 before it is multiplied: 0 times NaN is NaN."""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from kernels.attention.kernel import upstream_tables
from tpu_inference.kernels.mla.v1 import kernel as upstream

#: What a call may use of the chip's memory for vectors. The compiler keeps so much free around a kernel whatever the kernel declares, and may have another array of the program
#: behind it. With this limit it refuses a kernel that needs more.
VECTOR_MEMORY = 16 << 20

#: (rows of queries, pages) at once
Blocks = tuple[int, int]


class _Keys:
    """Upstream's buffer of turned keys. Transfers go to the buffer itself. The body reads it as words of two numbers, and there each number from `width` on is 0."""

    def __init__(self, ref, width: int, words: bool = False):
        self.ref, self.width, self.words = ref, width, words

    @property
    def at(self):
        return _Slots(self) if self.words else self.ref.at

    def bitcast(self, dtype):
        return type(self)(self.ref.bitcast(dtype), self.width, True)

    def reshape(self, *shape):
        return type(self)(self.ref.reshape(*shape), self.width, self.words)

    def __getitem__(self, index):
        if not self.words:
            raise TypeError("the turned keys are read as words alone")
        read = self.ref[index]
        return jnp.where(lax.broadcasted_iota(jnp.int32, read.shape, read.ndim - 1) < self.width, read, 0)


class _Slots:
    def __init__(self, keys: _Keys):
        self.keys = keys

    def __getitem__(self, index):
        return type(self.keys)(self.keys.ref.at[index], self.keys.width, True)


class _NoRequest:
    """Where a kind of request ends that this call has none of. Upstream makes code for all its kinds in every call, by `if number < end` as it is traced, and its kind of
    one row asserts that the heads are a multiple of the rows of queries. This end is below every number already when the body is traced, so that kind is left out."""

    def __gt__(self, number):
        return False

    def __le__(self, number):
        return True


def _read(q, turned, pool, tables, blocks: Blocks, one_row: bool, scale: float, rope: int):
    """One Pallas call as upstream makes it, but for the pool: it is an input only, and no array of new latents is there to be stored."""
    lens, pages, starts, requests = tables
    rows, block_pages = blocks
    _, pairs, two, latent = q.shape
    page_pairs = pool.shape[1]
    # what the body keeps between its steps: which buffers are in use, what was sent, and what upstream does not use
    state = (jnp.zeros(3, jnp.int32), jnp.full(4, -1, jnp.int32), jnp.full(6, -1, jnp.int32))
    scalars = (lens, pages.reshape(-1), starts, *state)

    def body(*refs):
        (lens, pages, starts, *state), (q_ref, turned_ref, pool_ref, out_ref), (latents, keys, *others) = refs[:6], refs[6:10], refs[10:]
        # by where each kind of request ends: those of one row, of a fixed number of rows, of any number
        none, all_of_them = _NoRequest(), pl.num_programs(0)
        ends = (all_of_them, none, none) if one_row else (none, none, all_of_them)
        upstream._mla_ragged_paged_attention_kernel(
            lens, pages, starts, ends, *state, q_ref, turned_ref, None, None, pool_ref.bitcast(q.dtype), out_ref, None, latents, _Keys(keys, rope), *others,
            sm_scale=scale, bkv_p=block_pages, bq_sz=rows,
        )

    queries = pltpu.VMEM((2, rows, pairs, two, latent), q.dtype)
    softmax = pltpu.VMEM((rows * pairs * two, 128), jnp.float32)
    return pl.pallas_call(
        body,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(scalars),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 3,
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            grid=(requests,),
            scratch_shapes=[
                pltpu.VMEM((2, block_pages * page_pairs, 2, latent), q.dtype),
                pltpu.VMEM((2, block_pages * page_pairs, 2, turned.shape[3]), q.dtype),
                queries,
                pltpu.VMEM((2, rows, pairs, two, turned.shape[3]), q.dtype),
                queries,
                pltpu.SemaphoreType.DMA((4, 2)),
                softmax,
                softmax,
                pltpu.VMEM((rows * pairs * two, latent), jnp.float32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=VECTOR_MEMORY,
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        input_output_aliases={len(scalars): 0},
        name="attend_latent_running" if one_row else "attend_latent_prompts",
    )(*scalars, q, turned, pool)


def score_scale(gain: float, dim: int) -> float:
    """What a query times a key is multiplied by: the square of the gain over the root of both parts' size together."""
    return gain**2 * dim**-0.5


def attend_latent_read(q, weight, pool, pages, lens, starts, *, nope: int, gain: float, running: Blocks, prompts: Blocks) -> jax.Array:
    """`attend_latent` of the contract, over a pool that holds this step's latents already. A head's query is `nope` numbers and then the
    turned ones; `weight` has each head's `nope` key rows and then its value rows. The pool is `[pages, pairs of positions, 2, cell]` in
    `ui16`, a cell a latent and then the turned key with what fills it up to 128 numbers. `running` are the blocks of the requests of one
    row, `prompts` those of all others."""
    _, heads, dim = q.shape
    latent = weight.shape[1]
    if latent % 128 or pool.shape[2] != 2 or pool.shape[3] != latent + -(-(dim - nope) // 128) * 128:
        raise ValueError(f"a pool {pool.shape} for latents of {latent} and turned keys of {dim - nope}")
    by_head = weight.reshape(heads, -1, latent)
    product = functools.partial(jnp.einsum, preferred_element_type=jnp.float32)
    attended = upstream.prepare_q_inputs(product("rhn,hnl->rhl", q[..., :nope], by_head[:, :nope]).astype(q.dtype))
    turned = upstream.prepare_q_inputs(q[..., nope:])
    lens, pages, starts, (first, _, live) = upstream_tables(pages, lens, starts)
    pages = pages.reshape(lens.shape[0], -1)
    others = jnp.arange(lens.shape[0] + 1) + first
    behind = jnp.minimum(others[:-1], lens.shape[0] - 1)
    for tables, blocks, one_row in (
        ((lens, pages, starts, first), running, True),
        ((lens[behind], pages[behind], starts[jnp.minimum(others, lens.shape[0])], live - first), prompts, False),
    ):
        attended = _read(attended, turned, pool, tables, blocks, one_row, score_scale(gain, dim), dim - nope)
    attended = upstream.prepare_outputs(attended, heads, latent)
    return product("rhl,hvl->rhv", attended, by_head[:, nope:]).astype(q.dtype)


def shapes(*, H, N, E, L, V, C, R, Q, M, P):
    a = jax.ShapeDtypeStruct
    return (
        a((R, H, N + E), jnp.bfloat16), a((H * (N + V), L), jnp.bfloat16), a((P, C // 2, 2, L + -(-E // 128) * 128), jnp.uint16),
        a((Q, M), jnp.int32), a((Q,), jnp.int32), a((Q + 1,), jnp.int32),
    )
