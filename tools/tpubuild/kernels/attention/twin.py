"""The contract of attention over pages in plain JAX (`coral/std/kernels/contract-parts/src/paged.rs`), one request after another."""
import jax
import jax.numpy as jnp


def attend_paged_read(q, pool, pages, lens, starts, picture=None, *, divisor=None, window=0, keys_before_values=False):
    """`divisor`, `window` and `keys_before_values` are the kernel's words (`kernel.py`), `picture` is that of its `runs_of`: then each request here is a run."""
    if pool.dtype == jnp.uint16:
        pool = jax.lax.bitcast_convert_type(pool, jnp.bfloat16)
    rows, heads, dim = q.shape
    keys = pool.shape[3 if keys_before_values else 2]
    kept = pages.shape[1] * pool.shape[1]
    row = jnp.arange(rows)
    position = jnp.arange(kept)

    def request(out, r):
        mine = (starts[r] <= row) & (row < starts[r + 1])
        own = lens[r] - starts[r + 1] + row
        end = own if picture is None else jnp.where(picture[r] != 0, lens[r] - 1, own)
        seen = position[None, :] <= end[:, None]
        if window:
            seen &= position[None, :] > own[:, None] - window
        found = pool[pages[r]]
        found = (found.swapaxes(2, 3) if keys_before_values else found).reshape(kept, keys, 2, -1)[..., :dim]
        # what lies past the request's length says nothing, whatever it is
        held = jnp.where((position < lens[r])[:, None, None, None], found, 0)
        held = jnp.repeat(held.astype(jnp.float32), heads // keys, axis=1)
        score = jnp.einsum("thd,phd->htp", q.astype(jnp.float32), held[:, :, 0]) * (divisor or dim) ** -0.5
        weight = jax.nn.softmax(jnp.where(seen, score, -jnp.inf), axis=-1)
        made = jnp.einsum("htp,phd->thd", weight, held[:, :, 1])
        return jnp.where(mine[:, None, None], made, out), None

    out, _ = jax.lax.scan(request, jnp.zeros(q.shape, jnp.float32), jnp.arange(lens.shape[0]))
    return out.astype(q.dtype)


def store(k, v, pool, pages, lens, starts):
    rows, _, dim = k.shape
    row = jnp.arange(rows)
    r = jnp.clip(jnp.searchsorted(starts, row, side="right") - 1, 0, lens.shape[0] - 1)
    position = lens[r] - starts[r + 1] + row
    page = jnp.where(row < starts[-1], pages[r, position // pool.shape[1]], pool.shape[0])  # a page past the pool stores nothing
    new = jnp.pad(jnp.stack([k, v], axis=2), ((0, 0), (0, 0), (0, 0), (0, pool.shape[4] - dim)))
    return pool.at[page, position % pool.shape[1]].set(new, mode="drop")


def attend_paged(q, k, v, pool, pages, lens, starts):
    if pool.dtype == jnp.uint16:
        k, v = (jax.lax.bitcast_convert_type(x, jnp.uint16) for x in (k, v))
    pool = store(k, v, pool, pages, lens, starts)
    return attend_paged_read(q, pool, pages, lens, starts), pool
