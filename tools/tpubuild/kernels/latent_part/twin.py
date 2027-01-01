"""One chip's part of `coral/mla-attend-latent` in plain JAX, by true positions: the weight makes each head's key and value of every latent, then the heads attend
over those positions whose page lies on the chip. One request after another."""
import jax
import jax.numpy as jnp


def attend_latent_part(q, weight, pool, pages, lens, starts, chip, *, nope: int, gain: float):
    rows, heads, dim = q.shape
    latent, here, page = weight.shape[1], pool.shape[0], pool.shape[1] * pool.shape[2]
    q, weight = q.astype(jnp.float32), weight.astype(jnp.float32).reshape(heads, -1, latent)
    least = jnp.finfo(jnp.float32).min
    row, position = jnp.arange(rows), jnp.arange(pages.shape[1] * page)

    def request(parts, r):
        mine = (starts[r] <= row) & (row < starts[r + 1])
        own = lens[r] - starts[r + 1] + row
        on = (position < lens[r]) & (pages[r, position // page] // here == chip)
        cells = pool[pages[r] % here].reshape(len(position), -1)[:, : latent + dim - nope]
        cells = jnp.where(on[:, None], jax.lax.bitcast_convert_type(cells, jnp.bfloat16).astype(jnp.float32), 0)
        made = jnp.einsum("hwl,pl->phw", weight, cells[:, :latent])
        score = jnp.einsum("thn,phn->htp", q[..., :nope], made[..., :nope]) + jnp.einsum("the,pe->htp", q[..., nope:], cells[:, latent:])
        score = jnp.where(on & (position <= own[:, None]), score * (gain * gain) / jnp.sqrt(jnp.float32(dim)), -jnp.inf)
        largest = jnp.max(score, axis=-1)
        weights = jnp.where(jnp.isneginf(score), 0, jnp.exp(score - largest[..., None]))
        largest = jnp.where(jnp.isneginf(largest), least, largest)
        new = largest.T, jnp.sum(weights, axis=-1).T, jnp.einsum("htp,phv->thv", weights, made[..., nope:])
        return tuple(jnp.where(mine.reshape(-1, *[1] * (x.ndim - 1)), x, old) for x, old in zip(new, parts, strict=True)), None

    none = jnp.full((rows, heads), least), jnp.zeros((rows, heads)), jnp.zeros((rows, heads, weight.shape[1] - nope))
    return jax.lax.scan(request, none, jnp.arange(lens.shape[0]))[0]
