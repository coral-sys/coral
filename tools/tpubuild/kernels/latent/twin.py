"""`coral/mla-attend-latent` (`coral/std/ops/dense/src/mla.rs`) over the pages of the contract `attend_latent`, in plain JAX and in the order of the
operator's text: the weight makes each head's key and value of every latent, then the heads attend. One request after another."""
import jax
import jax.numpy as jnp


def attend_latent_read(q, weight, pool, pages, lens, starts, *, nope: int, gain: float):
    rows, heads, dim = q.shape
    latent = weight.shape[1]
    q, weight = q.astype(jnp.float32), weight.astype(jnp.float32).reshape(heads, -1, latent)
    kept = pages.shape[1] * pool.shape[1] * pool.shape[2]
    row, position = jnp.arange(rows), jnp.arange(kept)

    def request(out, r):
        mine = (starts[r] <= row) & (row < starts[r + 1])
        own = lens[r] - starts[r + 1] + row
        cells = pool[pages[r]].reshape(kept, -1)[:, : latent + dim - nope]
        # what lies past the request's length says nothing, whatever it is
        cells = jnp.where((position < lens[r])[:, None], jax.lax.bitcast_convert_type(cells, jnp.bfloat16).astype(jnp.float32), 0)
        made = jnp.einsum("hwl,pl->phw", weight, cells[:, :latent])
        key, value = made[..., :nope], made[..., nope:]
        score = jnp.einsum("thn,phn->htp", q[..., :nope], key) + jnp.einsum("the,pe->htp", q[..., nope:], cells[:, latent:])
        score = score * (gain * gain) / jnp.sqrt(jnp.float32(dim))
        share = jax.nn.softmax(jnp.where(position[None, :] <= own[:, None], score, -jnp.inf), axis=-1)
        return jnp.where(mine[:, None, None], jnp.einsum("htp,phv->thv", share, value), out), None

    out, _ = jax.lax.scan(request, jnp.zeros((rows, heads, weight.shape[1] - nope), jnp.float32), jnp.arange(lens.shape[0]))
    return out.astype(jnp.bfloat16)
