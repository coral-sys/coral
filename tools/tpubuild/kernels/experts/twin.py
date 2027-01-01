"""The experts and their choice, one row and one choice after another in f32, written from Coral's contracts `expert_sum` and `route`
(`std/kernels/contract-parts/src/expert_sums.rs`) and not from the other forms here."""
import jax
import jax.numpy as jnp


def expert_sum(x, ids, weight, gate_up, down):
    experts, hidden, inner = down.shape

    def product(matrix, vector):
        return matrix.astype(jnp.float32) @ vector

    def row(one):
        x_r, ids_r, weight_r = one
        total = jnp.zeros((hidden,), jnp.float32)
        for k in range(ids.shape[1]):
            e = jnp.clip(ids_r[k], 0, experts - 1)
            gate = product(gate_up[e, :inner], x_r)
            up = product(gate_up[e, inner:], x_r)
            result = product(down[e], gate / (1 + jnp.exp(-gate)) * up)
            total += jnp.where(e == ids_r[k], weight_r[k] * result, 0)
        return total

    return jax.lax.map(row, (x.astype(jnp.float32), ids, weight)).astype(x.dtype)


def route(logits, chosen: int):
    """The experts with the largest shares of the softmax in f32, and those shares divided by their sum (`NORMALIZED` is 1)."""
    e = jnp.exp(logits.astype(jnp.float32) - jnp.max(logits, axis=1, keepdims=True).astype(jnp.float32))
    shares = e / jnp.sum(e, axis=1, keepdims=True)
    ids = jnp.argsort(-shares, axis=1, stable=True)[:, :chosen].astype(jnp.int32)
    kept = jnp.take_along_axis(shares, ids, axis=1)
    return ids, kept / jnp.sum(kept, axis=1, keepdims=True)
