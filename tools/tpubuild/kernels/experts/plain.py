"""The experts of each row in plain operations. No Pallas: the emitter writes the same operations itself
(`std/lowerings/stablehlo`, `experts_sum`), and nobody has to trust a kernel's body.

`x:[R,D]`, `ids:[R,E]`, `weight:[R,E]` f32, `gate_up:[X,2*F,D]` (an expert's gate rows, then its up rows) and `down:[X,D,F]`, both as
the checkpoint has them. The result is `sum over k of weight[r,k] * down[e] (silu(gate[e] x[r]) * (up[e] x[r]))` with `e = ids[r,k]`.
An expert that every row takes (Qwen's shared one, behind the routed ones) is one more id of each row, with the sigmoid of its gate as weight.
An id below 0 or from X on is an expert of another chip and adds 0. `F` may be a part of the experts' inner width: the sum over the
parts is then the caller's `all_reduce`, as the sum over whole experts is.
"""
import jax
import jax.numpy as jnp


def table(ids: jax.Array, weight: jax.Array, experts: int) -> jax.Array:
    """`[R,X]`: what row `r` gives to expert `e`, 0 for one that it does not take."""
    at = ids[:, :, None] == jnp.arange(experts, dtype=ids.dtype)
    return jnp.sum(jnp.where(at, weight[:, :, None], 0), axis=1)


def _gated(gate_and_up: jax.Array, share: jax.Array, dtype) -> jax.Array:
    """`silu(gate) * up * share` with one rounding. An expert that a row does not take gives 0 even where its numbers overflow."""
    gate, up = jnp.split(gate_and_up.astype(jnp.float32), 2, axis=-1)
    return jnp.where(share != 0, jax.nn.silu(gate) * up * share, 0).astype(dtype)


def dense(x, ids, weight, gate_up, down):
    """Every row through every expert, as two matrix products of the width `X * 2 * F` and `X * F`; the table takes out what a row
    does not take. The work does not depend on the choice."""
    share = table(ids, weight, down.shape[0])
    gate_and_up = jnp.einsum("rd,xgd->rxg", x, gate_up)
    return jnp.einsum("rxf,xdf->rd", _gated(gate_and_up, share[:, :, None], x.dtype), down)
