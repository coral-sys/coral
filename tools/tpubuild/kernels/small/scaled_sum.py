"""The smallest Pallas kernel, `2 x + y`. It shows that a pinned text is valid in a module that JAX did not make."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl


FACTOR = 2.0


def _body(x, y, out):
    out[...] = FACTOR * x[...] + y[...]


def kernel(x: jax.Array, y: jax.Array) -> jax.Array:
    # A step before and one after, as upstream's kernels have.
    made = pl.pallas_call(_body, out_shape=jax.ShapeDtypeStruct(x.shape[::-1], x.dtype))(x.T, y.T)
    return made.T


def twin(x: jax.Array, y: jax.Array) -> jax.Array:
    return FACTOR * x + y


def shapes():
    a = jax.ShapeDtypeStruct((128, 256), jnp.float32)
    return (a, a)
