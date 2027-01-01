# Upstream: https://github.com/huggingface/transformers @ ddb849abe009d1089e6c691bfc897f27211c663c src/transformers/models/siglip/modeling_siglip.py, src/transformers/models/gemma3/modeling_gemma3.py (Apache-2.0)
# Changes: Written anew in JAX after the two files, for the picture's encoder alone, with planted faults.
"""The picture's encoder of Gemma 3 as its authors publish it, in 32 or in 16 bits: `modeling_siglip.py` (SiglipVisionModel) and `Gemma3MultiModalProjector` of `modeling_gemma3.py`, Hugging Face transformers 5.12.1.

Written from those two files and from nothing of Coral's: the patches are a convolution here, and the mean is a pooling over the picture's grid. `wrong` plants one fault, by its name in `FAULTS`."""
from functools import partial

import jax
import jax.numpy as jnp
from jax import lax

GRID, PATCH, HEADS, SIDE, EPS = 64, 14, 16, 16, 1e-6
#: The planted epsilon. The variance of a row is about 1 here, so one as near as 1e-5 changes less than 16 bits keep: that is asked of the operator alone, on small rows (`emit/dense/picture/tests.rs`).
OTHER_EPS = 0.1
FAULTS = ("axes exchanged", "no bias", "positions one off", "another epsilon", "means of rows", "causal mask")
VISION, PROJECTOR = "vision_tower.vision_model.", "multi_modal_projector."


def linear(x, w, name, wrong=""):
    y = lax.dot_general(x, w[name + ".weight"], (((1,), (1,)), ((), ())), precision=lax.Precision.HIGHEST)
    return y if wrong == "no bias" else y + w[name + ".bias"]


def layer_norm(x, w, name, wrong=""):
    """torch's nn.LayerNorm computes in 32 bits and rounds its result to the type of its input."""
    full = x.astype(jnp.float32)
    mean = full.mean(-1, keepdims=True)
    variance = jnp.square(full - mean).mean(-1, keepdims=True)
    y = (full - mean) * lax.rsqrt(variance + (OTHER_EPS if wrong == "another epsilon" else EPS))
    return (y * w[name + ".weight"].astype(jnp.float32) + w[name + ".bias"].astype(jnp.float32)).astype(x.dtype)


def attention(x, w, name, wrong, runs=8):
    """Eager attention: the softmax in 32 bits, its result in the type of the queries. The queries go in runs, which changes no number."""
    n, width = x.shape
    q, k, v = (linear(x, w, f"{name}.{p}_proj").reshape(n, HEADS, width // HEADS).transpose(1, 0, 2) for p in "qkv")

    def some(at):
        scores = jnp.einsum("hqd,hkd->hqk", lax.dynamic_slice_in_dim(q, at, n // runs, 1), k, precision="highest") * (width // HEADS) ** -0.5
        if wrong == "causal mask":
            scores = jnp.where(jnp.arange(n)[None] <= at + jnp.arange(n // runs)[:, None], scores, -jnp.inf)
        weights = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(x.dtype)
        return jnp.einsum("hqk,hkd->qhd", weights, v, precision="highest").reshape(n // runs, width)

    out = lax.map(some, jnp.arange(runs) * (n // runs)).reshape(n, width)
    return linear(out, w, name + ".out_proj")


@partial(jax.jit, static_argnames="wrong")
def begin(pixels, w, wrong):
    """The patches of a picture `[3, 896, 896]` of bytes, with their positions."""
    kind = w["position_embedding.weight"].dtype
    # The processor: rescale_factor 1/255, image_mean and image_std 0.5.
    values = ((pixels.astype(jnp.float32) / 255 - 0.5) / 0.5).astype(kind)
    if wrong == "axes exchanged":
        values = values.transpose(0, 2, 1)
    grid = lax.conv_general_dilated(values[None], w["patch_embedding.weight"], (PATCH, PATCH), "VALID", precision=lax.Precision.HIGHEST)
    x = grid.reshape(grid.shape[1], GRID * GRID).T + w["patch_embedding.bias"]
    positions = w["position_embedding.weight"]
    return x + (jnp.roll(positions, 1, 0) if wrong == "positions one off" else positions)


@partial(jax.jit, static_argnames="wrong")
def layer(x, w, wrong):
    x = x + attention(layer_norm(x, w, "layer_norm1", wrong), w, "self_attn", wrong)
    inner = linear(layer_norm(x, w, "layer_norm2", wrong), w, "mlp.fc1", wrong)
    return x + linear(jax.nn.gelu(inner, approximate=True), w, "mlp.fc2")


@partial(jax.jit, static_argnames="wrong")
def project(x, norm, w, wrong):
    """The last norm, then Gemma3MultiModalProjector: AvgPool2d over the grid, the norm by `1 + w`, the product."""
    x = layer_norm(x, norm, "post_layernorm", wrong)
    kind, width, block = x.dtype, x.shape[1], GRID // SIDE
    if wrong == "means of rows":
        pooled = x.reshape(SIDE * SIDE, block * block, width).astype(jnp.float32).mean(1)
    else:
        pooled = x.reshape(SIDE, block, SIDE, block, width).astype(jnp.float32).mean((1, 3)).reshape(SIDE * SIDE, width)
    full = pooled.astype(kind).astype(jnp.float32)
    normed = full * lax.rsqrt(jnp.square(full).mean(-1, keepdims=True) + EPS)
    normed = (normed * (1.0 + w["mm_soft_emb_norm.weight"].astype(jnp.float32))).astype(kind)
    return jnp.einsum("nk,kt->nt", normed, w["mm_input_projection_weight"], precision="highest")


def encode(pixels, w, layers, wrong=""):
    """The 256 rows of a picture `[3, 896, 896]` of bytes, by the weights `w`, all of one type. All layers have one shape, so one is compiled."""
    if wrong and wrong not in FAULTS:
        raise ValueError(wrong)

    def under(prefix):
        return {n[len(prefix) :]: v for n, v in w.items() if n.startswith(prefix)}

    x = begin(pixels, under(VISION + "embeddings."), wrong)
    for i in range(layers):
        x = layer(x, under(f"{VISION}encoder.layers.{i}."), wrong)
    norm = {n: v for n, v in under(VISION).items() if n.startswith("post_layernorm.")}
    return project(x, norm, under(PROJECTOR), wrong)
