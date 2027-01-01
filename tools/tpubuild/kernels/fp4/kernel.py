"""How V4's FP4 codes become numbers on v6e: what `chosen.py`, the body of her pinned experts, takes the codes apart with.

**One lookup in a table of its own block.** v6e looks up a row for every number of a register at once. The weight is held in 8 bits with 2 digits (e5m2), exactly, since a code has 2 digits; the
matrix unit of v6e takes bf16 rows with it (`jax/_src/tpu_info.py`, `is_matmul_supported`). The block's power of two is added to what the table gives, one whole-number add for many numbers; 0 stays 0
by a mask. A scale byte has to be 114 to 140."""
import jax.numpy as jnp
import numpy as np

U32, BF, F32 = jnp.uint32, jnp.bfloat16, jnp.float32
#: The outputs of one step of the kernel.
OUTPUTS = 512
#: The scale bytes that are held exactly.
SCALES = (114, 140)


def rows_in_halves(q):
    """The order in which the kernel wants a row's numbers: those of the low halves of the bytes, then those of the high ones."""
    return jnp.concatenate([q[..., 0::2], q[..., 1::2]], -1)


def table():
    """`[2, 8]` words, 32 bytes each: the 16 codes' numbers without a scale, twice, and the mask that keeps zero zero. A field has 5 bits of exponent and 2 digits; that of 0.5 is 0 here, and the scale is added to it."""
    size = np.array([0, 0, 4, 6, 8, 10, 12, 14], np.uint8)
    found = np.tile(np.concatenate([size, size | 0x80]), 2).view("<u4")
    mask = np.tile(np.where(np.arange(16) % 8 == 0, 0, 0xFF).astype(np.uint8), 2).view("<u4")
    return np.stack([found, mask]).astype(np.uint32)
