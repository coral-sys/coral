"""Import stub (this project's, not torch's): what a verbatim Inductor kernel module imports from
torch._inductor.runtime.triton_helpers. set_driver_to_gpu only selects the GPU driver in torch; the AOT build
compiles for an explicit target, so it does nothing here. The functions at the end are torch's own, verbatim: a kernel with a
variance calls the first three, one that finds the place of the largest number the others."""
import triton
import triton.language as tl
from triton.language.extra import libdevice  # noqa: F401
math = tl.math


def set_driver_to_gpu():
    return None


# Verbatim from torch/_inductor/runtime/triton_helpers.py of https://github.com/pytorch/pytorch at a8ec1f47c5b233927bf23f5cd8f68db3475af226, the
# build in vLLM's ROCm image v0.35.0 (BSD-3-Clause, PyTorch contributors; the whole file there has sha256
# d6d7b056d8dbc8e5955bdc73c21ee51f7650b464bcfb80b820767c4cfae5e55e): the running mean and variance of a row.
@triton.jit
def welford_reduce(value, mean, m2, weight, first_iteration):
    if first_iteration:
        new_weight = tl.full(weight.shape, 1, weight.dtype)
        new_mean = value
        new_m2 = tl.zeros_like(m2)
    else:
        delta = value - mean
        new_weight = weight + 1
        new_mean = mean + delta / new_weight
        new_m2 = m2 + delta * (value - new_mean)
    return new_mean, new_m2, new_weight


@triton.jit
def welford_combine(mean_1, m2_1, weight_1, mean_2, m2_2, weight_2):
    # Guard against inf - inf = NaN when both means are infinite and equal.
    # This occurs during FP16/BF16 LayerNorm when inputs overflow to inf.
    delta = tl.where(mean_1 == mean_2, 0.0, mean_2 - mean_1)
    new_weight = weight_1 + weight_2
    w2_over_w = tl.where(new_weight == 0.0, 0.0, weight_2 / new_weight)
    return (
        mean_1 + delta * w2_over_w,
        m2_1 + m2_2 + delta * delta * weight_1 * w2_over_w,
        new_weight,
    )


@triton.jit
def welford(mean, m2, weight, dim):
    return tl.reduce((mean, m2, weight), dim, welford_combine)


# From the same file: the largest number and its place, the first of equals.
@triton.jit
def promote_to_tensor(x):
    # Addition promotes to tensor for us
    return x + tl.zeros((1,), tl.int1)


@triton.jit
def is_floating(x):
    return promote_to_tensor(x).dtype.is_floating()


@triton.jit
def maximum_with_index(a_value, a_index, b_value, b_index):
    mask = a_value > b_value
    equal = a_value == b_value
    if is_floating(a_value):
        a_isnan = a_value != a_value
        b_isnan = b_value != b_value
        mask |= a_isnan & (not b_isnan)
        # Consider NaNs as equal
        equal |= a_isnan & b_isnan

    # Prefer lowest index if values are equal
    mask |= equal & (a_index < b_index)
    return tl.where(mask, a_value, b_value), tl.where(mask, a_index, b_index)


@triton.jit
def max_with_index(value, index, dim):
    return tl.reduce((value, index), dim, maximum_with_index)
