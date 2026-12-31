"""Residual add and zero-centered RMSNorm of one row (gfx90a, Triton AMD backend).

Copied from the bespoke MI250 engine's ``engine/fast/kernels.py`` (head 214abf3, sha256
82534f3b...): ``_add_rms_kernel``, renamed ``coral_add_rms``; no other change.

Per row: ``x = bf16(x + h)`` (stored to ``sum``) when ``HAS_H``, then
``out = bf16(x * rsqrt(mean(x * x) + eps) * (1 + w))`` with Triton's reduction order. The
residual add rounds to BF16 because the reference's residual stream is BF16; with fp32
``x``/``h``/``sum`` operands the stored residual holds that BF16 value in fp32.

Built ahead of time by the builders in ``tools/kbuild``; never imported by serving.
"""
import triton
import triton.language as tl


@triton.jit
def coral_add_rms(
    x_ptr, h_ptr, w_ptr, sum_ptr, out_ptr, eps, N: tl.constexpr, BLOCK: tl.constexpr,
    HAS_H: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    ok = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=ok, other=0.0).to(tl.float32)
    if HAS_H:  # the residual add, rounded to BF16 as the BF16 tensor add rounds
        h = tl.load(h_ptr + row * N + cols, mask=ok, other=0.0).to(tl.float32)
        x = (x + h).to(tl.bfloat16).to(tl.float32)
        tl.store(sum_ptr + row * N + cols, x.to(tl.bfloat16), mask=ok)
    var = tl.sum(x * x, axis=0) / N
    w = tl.load(w_ptr + cols, mask=ok, other=0.0).to(tl.float32)
    y = x * tl.rsqrt(var + eps) * (1.0 + w)
    tl.store(out_ptr + row * N + cols, y.to(tl.bfloat16), mask=ok)

