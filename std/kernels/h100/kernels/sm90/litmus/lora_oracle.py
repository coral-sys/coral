"""Host oracle for the punica LoRA entries (lora_shrink_*, lora_expand_*): an independent PyTorch statement of each
kernel's contract, computed in float64 with the contract's rounding points. It never calls the kernel source.

Contract (vLLM PunicaWrapperGPU.add_shrink / add_expand docstrings, vLLM 0.33.0):
  shrink: out[s, t, :] += scaling * (x[t] @ lora_a[s][i]^T)       for every token t with adapter slot i = lora(t) != -1
  expand: y[t, off_s : off_s + N_s] += buffer[s, t] @ lora_b[s][i]^T  for every token t with i = lora(t) != -1
Tokens with lora(t) == -1 are left unchanged. The expand reads its f32 buffer as bf16 (CAST_TYPE), sums in f32,
rounds the product to bf16, then adds y in bf16; the oracle rounds at those same three points.
"""
import torch


def shrink_ref(x, lora_a, mapping, scaling, out0):
    """out0 [S, M, r] (any dtype) plus scaling * x @ A^T per mapped token, as float64."""
    out = out0.double().clone()
    xd = x.double()
    for s, a in enumerate(lora_a):
        a = a.reshape(a.shape[0], a.shape[-2], a.shape[-1]).double()  # [L, r, K]
        for i in mapping.unique().tolist():
            if i != -1:
                rows = mapping == i
                out[s, rows] += scaling * (xd[rows] @ a[i].T)
    return out


def expand_ref(buf, lora_b, mapping, y0):
    """y0 [M, sum N_s] bf16 plus bf16(bf16(buf[s, t]) @ B^T) per mapped token and slice, with the kernel's rounding
    points; returns (bf16 result, float64 value before the final bf16 rounding)."""
    y = y0.clone()
    exact = y0.double().clone()
    off = 0
    for s, b in enumerate(lora_b):
        b = b.reshape(b.shape[0], b.shape[-2], b.shape[-1]).double()  # [L, N_s, r]
        n = b.shape[1]
        for i in mapping.unique().tolist():
            if i == -1:
                continue
            rows = mapping == i
            a = buf[s, rows].to(torch.bfloat16).double()
            c = (a @ b[i].T).to(torch.bfloat16).double()
            v = c + y0[rows, off:off + n].double()
            exact[rows, off:off + n] = v
            y[rows, off:off + n] = v.to(torch.bfloat16)
        off += n
    return y, exact


def delta_ref(x, lora_a, lora_b, mapping, scaling, y0):
    """The spec's LoRA delta, unrounded: y0 + scaling * (x A_i^T) B_i^T, float64 (the end-to-end check)."""
    out = y0.double().clone()
    off = 0
    for a, b in zip(lora_a, lora_b):
        a = a.reshape(a.shape[0], a.shape[-2], a.shape[-1]).double()
        b = b.reshape(b.shape[0], b.shape[-2], b.shape[-1]).double()
        n = b.shape[1]
        for i in mapping.unique().tolist():
            if i != -1:
                rows = mapping == i
                out[rows, off:off + n] += scaling * ((x[rows].double() @ a[i].T) @ b[i].T)
        off += n
    return out


def steps_floor(got, ref, mantissa_bits):
    """Worst difference in steps of the format (2^(floor(log2 m) - mantissa_bits)) of m = max(|ref|, 2^-8 x peak|ref|),
    the litmus closeness metric (steps_floor)."""
    ref = ref.double()
    peak = ref.abs().max().item()
    if peak == 0:
        return float((got.double() - ref).abs().max().item() > 0) * float('inf')
    m = torch.clamp(ref.abs(), min=peak * 2.0 ** -8)
    step = torch.exp2(torch.floor(torch.log2(m)) - mantissa_bits)
    return ((got.double() - ref).abs() / step).max().item()
