"""Attention decode (gfx90a, Triton AMD backend): q/k norm + partial rotary + KV write, paged
split-K decode attention, and the split merge with the output gate.

Copied from the bespoke MI250 engine (head 214abf3): ``engine/fast/fused.py``
``_attn_prep_kernel`` and ``_attn_combine_kernel``, ``engine/fast/kernels.py``
``_paged_attn_kernel``. Changes: slot, position and page-table operands are i64; the decode
kernel takes the positions and computes each row's length as ``pos + 1`` (the bespoke prep
kernel wrote the lengths to a buffer the decode kernel then read), so every device-resident
index is a host-written table; the interpreter-only ``DOT_F32`` branch is removed. Built ahead of
time by the builders in ``tools/kbuild``; never imported by serving.

Layouts (one rank): the projection row holds, per q head, ``D`` query then ``D`` gate values,
then ``KVH`` key heads and ``KVH`` value heads of ``D`` values (BF16). KV pools are
``[pages][KVH][PAGE][D]`` BF16 with explicit strides; ``table[slot, i]`` is the pool page of the
slot's ``i``-th ``PAGE`` positions. ``cos_sin`` is the rotary table ``[positions][2 HALF]`` BF16 in vLLM's
cos|sin cache layout: row ``p`` holds cos at ``p * 2 HALF + j`` and sin at ``p * 2 HALF + HALF + j``.

``coral_attn_prep`` (program ``(row, head)``, ``QH + 2 KVH`` heads): q and k heads get the
zero-centered RMS norm ``y = bf16(x r (1 + w))``, ``r = rsqrt(mean(x^2) + eps)``, then on the
first ``2 HALF`` dims the rotate-half rotary ``bf16(bf16(y c) + bf16(-+y' s))``; q heads go to
``q``, k heads and the unchanged v heads to their slot's page at ``pos``.

``coral_attn_decode`` (program ``(row, kv head, split)``): over the split's share of the row's
``pos + 1`` positions, an online softmax of ``scale q . k`` for the kv head's ``GROUP`` q heads,
fp32 accumulators ``acc``, running max ``m`` and sum ``l`` written per split.

``coral_attn_combine`` (program ``(row, q head)``): ``o = bf16(sum_s acc_s w_s / sum_s l_s w_s)``,
``w_s = exp(m_s - max m)``, then ``out = bf16(o bf16(sigmoid(gate)))``.
"""
import triton
import triton.language as tl


@triton.jit
def coral_attn_prep(
    qkv, q, k_pool, v_pool, table, slots, pos_ptr, cos_sin, qn, kn, q_eps, k_eps,
    stride_in, stride_table, stride_page, stride_head, stride_tok,
    QH: tl.constexpr, KVH: tl.constexpr, D: tl.constexpr, HALF: tl.constexpr,
    PAGE: tl.constexpr,
):
    row = tl.program_id(0)
    h = tl.program_id(1)
    pos = tl.load(pos_ptr + row)
    d = tl.arange(0, D)
    rot = d < 2 * HALF
    partner = tl.where(d < HALF, d + HALF, d - HALF)
    sign = tl.where(d < HALF, -1.0, 1.0)
    base = qkv + row * stride_in
    c = tl.load(cos_sin + pos * (2 * HALF) + (d % HALF), mask=rot, other=0.0).to(tl.float32)
    s = tl.load(cos_sin + pos * (2 * HALF) + HALF + (d % HALF), mask=rot, other=0.0).to(tl.float32)
    if h < QH + KVH:
        if h < QH:
            off = h * 2 * D
            nw = qn
            eps = q_eps
        else:
            off = QH * 2 * D + (h - QH) * D
            nw = kn
            eps = k_eps
        x = tl.load(base + off + d).to(tl.float32)
        xp = tl.load(base + off + partner).to(tl.float32)
        r = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
        y = (x * r * (1.0 + tl.load(nw + d).to(tl.float32))).to(tl.bfloat16).to(tl.float32)
        yp = (xp * r * (1.0 + tl.load(nw + partner).to(tl.float32))).to(tl.bfloat16).to(tl.float32)
        t1 = (y * c).to(tl.bfloat16).to(tl.float32)
        t2 = ((sign * yp) * s).to(tl.bfloat16).to(tl.float32)
        y = tl.where(rot, (t1 + t2), y).to(tl.bfloat16)
        if h < QH:
            tl.store(q + (row * QH + h) * D + d, y)
        else:
            slot = tl.load(slots + row)
            page = tl.load(table + slot * stride_table + pos // PAGE)
            dst = page * stride_page + (h - QH) * stride_head + (pos % PAGE) * stride_tok + d
            tl.store(k_pool + dst, y)
    else:
        v = tl.load(base + QH * 2 * D + KVH * D + (h - QH - KVH) * D + d)
        slot = tl.load(slots + row)
        page = tl.load(table + slot * stride_table + pos // PAGE)
        dst = page * stride_page + (h - QH - KVH) * stride_head + (pos % PAGE) * stride_tok + d
        tl.store(v_pool + dst, v)


@triton.jit
def coral_attn_decode(
    q, k_pool, v_pool, table, slots, pos_ptr, acc_out, ml, scale,
    stride_table, stride_page, stride_head, stride_tok,
    QH: tl.constexpr, GROUP: tl.constexpr, GROUP_PAD: tl.constexpr, D: tl.constexpr,
    PAGE: tl.constexpr, SPLITS: tl.constexpr,
):
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split = tl.program_id(2)
    slot = tl.load(slots + row)
    length = tl.load(pos_ptr + row) + 1
    pages = tl.cdiv(length, PAGE)
    per_split = tl.cdiv(pages, SPLITS)
    first = split * per_split
    last = tl.minimum(first + per_split, pages)
    g = tl.arange(0, GROUP_PAD)
    g_ok = g < GROUP
    d = tl.arange(0, D)
    heads = kv_head * GROUP + g
    qv = tl.load(q + (row * QH + heads)[:, None] * D + d[None, :], mask=g_ok[:, None], other=0.0)
    m = tl.full([GROUP_PAD], float("-inf"), dtype=tl.float32)
    l = tl.zeros([GROUP_PAD], dtype=tl.float32)
    acc = tl.zeros([GROUP_PAD, D], dtype=tl.float32)
    t = tl.arange(0, PAGE)
    p = first
    while p < last:  # a while loop: its bounds come from device memory
        page = tl.load(table + slot * stride_table + p)
        t_ok = (p * PAGE + t) < length
        offs = page * stride_page + kv_head * stride_head + t[:, None] * stride_tok + d[None, :]
        keys = tl.load(k_pool + offs, mask=t_ok[:, None], other=0.0)
        sc = tl.dot(qv, tl.trans(keys)) * scale
        sc = tl.where(t_ok[None, :], sc, float("-inf"))
        m_new = tl.maximum(m, tl.max(sc, axis=1))
        alpha = tl.exp(m - m_new)
        prob = tl.exp(sc - m_new[:, None])
        l = l * alpha + tl.sum(prob, axis=1)
        values = tl.load(v_pool + offs, mask=t_ok[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(prob.to(values.dtype), values)
        m = m_new
        p += 1
    out_rows = (row * QH + heads) * SPLITS + split
    tl.store(acc_out + out_rows[:, None] * D + d[None, :], acc, mask=g_ok[:, None])
    tl.store(ml + out_rows * 2, m, mask=g_ok)
    tl.store(ml + out_rows * 2 + 1, l, mask=g_ok)


@triton.jit
def coral_attn_combine(
    acc_in, ml, qkv, out, stride_in,
    QH: tl.constexpr, D: tl.constexpr, SPLITS: tl.constexpr,
):
    row = tl.program_id(0)
    h = tl.program_id(1)
    sp = tl.arange(0, SPLITS)
    d = tl.arange(0, D)
    rows = (row * QH + h) * SPLITS + sp
    m = tl.load(ml + rows * 2)
    l = tl.load(ml + rows * 2 + 1)
    top = tl.max(m, axis=0)
    w = tl.exp(m - top)
    acc = tl.load(acc_in + rows[:, None] * D + d[None, :])
    o = tl.sum(acc * w[:, None], axis=0) / tl.sum(l * w, axis=0)
    o = o.to(tl.bfloat16).to(tl.float32)
    g = tl.load(qkv + row * stride_in + h * 2 * D + D + d).to(tl.float32)
    g = tl.sigmoid(g).to(tl.bfloat16).to(tl.float32)
    tl.store(out + row * (QH * D) + h * D + d, (o * g).to(tl.bfloat16))
