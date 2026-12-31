"""MoE decode (gfx90a, Triton AMD backend): router top-k, routed gate-up + SiLU-mul, and the
routed down projection with the weighted combine and the shared expert, for one rank of the
expert-range split.

Copied from the bespoke MI250 engine (head 214abf3): ``engine/fast/fused.py`` ``_topk`` /
``_topk_kernel``, ``_moe_up_kernel`` and ``_moe_down_kernel``. Changes:

- expert range: a rank holds the ``COUNT`` experts ``lo .. lo + COUNT`` (weights indexed by
  ``e - lo``); router logits and top-k are over all ``E`` experts (replicated), and a pair whose
  expert lies outside the range is skipped by both expert kernels;
- the down kernel writes the rank's fp32 partial (no BF16 rounding, no residual): the routed sum
  over the rank's pairs, plus, with ``SHARED`` (the one rank that holds the shared expert's leaf),
  ``bf16(bf16(sigmoid(sg)) * shared)``; the two-rank exchange sums the partials and rounds once;
- device-computed expert indices are clamped into ``[0, E)`` before any address is formed, and
  with ``CHECK`` an out-of-range index sets bit 0 of the sticky error word (atomic or, never
  cleared by a kernel), as the embedding gather does; ``CHECK = 0`` is the litmus control;
- top-k: the pick ranks the raw logits, not their softmax probabilities (distinct logits can
  round to one probability), and with ``CHECK`` a non-finite logit (NaN, +inf or -inf) sets
  bit 0 (the original sets it only when no lane equals the maximum probability);
- ``GLUE_TOPK`` and ``HAS_RES`` are removed; ``TOPKP`` is ``TOPK`` (a power of two); the item order
  is a scalar (it changes no value); weight strides are implied by the shape constants.

Built ahead of time by the builders in ``tools/kbuild``; never imported by serving.

Layouts (one rank): ``r`` rows of ``stride_r`` BF16 router-GEMV outputs, ``[E logits | IS shared
gate | IS shared up | 1 shared gate logit]`` (top-k also takes rows of fp32 logits); ``h`` rows of ``H`` BF16; ``idx`` ``R x TOPK`` i32 and
``wt`` ``R x TOPK`` fp32 (BF16 values), pair ``p = row TOPK + j``; ``w_up`` ``[COUNT][2 I][H]``
(gate rows, then up rows), ``act`` ``[R TOPK][I]`` BF16, ``w_down`` ``[COUNT][H][I]``, ``sd``
``[H][IS]``; ``out`` ``R x H`` fp32.
"""
import triton
import triton.language as tl


@triton.jit
def coral_moe_topk(r, idx, wt, err, stride_r, E: tl.constexpr, TOPK: tl.constexpr,
                   CHECK: tl.constexpr, R_BYTES: tl.constexpr):
    """Per row: the TOPK largest of the E logits (BF16 when R_BYTES == 2, fp32 when 4: the pointer
    type of the entry; R_BYTES only states it for the binding check; ties: lower index), their
    fp32 softmax probabilities renormalized and rounded to BF16. With CHECK, a non-finite logit
    (NaN, +inf or -inf) sets bit 0 of the error word."""
    row = tl.program_id(0)
    ee = tl.arange(0, E)
    p = tl.load(r + row * stride_r + ee).to(tl.float32)
    _topk_pick(p, row, idx, wt, err, E, TOPK, CHECK)


@triton.jit
def coral_moe_topk_parts(part, idx, wt, err, rsum, rrow, N, stride_rrow, E: tl.constexpr,
                         TOPK: tl.constexpr, CHECK: tl.constexpr, KSPLIT: tl.constexpr,
                         BM: tl.constexpr, W: tl.constexpr, CHUNK: tl.constexpr):
    """The router K-sum fused into the top-k (a Coral addition): the logits are the fp32 sum of
    the router GEMV's KSPLIT parts in part order (part kp of row r at ``(kp BM + r) N``, as
    ``coral_ksum``), written to ``rsum`` and selected as ``coral_moe_topk``. With ``W > E`` (the
    rank that holds the shared expert) the whole router row of ``W`` values is also summed and
    rounded once to BF16 into ``rrow`` (``coral_ksum`` with ``OUT_BYTES`` 2)."""
    row = tl.program_id(0)
    ee = tl.arange(0, E)
    p = tl.load(part + row * N + ee)
    for kp in tl.static_range(1, KSPLIT):
        p += tl.load(part + (kp * BM + row) * N + ee)
    tl.store(rsum + row * E + ee, p)
    if W > E:
        for c0 in tl.static_range(0, W, CHUNK):
            cc = c0 + tl.arange(0, CHUNK)
            m = cc < W
            v = tl.load(part + row * N + cc, mask=m, other=0.0)
            for kp in tl.static_range(1, KSPLIT):
                v += tl.load(part + (kp * BM + row) * N + cc, mask=m, other=0.0)
            tl.store(rrow + row * stride_rrow + cc, v.to(tl.bfloat16), mask=m)
    _topk_pick(p, row, idx, wt, err, E, TOPK, CHECK)


@triton.jit
def _topk_pick(p, row, idx, wt, err, E: tl.constexpr, TOPK: tl.constexpr, CHECK: tl.constexpr):
    # The pick ranks the raw fp32 logits p (ties: lower lane), not their softmax: two distinct
    # logits can round to one probability. Each pick's weight is its softmax probability.
    ee = tl.arange(0, E)
    fin = (p == p) & (tl.abs(p) < float('inf'))
    bad = (tl.min(fin.to(tl.int32), axis=0) == 0).to(tl.int32)
    q = tl.exp(p - tl.max(p, axis=0))
    q = q / tl.sum(q, axis=0)
    kk = tl.arange(0, TOPK)
    sel_w = tl.zeros([TOPK], dtype=tl.float32)
    sel_i = tl.zeros([TOPK], dtype=tl.int32)
    for j in tl.static_range(TOPK):
        mx = tl.max(p, axis=0)
        i = tl.min(tl.where(p == mx, ee, E), axis=0)
        bad = bad | (i >= E).to(tl.int32)
        i = tl.minimum(i, E - 1)
        sel_w = tl.where(kk == j, tl.sum(tl.where(ee == i, q, 0.0), axis=0), sel_w)
        sel_i = tl.where(kk == j, i, sel_i)
        p = tl.where(ee == i, float('-inf'), p)
    sel_w = sel_w / tl.sum(sel_w, axis=0)
    tl.store(idx + row * TOPK + kk, sel_i)
    tl.store(wt + row * TOPK + kk, sel_w.to(tl.bfloat16).to(tl.float32))
    if CHECK:
        if bad != 0:
            tl.atomic_or(err, 1)


@triton.jit
def coral_moe_up(
    h, idx, w_up, act, err, R, lo, order,
    H: tl.constexpr, I: tl.constexpr, TOPK: tl.constexpr, E: tl.constexpr,
    COUNT: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, CHECK: tl.constexpr,
):
    """act[p, n] = bf16(bf16(silu(g)) * u), g = bf16(Wg[e_p - lo, n] . h), u = bf16(Wu[e_p - lo,
    n] . h), for the pairs whose expert lies in the rank's range; work items (pair, tile of BN
    outputs), tile-outer when order == 1, else pair-major."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    ntile = tl.cdiv(I, BN)
    P = R * TOPK
    for t in range(pid, P * ntile, nprog):
        if order == 1:
            pair = t % P
            tile = t // P
        else:
            pair = t // ntile
            tile = t % ntile
        row = pair // TOPK
        e = tl.load(idx + pair)
        if CHECK:
            if (e < 0) | (e >= E):
                tl.atomic_or(err, 1)
        e = tl.minimum(tl.maximum(e, 0), E - 1)
        local = e - lo
        if (local >= 0) & (local < COUNT):
            rows = tile * BN + tl.arange(0, BN)
            rok = rows < I
            wbase = w_up + local.to(tl.int64) * (2 * I * H)
            acc_g = tl.zeros([BN], dtype=tl.float32)
            acc_u = tl.zeros([BN], dtype=tl.float32)
            for k0 in range(0, H, BK):
                cols = k0 + tl.arange(0, BK)
                cok = cols < H
                m = rok[:, None] & cok[None, :]
                xv = tl.load(h + row * H + cols, mask=cok, other=0.0).to(tl.float32)
                wg = tl.load(wbase + rows[:, None] * H + cols[None, :], mask=m, other=0.0).to(tl.float32)
                wu = tl.load(wbase + (rows[:, None] + I) * H + cols[None, :], mask=m, other=0.0).to(tl.float32)
                acc_g += tl.sum(wg * xv[None, :], axis=1)
                acc_u += tl.sum(wu * xv[None, :], axis=1)
            g = acc_g.to(tl.bfloat16).to(tl.float32)
            u = acc_u.to(tl.bfloat16).to(tl.float32)
            a = (g * tl.sigmoid(g)).to(tl.bfloat16).to(tl.float32)
            tl.store(act + pair * I + rows, (a * u).to(tl.bfloat16), mask=rok)


@triton.jit
def coral_moe_down(
    act, r, idx, wt, w_down, sd, out, err, R, lo, stride_r, order,
    H: tl.constexpr, I: tl.constexpr, IS: tl.constexpr, E: tl.constexpr,
    TOPK: tl.constexpr, COUNT: tl.constexpr, BN: tl.constexpr, BKI: tl.constexpr,
    BKS: tl.constexpr, SHARED: tl.constexpr, CHECK: tl.constexpr,
):
    """out[row, n] (fp32) = sum over the row's in-range pairs j (in order) of
    bf16(bf16(Wd[e - lo, n] . act[p]) * wt[p]), plus with SHARED bf16(bf16(sigmoid(sg)) *
    bf16(Sd[n] . bf16(bf16(silu(sgate)) * sup))); work items (row, tile of BN outputs)."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    ntile = tl.cdiv(H, BN)
    for t in range(pid, R * ntile, nprog):
        if order == 1:
            row = t % R
            tile = t // R
        else:
            row = t // ntile
            tile = t % ntile
        rows = tile * BN + tl.arange(0, BN)
        rok = rows < H
        acc = tl.zeros([BN], dtype=tl.float32)
        for j in tl.static_range(TOPK):
            pair = row * TOPK + j
            e = tl.load(idx + pair)
            if CHECK:
                if (e < 0) | (e >= E):
                    tl.atomic_or(err, 1)
            e = tl.minimum(tl.maximum(e, 0), E - 1)
            local = e - lo
            if (local >= 0) & (local < COUNT):
                weight = tl.load(wt + pair)
                wbase = w_down + local.to(tl.int64) * (H * I)
                part = tl.zeros([BN], dtype=tl.float32)
                for k0 in range(0, I, BKI):
                    cols = k0 + tl.arange(0, BKI)
                    cok = cols < I
                    hv = tl.load(act + pair * I + cols, mask=cok, other=0.0).to(tl.float32)
                    wv = tl.load(wbase + rows[:, None] * I + cols[None, :],
                                 mask=rok[:, None] & cok[None, :], other=0.0).to(tl.float32)
                    part += tl.sum(wv * hv[None, :], axis=1)
                acc += (part.to(tl.bfloat16).to(tl.float32) * weight).to(tl.bfloat16).to(tl.float32)
        if SHARED:
            rbase = r + row * stride_r
            shared = tl.zeros([BN], dtype=tl.float32)
            for k0 in range(0, IS, BKS):
                sc = k0 + tl.arange(0, BKS)
                sok = sc < IS
                g = tl.load(rbase + E + sc, mask=sok, other=0.0).to(tl.float32)
                u = tl.load(rbase + E + IS + sc, mask=sok, other=0.0).to(tl.float32)
                sa = ((g * tl.sigmoid(g)).to(tl.bfloat16).to(tl.float32) * u).to(tl.bfloat16).to(tl.float32)
                sw = tl.load(sd + rows[:, None] * IS + sc[None, :],
                             mask=rok[:, None] & sok[None, :], other=0.0).to(tl.float32)
                shared += tl.sum(sw * sa[None, :], axis=1)
            shared = shared.to(tl.bfloat16).to(tl.float32)
            sg = tl.load(rbase + E + 2 * IS).to(tl.float32)
            sg = tl.sigmoid(sg).to(tl.bfloat16).to(tl.float32)
            acc = acc + (sg * shared).to(tl.bfloat16).to(tl.float32)
        tl.store(out + row * H + rows, acc, mask=rok)


@triton.jit
def coral_moe_up_g(
    h, idx, w_up, act, err, R, lo,
    H: tl.constexpr, I: tl.constexpr, TOPK: tl.constexpr, E: tl.constexpr,
    COUNT: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, WMAX: tl.constexpr,
    CHECK: tl.constexpr,
):
    """Expert-grouped gate-up (no entry is built from it, no test covers it), same term as coral_moe_up: work item (pair, tile); a pair whose expert an earlier pair already
    chose is skipped, and the first pair computes every row that chose that expert, so each
    expert tile is read once per call."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    ntile = tl.cdiv(I, BN)
    P = R * TOPK
    wr = tl.arange(0, WMAX)
    kk = tl.arange(0, TOPK)
    flat = wr[:, None] * TOPK + kk[None, :]
    rowok = wr < R
    iv = tl.load(idx + flat, mask=rowok[:, None], other=-1)
    iv = tl.where(rowok[:, None], tl.minimum(tl.maximum(iv, 0), E - 1), -1)
    for t in range(pid, P * ntile, nprog):
        pair = t // ntile
        tile = t % ntile
        e = tl.load(idx + pair)
        if CHECK:
            if (e < 0) | (e >= E):
                tl.atomic_or(err, 1)
        e = tl.minimum(tl.maximum(e, 0), E - 1)
        local = e - lo
        same = iv == e
        dup = tl.sum(tl.sum((same & (flat < pair)).to(tl.int32), axis=1), axis=0)
        if (local >= 0) & (local < COUNT) & (dup == 0):
            hit = tl.max(same.to(tl.int32), axis=1) > 0
            q = tl.sum(tl.where(same, flat, 0), axis=1)
            rows = tile * BN + tl.arange(0, BN)
            rok = rows < I
            wbase = w_up + local.to(tl.int64) * (2 * I * H)
            acc_g = tl.zeros([WMAX, BN], dtype=tl.float32)
            acc_u = tl.zeros([WMAX, BN], dtype=tl.float32)
            for k0 in range(0, H, BK):
                cols = k0 + tl.arange(0, BK)
                cok = cols < H
                m = rok[:, None] & cok[None, :]
                wg = tl.load(wbase + rows[:, None] * H + cols[None, :], mask=m, other=0.0).to(tl.float32)
                wu = tl.load(wbase + (rows[:, None] + I) * H + cols[None, :], mask=m, other=0.0).to(tl.float32)
                for r in tl.static_range(WMAX):
                    hr = tl.sum(tl.where((wr == r) & hit, 1, 0), axis=0)
                    if hr > 0:
                        xv = tl.load(h + r * H + cols, mask=cok, other=0.0).to(tl.float32)
                        sg = tl.sum(wg * xv[None, :], axis=1)
                        su = tl.sum(wu * xv[None, :], axis=1)
                        acc_g = tl.where(wr[:, None] == r, acc_g + sg[None, :], acc_g)
                        acc_u = tl.where(wr[:, None] == r, acc_u + su[None, :], acc_u)
            g = acc_g.to(tl.bfloat16).to(tl.float32)
            u = acc_u.to(tl.bfloat16).to(tl.float32)
            a = (g * tl.sigmoid(g)).to(tl.bfloat16).to(tl.float32)
            om = hit[:, None] & rok[None, :]
            tl.store(act + q[:, None] * I + rows[None, :], (a * u).to(tl.bfloat16), mask=om)
