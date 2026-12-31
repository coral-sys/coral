// GDN decode conv prep (own; sm_90 library entry gdn_conv_dec_bf16_h16_hv32_k128): the first launch of the GDN decode
// group, before vLLM's post-conv MTP kernel (gdn_decode_post_conv_mtp_kernel<float, 2, false, 1>). One
// (value head, row) block per row of a decode or verify step (T <= keep rows per lane: every row keeps a snapshot):
//   - the causal conv + SiLU of value head h's v channels (and of its key head's q and k, by the first value head of
//     each key head), written as vLLM's conv output row `mixed` (bf16), from this step's rows or the read slot's taps;
//   - the gate projections b = bf16(wba[h] . xn) and a = bf16(wba[nv + h] . xn);
//   - each row's snapshot taps into its write slot;
//   - per lane, the slot table vLLM's kernel reads (its state pool is passed one slot early, so kernel slot s + 1 is
//     pool slot s and 0 is none): slots[l][j] = 1 + row j's write slot for j < T, slots[l][T] = 1 + the read slot (the
//     never-written zero slot at position 0), num_accepted[l] = T + 1, cu[l] = l T (and cu[lanes] = lanes T).
// A lane's slots are its lane words, never computed from its position: gdn_src = 1 + the read slot, gdn_out =
// 1 + row 0's write slot, row j writing j slots on in that ring (gdn_slots.cuh). gdn_snap is 0 on a decode step (a
// lent cache slot only reaches a prompt run's last row); a live lane with another value traps. A padding lane
// (lane_at < 0) gets an all-zero slot-table row, so vLLM's kernel writes zeros to its output and touches no state, and
// this kernel forms no slot address for it and writes no taps.
// Grid: (nv, rows, 1), block 128.
#include "gdn_slots.cuh"

extern "C" __global__ void __launch_bounds__(128)
    gdn_conv_dec(const bf16* __restrict__ proj, const bf16* __restrict__ wba, const bf16* __restrict__ xn,
                 const bf16* __restrict__ conv_w, bf16* __restrict__ taps, const int* __restrict__ pos_p,
                 const int* __restrict__ gdn_src, const int* __restrict__ gdn_out, const int* __restrict__ gdn_snap,
                 bf16* __restrict__ mixed, bf16* __restrict__ ga, bf16* __restrict__ gb, int* __restrict__ slots,
                 int* __restrict__ cu, int* __restrict__ acc, i64 nk, i64 nv, i64 hidden, i64 T, i64 keep, i64 depth,
                 i64 zero_slot) {
    // A decode or verify step: every row keeps a snapshot, and no snapshot slot is the read slot (T <= keep < depth).
    if (T > keep || keep >= depth) __trap();
    const int D = 128;
    __shared__ float rb_s[4], ra_s[4];
    const int h = blockIdx.x, col = threadIdx.x, warp = col >> 5, lane = col & 31;
    const int ratio = (int)(nv / nk), kh = h / ratio;
    const bool do_qk = (h % ratio) == 0;
    const i64 r = blockIdx.y, lb = r / T, j = r - lb * T;
    const int pos0 = pos_at(pos_p[lb]);
    const bool live = lane_at(pos_p[lb], lb) >= 0;
    const int src_w = gdn_src[lb], out_w = gdn_out[lb];
    if (live && gdn_snap[lb] != 0) __trap();
    const i64 key_dim = nk * D, conv_dim = 2 * key_dim + nv * D, pstride = conv_dim + nv * D;
    const bf16* pr = proj + r * pstride;
    const bf16* xr = xn + r * hidden;
    const i64 tap_sz = nv * 3 * GDN_TAPS * D, head = (i64)h * 3 * GDN_TAPS * D + col;
    // The read slot's taps: an address is formed from the read word only under `live && pos0 != 0`.
    const bool reads = live && pos0 != 0;
    const bf16* tp = reads ? taps + gdn_src_slot(src_w, true) * tap_sz + head : nullptr;

    // Channel ch (group g: q, k, v) of row j: conv over the 3 inputs before the token (this step's earlier rows, the
    // read slot's taps, zero before position 0) and the token's own, then SiLU, rounded to bf16 as vLLM stores it.
    auto conv_ch = [&](i64 ch, int g) -> float {
        float a_ = b2f(__ldg(conv_w + ch * 4 + 3)) * b2f(pr[ch]);
#pragma unroll
        for (int i = 0; i < 3; i++) {
            const int pj = (int)j - 3 + i;
            if (pos0 + pj >= 0) {
                const bf16 v_in = pj >= 0 ? proj[(lb * T + pj) * pstride + ch] : tp[(g * GDN_TAPS + 3 + pj) * D];
                a_ += b2f(__ldg(conv_w + ch * 4 + i)) * b2f(v_in);
            }
        }
        return rb(silu(a_));
    };
    bf16* mr = mixed + r * conv_dim;
    const i64 qch = (i64)kh * D + col, kch = key_dim + (i64)kh * D + col, vch = 2 * key_dim + (i64)h * D + col;
    mr[vch] = __float2bfloat16(conv_ch(vch, 2));
    if (do_qk) {
        mr[qch] = __float2bfloat16(conv_ch(qch, 0));
        mr[kch] = __float2bfloat16(conv_ch(kch, 1));
    }

    // b, a: 16 products per thread over 128 threads (hidden = 2048), rounded to bf16 as the projections' outputs are.
    float vb = 0.f, va = 0.f;
    const uint4* wb4 = reinterpret_cast<const uint4*>(wba + (i64)h * hidden + col * 16);
    const uint4* wa4 = reinterpret_cast<const uint4*>(wba + (nv + h) * hidden + col * 16);
    const uint4* xx4 = reinterpret_cast<const uint4*>(xr + col * 16);
#pragma unroll
    for (int u = 0; u < 2; u++) {
        const uint4 xq = xx4[u], bq = __ldg(wb4 + u), aq = __ldg(wa4 + u);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xq);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bq);
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&aq);
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const float2 xf = __bfloat1622float2(x2[e]);
            const float2 bf = __bfloat1622float2(b2[e]);
            const float2 af = __bfloat1622float2(a2[e]);
            vb += bf.x * xf.x + bf.y * xf.y;
            va += af.x * xf.x + af.y * xf.y;
        }
    }
    vb = warp_sum(vb);
    va = warp_sum(va);
    if (lane == 0) {
        rb_s[warp] = vb;
        ra_s[warp] = va;
    }
    __syncthreads();
    if (col == 0) {
        gb[r * nv + h] = __float2bfloat16(rb_s[0] + rb_s[1] + rb_s[2] + rb_s[3]);
        ga[r * nv + h] = __float2bfloat16(ra_s[0] + ra_s[1] + ra_s[2] + ra_s[3]);
    }

    // Row j's snapshot taps (a live lane only): value head h's q, k and v inputs at pos - 2 .. pos, into row j's write
    // slot, which is never the read slot (T <= keep < depth).
    if (live) {
        bf16* dst = taps + gdn_ring_slot(j, depth, out_w) * tap_sz + head;
        const i64 chs[3] = {qch, kch, vch};
        bf16 v[3][GDN_TAPS];
#pragma unroll
        for (int g = 0; g < 3; g++)
#pragma unroll
            for (int t = 0; t < GDN_TAPS; t++) {
                const int pj = (int)j - 2 + t;
                v[g][t] = pj >= 0 ? proj[(lb * T + pj) * pstride + chs[g]]
                        : pos0 + pj >= 0 ? tp[(g * GDN_TAPS + 3 + pj) * D] : __float2bfloat16(0.f);
            }
#pragma unroll
        for (int g = 0; g < 3; g++)
#pragma unroll
            for (int t = 0; t < GDN_TAPS; t++) dst[(g * GDN_TAPS + t) * D] = v[g][t];
    }

    // The lane's slot table, by block (0, lane row 0): columns 0 .. T.
    if (h == 0 && j == 0 && col <= T) {
        const i64 s = !live ? -1 : col < T ? gdn_ring_slot(col, depth, out_w) : pos0 != 0 ? gdn_src_slot(src_w, true) : zero_slot;
        slots[lb * (T + 1) + col] = (int)(s + 1);
        if (col == 0) {
            acc[lb] = (int)(T + 1);
            cu[lb] = (int)(lb * T);
            if ((lb + 1) * T == (i64)gridDim.y) cu[lb + 1] = (int)((lb + 1) * T);
        }
    }
}
