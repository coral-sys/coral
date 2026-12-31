// Qwen3.6-35B-A3B FP8 decode kernels: T tokens per sequence per step (T = 1 for plain decode, T = 4
// to verify a token and 3 drafts) for `lanes` sequences at once; bf16 activations, fp32 math.
//
// Activation buffers have one slice per row, row r = lane x T + j holding lane r / T's token at
// position pos[lane] + j; ids and positions have one slice per lane. Every kernel reads each lane's
// position from device memory (`pos[b]`), so one captured CUDA graph per batch size serves every step:
// the last kernel (q_pick) writes each lane's next token id(s) and advances its `pos`.
//
// Cache lanes: a position word (`pos`, `mpos`) holds the position in its low 20 bits and, above them,
// 1 + the cache lane whose sequence state (KV caches, GDN state ring) the lane reads and writes
// (0: none, a padding lane, see lane_at). The host points each lane at its request's cache lane, so a request keeps its state
// whichever lane computes it, and a replay runs only the requests that need it: the others' state is not
// touched. q_pick keeps the cache lane when it advances a position. A row's arithmetic never reads another row's data except its own lane's
// earlier positions, and is the same code for every T and batch size, so a sequence gets the same
// tokens at every batch size and with or without speculative drafts.
//
// MTP speculative decoding (k = 3): the target step verifies (T_0, d_1, d_2, d_3) in one T = 4 step
// and q_pick accepts the longest prefix of drafts equal to the target's greedy picks (on the GPU);
// then the MTP draft layer (q_mtp_in, q_gemv_bf16 and one attention + MoE layer) proposes the next
// three drafts. GDN state (the delta-rule state and the conv taps) keeps one snapshot per verified token
// in a ring indexed by position (the engine's ring slot words), and the next step reads the slot of its position - 1, the
// last accepted token's; a step never writes the slot it reads, so a rejected draft never overwrites a
// kept snapshot; KV caches are indexed by position and need no undo.
//
// Every kernel's first four arguments are its launch tag (call id, kernel declaration, launch index,
// parts). The kernels ignore them: they tell whoever reads a captured graph back which launch each
// node is.
//
// A grid-wide epilogue (the RMSNorm after q_gemv_bf16's product) runs in whichever block finishes
// last (last_of): each block makes its writes visible (__threadfence), counts
// itself on a device counter, and the block that brings the count to the total resets the counter
// to 0 for the next launch, reads every block's output (through L2, __ldcg) and does the epilogue.
// The counter counts the whole grid. It has to be 0 at the first launch. Kernels on one stream run
// in order, so one counter serves every launch.
// Integer arguments are 64-bit (`long long`) to match the host's 8-byte argument slots.
//
// FP8 projections follow the checkpoint's block recipe as vLLM serves it: weights are e4m3 with one
// fp32 `weight_scale_inv` per 128 x 128 block; the input vector is quantized per 128-lane group to
// e4m3 ("dynamic per-token-group activation quantization": scale s = max(|x|, 1e-10) / 448, value
// x * (1/s) rounded to nearest even); each group's dot product is scaled by (activation scale x
// weight block scale). The kernel that produces an FP8 projection's input quantizes it once (an
// "act8" pair: e4m3 bytes and one fp32 scale per group), so the projections only load and multiply.
// Where vLLM stores a bf16 tensor, the kernels round to bf16 (`rb`).
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include "coral_greedy.cuh"

typedef __nv_bfloat16 bf16;
typedef long long i64;
typedef unsigned char u8;
typedef unsigned long long u64;

// The launch tag every kernel takes first (see the file comment).
#define TAG i64 tag_id, i64 tag_decl, i64 tag_launch, i64 tag_parts

#define QB 128          // FP8 block edge (weight_scale_inv covers QB x QB)
#define FP8_MAX 448.f
#define MAXLANES 128    // the most rows one step serves (up to 32 slots x 4 verify rows for MTP k=3)
#define POS_BITS 20     // a position word: position below, 1 + cache lane above (see the file comment)
#define POS_MASK ((1 << POS_BITS) - 1)

__device__ __forceinline__ float b2f(bf16 x) { return __bfloat162float(x); }
// Round to the nearest bf16 and back: where the reference stores a bf16 tensor.
__device__ __forceinline__ float rb(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// The position in position word w, and the cache lane of lane b whose position word is w: -1 when its high bits are 0,
// a lane that runs no request (a padding lane), which reads and writes no recurrent state and no KV page.
__device__ __forceinline__ int pos_at(int w) { return w & POS_MASK; }
__device__ __forceinline__ i64 lane_at(int w, i64 b) { return (w >> POS_BITS) ? (i64)(w >> POS_BITS) - 1 : -1; }

// Sum over the block (blockDim.x a multiple of 32, at most 1024). `sh` holds 33 floats.
__device__ float block_sum(float v, float* sh) {
    v = warp_sum(v);
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    if (w == 0) {
        v = (l < (int)(blockDim.x >> 5)) ? sh[l] : 0.f;
        v = warp_sum(v);
        if (l == 0) sh[32] = v;
    }
    __syncthreads();
    return sh[32];
}

// The e4m3 byte of x (round to nearest even, saturating).
__device__ __forceinline__ unsigned int e4m3_byte(float x) {
    __nv_fp8_e4m3 q(x);
    return q.__x;
}

// Warp-collective: lane l holds v[0..4), elements 4l..4l+3 of one QB-element group, and m = max |v|.
// Writes the group's e4m3 bytes (at q8, the group's start) and its scale (at *s).
__device__ __forceinline__ void quant_group_warp(const float* v, float m, u8* q8, float* s) {
    const int lane = threadIdx.x & 31;
    float sc = fmaxf(warp_max(m), 1e-10f) / FP8_MAX, inv = 1.f / sc;
    unsigned int packed = e4m3_byte(v[0] * inv) | e4m3_byte(v[1] * inv) << 8 | e4m3_byte(v[2] * inv) << 16 |
                          e4m3_byte(v[3] * inv) << 24;
    reinterpret_cast<unsigned int*>(q8)[lane] = packed;
    if (lane == 0) *s = sc;
}

// Block-collective: thread t holds value v of group t / QB (QB consecutive threads); `active` threads
// write their e4m3 byte at q8[t] and the first thread of each group the scale at s[t / QB].
__device__ void quant_thread_groups(float v, bool active, u8* q8, float* s) {
    __shared__ float wm[32];
    const int t = threadIdx.x, w = t >> 5;
    float m = warp_max(active ? fabsf(v) : 0.f);
    __syncthreads();
    if ((t & 31) == 0) wm[w] = m;
    __syncthreads();
    const int w0 = (t / QB) * (QB / 32);
    float gm = 0.f;
    for (int i = 0; i < QB / 32; i++) gm = fmaxf(gm, wm[w0 + i]);
    float sc = fmaxf(gm, 1e-10f) / FP8_MAX;
    if (active) {
        q8[t] = (u8)e4m3_byte(v * (1.f / sc));
        if (t % QB == 0) s[t / QB] = sc;
    }
}

// Dot product of 16 e4m3 weights with 16 e4m3 activations (one uint4 each), in fp32.
__device__ __forceinline__ float dot16(uint4 w, uint4 a) {
    const unsigned int uw[4] = {w.x, w.y, w.z, w.w}, ua[4] = {a.x, a.y, a.z, a.w};
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        __nv_fp8x4_e4m3 qw, qa;
        qw.__x = uw[i];
        qa.__x = ua[i];
        float4 fw = float4(qw), fa = float4(qa);
        s += fw.x * fa.x + fw.y * fa.y + fw.z * fa.z + fw.w * fa.w;
    }
    return s;
}

// True in every thread of the block that brings `counter` to `total` (see the file comment); resets
// the counter.
__device__ bool last_of(unsigned int* counter, unsigned int total) {
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned int prev = atomicAdd(counter, 1u);
        last = prev == total - 1;
        if (last) *counter = 0;
    }
    __syncthreads();
    return last;
}

// Qwen3.6 RMSNorm by one block: out = bf16(x / rms(x) * (1 + w)), also as act8 (q8, qs). n is a
// multiple of QB.
__device__ void rmsnorm_block(const float* x, const bf16* w, bf16* out, u8* q8, float* qs, i64 n, float eps) {
    __shared__ float sh[33];
    float s = 0.f;
    for (i64 i = threadIdx.x; i < n; i += blockDim.x) { float v = __ldcg(x + i); s += v * v; }
    float r = rsqrtf(block_sum(s, sh) / (float)n + eps);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (i64 g = warp; g < n / QB; g += nw) {
        float v[4], m = 0.f;
        for (int e = 0; e < 4; e++) {
            i64 i = g * QB + lane * 4 + e;
            v[e] = rb(__ldcg(x + i) * r * (1.f + b2f(w[i])));
            out[i] = __float2bfloat16(v[e]);
            m = fmaxf(m, fabsf(v[e]));
        }
        quant_group_warp(v, m, q8 + g * QB, qs + g);
    }
}

// The same RMSNorm by one warp, for n = 2048 (16 groups): lane l holds elements 4l..4l+3 of every
// group in registers (one float4 load per group, all issued at once). Marked __noinline__ so its
// 64-reg v[16] array does not inflate the register count of caller GEMV kernels.
__device__ __noinline__ void rmsnorm_warp(const float* x, const bf16* w, bf16* out, u8* q8, float* qs, i64 n, float eps) {
    if (n != 16 * QB) __trap();
    const int lane = threadIdx.x & 31;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float4 v[16];
#pragma unroll
    for (int g = 0; g < 16; g++) v[g] = __ldcg(x4 + g * 32 + lane);
    float s = 0.f;
#pragma unroll
    for (int g = 0; g < 16; g++) s += v[g].x * v[g].x + v[g].y * v[g].y + v[g].z * v[g].z + v[g].w * v[g].w;
    const float r = rsqrtf(warp_sum(s) / (float)n + eps);
#pragma unroll
    for (int g = 0; g < 16; g++) {
        const i64 i = g * QB + lane * 4;
        const uint2 wr = *reinterpret_cast<const uint2*>(w + i);
        const bf16* wb = reinterpret_cast<const bf16*>(&wr);
        float o[4] = {v[g].x, v[g].y, v[g].z, v[g].w}, m = 0.f;
        bf16 ob[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
            o[e] = rb(o[e] * r * (1.f + b2f(wb[e])));
            ob[e] = __float2bfloat16(o[e]);
            m = fmaxf(m, fabsf(o[e]));
        }
        *reinterpret_cast<uint2*>(out + i) = *reinterpret_cast<const uint2*>(ob);
        quant_group_warp(o, m, q8 + g * QB, qs + g);
    }
}

// Tensor-core tiles. A warp multiplies a 16-row weight tile by up to 8 input columns ("lanes" or
// expert members) with mma.sync (m16n8k32 e4m3 for FP8, m16n8k16 bf16 for the head), fp32
// accumulate. Thread (g = lane / 4, t = lane % 4) loads 16 contiguous bytes of weight rows g and
// g + 8 and of input column g at the same k offset t x 16 (FP8; t x 8 elements for bf16); the k
// order inside an mma is a permutation of the physical order, the same for both operands, so each
// mma is a plain dot product over its k range. Results: c[0], c[1] = row g, columns 2t, 2t + 1;
// c[2], c[3] = row g + 8, columns 2t, 2t + 1. Each 128-wide FP8 group is accumulated separately
// and scaled by (input group scale x weight block scale), as in the scalar recipe.

__device__ __forceinline__ void mma_e4m3(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_bf16(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// One 16-row x 8-column FP8 product over a 64-byte k chunk: wg / wg8 = weight rows g / g + 8, x =
// input column g, each the thread's 16 bytes. Adds into c.
__device__ __forceinline__ void tile64(float* c, uint4 wg, uint4 wg8, uint4 x) {
    mma_e4m3(c, wg.x, wg8.x, wg.y, wg8.y, x.x, x.y);
    mma_e4m3(c, wg.z, wg8.z, wg.w, wg8.w, x.z, x.w);
}

// The FP8 tile over 128-wide groups [g0, g1) step gs of k for one 8-column tile: W rows r0..
// (row stride k), weight scales srow (this 16-row tile's row of block scales, one per group), this
// thread's load column xp (column g; null = zero) and the scales of its result columns (sp0 / sp1:
// columns 2t / 2t + 1; null = 0). acc[4] += the scaled result.
__device__ __forceinline__ void fp8_tile_groups(float* acc, const u8* W, i64 r0, i64 k, const float* srow, const u8* xp,
                                                const float* sp0, const float* sp1, int g0, int g1, int gs) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const u8* wg = W + (r0 + g) * k + t * 16;
    const u8* wg8 = W + (r0 + g + 8) * k + t * 16;
    const uint4 z = make_uint4(0, 0, 0, 0);
#pragma unroll 1
    for (int q = g0; q < g1; q += gs) {
        const i64 kb = (i64)q * QB;
        const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(wg + kb)), a1 = __ldg(reinterpret_cast<const uint4*>(wg + kb + 64));
        const uint4 b0 = __ldg(reinterpret_cast<const uint4*>(wg8 + kb)), b1 = __ldg(reinterpret_cast<const uint4*>(wg8 + kb + 64));
        const uint4 x0 = xp ? *reinterpret_cast<const uint4*>(xp + kb) : z;
        const uint4 x1 = xp ? *reinterpret_cast<const uint4*>(xp + kb + 64) : z;
        const float ws = __ldg(srow + q);
        float c[4] = {0.f, 0.f, 0.f, 0.f};
        tile64(c, a0, b0, x0);
        tile64(c, a1, b1, x1);
        const float s0 = sp0 ? sp0[q] * ws : 0.f, s1 = sp1 ? sp1[q] * ws : 0.f;
        acc[0] += c[0] * s0;
        acc[1] += c[1] * s1;
        acc[2] += c[2] * s0;
        acc[3] += c[3] * s1;
    }
}

// Two FP8 tiles of one matrix with the same input column (rows r0.. and r1..): split gate/up loads
// to keep register count <= 64 with 0 spills.
__device__ __forceinline__ void fp8_tile2_groups(float* acc0, float* acc1, const u8* W, i64 r0, i64 r1, i64 k,
                                                 const float* srow0, const float* srow1, const u8* xp,
                                                 const float* sp0, const float* sp1, int g0, int g1, int gs) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const u8* p0 = W + (r0 + g) * k + t * 16;
    const u8* p08 = W + (r0 + g + 8) * k + t * 16;
    const u8* p1 = W + (r1 + g) * k + t * 16;
    const u8* p18 = W + (r1 + g + 8) * k + t * 16;
    const uint4 z = make_uint4(0, 0, 0, 0);
#pragma unroll 1
    for (int q = g0; q < g1; q += gs) {
        const i64 kb = (i64)q * QB;
        const uint4 x0 = xp ? *reinterpret_cast<const uint4*>(xp + kb) : z;
        const uint4 x1 = xp ? *reinterpret_cast<const uint4*>(xp + kb + 64) : z;
        const float sa0 = sp0 ? sp0[q] : 0.f, sa1 = sp1 ? sp1[q] : 0.f;
        {
            const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(p0 + kb));
            const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(p0 + kb + 64));
            const uint4 a2 = __ldg(reinterpret_cast<const uint4*>(p08 + kb));
            const uint4 a3 = __ldg(reinterpret_cast<const uint4*>(p08 + kb + 64));
            const float w0 = __ldg(srow0 + q);
            float c[4] = {0.f, 0.f, 0.f, 0.f};
            tile64(c, a0, a2, x0);
            tile64(c, a1, a3, x1);
            acc0[0] += c[0] * (sa0 * w0);
            acc0[1] += c[1] * (sa1 * w0);
            acc0[2] += c[2] * (sa0 * w0);
            acc0[3] += c[3] * (sa1 * w0);
        }
        {
            const uint4 a4 = __ldg(reinterpret_cast<const uint4*>(p1 + kb));
            const uint4 a5 = __ldg(reinterpret_cast<const uint4*>(p1 + kb + 64));
            const uint4 a6 = __ldg(reinterpret_cast<const uint4*>(p18 + kb));
            const uint4 a7 = __ldg(reinterpret_cast<const uint4*>(p18 + kb + 64));
            const float w1 = __ldg(srow1 + q);
            float d[4] = {0.f, 0.f, 0.f, 0.f};
            tile64(d, a4, a6, x0);
            tile64(d, a5, a7, x1);
            acc1[0] += d[0] * (sa0 * w1);
            acc1[1] += d[1] * (sa1 * w1);
            acc1[2] += d[2] * (sa0 * w1);
            acc1[3] += d[3] * (sa1 * w1);
        }
    }
}

// Multi-column-tile FP8 product: loads each 128-wide FP8 weight group ONCE and multiplies against NT column tiles
// of 8 lanes (eliminates 2x-4x FP8 weight reloads at nb = 16 / 32).
template <int NT>
__device__ __forceinline__ void fp8_tile_groups_w(float (&acc)[NT][4], const u8* W, i64 r0, i64 k, const float* srow,
                                                  const u8* const (&xp)[NT], const float* const (&sp0)[NT],
                                                  const float* const (&sp1)[NT], int g0, int g1, int gs) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const u8* wg = W + (r0 + g) * k + t * 16;
    const u8* wg8 = W + (r0 + g + 8) * k + t * 16;
    const uint4 z = make_uint4(0, 0, 0, 0);
#pragma unroll 1
    for (int q = g0; q < g1; q += gs) {
        const i64 kb = (i64)q * QB;
        const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(wg + kb)), a1 = __ldg(reinterpret_cast<const uint4*>(wg + kb + 64));
        const uint4 b0 = __ldg(reinterpret_cast<const uint4*>(wg8 + kb)), b1 = __ldg(reinterpret_cast<const uint4*>(wg8 + kb + 64));
        const float ws = __ldg(srow + q);
#pragma unroll
        for (int ti = 0; ti < NT; ti++) {
            const uint4 x0 = xp[ti] ? *reinterpret_cast<const uint4*>(xp[ti] + kb) : z;
            const uint4 x1 = xp[ti] ? *reinterpret_cast<const uint4*>(xp[ti] + kb + 64) : z;
            float c[4] = {0.f, 0.f, 0.f, 0.f};
            tile64(c, a0, b0, x0);
            tile64(c, a1, b1, x1);
            const float s0 = sp0[ti] ? sp0[ti][q] * ws : 0.f, s1 = sp1[ti] ? sp1[ti][q] * ws : 0.f;
            acc[ti][0] += c[0] * s0;
            acc[ti][1] += c[1] * s1;
            acc[ti][2] += c[2] * s0;
            acc[ti][3] += c[3] * s1;
        }
    }
}

template <int NT>
__device__ __forceinline__ void fp8_tile2_groups_w(float (&acc0)[NT][4], float (&acc1)[NT][4], const u8* W, i64 r0, i64 r1,
                                                   i64 k, const float* srow0, const float* srow1,
                                                   const u8* const (&xp)[NT], const float* const (&sp0)[NT],
                                                   const float* const (&sp1)[NT], int g0, int g1, int gs) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const u8* p0 = W + (r0 + g) * k + t * 16;
    const u8* p08 = W + (r0 + g + 8) * k + t * 16;
    const u8* p1 = W + (r1 + g) * k + t * 16;
    const u8* p18 = W + (r1 + g + 8) * k + t * 16;
    const uint4 z = make_uint4(0, 0, 0, 0);
#pragma unroll 1
    for (int q = g0; q < g1; q += gs) {
        const i64 kb = (i64)q * QB;
        uint4 x0[NT], x1[NT];
#pragma unroll
        for (int ti = 0; ti < NT; ti++) {
            x0[ti] = xp[ti] ? *reinterpret_cast<const uint4*>(xp[ti] + kb) : z;
            x1[ti] = xp[ti] ? *reinterpret_cast<const uint4*>(xp[ti] + kb + 64) : z;
        }
        {
            const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(p0 + kb)), a1 = __ldg(reinterpret_cast<const uint4*>(p0 + kb + 64));
            const uint4 a2 = __ldg(reinterpret_cast<const uint4*>(p08 + kb)), a3 = __ldg(reinterpret_cast<const uint4*>(p08 + kb + 64));
            const float w0 = __ldg(srow0 + q);
#pragma unroll
            for (int ti = 0; ti < NT; ti++) {
                float c[4] = {0.f, 0.f, 0.f, 0.f};
                tile64(c, a0, a2, x0[ti]);
                tile64(c, a1, a3, x1[ti]);
                const float sa0 = sp0[ti] ? sp0[ti][q] * w0 : 0.f, sa1 = sp1[ti] ? sp1[ti][q] * w0 : 0.f;
                acc0[ti][0] += c[0] * sa0;
                acc0[ti][1] += c[1] * sa1;
                acc0[ti][2] += c[2] * sa0;
                acc0[ti][3] += c[3] * sa1;
            }
        }
        {
            const uint4 a4 = __ldg(reinterpret_cast<const uint4*>(p1 + kb)), a5 = __ldg(reinterpret_cast<const uint4*>(p1 + kb + 64));
            const uint4 a6 = __ldg(reinterpret_cast<const uint4*>(p18 + kb)), a7 = __ldg(reinterpret_cast<const uint4*>(p18 + kb + 64));
            const float w1 = __ldg(srow1 + q);
#pragma unroll
            for (int ti = 0; ti < NT; ti++) {
                float d[4] = {0.f, 0.f, 0.f, 0.f};
                tile64(d, a4, a6, x0[ti]);
                tile64(d, a5, a7, x1[ti]);
                const float sa0 = sp0[ti] ? sp0[ti][q] * w1 : 0.f, sa1 = sp1[ti] ? sp1[ti][q] * w1 : 0.f;
                acc1[ti][0] += d[0] * sa0;
                acc1[ti][1] += d[1] * sa1;
                acc1[ti][2] += d[2] * sa0;
                acc1[ti][3] += d[3] * sa1;
            }
        }
    }
}

// Sum acc[4] over the block's 8 warps (fixed order) through shared memory (`red`: 8 x 4 x 32
// floats); afterwards warp 0 holds the total.
__device__ __forceinline__ void reduce_warps(float* acc, float* red) {
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int e = 0; e < 4; e++) red[(w * 4 + e) * 32 + lane] = acc[e];
    __syncthreads();
    if (w == 0)
        for (int e = 0; e < 4; e++) {
            float v = 0.f;
            for (int ww = 0; ww < 8; ww++) v += red[(ww * 4 + e) * 32 + lane];
            acc[e] = v;
        }
    __syncthreads();
}

// y = W a for FP8 W [n, k] (n a multiple of 16, k = 512, 2048 or 4096) and each lane's act8 input (a8,
// lane stride k; scales as, lane stride k / QB), on tensor cores: one 16-row tile per block of 8
// warps, the warps splitting the k groups; up to 32 columns (4 MMA N-tiles) per block so c=32 reads
// each dense weight matrix once. Grid: (n / 16, ceil(nb / 32), 1), block 256.
extern "C" __global__ void __launch_bounds__(256, 2) q_gemv_fp8(TAG, const u8* W, const float* S, const u8* a8, const float* as, bf16* y,
                                      float* resid, i64 n, i64 k, i64 nb) {
    if ((k != 512 && k != 2048 && k != 4096) || nb > MAXLANES || n % 16) __trap();
    __shared__ float red[4 * 8 * 4 * 32];  // up to 4 column tiles reduced in ONE barrier (16 KB)
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const i64 r0 = (i64)blockIdx.x * 16, cbase = (i64)blockIdx.y * 32;
    const i64 ng = k / QB;
    const i64 chunk = min((i64)32, nb - cbase);
    if (chunk <= 8) {
        const i64 c = cbase + g, c0 = cbase + 2 * t, c1 = c0 + 1;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        fp8_tile_groups(acc, W, r0, k, S + (r0 / QB) * ng, c < nb ? a8 + c * k + t * 16 : nullptr,
                        c0 < nb ? as + c0 * ng : nullptr, c1 < nb ? as + c1 * ng : nullptr, w, (int)ng, 8);
#pragma unroll
        for (int e = 0; e < 4; e++) red[(w * 4 + e) * 32 + lane] = acc[e];
        __syncthreads();
        if (w == 0) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                float v = 0.f;
#pragma unroll
                for (int ww = 0; ww < 8; ww++) v += red[(ww * 4 + e) * 32 + lane];
                const i64 col = cbase + 2 * t + (e & 1), row = r0 + g + 8 * (e >> 1);
                if (col >= nb) continue;
                if (resid) resid[col * n + row] = rb(resid[col * n + row] + rb(v));
                else y[col * n + row] = __float2bfloat16(v);
            }
        }
    } else if (chunk <= 16) {
        const u8* xp[2];
        const float *sp0[2], *sp1[2];
        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
        for (int ti = 0; ti < 2; ti++) {
            const i64 c = cbase + 8 * ti + g, c0 = cbase + 8 * ti + 2 * t, c1 = c0 + 1;
            xp[ti] = c < nb ? a8 + c * k + t * 16 : nullptr;
            sp0[ti] = c0 < nb ? as + c0 * ng : nullptr;
            sp1[ti] = c1 < nb ? as + c1 * ng : nullptr;
        }
        fp8_tile_groups_w<2>(acc, W, r0, k, S + (r0 / QB) * ng, xp, sp0, sp1, w, (int)ng, 8);
#pragma unroll
        for (int ti = 0; ti < 2; ti++)
#pragma unroll
            for (int e = 0; e < 4; e++) red[((ti * 8 + w) * 4 + e) * 32 + lane] = acc[ti][e];
        __syncthreads();
        if (w < 2) {
            const int ti = w;
#pragma unroll
            for (int e = 0; e < 4; e++) {
                float v = 0.f;
#pragma unroll
                for (int ww = 0; ww < 8; ww++) v += red[((ti * 8 + ww) * 4 + e) * 32 + lane];
                const i64 col = cbase + 8 * ti + 2 * t + (e & 1), row = r0 + g + 8 * (e >> 1);
                if (col >= nb) continue;
                if (resid) resid[col * n + row] = rb(resid[col * n + row] + rb(v));
                else y[col * n + row] = __float2bfloat16(v);
            }
        }
    } else {
        const u8* xp[4];
        const float *sp0[4], *sp1[4];
        float acc[4][4] = {
            {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
            {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
        };
#pragma unroll
        for (int ti = 0; ti < 4; ti++) {
            const i64 c = cbase + 8 * ti + g, c0 = cbase + 8 * ti + 2 * t, c1 = c0 + 1;
            xp[ti] = c < nb ? a8 + c * k + t * 16 : nullptr;
            sp0[ti] = c0 < nb ? as + c0 * ng : nullptr;
            sp1[ti] = c1 < nb ? as + c1 * ng : nullptr;
        }
        fp8_tile_groups_w<4>(acc, W, r0, k, S + (r0 / QB) * ng, xp, sp0, sp1, w, (int)ng, 8);
#pragma unroll
        for (int ti = 0; ti < 4; ti++)
#pragma unroll
            for (int e = 0; e < 4; e++) red[((ti * 8 + w) * 4 + e) * 32 + lane] = acc[ti][e];
        __syncthreads();
        if (w < 4) {
            const int ti = w;
#pragma unroll
            for (int e = 0; e < 4; e++) {
                float v = 0.f;
#pragma unroll
                for (int ww = 0; ww < 8; ww++) v += red[((ti * 8 + ww) * 4 + e) * 32 + lane];
                const i64 col = cbase + 8 * ti + 2 * t + (e & 1), row = r0 + g + 8 * (e >> 1);
                if (col >= nb) continue;
                if (resid) resid[col * n + row] = rb(resid[col * n + row] + rb(v));
                else y[col * n + row] = __float2bfloat16(v);
            }
        }
    }
}

// One warp's dot product of bf16 row `w` with bf16 x, both `k` long (k a multiple of 256).
__device__ __forceinline__ float bf16_row_dot(const bf16* __restrict__ w, const bf16* __restrict__ x, i64 k) {
    const int lane = threadIdx.x & 31;
    const uint4* w4 = reinterpret_cast<const uint4*>(w);
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    float s = 0.f;
#pragma unroll 4
    for (i64 j = lane; j < k / 8; j += 32) {
        uint4 a = __ldg(w4 + j), b = __ldg(x4 + j);
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
#pragma unroll
        for (int e = 0; e < 4; e++) {
            float2 fa = __bfloat1622float2(a2[e]), fb = __bfloat1622float2(b2[e]);
            s += fa.x * fb.x + fa.y * fb.y;
        }
    }
    return warp_sum(s);
}

// x[i] = table[ids[pos + j]][i] (the residual stream, bf16 values held in fp32), then xn = RMSNorm(x)
// with the first layer's input norm, in bf16 and as act8. One block per row r = b T + j; lane b's ids
// are a ring of `ring` slots (a power of two) at ids[b ring ..], position p in slot p & (ring - 1).
// A chained lane (chained[b] == 1) takes row 0's token from the token cells instead: cell cell_ix[0] (the cell the
// previous step's pick wrote), word s, its position word's cache lane s = (pos >> POS_BITS) - 1, so a step can run
// before the host has read the previous pick back. Row 0 of every lane writes the token it embedded (the cell's or
// the uploaded one) into used[b], one i64 word per lane (the token sign-extended), which the host reads back. cells is depth cells of slots words, [cell][slot]; a
// chained lane with no cache lane or one past slots, or a cell_ix[0] outside the cells, traps.
extern "C" __global__ void q_embed(TAG, const int* ids, const int* pos, const int* gdn_src, const int* gdn_out,
                                   const bf16* table, float* x, const bf16* norm_w, bf16* xn, u8* xq8, float* xqs,
                                   i64 hidden, i64 ring, i64 T, float eps, const int* chained, const int* cell_ix,
                                   const int* cells, i64* used, i64 slots, i64 depth) {
    if (ring <= 0 || (ring & (ring - 1))) __trap();
    const i64 r = blockIdx.x, b = r / T, j = r % T;
    // The step's slot-word check, once for every GDN kernel after it in the step, which read these same words and
    // do not check them (no kernel of the step writes them): a live lane's 0 read word past position 0, or its 0
    // write word, traps here, before this kernel or any later one writes. A padding lane names no cache lane.
    const int pw = pos[b];
    if ((pw >> POS_BITS) != 0 && ((pos_at(pw) != 0 && gdn_src[b] <= 0) || gdn_out[b] <= 0)) __trap();
    // A chained lane's cell check, in every row's block (not only row 0's), so like the checks above it traps before
    // this kernel writes anything: no branch on the row skips from ahead of the traps into the stores.
    const int lane = pw >> POS_BITS, c = cell_ix[0];
    const bool chain = chained[b] == 1;
    if (chain && (lane == 0 || lane > slots || c < 0 || c >= depth)) __trap();
    x += r * hidden;
    // An id of -1 is a greedy pick with no pick (q_pick, coral_greedy.cuh), which the host read-back refuses; it reads
    // row 0 so a device-chained step stays inside the table (its output is never accepted).
    int id = ids[b * ring + ((pos_at(pos[b]) + j) & (ring - 1))];
    if (j == 0) {
        if (chain) id = cells[(i64)c * slots + (lane - 1)];
        if (threadIdx.x == 0) used[b] = (i64)id;
    }
    const bf16* row = table + (i64)(id < 0 ? 0 : id) * hidden;
    for (i64 i = threadIdx.x; i < hidden; i += blockDim.x) x[i] = b2f(row[i]);
    __syncthreads();
    rmsnorm_block(x, norm_w, xn + r * hidden, xq8 + r * hidden, xqs + r * (hidden / QB), hidden, eps);
}

// The GDN state ring. The state pool holds `depth` slots per request slot, request slot q's ring at pool slots
// q x depth ..: `state` [slot][nv][128 v][128 k] fp32 (value-major, key innermost: vLLM's per-slot ssm_state layout, which
// its prefill and decode GDN kernels share) and `taps` [slot][nv][3][3][128] bf16, the conv inputs of value
// head h's q, k and v channels at the 3 positions before the slot's next token, oldest first (0 before position 0).
// q and k taps are kept once per value head reading them, so each block owns its slot bytes. A lane's slots are the
// engine's ring words, never computed here from its position: lane-state field gdn_src is pool slot c + 1 for the
// slot c row 0 reads (the step row's slot_in; the zero state at position 0), gdn_out pool slot c + 1 for the slot c
// row 0 writes (its slot_out); 0 names no slot (a padding lane's; a live lane with a 0 word traps: its host refuses
// one). Row j writes the slot j on from row 0's in the ring holding it (gdn_out_slot, which wraps
// inside the ring's depth slots) if it keeps a snapshot (gdn_keeps: every row when
// T <= keep, a decode or verify step with keep = the verify width; else only the last row, a prompt run). Row j
// starts from row j - 1's state, in registers; only row 0 reads the read slot. Every GDN kernel takes its slots from
// these helpers only.
// Precondition (for the host to keep; no kernel checks it): no decode or verify snapshot slot is the read slot
// (T <= keep < depth). A prompt run (T > keep) keeps only its last row, whose slot is the read slot when T is a
// multiple of depth; that row writes it in place: each thread reads its own read-slot elements into registers (row 0)
// before it writes the same elements (the last row), and no other thread reads them in that step. The slot then
// holds the state after position k + T - 1.
// gdn_snap (0 = none, c + 1 = pool slot c) names another slot for the last row's snapshot: a prompt run whose final
// state is kept for prefix reuse writes it into the cache slot c lent to it. The host has to
// give it only on a prompt run, never equal to the read slot, and only inside the cache
// region (no kernel checks it).
__device__ __forceinline__ bool gdn_keeps(i64 j, i64 T, i64 keep) { return T <= keep || j == T - 1; }
__device__ __forceinline__ i64 gdn_src_slot(int src, bool live) {
    if (live && src <= 0) __trap();
    return (i64)src - 1;
}
// Row j's slot in the ring holding write word out's slot (out > 0): j slots on from it, wrapping inside the ring.
__device__ __forceinline__ i64 gdn_ring_slot(i64 j, i64 depth, int out) {
    const i64 w = (i64)out - 1;
    return w - w % depth + (w % depth + j) % depth;
}
__device__ __forceinline__ i64 gdn_out_slot(i64 j, i64 depth, bool snap, int out) {
    if (snap && out <= 0) __trap();
    return snap ? gdn_ring_slot(j, depth, out) : -1;
}
__device__ __forceinline__ i64 gdn_dst_slot(i64 j, i64 T, i64 depth, bool snap, int out, int dst) {
    return snap && dst > 0 && j == T - 1 ? (i64)(dst - 1) : gdn_out_slot(j, depth, snap, out);
}
// A lane's write ring from its write word, once per launch in 32-bit: `base` is the ring's first slot, `off` row 0's
// slot in it. Row j < depth writes base + (off + j) wrapped once (gdn_row_slot), the slot gdn_out_slot(j, depth, true,
// out) names, with no division per row. Only a step of at most keep < depth rows keeps a row before its last.
struct gdn_wring { int base, off, depth; };
__device__ __forceinline__ gdn_wring gdn_write_ring(int out, i64 depth) {
    const int d = (int)depth, w = out - 1, o = w % d;
    return gdn_wring{w - o, o, d};
}
__device__ __forceinline__ i64 gdn_row_slot(gdn_wring g, i64 j) {
    int x = g.off + (int)j;
    if (x >= g.depth) x -= g.depth;
    return (i64)g.base + x;
}
#define GDN_TAPS 3

// Gated delta net, T tokens of each lane in order. Grid: (value heads (nv = 32), lanes); block: 512
// threads = 4 slices of the 128 head lanes. Row r = lane T + j holds the lane's token at position
// pos + j. proj = [q (nk x 128) | k (nk x 128) | v (nv x 128) | z (nv x 128)] (in_proj_qkv then
// in_proj_z); wba = [in_proj_b (nv rows) | in_proj_a (nv rows)], bf16 [*, hidden].
// Value head h reads key head h / (nv / nk).
// Slices 0..2 run the causal conv (kernel 4: the 3 inputs before the token, from the read slot's taps
// or this step's earlier rows, then the token's own) and SiLU for the q, k and v channels; slice 3
// computes b = bf16(wba[h] . xn) and a = bf16(wba[nv + h] . xn).
// q and k are L2-normalized, q scaled by 1/sqrt(128). Delta rule on the fp32 state S [h][v][k] (stored value-major)
// (warp w owns values v in [8 w, 8 w + 8), lane l keys [4 l, 4 l + 4) of each, held in registers across the T tokens;
// the key reductions are warp shuffles): S *= exp(g);
// delta = (v - S^T k) * beta; S += k delta^T; o = S^T q, with g = -exp(A_log) softplus(a + dt_bias),
// beta = sigmoid(b). Finally the gated RMSNorm: y = bf16(bf16(o) / rms * w * silu(z)), written as act8
// (out8, outs; row stride mix).
// State: the ring slots (state and conv taps) the lane's slot words name, read and written as gdn_src_slot and
// gdn_dst_slot say.
extern "C" __global__ void __maxnreg__(128) q_gdn(TAG, const bf16* proj, const bf16* wba, const bf16* xn, const bf16* conv_w, bf16* taps,
                                 float* state, const bf16* a_log, const bf16* dt_bias, const bf16* norm_w,
                                 const int* pos_p, const int* gdn_src, const int* gdn_out, const int* gdn_snap,
                                 u8* out8, float* outs, i64 nk, i64 nv, i64 hidden, i64 mix, i64 T, i64 keep, i64 depth,
                                 float eps) {
    // The recurrence's mapping onto the value-major slot ([v][k], key innermost): warp w owns values VW w .. VW w + 7,
    // lane l keys 4 l .. 4 l + 3 of each, so a warp moves 512 contiguous bytes per value row and reduces over keys with
    // shuffles.
    const int D = 128, VW = 8;
    __shared__ float cq[D], ck[D], cv[D], qs[D], ks[D], os[D], red[16], red2[16];
    const int h = blockIdx.x, t = threadIdx.x, col = t & (D - 1), slice = t >> 7;
    const int warp = t >> 5, lane = t & 31, kh = h / (int)(nv / nk);
    const i64 lb = blockIdx.y;
    const int pos0 = pos_at(pos_p[lb]);
    const i64 cl = lane_at(pos_p[lb], lb);
    const i64 key_dim = nk * D;
    const i64 conv_dim = 2 * key_dim + nv * D;
    const i64 slot_sz = nv * D * D, tap_sz = nv * 3 * GDN_TAPS * D;
    float* st = state + (i64)h * D * D;
    // Slice s < 3's taps: value head h's channel group s (q, k, v), tap i at [i][col].
    bf16* tp = taps + ((i64)h * 3 + (slice < 3 ? slice : 0)) * GDN_TAPS * D + col;
    // A padding lane (no cache lane) reads the zero state and writes no snapshot.
    const bool live = cl >= 0;
    // The lane's slot words, read once and used directly. Precondition (KF-gdn-ring), a lane being live when its
    // position word names a cache lane: a live lane has write word w >= 1, read word r >= 1 when position > 0, every
    // word below 2^31, and distinct live lanes have distinct write words; a padding lane has w = 0. The host has to
    // give this for all lanes at every
    // upload of the words; no kernel of the step writes them before the GDN kernels. The step's
    // first kernel q_embed traps a live 0 word at run time as the backup. Every access below is gated on `live`.
    const int src_w = gdn_src[lb], out_c = gdn_out[lb], snap_w = gdn_snap[lb];
    const i64 rd = (i64)src_w - 1;
    // The last row's snapshot slot (gdn_dst_slot at j = T - 1: the override when lent, else the ring slot), the only
    // one the override can move; the rows before it write j slots on in the ring holding the write word's slot.
    const bool keep_last = live && gdn_keeps(T - 1, T, keep);
    const i64 ws_last = !keep_last ? -1 : snap_w > 0 ? (i64)snap_w - 1 : gdn_ring_slot(T - 1, depth, out_c);
    const int v0 = warp * VW, kq = lane * 4;
    float4 S[VW];
    {
        // The state reads as zero at position 0 and on a padding lane: an address is formed from rd only under
        // `live && pos0 != 0`, where rd >= 0 by the precondition.
        const bool reads = live && pos0 != 0;
#pragma unroll
        for (int i = 0; i < VW; i++)
            S[i] = reads ? *reinterpret_cast<const float4*>(st + rd * slot_sz + (i64)(v0 + i) * D + kq)
                         : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    // The conv inputs at positions pos - 3, pos - 2, pos - 1 of the current row (zero before position 0).
    bf16 w0 = __float2bfloat16(0.f), w1 = w0, w2 = w0;
    if (slice < 3 && pos0 != 0 && live) {
        const bf16* src = tp + rd * tap_sz;
        w0 = src[0];
        w1 = src[D];
        w2 = src[2 * D];
    }
    for (i64 j = 0; j < T; j++) {
        const int pos = pos0 + (int)j;
        const i64 r = lb * T + j;
        const bf16* pr = proj + r * (conv_dim + nv * D);
        const bf16* xr = xn + r * hidden;
        const bool snap = live && gdn_keeps(j, T, keep);
        const i64 ws = j == T - 1 ? ws_last : snap ? gdn_ring_slot(j, depth, out_c) : -1;
        __syncthreads();  // the previous token's shared-memory reads are done
        float v1 = 0.f, v2 = 0.f;
        if (slice < 3) {
            const i64 ch = slice == 0 ? (i64)kh * D + col : slice == 1 ? key_dim + (i64)kh * D + col : 2 * key_dim + (i64)h * D + col;
            bf16 xin = pr[ch];
            float acc = b2f(conv_w[ch * 4 + 3]) * b2f(xin);
            const bf16 win[3] = {w0, w1, w2};
#pragma unroll
            for (int i = 0; i < 3; i++) {
                int p = pos - 3 + i;
                if (p >= 0) acc += b2f(conv_w[ch * 4 + i]) * b2f(win[i]);
            }
            w0 = w1;
            w1 = w2;
            w2 = xin;
            if (snap) {
                // This row's snapshot taps: the inputs at pos - 2, pos - 1, pos (each thread its own elements).
                bf16* dt = tp + ws * tap_sz;
                dt[0] = w0;
                dt[D] = w1;
                dt[2 * D] = w2;
            }
            float c = rb(silu(acc));
            (slice == 0 ? cq : slice == 1 ? ck : cv)[col] = c;
            v1 = slice < 2 ? c * c : 0.f;
        } else {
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
                    v1 += bf.x * xf.x + bf.y * xf.y;
                    v2 += af.x * xf.x + af.y * xf.y;
                }
            }
        }
        v1 = warp_sum(v1);
        v2 = warp_sum(v2);
        if (lane == 0) { red[warp] = v1; red2[warp] = v2; }
        __syncthreads();
        float qss = red[0] + red[1] + red[2] + red[3], kss = red[4] + red[5] + red[6] + red[7];
        float b = rb(red[12] + red[13] + red[14] + red[15]), a = rb(red2[12] + red2[13] + red2[14] + red2[15]);
        if (slice == 0) {
            qs[col] = cq[col] * rsqrtf(qss + 1e-6f) * rsqrtf((float)D);
            ks[col] = ck[col] * rsqrtf(kss + 1e-6f);
        }
        float beta = sigm(b);
        float sp_in = a + b2f(dt_bias[h]);
        float softplus = sp_in > 20.f ? sp_in : log1pf(expf(sp_in));
        float eg = expf(-expf(b2f(a_log[h])) * softplus);
        __syncthreads();
        // Per owned value v: kv = S[v] . k, delta = (v_in - eg kv) beta, S[v] = eg S[v] + delta k, o = S[v] . q.
        const float4 kk = *reinterpret_cast<const float4*>(ks + kq), qq = *reinterpret_cast<const float4*>(qs + kq);
        float4* dst = snap ? reinterpret_cast<float4*>(st + ws * slot_sz + kq) : nullptr;
#pragma unroll
        for (int i = 0; i < VW; i++) {
            float4& x = S[i];
            const float kv = warp_sum(x.x * kk.x + x.y * kk.y + x.z * kk.z + x.w * kk.w);
            const float delta = (cv[v0 + i] - eg * kv) * beta;
            x = make_float4(x.x * eg + kk.x * delta, x.y * eg + kk.y * delta, x.z * eg + kk.z * delta, x.w * eg + kk.w * delta);
            const float ov = warp_sum(x.x * qq.x + x.y * qq.y + x.z * qq.z + x.w * qq.w);
            if (lane == 0) os[v0 + i] = ov;
            if (snap) dst[(i64)(v0 + i) * (D / 4)] = x;  // block-uniform: gdn_keeps depends on j, T and keep only
        }
        __syncthreads();
        float o = rb(os[col]);
        float oo = warp_sum(slice == 0 ? o * o : 0.f);
        __syncthreads();
        if (lane == 0) red[warp] = oo;
        __syncthreads();
        float y = 0.f;
        if (slice == 0) {
            float rr = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float)D + eps);
            float z = b2f(pr[2 * key_dim + nv * D + (i64)h * D + col]);
            y = rb(o * rr * b2f(norm_w[col]) * silu(z));
        }
        // Head h's 128 outputs are one QB group of out_proj's input.
        quant_thread_groups(y, slice == 0, out8 + r * mix + (i64)h * D, outs + r * (mix / QB) + h);
    }
}

// The KV pages (vLLM's paged KV cache, block size KV_PAGE): a layer's K (and V) cache is a pool of KV_PAGE-position
// pages, page e's KV_PAGE rows of nkv x hd values starting at element e * bstride of the layer's base (bstride = the
// engine's page size in elements: one page holds every layer's K and V regions). Cache lane c's position p is row
// p % KV_PAGE of page bt[c * maxp + p / KV_PAGE], `bt` the page table the host uploads every step (maxp entries per
// cache lane). An entry of -1 names no page (a slot the step does not run); a padding lane (no cache lane, `lane_at`)
// reads and writes no KV.
#define KV_PAGE 16
// Pages whose offsets q_attn holds in shared memory at once (4096 keys): one table load per page, not per key.
#define ATTN_PAGES 256
// q_attn's warps: warp w folds keys w and w + ATTN_WARPS of each page, so a page is exactly two keys per warp.
#define ATTN_WARPS 8
static_assert(KV_PAGE == 2 * ATTN_WARPS, "q_attn folds two keys per page per warp");
// The element offset of cache lane c's position pos in a layer's K or V pool (rows of `row` values), or -1 when the
// lane has no page there.
__device__ __forceinline__ i64 kv_off(const int* bt, i64 maxp, i64 bstride, i64 c, int pos, i64 row) {
    const int e = bt[c * maxp + pos / KV_PAGE];
    return e < 0 ? -1 : (i64)e * bstride + (i64)(pos % KV_PAGE) * row;
}

// Full attention, part 1: per-head q/k RMSNorm (1 + w), partial rotary embedding on the first
// `rot` dims (rotate-half form), KV append into the row's page (kv_off). Grid: (nq + nkv, rows); block: hd/2 threads
// (thread t owns dims t and t + hd/2). Row r = b T + j is lane b's token at position pos[b] + j. proj = [per q head: q (hd) | gate (hd)] then k, v
// (nkv x hd each). Angle for pair i: pos * theta^(-2i/rot).
extern "C" __global__ void q_attn_prep(TAG, const bf16* proj, const bf16* q_norm, const bf16* k_norm, const int* pos_p,
                                       bf16* q_out, bf16* k_cache, bf16* v_cache, const int* bt, i64 maxp,
                                       i64 bstride, i64 nq, i64 nkv, i64 hd, i64 rot, i64 T, float theta, float eps) {
    __shared__ float sh[33], buf[512];
    const int h = blockIdx.x, t = threadIdx.x, half = (int)hd / 2;
    const i64 row = blockIdx.y, lb = row / T;
    const int pos = pos_at(pos_p[lb]) + (int)(row % T);
    const i64 cl = lane_at(pos_p[lb], lb);
    proj += row * (nq * 2 + nkv * 2) * hd;
    q_out += row * nq * hd;
    const bool is_q = h < nq;
    const int kh = h - (int)nq;
    const bf16* src = is_q ? proj + (i64)h * 2 * hd : proj + nq * 2 * hd + (i64)kh * hd;
    const bf16* w = is_q ? q_norm : k_norm;
    float a = b2f(src[t]), b = b2f(src[t + half]);
    float r = rsqrtf(block_sum(a * a + b * b, sh) / (float)hd + eps);
    buf[t] = rb(a * r * (1.f + b2f(w[t])));
    buf[t + half] = rb(b * r * (1.f + b2f(w[t + half])));
    __syncthreads();
    const int rh = (int)rot / 2;
    float o[2];
    for (int e = 0; e < 2; e++) {
        int d = t + e * half;
        float v = buf[d];
        if (d < rot) {
            int i = d < rh ? d : d - rh;
            float inv_freq = 1.0f / powf(theta, (float)(2 * i) / (float)rot);
            float ang = (float)pos * inv_freq;
            float cs = cosf(ang), sn = sinf(ang);
            v = d < rh ? v * cs - buf[d + rh] * sn : v * cs + buf[d - rh] * sn;
        }
        o[e] = v;
    }
    if (is_q) {
        q_out[(i64)h * hd + t] = __float2bfloat16(o[0]);
        q_out[(i64)h * hd + t + half] = __float2bfloat16(o[1]);
    } else {
        const i64 page = cl < 0 ? -1 : kv_off(bt, maxp, bstride, cl, pos, nkv * hd);
        if (page < 0) return;
        const i64 base = page + (i64)kh * hd;
        k_cache[base + t] = __float2bfloat16(o[0]);
        k_cache[base + t + half] = __float2bfloat16(o[1]);
        const bf16* v = proj + nq * 2 * hd + nkv * hd + (i64)kh * hd;
        v_cache[base + t] = v[t];
        v_cache[base + t + half] = v[t + half];
    }
}

// One key of q_attn's online softmax: fold key `ku`'s score against the lane's query slice `qv` (scaled) and value
// `vu` into the warp's running max `m`, sum `l` and accumulator `acc` (lane l owns dims 8l..8l+7).
__device__ __forceinline__ void attn_fold(uint4 ku, uint4 vu, const float* qv, float scale, float& m, float& l,
                                          float* acc) {
    const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&ku);
    const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vu);
    float s = 0.f, vv[8];
#pragma unroll
    for (int e = 0; e < 4; e++) {
        float2 kf = __bfloat1622float2(k2[e]), vf = __bfloat1622float2(v2[e]);
        s += qv[2 * e] * kf.x + qv[2 * e + 1] * kf.y;
        vv[2 * e] = vf.x;
        vv[2 * e + 1] = vf.y;
    }
    s = warp_sum(s) * scale;
    float mn = fmaxf(m, s);
    float corr = expf(m - mn), p = expf(s - mn);
    l = l * corr + p;
#pragma unroll
    for (int d = 0; d < 8; d++) acc[d] = acc[d] * corr + p * vv[d];
    m = mn;
}

// Full attention, part 2: decode attention for head_dim 256 over keys 0..pos, each read from its page (kv_off), then
// the output gate: y = bf16(bf16(o) * bf16(sigmoid(gate))), written as act8 (out8, outs; row stride mix). Grid:
// (nq, rows), row r = b T + j at position pos[b] + j; one block of 256 threads (8 warps) per query head;
// warp w takes keys w, w + 8, ...; lane l owns dims 8l..8l+7. Online softmax per warp, merged. A key with no page (a
// lane that runs no request) is skipped, and a row that attends no key writes zeros.
extern "C" __global__ void q_attn(TAG, const bf16* q, const bf16* k_cache, const bf16* v_cache, const bf16* proj,
                                  const int* pos_p, u8* out8, float* outs, const int* bt, i64 maxp, i64 bstride,
                                  i64 nq, i64 nkv, i64 mix, i64 T, float scale) {
    const int HD = 256, NW = ATTN_WARPS;
    __shared__ float sm[NW], sl[NW], sacc[NW][HD];
    const int h = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kh = h / (int)(nq / nkv);
    const i64 r = blockIdx.y, lb = r / T;
    const int pos = pos_at(pos_p[lb]) + (int)(r % T);
    const i64 cl = lane_at(pos_p[lb], lb);
    q += r * nq * HD;
    proj += r * (nq * 2 + nkv * 2) * HD;
    out8 += r * mix;
    outs += r * (mix / QB);
    float qv[8];
    for (int d = 0; d < 8; d++) qv[d] = b2f(q[(i64)h * HD + lane * 8 + d]);
    float m = -INFINITY, l = 0.f, acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    // The row's pages are read from the table once per window of ATTN_PAGES pages (one coalesced load into shared
    // memory), not once per key.
    __shared__ i64 spg[ATTN_PAGES];
    const int* row_bt = bt + (cl < 0 ? 0 : cl) * maxp;
    const int last_page = cl < 0 ? -1 : pos / KV_PAGE;
    // A position past the table's width would read the next lane's entries: fault instead (the host keeps every
    // position below maxp * KV_PAGE).
    if (last_page >= maxp) __trap();
    for (int p0 = 0; p0 <= last_page; p0 += ATTN_PAGES) {
        const int pn = min(ATTN_PAGES, last_page - p0 + 1);
        __syncthreads();
        for (int i = threadIdx.x; i < pn; i += blockDim.x) {
            const int e = row_bt[p0 + i];
            spg[i] = e < 0 ? -1 : (i64)e * bstride;
        }
        __syncthreads();
        // Page by page: warp w takes the page's keys w and w + 8 (the key order of a warp-strided walk), loading both
        // keys' rows before folding either in, so each page costs one shared read and two loads in flight.
        const i64 head = (i64)kh * HD + lane * 8;
        for (int pg = p0; pg < p0 + pn; pg++) {
            const i64 page = spg[pg - p0];
            if (page < 0) continue;
            const int j0 = pg * KV_PAGE + warp;
            if (j0 > pos) break;
            const bool two = j0 + NW <= pos;
            const i64 b0 = page + (i64)warp * nkv * HD + head, b1 = b0 + (i64)NW * nkv * HD;
            const uint4 k0 = *reinterpret_cast<const uint4*>(k_cache + b0);
            const uint4 v0 = *reinterpret_cast<const uint4*>(v_cache + b0);
            uint4 k1 = k0, v1 = v0;
            if (two) {
                k1 = *reinterpret_cast<const uint4*>(k_cache + b1);
                v1 = *reinterpret_cast<const uint4*>(v_cache + b1);
            }
            attn_fold(k0, v0, qv, scale, m, l, acc);
            if (two) attn_fold(k1, v1, qv, scale, m, l, acc);
        }
    }
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
    for (int d = 0; d < 8; d++) sacc[warp][lane * 8 + d] = acc[d];
    __syncthreads();
    const int t = threadIdx.x;
    float M = -INFINITY;
    for (int w = 0; w < NW; w++) M = fmaxf(M, sm[w]);
    float L = 0.f, o = 0.f;
    for (int w = 0; w < NW; w++) {
        float f = (sm[w] == -INFINITY) ? 0.f : expf(sm[w] - M);
        L += sl[w] * f;
        o += sacc[w][t] * f;
    }
    float gate = b2f(proj[(i64)h * 2 * HD + HD + t]);
    // Head h's 256 outputs are two QB groups of o_proj's input.
    quant_thread_groups(L > 0.f ? rb(rb(o / L) * rb(sigm(gate))) : 0.f, true, out8 + (i64)h * HD, outs + h * (HD / QB));
}

// The routed experts' groups (layout of `groups`, ints): [0] = u, the number of distinct experts the
// lanes picked; then four arrays of MAXPICKS: G_E[g] = group g's expert (groups in expert order),
// G_OFF[g] and G_CNT[g] = where its members start in G_MEM and how many there are; G_MEM = members,
// each a pick index i = lane k + slot, in increasing order. Built by q_router_group_dec from the
// n = lanes x k picks top_id[0 .. n).
#define MAXPICKS 1024
#define G_E 1
#define G_OFF (1 + MAXPICKS)
#define G_CNT (1 + 2 * MAXPICKS)
#define G_MEM (1 + 3 * MAXPICKS)
// The member list of MoE grid row y: routed group y (members from `groups`), or, for y >= maxg,
// a 32-row slice of the shared expert (slot k of lanes sh_base..sh_base+32). Returns count 0 if unused.
struct Members {
    const int* mem;  // pick indices (lane k + slot); null for the shared expert
    int cnt;
    i64 expert;      // -1 for the shared expert
    int sh_base;     // first lane of this shared-expert slice
};
__device__ __forceinline__ Members members_of(const int* groups, int y, i64 maxg, i64 nb) {
    if (y >= (int)maxg) {
        const int b = (y - (int)maxg) * 32;
        const int rem = (int)nb - b;
        return Members{nullptr, rem > 0 ? (rem < 32 ? rem : 32) : 0, -1, b};
    }
    if (y >= __ldcg(groups)) return Members{nullptr, 0, 0, 0};
    return Members{groups + G_MEM + __ldcg(groups + G_OFF + y), __ldcg(groups + G_CNT + y), (i64)__ldcg(groups + G_E + y), 0};
}
// Member m's (lane, slot).
__device__ __forceinline__ void member(const Members& g, int m, i64 k, i64* lane, i64* slot) {
    if (g.expert < 0) { *lane = g.sh_base + m; *slot = k; return; }
    int i = __ldcg(g.mem + m);
    *lane = i / k;
    *slot = i % k;
}

// MoE gate/up with fused SwiGLU, grouped by expert, on tensor cores. Grid: (inter / 64, lanes x k + 1);
// block 256 (4 row-tiles of 16 rows x 2 K-warps per tile = 64 rows/block, 8 K-groups/warp, 1 barrier, 0 spills).
extern "C" __global__ void __launch_bounds__(256, 2) q_moe_gate_up(TAG, const u8* W, const float* S, const u8* Wsh, const float* Ssh,
                                         const u8* x8, const float* xs, const int* groups, bf16* act, i64 hidden,
                                         i64 inter, i64 k, i64 nb) {
    if (hidden != 2048 || nb > MAXLANES || inter % 64) __trap();
    __shared__ float red[4 * 2 * 4 * 32];  // [4 row-tiles][gate,up][4 elems][32 lanes]
    const Members gm = members_of(groups, blockIdx.y, min(nb * k, (i64)256), nb);
    if (gm.cnt == 0) return;
    const u8* w = gm.expert < 0 ? Wsh : W + gm.expert * 2 * inter * hidden;
    const float* s = gm.expert < 0 ? Ssh : S + gm.expert * (2 * inter / QB) * (hidden / QB);
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int rt = wp >> 1, kp = wp & 1;  // 4 row-tiles (rt = 0..3), 2 K-parts (kp = 0..1)
    const i64 j0 = (i64)blockIdx.x * 64 + rt * 16, ng = hidden / QB;
    const float* s0 = s + (j0 / QB) * ng;
    const float* s1 = s + ((inter + j0) / QB) * ng;
    for (int base = 0; base < gm.cnt; base += 8) {
        const int c = base + g, c0 = base + 2 * t, c1 = c0 + 1;
        i64 lb, slot;
        const u8* xp = nullptr;
        const float *sp0 = nullptr, *sp1 = nullptr;
        if (c < gm.cnt) { member(gm, c, k, &lb, &slot); xp = x8 + lb * hidden + t * 16; }
        if (c0 < gm.cnt) { member(gm, c0, k, &lb, &slot); sp0 = xs + lb * ng; }
        if (c1 < gm.cnt) { member(gm, c1, k, &lb, &slot); sp1 = xs + lb * ng; }
        float ga[4] = {0.f, 0.f, 0.f, 0.f}, ua[4] = {0.f, 0.f, 0.f, 0.f};
        fp8_tile2_groups(ga, ua, w, j0, inter + j0, hidden, s0, s1, xp, sp0, sp1, kp, (int)ng, 2);
        if (kp == 1) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                red[(rt * 8 + e) * 32 + lane] = ga[e];
                red[(rt * 8 + 4 + e) * 32 + lane] = ua[e];
            }
        }
        __syncthreads();
        if (kp == 0) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int m = base + 2 * t + (e & 1);
                if (m >= gm.cnt) continue;
                const float gv = ga[e] + red[(rt * 8 + e) * 32 + lane];
                const float uv = ua[e] + red[(rt * 8 + 4 + e) * 32 + lane];
                member(gm, m, k, &lb, &slot);
                const i64 j = j0 + g + 8 * (e >> 1);
                act[(lb * (k + 1) + slot) * inter + j] = __float2bfloat16(silu(rb(gv)) * rb(uv));
            }
        }
        if (base + 8 < gm.cnt) __syncthreads();
    }
}

// Lane lb's MoE combine by one warp, hidden = 2048 (lane l holds elements 4l..4l+3 of each group):
//   routed = sum_{s<k} part[s][r] (in slot order);  shared = part[k][r];
//   resid[r] = bf16(resid[r] + bf16(bf16(routed) + bf16(bf16(sigmoid(gate_logit)) * shared))),
// gate_logit = logits[lb][n_exp]; then xn = RMSNorm(resid) with norm_w as rmsnorm_warp does.
__device__ void combine_norm_warp(const float* part, const float* logits, float* resid, const bf16* norm_w, bf16* xn,
                                  u8* xq8, float* xqs, i64 lb, i64 hidden, i64 k, i64 n_exp, float eps) {
    if (hidden != 16 * QB) __trap();
    const int lane = threadIdx.x & 31;
    const float4* p = reinterpret_cast<const float4*>(part + lb * (k + 1) * hidden);
    float4* x4 = reinterpret_cast<float4*>(resid + lb * hidden);
    const float gate = rb(sigm(__ldcg(logits + lb * (n_exp + 1) + n_exp)));
    if (k != 8) __trap();
    float4 v[16];
    float ss = 0.f;
    // All loads first (parts and the residual), then the stores.
#pragma unroll
    for (int gq = 0; gq < 16; gq++) {
        const int f = gq * 32 + lane;
        float4 q[9];
#pragma unroll
        for (int sl = 0; sl < 9; sl++) q[sl] = __ldcg(p + sl * (hidden / 4) + f);
        const float4 xo = __ldcg(x4 + f);
        float4 r = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int sl = 0; sl < 8; sl++) { r.x += q[sl].x; r.y += q[sl].y; r.z += q[sl].z; r.w += q[sl].w; }
        const float4 sh = q[8];
        float4 o;
        o.x = rb(xo.x + rb(rb(r.x) + rb(gate * sh.x)));
        o.y = rb(xo.y + rb(rb(r.y) + rb(gate * sh.y)));
        o.z = rb(xo.z + rb(rb(r.z) + rb(gate * sh.z)));
        o.w = rb(xo.w + rb(rb(r.w) + rb(gate * sh.w)));
        v[gq] = o;
        ss += o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
    }
#pragma unroll
    for (int gq = 0; gq < 16; gq++) x4[gq * 32 + lane] = v[gq];
    const float rr = rsqrtf(warp_sum(ss) / (float)hidden + eps);
    bf16* out = xn + lb * hidden;
#pragma unroll
    for (int gq = 0; gq < 16; gq++) {
        const i64 i = gq * QB + lane * 4;
        const uint2 wr = *reinterpret_cast<const uint2*>(norm_w + i);
        const bf16* wb = reinterpret_cast<const bf16*>(&wr);
        float o[4] = {v[gq].x, v[gq].y, v[gq].z, v[gq].w}, m = 0.f;
        bf16 ob[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
            o[e] = rb(o[e] * rr * (1.f + b2f(wb[e])));
            ob[e] = __float2bfloat16(o[e]);
            m = fmaxf(m, fabsf(o[e]));
        }
        *reinterpret_cast<uint2*>(out + i) = *reinterpret_cast<const uint2*>(ob);
        quant_group_warp(o, m, xq8 + lb * hidden + gq * QB, xqs + lb * (hidden / QB) + gq);
    }
}

#define DOWN_ROWS_PER_BLOCK 128
#define DOWN_INTER 512

// Quantize MoE SwiGLU activations `act` [total_rows][inter] (bf16) into act8 (`act8`, `acts`) ONCE
// before q_moe_down so q_moe_down does zero quantization, uses zero SMEM, and runs at 4-6 blocks/SM.
// Grid: (ceil(total_rows * (inter / QB) / 8), 1, 1), block 256 (one warp per 128-wide group).
extern "C" __global__ void q_quant_act(TAG, const bf16* act, u8* act8, float* acts, i64 total_rows, i64 inter) {
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const i64 ng = inter / QB;
    const i64 task = (i64)blockIdx.x * 8 + wp;
    if (task >= total_rows * ng) return;
    const i64 row = task / ng, q = task % ng;
    const uint2 raw = *reinterpret_cast<const uint2*>(act + row * inter + q * QB + lane * 4);
    const bf16* rv = reinterpret_cast<const bf16*>(&raw);
    float v[4], mx = 0.f;
#pragma unroll
    for (int e = 0; e < 4; e++) { v[e] = b2f(rv[e]); mx = fmaxf(mx, fabsf(v[e])); }
    quant_group_warp(v, mx, act8 + row * inter + q * QB, acts + row * ng + q);
}

// MoE down projections, grouped by expert, on tensor cores. Zero SMEM, zero barriers, zero quantization
// (reads pre-quantized act8/acts from q_quant_act). Grid: (hidden / 128, lanes x k + 1), block 256.
extern "C" __global__ void __launch_bounds__(256, 2) q_moe_down(TAG, const u8* W, const float* S, const u8* Wsh, const float* Ssh,
                                      const u8* act8, const float* acts, const int* groups, const float* top_w,
                                      float* part, i64 hidden, i64 inter, i64 k, i64 nb) {
    if (inter != DOWN_INTER || nb > MAXLANES || hidden % DOWN_ROWS_PER_BLOCK) __trap();
    const Members gm = members_of(groups, blockIdx.y, min(nb * k, (i64)256), nb);
    if (gm.cnt == 0) return;
    const u8* w = gm.expert < 0 ? Wsh : W + gm.expert * hidden * inter;
    const float* s = gm.expert < 0 ? Ssh : S + gm.expert * (hidden / QB) * (inter / QB);
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int ng = DOWN_INTER / QB;
    const i64 r0 = (i64)blockIdx.x * DOWN_ROWS_PER_BLOCK + wp * 16;
    const float* srow = s + (r0 / QB) * ng;
    for (int base = 0; base < gm.cnt; base += 8) {
        const int c = base + g, c0 = base + 2 * t, c1 = c0 + 1;
        i64 lb, slot;
        const u8* xp = nullptr;
        const float *sp0 = nullptr, *sp1 = nullptr;
        if (c < gm.cnt) { member(gm, c, k, &lb, &slot); xp = act8 + (lb * (k + 1) + slot) * inter + t * 16; }
        if (c0 < gm.cnt) { member(gm, c0, k, &lb, &slot); sp0 = acts + (lb * (k + 1) + slot) * ng; }
        if (c1 < gm.cnt) { member(gm, c1, k, &lb, &slot); sp1 = acts + (lb * (k + 1) + slot) * ng; }
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        fp8_tile_groups(acc, w, r0, inter, srow, xp, sp0, sp1, 0, ng, 1);
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int m = base + 2 * t + (e & 1);
            if (m >= gm.cnt) continue;
            member(gm, m, k, &lb, &slot);
            const i64 row = r0 + g + 8 * (e >> 1);
            part[(lb * (k + 1) + slot) * hidden + row] = slot < k ? rb(top_w[lb * k + slot] * acc[e]) : rb(acc[e]);
        }
    }
}

// Separate MoE combine + residual add + next RMSNorm (split out of q_moe_down to keep q_moe_down at ~48 regs / 0 spills).
// 1 block per lane (8 warps/block, 2 QB groups/warp -> ~32 regs, full SM utilization).
// Grid: (nb, 1, 1), block 256.
extern "C" __global__ void q_moe_combine_norm(TAG, const float* part, const float* logits,
                                              float* resid, const bf16* norm_w, bf16* xn,
                                              u8* xq8, float* xqs, i64 hidden, i64 k,
                                              i64 n_exp, i64 nb, float eps) {
    if (hidden != 16 * QB || k != 8) __trap();
    __shared__ float sh[33];
    const i64 lb = blockIdx.x;
    if (lb >= nb) return;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float4* p = reinterpret_cast<const float4*>(part + lb * (k + 1) * hidden);
    float4* x4 = reinterpret_cast<float4*>(resid + lb * hidden);
    const float gate = rb(sigm(logits[lb * (n_exp + 1) + n_exp]));
    float4 v[2];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const int gq = w * 2 + j;
        const int f = gq * 32 + lane;
        float4 r = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int sl = 0; sl < 8; sl++) {
            const float4 q = p[sl * (hidden / 4) + f];
            r.x += q.x; r.y += q.y; r.z += q.z; r.w += q.w;
        }
        const float4 shv = p[8 * (hidden / 4) + f];
        const float4 xo = x4[f];
        float4 o;
        o.x = rb(xo.x + rb(rb(r.x) + rb(gate * shv.x)));
        o.y = rb(xo.y + rb(rb(r.y) + rb(gate * shv.y)));
        o.z = rb(xo.z + rb(rb(r.z) + rb(gate * shv.z)));
        o.w = rb(xo.w + rb(rb(r.w) + rb(gate * shv.w)));
        v[j] = o;
        x4[f] = o;
        ss += o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
    }
    const float rr = rsqrtf(block_sum(ss, sh) / (float)hidden + eps);
    bf16* out = xn + lb * hidden;
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const int gq = w * 2 + j;
        const i64 i = gq * QB + lane * 4;
        const uint2 wr = *reinterpret_cast<const uint2*>(norm_w + i);
        const bf16* wb = reinterpret_cast<const bf16*>(&wr);
        float o[4] = {v[j].x, v[j].y, v[j].z, v[j].w}, m = 0.f;
        bf16 ob[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
            o[e] = rb(o[e] * rr * (1.f + b2f(wb[e])));
            ob[e] = __float2bfloat16(o[e]);
            m = fmaxf(m, fabsf(o[e]));
        }
        *reinterpret_cast<uint2*>(out + i) = *reinterpret_cast<const uint2*>(ob);
        quant_group_warp(o, m, xq8 + lb * hidden + gq * QB, xqs + lb * (hidden / QB) + gq);
    }
}

// The greedy pick after the head (one block of 1024 threads, at least MAXLANES; the ring_pick operator with
// q_argmax_bf16): merges each column's `parts` partials from best[] (q_argmax_bf16 writes every one of a column each
// step), one warp per column, into its pick a_j,
// the greedy pick (coral_greedy.cuh: the lowest index of the largest fixed-point key; -1 when the row held
// a logit with no fixed point), and clears them, so best[] is zero between steps. Then, per lane b with position
// p = pos[b] and greedy picks a_j (row b T + j; with mode 2 and T > 1, one column per lane), writes picked[b] (an i64
// word, the ring_pick operator's out: the lane's last pick, or -1) and, unless a pick the lane read is -1, the picked
// ids and the positions:
// Lane b's ids are a ring of `ring` slots (a power of two) at ids[b ring ..]: position p is slot p & (ring - 1);
// positions at or past max_seq are never written.
//   mode 0 (plain decode, T = 1): picked[b] = a_0; writes ids[p + 1] = a_0; mpos[b] = p; pos[b] = p + 1.
//   mode 1 (verify, T = k + 1): the row inputs were ids[p .. p + k] = (T_0, d_1 .. d_k); accepts
//     m = the longest prefix with d_{j+1} = a_j (j < m), writes ids[p + 1 + j] = a_j for every j (the
//     accepted drafts, the target's own next token, then the picks after a rejected draft); acc[b] = m;
//     mpos[b] = p; pos[b] = p + m + 1; picked[b] = a_m.
//   mode 2 (MTP draft): the drafter's row s = (T > 1 ? acc[b] : 0) ran at position q = mpos[b] + s
//     and predicts the id at q + 2: picked[b] = a_s; writes ids[q + 2] = a_s; mpos[b] = q + 1 (the next draft
//     step's position).
// Every step runs past the lane's prompt (a prompt is a separate pass, which runs no pick), so each write lands after it.
// A lane with a pick of -1 among the rows it read (mode 1: any of its T rows; modes 0 and 2: its one row) writes
// picked[b] = -1 and no id, and keeps pos and acc, so every ring slot ever written holds a token. Modes 0 and 1 still
// write mpos[b] = p (the lane's own position word, not advanced), so the drafts after the step stay on the lane's own
// cache lane at its own position; mode 2 keeps mpos.
// Token cells (async decode): `cells` holds `depth` cells of `slots` i32 words; cell c, word s is request slot s's
// token, which a device-chained row of the next step reads (q_embed) instead of an uploaded id. cell_ix points at the
// step's two uploaded cell-index words: word 0 the cell chained rows read, word 1 the cell this step writes. In modes 0
// and 1 every lane b with a cache lane (the slot: its position word's lane, read before the update) writes
// cells[cell_ix[1] slots + slot] = picked[b], the same word as its pick (-1 included), so a cell never keeps an earlier
// step's token; a padding lane writes no cell. Mode 2 (a draft, not the target's token) writes none. The kernel traps
// unless 0 <= cell_ix[1] < depth and every written slot is below `slots`.
extern "C" __global__ void q_pick(TAG, longlong2* best, int* ids, int* pos_p, int* acc, int* mpos, i64* picked, i64 nb,
                                  i64 max_seq, i64 ring, i64 T, i64 mode, i64 parts, int* cells, const int* cell_ix,
                                  i64 slots, i64 depth) {
    if (nb > MAXLANES || nb % T || mode < 0 || mode > 2 || blockDim.x < MAXLANES || ring <= 0 || (ring & (ring - 1)) ||
        parts < 1 || slots < 1 || depth < 1)
        __trap();
    const int ncol = mode == 2 && T > 1 ? (int)(nb / T) : (int)nb;
    __shared__ int pick[MAXLANES];
    // One warp per column (columns c, c + warps, ..): each lane merges and clears every 32nd partial, then the warp
    // merges its lanes.
    const int wp = threadIdx.x >> 5, ln = threadIdx.x & 31;
    for (int c = wp; c < ncol; c += (int)(blockDim.x >> 5)) {
        long long bk = CORAL_KEY_NONE, bi = CORAL_IDX_NONE;
        for (i64 q = ln; q < parts; q += 32) {
            longlong2* v = best + (i64)c * parts + q;
            coral_merge(bk, bi, v->x, v->y);
            *v = make_longlong2(0, 0);
        }
        for (int o = 16; o > 0; o >>= 1) {
            const long long k = __shfl_xor_sync(0xffffffffu, bk, o), i = __shfl_xor_sync(0xffffffffu, bi, o);
            coral_merge(bk, bi, k, i);
        }
        if (ln == 0) pick[c] = (int)coral_pick_of(bk, bi);
    }
    __syncthreads();
    if (threadIdx.x < nb / T) {
        const i64 b = threadIdx.x;
        int* lid = ids + b * ring;
        const int rm = (int)(ring - 1);
        const int p = pos_at(pos_p[b]), hi = pos_p[b] & ~POS_MASK;
        // The token cell this lane writes in modes 0 and 1 (null for a padding lane or in mode 2).
        int* cell = nullptr;
        if (mode != 2) {
            const i64 c = cell_ix[1], slot = lane_at(pos_p[b], b);
            if (c < 0 || c >= depth || slot >= slots) __trap();
            if (slot >= 0) cell = cells + c * slots + slot;
        }
        if (mode == 0) {
            const int a = pick[b];
            picked[b] = a;
            if (cell) *cell = a;
            mpos[b] = hi | p;
            if (a < 0) return;
            if (p + 1 < max_seq) lid[(p + 1) & rm] = a;
            pos_p[b] = hi | (p + 1);
        } else if (mode == 1) {
            const int* a = pick + b * T;
            bool none = false;
            for (int j = 0; j < T; j++) none |= a[j] < 0;
            mpos[b] = hi | p;
            if (none) {
                picked[b] = -1;
                if (cell) *cell = -1;
                return;
            }
            int m = 0;
            while (m < T - 1 && p + m + 1 < max_seq && lid[(p + m + 1) & rm] == a[m]) m++;
            for (int j = 0; j < T; j++)
                if (p + j + 1 < max_seq) lid[(p + j + 1) & rm] = a[j];
            acc[b] = m;
            pos_p[b] = hi | (p + m + 1);
            picked[b] = a[m];
            if (cell) *cell = a[m];
        } else {
            // Column b is the lane's draft row s (its accepted row, or its only row).
            const int a = pick[b];
            picked[b] = a;
            if (a < 0) return;
            const int s = T > 1 ? acc[b] : 0;
            const int q = pos_at(mpos[b]) + s;
            if (q + 2 < max_seq) lid[(q + 2) & rm] = a;
            mpos[b] = (mpos[b] & ~POS_MASK) | (q + 1);
        }
    }
}

// MTP draft layer input for row r = b T + j (lane b's draft row at position q = pos[b] + j, with pos =
// mpos): the embedding of lane b's id at q + 1 (ring slot (q + 1) & (ring - 1), as in q_embed) and the hidden state of position q (row
// b Tsrc + (sel ? sel[b] : j) of `hsrc`: the target's final-norm output, or the drafter's own output
// for a chained draft), each RMS-normalized with its (1 + w) norm, written side by side:
// cat[r] = [bf16(norm_e(embed)) | bf16(norm_h(hidden))] (row stride 2 hidden). One block per row.
extern "C" __global__ void q_mtp_in(TAG, const int* ids, const int* pos_p, const bf16* table, const bf16* hsrc,
                                    const int* sel, const bf16* we, const bf16* wh, bf16* cat, i64 hidden,
                                    i64 ring, i64 T, i64 Tsrc, float eps) {
    if (ring <= 0 || (ring & (ring - 1))) __trap();
    __shared__ float sh[33];
    const i64 r = blockIdx.x, b = r / T, j = r % T;
    // A pick of -1 (no pick, refused by the host read-back) reads row 0, so the chained draft stays inside the table.
    const int tok = ids[b * ring + ((pos_at(pos_p[b]) + j + 1) & (ring - 1))];
    const bf16* e = table + (i64)(tok < 0 ? 0 : tok) * hidden;
    const bf16* hs = hsrc + (b * Tsrc + (sel ? sel[b] : j)) * hidden;
    bf16* out = cat + r * 2 * hidden;
    float se = 0.f, shh = 0.f;
    for (i64 i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float ev = b2f(e[i]), hv = b2f(hs[i]);
        se += ev * ev;
        shh += hv * hv;
    }
    const float re = rsqrtf(block_sum(se, sh) / (float)hidden + eps);
    const float rh = rsqrtf(block_sum(shh, sh) / (float)hidden + eps);
    for (i64 i = threadIdx.x; i < hidden; i += blockDim.x) {
        out[i] = __float2bfloat16(b2f(e[i]) * re * (1.f + b2f(we[i])));
        out[hidden + i] = __float2bfloat16(b2f(hs[i]) * rh * (1.f + b2f(wh[i])));
    }
}

// y = W a for bf16 W [n, k] (n a multiple of 16, k a multiple of 256) and each row's bf16 input a (row
// stride k), on tensor cores (mma m16n8k16 bf16, fp32 accumulate): one 16-row tile per block of 8
// warps, the warps splitting k in 32-element chunks, one 8-row column tile after another. Writes the
// residual stream resid = bf16(y) (row stride n, fp32 holding bf16 values), then the last block writes
// each row's xn = RMSNorm(resid) with norm_w, in bf16 and as act8 (xq8, xqs), one warp per row
// (n = 2048). The MTP layer's fc projection (k = 2 hidden) and its input norm.
extern "C" __global__ void __launch_bounds__(256, 2) q_gemv_bf16(TAG, const bf16* W, const bf16* a, float* resid,
                                       const bf16* norm_w, bf16* xn, u8* xq8, float* xqs, unsigned int* counter,
                                       i64 n, i64 k, i64 nb, float eps) {
    if (n != 16 * QB || k % 256) __trap();
    __shared__ float red[8 * 4 * 32];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const i64 r0 = (i64)blockIdx.x * 16;
    const bf16* wg = W + (r0 + g) * k + t * 8;
    const bf16* wg8 = W + (r0 + g + 8) * k + t * 8;
    for (i64 c8 = 0; c8 < nb; c8 += 8) {
        const i64 c = c8 + g;
        const bf16* xp = c < nb ? a + c * k + t * 8 : nullptr;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
        for (i64 kc = (i64)w * 32; kc < k; kc += 8 * 32) {
            const uint4 A = __ldg(reinterpret_cast<const uint4*>(wg + kc)), B = __ldg(reinterpret_cast<const uint4*>(wg8 + kc));
            const uint4 X = xp ? *reinterpret_cast<const uint4*>(xp + kc) : make_uint4(0, 0, 0, 0);
            mma_bf16(acc, A.x, B.x, A.y, B.y, X.x, X.y);
            mma_bf16(acc, A.z, B.z, A.w, B.w, X.z, X.w);
        }
        reduce_warps(acc, red);
        if (w == 0) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const i64 col = c8 + 2 * t + (e & 1), row = r0 + g + 8 * (e >> 1);
                if (col < nb) resid[col * n + row] = rb(acc[e]);
            }
        }
    }
    if (last_of(counter, gridDim.x)) {
        const int nw = blockDim.x >> 5;
        for (i64 b = w; b < nb; b += nw) rmsnorm_warp(resid + b * n, norm_w, xn + b * n, xq8 + b * n, xqs + b * (n / QB), n, eps);
    }
}

// ---- Wide batched prefill kernels (up to 512 rows per pass: e.g. 32 lanes x 16 tokens, or 1 lane x 255 tokens) ----
// Parallel RMSNorm + act8 quantization: 1 block per row (8 warps/block, 2 QB groups/warp -> ~32 regs, full SM utilization).
// Grid: (nb, 1, 1), block 256.
extern "C" __global__ void q_rmsnorm_pf(TAG, const float* resid, const bf16* norm_w, bf16* xn, u8* xq8, float* xqs,
                                        i64 n, i64 nb, float eps) {
    if (n != 16 * QB) __trap();
    __shared__ float sh[33];
    const i64 b = blockIdx.x;
    if (b >= nb) return;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float4* x4 = reinterpret_cast<const float4*>(resid + b * n);
    float4 v[2];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const int gq = w * 2 + j;
        v[j] = x4[gq * 32 + lane];
        ss += v[j].x * v[j].x + v[j].y * v[j].y + v[j].z * v[j].z + v[j].w * v[j].w;
    }
    const float rr = rsqrtf(block_sum(ss, sh) / (float)n + eps);
    bf16* out = xn + b * n;
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const int gq = w * 2 + j;
        const i64 i = gq * QB + lane * 4;
        const uint2 wr = *reinterpret_cast<const uint2*>(norm_w + i);
        const bf16* wb = reinterpret_cast<const bf16*>(&wr);
        float o[4] = {v[j].x, v[j].y, v[j].z, v[j].w}, m = 0.f;
        bf16 ob[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
            o[e] = rb(o[e] * rr * (1.f + b2f(wb[e])));
            ob[e] = __float2bfloat16(o[e]);
            m = fmaxf(m, fabsf(o[e]));
        }
        *reinterpret_cast<uint2*>(out + i) = *reinterpret_cast<const uint2*>(ob);
        quant_group_warp(o, m, xq8 + b * n + gq * QB, xqs + b * (n / QB) + gq);
    }
}

// Wide router GEMM for both decode and prefill (nb up to 1024, n_exp = 256).
// 16 columns per block, single barrier reduction across both 8-col MMA tiles.
// Grid: (ceil((n_exp + 1) / 16), ceil(nb / 16), 1), block 256.
extern "C" __global__ void __launch_bounds__(256, 2) q_router_pf(TAG, const bf16* W, const bf16* x, float* logits,
                                       i64 n_exp, i64 hidden, i64 nb) {
    if (hidden % 256 || n_exp != 256) __trap();
    __shared__ float red[2 * 8 * 4 * 32];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const i64 r0 = (i64)blockIdx.x * 16, base = (i64)blockIdx.y * 16;
    const i64 nrows = n_exp + 1;
    const i64 rg = min(r0 + g, nrows - 1), rg8 = min(r0 + g + 8, nrows - 1);
    const bf16* wg = W + rg * hidden + t * 8;
    const bf16* wg8 = W + rg8 * hidden + t * 8;
    const uint4 z = make_uint4(0, 0, 0, 0);
    const bf16* xp0 = (base + g < nb) ? x + (base + g) * hidden + t * 8 : nullptr;
    const bf16* xp1 = (base + 8 + g < nb) ? x + (base + 8 + g) * hidden + t * 8 : nullptr;
    float a0[4] = {0.f, 0.f, 0.f, 0.f}, a1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
    for (i64 kc = (i64)w * 32; kc < hidden; kc += 8 * 32) {
        const uint4 A = __ldg(reinterpret_cast<const uint4*>(wg + kc));
        const uint4 B = __ldg(reinterpret_cast<const uint4*>(wg8 + kc));
        const uint4 X0 = xp0 ? *reinterpret_cast<const uint4*>(xp0 + kc) : z;
        const uint4 X1 = xp1 ? *reinterpret_cast<const uint4*>(xp1 + kc) : z;
        mma_bf16(a0, A.x, B.x, A.y, B.y, X0.x, X0.y);
        mma_bf16(a0, A.z, B.z, A.w, B.w, X0.z, X0.w);
        mma_bf16(a1, A.x, B.x, A.y, B.y, X1.x, X1.y);
        mma_bf16(a1, A.z, B.z, A.w, B.w, X1.z, X1.w);
    }
#pragma unroll
    for (int e = 0; e < 4; e++) {
        red[(w * 4 + e) * 32 + lane] = a0[e];
        red[((8 + w) * 4 + e) * 32 + lane] = a1[e];
    }
    __syncthreads();
    if (w < 2) {
        const int ti = w;
#pragma unroll
        for (int e = 0; e < 4; e++) {
            float v = 0.f;
#pragma unroll
            for (int ww = 0; ww < 8; ww++) v += red[((ti * 8 + ww) * 4 + e) * 32 + lane];
            const i64 col = base + 8 * ti + 2 * t + (e & 1), row = r0 + g + 8 * (e >> 1);
            if (col < nb && row < nrows) logits[col * nrows + row] = rb(v);
        }
    }
}

// Parallel top-k softmax over all nb rows (one warp per row), decode and prefill alike: each row's k experts of its
// n_exp = 256 routed logits (row stride n_exp + 1: the shared expert's gate logit last), their softmax weights
// renormalized over the k. A row with a non-finite logit (NaN or an infinity, the shared gate's included) has no
// ranking: it gets experts 0 .. k - 1 with weight 0, so every id is below n_exp, and stores 0xff into the sticky
// error flag err (only nonzero bytes; the host faults the step). Grid: (ceil(nb / 8), 1, 1), block 256.
extern "C" __global__ void q_router_topk_pf(TAG, const float* logits, int* top_id, float* top_w, u8* err, i64 n_exp,
                                            i64 k, i64 nb) {
    if (n_exp != 256 || k < 1 || k > 8) __trap();
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const i64 lb = (i64)blockIdx.x * (blockDim.x >> 5) + w;
    if (lb >= nb) return;
    const float* lg = logits + lb * (n_exp + 1);
    int* tid = top_id + lb * k;
    float* tw = top_w + lb * k;
    float p[8], mx = -INFINITY;
    bool bad = lane == 0 && !isfinite(lg[n_exp]);
#pragma unroll
    for (int j = 0; j < 8; j++) {
        p[j] = lg[lane + 32 * j];
        bad |= !isfinite(p[j]);
        mx = fmaxf(mx, p[j]);
    }
    if (__any_sync(0xffffffffu, bad)) {
        if (lane < k) {
            tid[lane] = lane;
            tw[lane] = 0.f;
        }
        if (lane == 0) err[0] = 0xff;
        return;
    }
    mx = warp_max(mx);
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) { p[j] = expf(p[j] - mx); s += p[j]; }
    s = warp_sum(s);
#pragma unroll
    for (int j = 0; j < 8; j++) p[j] /= s;
    float ch[8];
    int id[8];
    for (int r = 0; r < k; r++) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < 8; j++)
            if (p[j] > bv) { bv = p[j]; bi = lane + 32 * j; }
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        ch[r] = bv;
        id[r] = bi;
#pragma unroll
        for (int j = 0; j < 8; j++)
            if (lane + 32 * j == bi) p[j] = -INFINITY;
    }
    if (lane == 0) {
        float tot = 0.f;
        for (int r = 0; r < k; r++) tot += ch[r];
        for (int r = 0; r < k; r++) { tid[r] = id[r]; tw[r] = ch[r] / tot; }
    }
}

// O(npicks / 256) parallel CSR expert grouping for decode using SMEM histogram + prefix sum + atomic scatter.
// The routed experts' groups layout above (G_E/G_OFF/G_CNT/G_MEM with MAXPICKS = 1024). Grid: (1, 1, 1), block 256.
extern "C" __global__ void q_router_group_dec(TAG, const int* top_id, int* groups, i64 npicks) {
    __shared__ int cnt[256], cur[256], cnt_w[8], wg_w[8];
    const int e = threadIdx.x;
    cnt[e] = 0;
    __syncthreads();
    for (i64 i = e; i < npicks; i += 256) atomicAdd(&cnt[top_id[i]], 1);
    __syncthreads();
    const int c = cnt[e];
    const int l = e & 31, wp = e >> 5;
    int pc = c, pg = c > 0;
    for (int o = 1; o < 32; o <<= 1) {
        const int uc = __shfl_up_sync(0xffffffffu, pc, o), ug = __shfl_up_sync(0xffffffffu, pg, o);
        if (l >= o) { pc += uc; pg += ug; }
    }
    if (l == 31) { cnt_w[wp] = pc; wg_w[wp] = pg; }
    __syncthreads();
    int bc = 0, bg = 0;
    for (int j = 0; j < wp; j++) { bc += cnt_w[j]; bg += wg_w[j]; }
    const int off = bc + pc - c;
    const int gg = bg + pg - (c > 0);
    cur[e] = off;
    if (e == 255) groups[0] = bg + pg;
    if (c > 0) {
        groups[G_E + gg] = e;
        groups[G_OFF + gg] = off;
        groups[G_CNT + gg] = c;
    }
    __syncthreads();
    for (i64 i = e; i < npicks; i += 256) {
        const int ex = top_id[i];
        const int pos = atomicAdd(&cur[ex], 1);
        groups[G_MEM + pos] = (int)i;
    }
}

// Dequantize block-scaled FP8 weight [rows, cols] (multiples of QB=128) to BF16 [rows, cols] for cuBLASLt prefill.
// Grid: (ceil((rows * cols / 8) / 256), 1, 1), block 256.
extern "C" __global__ void q_dequant_fp8_bf16(TAG, const u8* __restrict__ W, const float* __restrict__ S,
                                              bf16* __restrict__ out, i64 rows, i64 cols) {
    const i64 idx = ((i64)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (idx >= rows * cols) return;
    const i64 r = idx / cols, c = idx - r * cols;
    const float sc = __ldg(S + (r / QB) * (cols / QB) + (c / QB));
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(W + idx));
    const __nv_fp8_e4m3* f8 = reinterpret_cast<const __nv_fp8_e4m3*>(&raw);
    alignas(16) bf16 ob[8];
#pragma unroll
    for (int i = 0; i < 8; i++) ob[i] = __float2bfloat16((float)f8[i] * sc);
    *reinterpret_cast<uint4*>(out + idx) = *reinterpret_cast<const uint4*>(ob);
}

// Dequantize row-wise 128-group act8 [rows, cols] to BF16 [rows, cols] for cuBLASLt prefill.
// Grid: (ceil((rows * cols / 8) / 256), 1, 1), block 256.
extern "C" __global__ void q_dequant_act_bf16(TAG, const u8* __restrict__ a8, const float* __restrict__ as,
                                              bf16* __restrict__ out, i64 rows, i64 cols) {
    const i64 idx = ((i64)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (idx >= rows * cols) return;
    const i64 r = idx / cols, c = idx - r * cols;
    const float sc = __ldg(as + r * (cols / QB) + (c / QB));
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(a8 + idx));
    const __nv_fp8_e4m3* f8 = reinterpret_cast<const __nv_fp8_e4m3*>(&raw);
    alignas(16) bf16 ob[8];
#pragma unroll
    for (int i = 0; i < 8; i++) ob[i] = __float2bfloat16((float)f8[i] * sc);
    *reinterpret_cast<uint4*>(out + idx) = *reinterpret_cast<const uint4*>(ob);
}

// Residual add (add != 0) or store (add == 0): x[i] = add ? rb(x[i] + b2f(y[i])) : b2f(y[i]) (4 elements/thread).
// Grid: (ceil((n / 4) / 256), 1, 1), block 256.
extern "C" __global__ void q_add_bf16_to_f32(TAG, const bf16* __restrict__ y, float* __restrict__ x, i64 n, i64 add) {
    const i64 i = ((i64)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i >= n) return;
    const uint2 yr = *reinterpret_cast<const uint2*>(y + i);
    const __nv_bfloat162* y2 = reinterpret_cast<const __nv_bfloat162*>(&yr);
    const float2 a = __bfloat1622float2(y2[0]), b = __bfloat1622float2(y2[1]);
    if (add) {
        float4 xv = *reinterpret_cast<const float4*>(x + i);
        xv.x = rb(xv.x + a.x);
        xv.y = rb(xv.y + a.y);
        xv.z = rb(xv.z + b.x);
        xv.w = rb(xv.w + b.y);
        *reinterpret_cast<float4*>(x + i) = xv;
    } else {
        *reinterpret_cast<float4*>(x + i) = make_float4(a.x, a.y, b.x, b.y);
    }
}

// SwiGLU for shared expert prefill: out[r, j] = silu(gu[r, j]) * gu[r, inter + j].
// Grid: (ceil((rows * inter) / 256), 1, 1), block 256.
extern "C" __global__ void q_swiglu_bf16(TAG, const bf16* __restrict__ gu, bf16* __restrict__ out, i64 rows, i64 inter) {
    const i64 idx = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * inter) return;
    const i64 r = idx / inter, j = idx - r * inter;
    const float g = b2f(gu[r * 2 * inter + j]);
    const float u = b2f(gu[r * 2 * inter + inter + j]);
    out[idx] = __float2bfloat16(silu(g) * u);
}

// Parallel GDN prefill prep: the causal conv + SiLU of every (head, row), written as vLLM's conv output row
// (mixed_qkv, bf16: q and k channels by the first value head of each key head, v by every head), and the gate
// projections a, b (bf16). vLLM's GDN prefill kernels take it from there: the post-conv prep (split, L2-norm, gates)
// and the FLA chunked delta rule. Reads the conv inputs before pos0 from the read slot's taps (gdn_src_slot; never
// writes them here: q_gdn_norm_pf writes the snapshot rows' taps).
// Grid: (nv, rows, 1), block 128.
extern "C" __global__ void q_gdn_prep_pf(TAG, const bf16* __restrict__ proj, const bf16* __restrict__ wba,
                                         const bf16* __restrict__ xn, const bf16* __restrict__ conv_w,
                                         const bf16* __restrict__ taps, const int* __restrict__ pos_p,
                                         const int* __restrict__ gdn_src,
                                         bf16* __restrict__ mixed, bf16* __restrict__ ga, bf16* __restrict__ gb,
                                         i64 nk, i64 nv, i64 hidden, i64 T, i64 depth) {
    const int D = 128;
    __shared__ float rb_s[4], ra_s[4];
    const int h = blockIdx.x, col = threadIdx.x, warp = col >> 5, lane = col & 31;
    const int ratio = (int)(nv / nk), kh = h / ratio;
    const bool do_qk = (h % ratio) == 0;
    const i64 r = blockIdx.y, lb = r / T, j = r - lb * T;
    const int pos0 = pos_at(pos_p[lb]);
    const i64 cl = lane_at(pos_p[lb], lb);
    const i64 key_dim = nk * D, conv_dim = 2 * key_dim + nv * D, pstride = conv_dim + nv * D;
    const bf16* pr = proj + r * pstride;
    const bf16* xr = xn + r * hidden;
    // Value head h's taps in the read slot: group g (q, k, v), tap t (position pos0 - 3 + t) at [g][t][col].
    const i64 tap_sz = nv * 3 * GDN_TAPS * D;
    const bf16* tp = taps + gdn_src_slot(gdn_src[lb], cl >= 0 && pos0 != 0) * tap_sz + (i64)h * 3 * GDN_TAPS * D + col;

    auto conv_ch = [&](i64 ch, int g) -> float {
        float acc = b2f(__ldg(conv_w + ch * 4 + 3)) * b2f(pr[ch]);
#pragma unroll
        for (int i = 0; i < 3; i++) {
            const int pj = (int)j - 3 + i;
            const int p = pos0 + pj;
            if (p >= 0) {
                bf16 v_in = (pj >= 0) ? proj[(lb * T + pj) * pstride + ch] : tp[(g * GDN_TAPS + 3 + pj) * D];
                acc += b2f(__ldg(conv_w + ch * 4 + i)) * b2f(v_in);
            }
        }
        return rb(silu(acc));
    };

    // The conv output row (vLLM's mixed_qkv: q, k, v channels, bf16), the input of vLLM's GDN prefill post-conv.
    bf16* mr = mixed + r * conv_dim;
    const i64 vch = 2 * key_dim + (i64)h * D + col;
    mr[vch] = __float2bfloat16(conv_ch(vch, 2));
    if (do_qk) {
        const i64 qch = (i64)kh * D + col, kch = key_dim + (i64)kh * D + col;
        mr[qch] = __float2bfloat16(conv_ch(qch, 0));
        mr[kch] = __float2bfloat16(conv_ch(kch, 1));
    }

    // b, a dot products (16 elements per thread across 128 threads = 2048 hidden), rounded to bf16 as the
    // projection's outputs are.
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
        rb_s[warp] = vb; ra_s[warp] = va;
    }
    __syncthreads();
    if (col == 0) {
        gb[r * nv + h] = __float2bfloat16(rb_s[0] + rb_s[1] + rb_s[2] + rb_s[3]);
        ga[r * nv + h] = __float2bfloat16(ra_s[0] + ra_s[1] + ra_s[2] + ra_s[3]);
    }
}

// Parallel GDN prefill gated RMSNorm of vLLM's chunked delta-rule output o (bf16 [row][nv][128]) directly to BF16
// mix_bf (skips act8 quant+dequant!), then each
// snapshot row (gdn_keeps, gdn_dst_slot) writes its slot's taps: value head h's q, k and v inputs at pos - 2 .. pos,
// from this step's rows or the read slot's taps (after q_gdn_prep_pf's reads; in the one case where a
// prompt run's last row writes the read slot, its threads read their own elements before writing them).
// Grid: (nv, rows, 1), block 128.
extern "C" __global__ void q_gdn_norm_pf(TAG, const bf16* __restrict__ gdn_o, const bf16* __restrict__ proj,
                                         const bf16* __restrict__ norm_w, bf16* __restrict__ taps,
                                         const int* __restrict__ pos_p, const int* __restrict__ gdn_src,
                                         const int* __restrict__ gdn_out, const int* __restrict__ gdn_snap,
                                         bf16* __restrict__ mix_bf, i64 nk, i64 nv, i64 mix, i64 T, i64 keep, i64 depth,
                                         float eps) {
    const int D = 128;
    __shared__ float red[4];
    const int h = blockIdx.x, col = threadIdx.x, warp = col >> 5, lane = col & 31;
    const int kh = h / (int)(nv / nk);
    const i64 r = blockIdx.y, lb = r / T, j = r - lb * T;
    const int pos0 = pos_at(pos_p[lb]);
    const i64 cl = lane_at(pos_p[lb], lb);
    const i64 key_dim = nk * D, conv_dim = 2 * key_dim + nv * D;
    const bf16* pr = proj + r * (conv_dim + nv * D);

    const float o = b2f(gdn_o[(r * nv + h) * D + col]);
    const float oo = warp_sum(o * o);
    if (lane == 0) red[warp] = oo;
    __syncthreads();
    const float rr = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float)D + eps);
    const float z = b2f(pr[conv_dim + (i64)h * D + col]);
    mix_bf[r * mix + (i64)h * D + col] = __float2bfloat16(o * rr * b2f(norm_w[col]) * silu(z));

    const bool snap = gdn_keeps(j, T, keep);
    if (snap) {
        const i64 tap_sz = nv * 3 * GDN_TAPS * D, head = (i64)h * 3 * GDN_TAPS * D + col;
        const bf16* src = taps + gdn_src_slot(gdn_src[lb], cl >= 0 && pos0 != 0) * tap_sz + head;
        bf16* dst = taps + gdn_dst_slot(j, T, depth, snap, gdn_out[lb], gdn_snap[lb]) * tap_sz + head;
        const i64 chs[3] = {(i64)kh * D + col, key_dim + (i64)kh * D + col, 2 * key_dim + (i64)h * D + col};
        bf16 v[3][GDN_TAPS];
#pragma unroll
        for (int g = 0; g < 3; g++)
#pragma unroll
            for (int t = 0; t < GDN_TAPS; t++) {
                // Tap t: the input at position pos - 2 + t, row j - 2 + t of this step (or before it).
                const int pj = (int)j - 2 + t;
                v[g][t] = pj >= 0 ? proj[(lb * T + pj) * (conv_dim + nv * D) + chs[g]]
                        : pos0 + pj >= 0 ? src[(g * GDN_TAPS + 3 + pj) * D] : __float2bfloat16(0.f);
            }
#pragma unroll
        for (int g = 0; g < 3; g++)
#pragma unroll
            for (int t = 0; t < GDN_TAPS; t++) dst[(g * GDN_TAPS + t) * D] = v[g][t];
    }
}

// Block-aligned MoE token sorting for vLLM's verbatim `fused_moe_kernel` (E = 256, block_size = 32/16).
// Produces `sorted_ids[0..max_padded]` (padded with sentinel `npicks`), `expert_ids[0..max_blocks]`,
// and `*num_padded` (total padded token count). Grid: (1, 1, 1), block 256.
extern "C" __global__ void q_moe_align_blocks_pf(TAG, const int* __restrict__ top_id,
                                                 int* __restrict__ sorted_ids,
                                                 int* __restrict__ expert_ids,
                                                 int* __restrict__ num_padded,
                                                 i64 npicks, i64 block_size, i64 max_padded) {
    __shared__ int cnt[256], cur[256], wsum[8];
    const int e = threadIdx.x;
    cnt[e] = 0;
    for (i64 i = e; i < max_padded; i += 256) sorted_ids[i] = (int)npicks;
    __syncthreads();
    for (i64 i = e; i < npicks; i += 256) atomicAdd(&cnt[top_id[i]], 1);
    __syncthreads();
    const int bs = (int)block_size;
    const int pc = cnt[e] > 0 ? ((cnt[e] + bs - 1) / bs) * bs : 0;
    const int l = e & 31, wp = e >> 5;
    int s = pc;
    for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, s, o);
        if (l >= o) s += u;
    }
    if (l == 31) wsum[wp] = s;
    __syncthreads();
    int base = 0;
    for (int j = 0; j < wp; j++) base += wsum[j];
    const int off = base + s - pc;
    cur[e] = off;
    if (e == 255) *num_padded = base + s;
    for (int b = 0; b < pc / bs; b++) expert_ids[off / bs + b] = e;
    __syncthreads();
    for (i64 i = e; i < npicks; i += 256) {
        const int ex = top_id[i];
        const int pos = atomicAdd(&cur[ex], 1);
        sorted_ids[pos] = (int)i;
    }
}

// Fused SwiGLU + per-128 FP8 E4M3 quantization of `fused_moe_kernel` up output `[total_rows, 2 * inter]` bf16.
// Grid: (ceil(total_rows * (inter / QB) / 8), 1, 1), block 256 (one warp per 128-wide group).
extern "C" __global__ void q_swiglu_quant_fp8(TAG, const bf16* __restrict__ gu,
                                              u8* __restrict__ act8, float* __restrict__ acts,
                                              i64 total_rows, i64 inter) {
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const i64 ng = inter / QB;
    const i64 task = (i64)blockIdx.x * 8 + wp;
    if (task >= total_rows * ng) return;
    const i64 row = task / ng, q = task % ng;
    const i64 col = q * QB + lane * 4;
    const uint2 gr = *reinterpret_cast<const uint2*>(gu + row * 2 * inter + col);
    const uint2 ur = *reinterpret_cast<const uint2*>(gu + row * 2 * inter + inter + col);
    const bf16* gb = reinterpret_cast<const bf16*>(&gr);
    const bf16* ub = reinterpret_cast<const bf16*>(&ur);
    float v[4], mx = 0.f;
#pragma unroll
    for (int e = 0; e < 4; e++) {
        v[e] = silu(b2f(gb[e])) * b2f(ub[e]);
        mx = fmaxf(mx, fabsf(v[e]));
    }
    quant_group_warp(v, mx, act8 + row * inter + q * QB, acts + row * ng + q);
}

// MoE combine + residual add + next RMSNorm reading BF16 routed `[nb, k, hidden]` and BF16 shared `[nb, hidden]`.
// Grid: (nb, 1, 1), block 256.
extern "C" __global__ void q_moe_combine_norm_bf16(TAG, const bf16* __restrict__ routed,
                                                   const bf16* __restrict__ shared,
                                                   const float* __restrict__ logits,
                                                   float* __restrict__ resid,
                                                   const bf16* __restrict__ norm_w,
                                                   bf16* __restrict__ xn, u8* __restrict__ xq8,
                                                   float* __restrict__ xqs, i64 hidden, i64 k,
                                                   i64 n_exp, i64 nb, float eps) {
    if (hidden != 16 * QB || k != 8) __trap();
    __shared__ float sh[33];
    const i64 lb = blockIdx.x;
    if (lb >= nb) return;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint2* rp = reinterpret_cast<const uint2*>(routed + lb * k * hidden);
    const uint2* sp = reinterpret_cast<const uint2*>(shared + lb * hidden);
    float4* x4 = reinterpret_cast<float4*>(resid + lb * hidden);
    const float gate = rb(sigm(logits[lb * (n_exp + 1) + n_exp]));
    float4 v[2];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const int gq = w * 2 + j;
        const int f = gq * 32 + lane;
        float r0 = 0.f, r1 = 0.f, r2 = 0.f, r3 = 0.f;
#pragma unroll
        for (int sl = 0; sl < 8; sl++) {
            const uint2 raw = rp[sl * (hidden / 4) + f];
            const bf16* b = reinterpret_cast<const bf16*>(&raw);
            r0 += b2f(b[0]); r1 += b2f(b[1]); r2 += b2f(b[2]); r3 += b2f(b[3]);
        }
        const uint2 sraw = sp[f];
        const bf16* sb = reinterpret_cast<const bf16*>(&sraw);
        const float4 xo = x4[f];
        float4 o;
        o.x = rb(xo.x + rb(rb(r0) + rb(gate * b2f(sb[0]))));
        o.y = rb(xo.y + rb(rb(r1) + rb(gate * b2f(sb[1]))));
        o.z = rb(xo.z + rb(rb(r2) + rb(gate * b2f(sb[2]))));
        o.w = rb(xo.w + rb(rb(r3) + rb(gate * b2f(sb[3]))));
        v[j] = o;
        x4[f] = o;
        ss += o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
    }
    const float rr = rsqrtf(block_sum(ss, sh) / (float)hidden + eps);
    bf16* out = xn + lb * hidden;
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const int gq = w * 2 + j;
        const i64 i = gq * QB + lane * 4;
        const uint2 wr = *reinterpret_cast<const uint2*>(norm_w + i);
        const bf16* wb = reinterpret_cast<const bf16*>(&wr);
        float o[4] = {v[j].x, v[j].y, v[j].z, v[j].w}, m = 0.f;
        bf16 ob[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
            o[e] = rb(o[e] * rr * (1.f + b2f(wb[e])));
            ob[e] = __float2bfloat16(o[e]);
            m = fmaxf(m, fabsf(o[e]));
        }
        *reinterpret_cast<uint2*>(out + i) = *reinterpret_cast<const uint2*>(ob);
        quant_group_warp(o, m, xq8 + lb * hidden + gq * QB, xqs + lb * (hidden / QB) + gq);
    }
}

// Greedy partials of BF16 logits `[rows, vocab]`: block (r, s) folds slice s of output column r's logits into one
// (key, index) partial (coral_greedy.cuh) and writes it to best[r gridDim.y + s]; q_pick merges a column's gridDim.y
// partials and clears them, so best is zero between steps (this kernel writes every partial of its columns, whatever
// they held). Grid: (rows, slices, 1), block 256.
extern "C" __global__ void q_argmax_bf16(TAG, const bf16* __restrict__ logits, longlong2* __restrict__ best,
                                         i64 vocab, i64 rows, const int* __restrict__ acc, i64 T) {
    if (vocab % 4 || T < 1) __trap();
    __shared__ long long shk[8], shi[8];
    // Output column r (rows of them): logits row r, or with T > 1 (a draft step over T rows per lane) lane r's
    // accepted row r T + acc[r]. The row is split over gridDim.y blocks, each scanning one slice of columns (a multiple
    // of 4 wide); the merge is commutative and associative, so the pick is the row's whatever the slice count.
    const i64 r = blockIdx.x;
    if (r >= rows) return;
    const bf16* row = logits + (T > 1 ? r * T + acc[r] : r) * vocab;
    const i64 span = ((vocab / 4 + (i64)gridDim.y - 1) / (i64)gridDim.y) * 4;
    const i64 lo = (i64)blockIdx.y * span, hi = lo + span < vocab ? lo + span : vocab;
    // Each thread's scan in float, then one coral_greedy partial: for |x| < 2^37, x * 65536 is exact in float and
    // roundf (half away from zero) of it is an exact integer, so the float key orders and equals exactly as
    // coral_to_fixed_key's i64 does; the thread's indices only grow, so a strict compare keeps the first of equal keys.
    float fk = -INFINITY;
    int fi = -1;
    bool bottom = false;
    for (i64 j = lo + (i64)threadIdx.x * 4; j + 3 < hi; j += (i64)blockDim.x * 4) {
        const uint2 raw = *reinterpret_cast<const uint2*>(row + j);
        const bf16* b = reinterpret_cast<const bf16*>(&raw);
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const float x = b2f(b[e]);
            bottom |= coral_is_bottom(x);
            const float y = roundf(x * 65536.f);
            if (y > fk) {
                fk = y;
                fi = (int)(j + e);
            }
        }
    }
    long long bk = bottom ? CORAL_KEY_BAD : fi < 0 ? CORAL_KEY_NONE : (long long)fk;
    long long bi = bottom ? -1 : fi < 0 ? CORAL_IDX_NONE : fi;
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int o = 16; o > 0; o >>= 1) {
        const long long k = __shfl_xor_sync(0xffffffffu, bk, o), i = __shfl_xor_sync(0xffffffffu, bi, o);
        coral_merge(bk, bi, k, i);
    }
    if (lane == 0) {
        shk[wp] = bk;
        shi[wp] = bi;
    }
    __syncthreads();
    if (wp == 0) {
        long long vk = lane < 8 ? shk[lane] : CORAL_KEY_NONE, vi = lane < 8 ? shi[lane] : CORAL_IDX_NONE;
        for (int o = 4; o > 0; o >>= 1) {
            const long long k = __shfl_xor_sync(0xffffffffu, vk, o), i = __shfl_xor_sync(0xffffffffu, vi, o);
            coral_merge(vk, vi, k, i);
        }
        if (lane == 0) best[r * (i64)gridDim.y + blockIdx.y] = make_longlong2(vk, vi);
    }
}
