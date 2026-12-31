// DeepSeek-V2-Lite's FA3 MLA prefill helpers (sm_90, own): the three kernels around FlashAttention-3 in vLLM's
// non-absorbed MLA prefill with chunked context. Per attention call they gather the call's cached latent rows,
// write each head's key from the latent and the up-projection, and (first call only) rotate the query's rotary
// part. vLLM does this with PyTorch indexing and its rotary op; there is no kernel to adopt.
//
// Shapes (DeepSeek-V2-Lite): latent row 576 = 512 latent columns + 64 rotary columns (already rotated when cached);
// key per head 192 = 128 no-position columns + 64 rotary; up-projection row per head 128 + vdim (keys, then values).
// The latent caches are pools of 16-position pages read through the page table `bt` (maxp pages per cache lane).
//
// Build: nvcc -cubin -arch=sm_90 -O3 (no fast math: cosf/sinf stay accurate), one code object per entry.

#include <stdint.h>

typedef unsigned short bf16;

#define LATENT 576
#define KV_RANK 512
#define ROPE 64
#define NOPE 128
#define KV_PAGE 16

__device__ __forceinline__ float bf(bf16 b) { return __uint_as_float(((unsigned)b) << 16); }

// Round to nearest even; a NaN stays a NaN (0x7fff, as __float2bfloat16_rn gives). Without the NaN case the rounding
// add carries a NaN's mantissa into the sign: the GPU's canonical NaN 0x7fffffff becomes 0x8000, which is -0.0.
__device__ __forceinline__ bf16 f2bf(float x) {
    unsigned u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (bf16)0x7fffu;
    return (bf16)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// Key row t (blockIdx.x) of one context chunk (vLLM's `_compute_prefill_context` gather, then its split of the
// latent from the rotary columns): the chunk's keys are its rows' context pieces packed in row order, row r's keys
// t in [cu[r], cu[r+1]) (cu: rows + 1 words, the chunk's key counts summed up) at positions off[r] + t - cu[r] (off: rows
// words, each row's first position in the chunk). Row r's position p is slot p % KV_PAGE of page bt[r * maxp + p / KV_PAGE]; a page is
// bstride elements (every layer's region of the page) and `cache` is this layer's region. The cached row's 512 latent
// columns go to lat[t] (the up-projection's input) and its 64 rotary columns to every head's key columns 128..192 of
// k[t]. Grid (at least the chunk's keys), block 128; a block past cu[rows] writes nothing.
extern "C" __global__ void __launch_bounds__(128) ds_mla_kgather(const bf16* cache, const int* bt, int64_t maxp,
                                                                  int64_t bstride, const int* cu, const int* off,
                                                                  int64_t rows, bf16* lat, bf16* k, int64_t heads) {
    const int64_t t = blockIdx.x;
    if (rows <= 0 || t >= (int64_t)cu[rows]) return;
    // The last row whose first key is at or before t (cu is non-decreasing; rows with no keys are skipped).
    int64_t lo = 0, hi = rows - 1;
    while (lo < hi) {
        const int64_t mid = (lo + hi + 1) / 2;
        if ((int64_t)cu[mid] <= t) lo = mid; else hi = mid - 1;
    }
    const int64_t pos = (int64_t)off[lo] + t - (int64_t)cu[lo];
    const int64_t page = (int64_t)bt[lo * maxp + pos / KV_PAGE];
    const uint4* src = reinterpret_cast<const uint4*>(cache + page * bstride + (pos % KV_PAGE) * LATENT);
    uint4* dl = reinterpret_cast<uint4*>(lat + t * KV_RANK);
    for (int i = threadIdx.x; i < KV_RANK / 8; i += blockDim.x) dl[i] = src[i];
    for (int i = threadIdx.x; i < heads * (ROPE / 8); i += blockDim.x) {
        const int64_t h = i / (ROPE / 8), j = i % (ROPE / 8);
        reinterpret_cast<uint4*>(k + (t * heads + h) * (NOPE + ROPE) + NOPE)[j] = src[KV_RANK / 8 + j];
    }
}

// The no-position key columns of key row t (blockIdx.x): k[t][h][0:128] = kvup[t][h * (128 + vdim) + 0:128], from the
// up-projection's bf16 output. Grid (total_k), block 256.
extern "C" __global__ void __launch_bounds__(256) ds_mla_knope(const bf16* kvup, bf16* k, int64_t heads, int64_t vdim) {
    const int64_t t = blockIdx.x;
    for (int i = threadIdx.x; i < heads * (NOPE / 8); i += blockDim.x) {
        const int64_t h = i / (NOPE / 8), j = i % (NOPE / 8);
        reinterpret_cast<uint4*>(k + (t * heads + h) * (NOPE + ROPE))[j] =
            reinterpret_cast<const uint4*>(kvup + t * heads * (NOPE + vdim) + h * (NOPE + vdim))[j];
    }
}

// The rotary query of row l (blockIdx.x), rotated in place in the bf16 query: q[l][h][128:192] = YaRN rope at the row's
// position (st[2l + 1] low 32 bits), f32 arithmetic then rounded to bf16, the rotation the decode path's absorbed query
// applies. Grid (rows), block 512.
extern "C" __global__ void __launch_bounds__(512) ds_mla_qrope(bf16* q, const float* inv_freq, const int64_t* st,
                                                                float rope_gain, int64_t heads) {
    const int64_t l = blockIdx.x;
    const int64_t pos = st[2 * l + 1] & 0xffffffffLL;
    for (int i = threadIdx.x; i < heads * (ROPE / 2); i += blockDim.x) {
        const int64_t h = i / (ROPE / 2), t = i % (ROPE / 2);
        bf16* p = q + (l * heads + h) * (NOPE + ROPE) + NOPE + 2 * t;
        const float x0 = bf(p[0]), x1 = bf(p[1]);
        const float ang = (float)pos * inv_freq[t];
        const float cs = cosf(ang) * rope_gain, sn = sinf(ang) * rope_gain;
        p[0] = f2bf(x0 * cs - x1 * sn);
        p[1] = f2bf(x1 * cs + x0 * sn);
    }
}
