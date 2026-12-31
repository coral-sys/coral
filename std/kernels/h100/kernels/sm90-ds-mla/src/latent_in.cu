// What a token of DeepSeek-V2-Lite's latent attention goes through before it attends, in one launch (own; sm_90): in place of three, Inductor's norm of the latent, our turn
// by position (ds_mla_rope_pos) and vLLM's store into the cache (concat_and_cache_mla_kernel). One block a token, 128 threads.
//
// NO WAIT: no block waits for another and every loop's bound is a constant or `heads`. Plain reads and writes alone, so no fence is due.
//
// For token t at position p = pos[t] & 0xffffffff (one word a token), q at q + t * q_stride and kv at kv + t * kv_stride, both in numbers:
// - the latent, kv[0 .. 512): y[i] = x[i] * r * w[i] with r = 1 / sqrt(sum of x^2 / 512 + 1 / CORAL_EPS_DEN), in f32, rounded once, to bf16. The squares are added in 8 chains of 64, then those in order.
// - pairs (2 i, 2 i + 1) of the 64 rotary columns, of each head's query (columns 128 .. 192 of its 192) and of the key (kv[512 .. 576)): turned by the angle p * inv_freq[i] with
//   c = cos * rope_gain and s = sin * rope_gain: x0 c - x1 s and x1 c + x0 s. Each product, difference and sum is rounded in f32, then to bf16, as ds_mla_rope_pos does.
// - the query is turned in place, or with CORAL_APART 1 out of `q_in` into q: there the numbers of a query that do not turn are copied, bit for bit, and `q_in` is only read. So the queries and `kv` may be parts of one
//   row, as one product gives them, and stand in q as the attention wants them. The latent's y and the key's turned columns go to the cache alone: cache[page * page_stride + cell * cell_stride + 0 .. 576), with
//   page = slot[t] / cells and cell = slot[t] % cells. A slot below 0 stores nothing, the query is turned all the same. kv is only read.
// A NaN stays a NaN in every rounding.
// In place the compiler reads q as memory that nobody writes during the launch (LDG.CONSTANT). That is right here, for each number of q is read once, before its only write, by the thread that writes it. A text
// in which a thread reads what another one turned would get old numbers without a word.

typedef long long i64;
typedef unsigned int u32;
typedef unsigned short bf16;

// the sizes come from the recipe, so a contract can hold its own to them
#define HEAD CORAL_HEAD
#define NOPE CORAL_NOPE
#define PAIRS ((HEAD - NOPE) / 2)
#define RANK CORAL_RANK
#define CHAINS 8
#ifndef CORAL_APART
#define CORAL_APART 0
#endif

__device__ __forceinline__ float wide(bf16 b) { return __uint_as_float(((u32)b) << 16); }
// to the nearest, ties to even; a NaN stays one: without the test 0x7fffffff would round up into the sign bit
__device__ __forceinline__ bf16 narrow(float x) {
    const u32 u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (bf16)0x7fffu;
    return (bf16)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// The cosine and the sine as cosf and sinf of CUDA 13.1 have them, number for number: the quarter turn, what is left of the angle and one polynomial. From 105,615 on the library reads a table of 2 / pi out of
// the memory of the module, whose address no kernel here may take; there the angle is reduced in 64 bits, which gives the same number for each position up to 163,839. a is not below 0.
__device__ __forceinline__ float wave(float r, int quarter) {
    const float z = r * r;
    const bool even = quarter & 1;  // the cosine's polynomial, else the sine's
    float p = even ? fmaf(z, __uint_as_float(0x37cbac00u), -0.0013887860113754868507f) : __uint_as_float(0xb94d4153u);
    p = fmaf(z, p, even ? 0.041666727513074874878f : __uint_as_float(0x3c0885e4u));
    p = fmaf(z, p, even ? -0.4999999701976776123f : -__uint_as_float(0x3e2aaaa8u));
    const float b = even ? 1.f : r, y = fmaf(p, fmaf(b, z, 0.f), b);
    return quarter & 2 ? fmaf(y, -1.f, 0.f) : y;
}
__device__ __forceinline__ void cos_sin(float a, float* c, float* s) {
    int quarter;
    float r;
    if (a >= 105615.f) {
        const double n = rint((double)a * 0.63661977236758138);
        r = (float)fma(-n, 6.123233995736766e-17, fma(-n, 1.5707963267948966, (double)a));
        quarter = (int)((i64)n & 3);
    } else {
        quarter = __float2int_rn(a * 0.63661974668502807617f);
        const float n = (float)quarter;
        r = fmaf(n, -5.3903029534742383927e-15f, fmaf(n, -7.5497894158615963534e-08f, fmaf(n, -1.5707962512969970703f, a)));
    }
    *c = wave(r, quarter + 1);
    *s = wave(r, quarter);
}

extern "C" __global__ void __launch_bounds__(128)
#if CORAL_APART
    coral_ds_latent_in_apart(const bf16* __restrict__ q_in, bf16* __restrict__ q, const bf16* __restrict__ kv, const bf16* __restrict__ w, const float* __restrict__ inv_freq, const i64* __restrict__ pos,
                       bf16* __restrict__ cache, const i64* __restrict__ slot, float rope_gain, i64 heads, i64 q_in_stride, i64 q_stride, i64 kv_stride, i64 cells, i64 page_stride, i64 cell_stride)
#else
    coral_ds_latent_in(bf16* __restrict__ q, const bf16* __restrict__ kv, const bf16* __restrict__ w, const float* __restrict__ inv_freq, const i64* __restrict__ pos,
                       bf16* __restrict__ cache, const i64* __restrict__ slot, float rope_gain, i64 heads, i64 q_stride, i64 kv_stride, i64 cells, i64 page_stride, i64 cell_stride)
#endif
{
    __shared__ float cs[PAIRS], sn[PAIRS], part[CHAINS], scale[1];
    const int t = threadIdx.x;
    const i64 r = blockIdx.x;
    const bf16* mine = kv + r * kv_stride;
#if CORAL_APART
    // what of a query does not turn, four numbers a word
    const bf16* came = q_in + r * q_in_stride;
    for (i64 u = t; u < heads * (NOPE / 4); u += 128) {
        const i64 at = u / (NOPE / 4) * HEAD + u % (NOPE / 4) * 4;
        *(unsigned long long*)(q + r * q_stride + at) = *(const unsigned long long*)(came + at);
    }
#else
    const bf16* came = q + r * q_stride;
#endif
    // four numbers a thread: the latent's
    float x[RANK / 128];
    for (int j = 0; j < RANK / 128; j++) x[j] = wide(mine[t + 128 * j]);
    if (t < PAIRS) {
        const float a = __fmul_rn((float)(pos[r] & 0xffffffffLL), inv_freq[t]);
        float c, s;
        cos_sin(a, &c, &s);
        cs[t] = __fmul_rn(c, rope_gain);
        sn[t] = __fmul_rn(s, rope_gain);
    }
    __shared__ float square[RANK];
    for (int j = 0; j < RANK / 128; j++) square[t + 128 * j] = x[j] * x[j];
    __syncthreads();
    if (t < CHAINS) {
        float s = 0.f;
        for (int k = 0; k < RANK / CHAINS; k++) s += square[t * (RANK / CHAINS) + k];
        part[t] = s;
    }
    __syncthreads();
    if (t == 0) {
        float s = part[0];
        for (int c = 1; c < CHAINS; c++) s += part[c];
        scale[0] = rsqrtf(s / (float)RANK + 1.f / (float)CORAL_EPS_DEN);
    }
    __syncthreads();
    const i64 at = slot[r];
    bf16* to = at < 0 ? 0 : cache + (at / cells) * page_stride + (at % cells) * cell_stride;
    if (to) for (int j = 0; j < RANK / 128; j++) to[t + 128 * j] = narrow(x[j] * scale[0] * wide(w[t + 128 * j]));
    for (i64 u = t; u < (heads + 1) * PAIRS; u += 128) {
        const i64 i = u % PAIRS, h = u / PAIRS;
        const bf16* from = h < heads ? came + h * HEAD + NOPE + 2 * i : mine + RANK + 2 * i;
        const float x0 = wide(from[0]), x1 = wide(from[1]), c = cs[i], s = sn[i];
        const bf16 y0 = narrow(__fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s))), y1 = narrow(__fadd_rn(__fmul_rn(x1, c), __fmul_rn(x0, s)));
        if (h < heads) {
            bf16* p = q + r * q_stride + h * HEAD + NOPE + 2 * i;
            p[0] = y0;
            p[1] = y1;
        } else if (to) {
            to[RANK + 2 * i] = y0;
            to[RANK + 2 * i + 1] = y1;
        }
    }
}
