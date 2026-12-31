// DeepSeek-V2-Lite's MLA rotary embedding (sm_90, own): the rotation vLLM v0.34 runs for every MLA layer as torch ops
// that Inductor compiles (`DeepseekScalingRotaryEmbedding.forward_static`, deepseek_scaling_rope.py:135-175, with
// `is_neox_style` False; called at layers/mla.py:229-231), so there is no vLLM kernel to adopt.
//
// What it computes, in place, for every token row t < rows (blockIdx.x) at position p = pos[t] & 0xffffffff (one
// word a row, as the sampler reads the positions of a step in which every row gives a word):
// - each of the `heads` query heads' rotary columns, q[t][h][128..192] of the bf16 query [rows][heads][192];
// - the latent key's rotary columns, kv[t][512..576] of the bf16 `kv_a` output [rows][576] (columns 0..512 untouched).
// Pairs are GPT-J interleaved: pair i is columns (2i, 2i + 1) of the 64, turned by angle a = p * inv_freq[i] with
// c = cos(a) * rope_gain and s = sin(a) * rope_gain (the YaRN inverse frequencies,
// `coral_op_dense::angles::YarnFrequency`, and gain; the same rotation as ds_mla_qrope and ds_mla_latent):
//     y[2i]     = x[2i] * c - x[2i + 1] * s
//     y[2i + 1] = x[2i + 1] * c + x[2i] * s
//
// Rounding points, each an explicit round-to-nearest f32 operation (independent of nvcc's contraction): the angle
// (float)p * inv_freq[i]; cosf and sinf (no fast math); the two gain products; each of the four pair products; the
// difference and the sum; then the result rounded to bf16 (nearest, ties to even) on the store. An oracle that keeps
// this order differs from the kernel only by cosf/sinf against the host's cos/sin.
//
// Grid (rows), block 128. The first 32 threads form the row's 32 (c, s) pairs in shared memory; then each thread
// turns pairs: heads * 32 query pairs, then 32 key pairs.
//
// Build: nvcc -cubin -arch=sm_90 -O3, one code object.

#include <stdint.h>

typedef unsigned short bf16;

#define HEAD 192
#define NOPE 128
#define ROPE 64
#define LATENT 576
#define KV_RANK 512
#define PAIRS (ROPE / 2)

__device__ __forceinline__ float bf(bf16 b) { return __uint_as_float(((unsigned)b) << 16); }

// Round to nearest even; a NaN stays NaN (0x7fff, as __float2bfloat16_rn gives): without the test, the canonical NaN
// 0x7fffffff would round up into the sign bit and store -0.0.
__device__ __forceinline__ bf16 f2bf(float x) {
    unsigned u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (bf16)0x7fffu;
    return (bf16)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

extern "C" __global__ void __launch_bounds__(128) ds_mla_rope_pos(bf16* q, bf16* kv, const float* inv_freq,
                                                                   const int64_t* pos, float rope_gain,
                                                                   int64_t heads) {
    __shared__ float cs[PAIRS], sn[PAIRS];
    const int64_t t = blockIdx.x;
    const int64_t p32 = pos[t] & 0xffffffffLL;
    if (threadIdx.x < PAIRS) {
        const float a = __fmul_rn((float)p32, inv_freq[threadIdx.x]);
        cs[threadIdx.x] = __fmul_rn(cosf(a), rope_gain);
        sn[threadIdx.x] = __fmul_rn(sinf(a), rope_gain);
    }
    __syncthreads();
    for (int64_t u = threadIdx.x; u < (heads + 1) * PAIRS; u += blockDim.x) {
        const int64_t i = u % PAIRS;
        bf16* p = u < heads * PAIRS ? q + (t * heads + u / PAIRS) * HEAD + NOPE + 2 * i
                                    : kv + t * LATENT + KV_RANK + 2 * i;
        const float x0 = bf(p[0]), x1 = bf(p[1]), c = cs[i], s = sn[i];
        p[0] = f2bf(__fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s)));
        p[1] = f2bf(__fadd_rn(__fmul_rn(x1, c), __fmul_rn(x0, s)));
    }
}
