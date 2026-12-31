// The shared expert as a row's ninth pick (own; sm_90 library entry moe_pick9_bf16_h2048_e256_k8). This kernel is this
// project's and not vLLM's. vLLM's expert kernels take the shared expert as expert 256 of 257 without a change, if a
// row has nine picks: the router's eight, and 256 with the shared gate's weight. vLLM writes that ninth pick on AMD
// GPUs only, with PyTorch copies (rocm_aiter_moe.py): it has no kernel for it that could be adopted here. For one GPU
// that holds all 257 experts. Per row r:
//   picks[r][j] = ids[r][j],  weights9[r][j] = weights[r][j]    for the router's j = 0..7, the same 32 bits
//   picks[r][8] = 256
//   weights9[r][8] = 1 / (1 + exp(-(gate . x[r])))              in f32, never rounded to bf16
// How gate . x[r] is summed, all in f32: lane t of 256 adds its 8 products t, t + 256, .., t + 1792 in this order from
// 0, one fmaf each, so a product (exact) is not rounded by itself. Five rounds of pairwise adds join the 32 lanes of a
// warp, and lane 0 adds the 8 warps in order from 0. No product passes through more than 8 + 5 + 8 = 21 rounded adds.
// Every row of the grid is written whole, live or not. An id is copied unchecked: 0 <= picks <= 256 holds where
// 0 <= ids <= 255 does.
// Grid: (rows), block 256.
#include <cuda_bf16.h>

typedef __nv_bfloat16 bf16;
typedef long long i64;

#ifndef CORAL_HIDDEN
#define CORAL_HIDDEN 2048
#endif
#ifndef CORAL_TOP_K
#define CORAL_TOP_K 8
#endif
#ifndef CORAL_EXPERTS
#define CORAL_EXPERTS 256
#endif

extern "C" __global__ void __launch_bounds__(256)
    coral_moe_pick9(const bf16* __restrict__ x, const bf16* __restrict__ gate, const int* __restrict__ ids,
                    const float* __restrict__ weights, int* __restrict__ picks, float* __restrict__ weights9,
                    i64 rows) {
    __shared__ float warp_sum[8];
    const i64 r = blockIdx.x;
    const int t = threadIdx.x;
    if (r >= rows) return;
    float s = 0.f;
    for (int i = t; i < CORAL_HIDDEN; i += 256)
        s = fmaf(__bfloat162float(x[r * CORAL_HIDDEN + i]), __bfloat162float(gate[i]), s);
    for (int d = 16; d > 0; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
    if (t % 32 == 0) warp_sum[t / 32] = s;
    __syncthreads();
    const i64 row = r * (CORAL_TOP_K + 1);
    if (t < CORAL_TOP_K) {
        picks[row + t] = ids[r * CORAL_TOP_K + t];
        weights9[row + t] = weights[r * CORAL_TOP_K + t];
    }
    if (t == 0) {
        float g = 0.f;
        for (int w = 0; w < 8; ++w) g += warp_sum[w];
        picks[row + CORAL_TOP_K] = CORAL_EXPERTS;
        weights9[row + CORAL_TOP_K] = 1.f / (1.f + expf(-g));
    }
}
