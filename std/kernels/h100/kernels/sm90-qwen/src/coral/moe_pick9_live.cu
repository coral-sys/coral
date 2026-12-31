// The nine expert picks of a row that a request has, and none for a row without one (own; sm_90 library entry
// moe_pick9_live_bf16_h2048_e256_k8, and moe_pick9_kept_bf16_h2048_e256_k8 with CORAL_SHARED_KEPT 1). It is moe_pick9.cu with one word more, `live`: the number of rows that requests
// have, which are the first ones of the step. Per row r:
//   picks[r][j] = ids[r][j],  weights9[r][j] = weights[r][j]    for the router's j = 0..7, the same 32 bits
//   picks[r][8] = 256
//   weights9[r][8] = 1 / (1 + exp(-(gate . x[r])))              in f32, never rounded to bf16
// and from row live[0] on, -1 for all nine picks, with the same weights; with CORAL_SHARED_KEPT 1 for the first eight,
// and the ninth stays 256, so that every row of a table that a product indexes with has its largest pick. vLLM's expert kernels take -1 for no expert: the
// count and the order leave the entry out (moe_align_sum_kernels.cu, get_local_expert_id), and a product without an
// order writes zeros for it (fused_moe.py). vLLM has its router write that -1, from a table of one bool a row
// (topk_softmax_kernels.cu, is_padding). There the pick of the shared expert, which its own router does not know, would
// stay.
// How gate . x[r] is summed: as moe_pick9.cu says, with the same bounds. Every row of the grid is written whole. An id of
// a row that a request has is copied unchecked: there 0 <= picks <= 256 holds where 0 <= ids <= 255 does.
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
#ifndef CORAL_SHARED_KEPT
#define CORAL_SHARED_KEPT 0
#endif

extern "C" __global__ void __launch_bounds__(256)
    coral_moe_pick9_live(const bf16* __restrict__ x, const bf16* __restrict__ gate, const int* __restrict__ ids,
                         const float* __restrict__ weights, const int* __restrict__ live, int* __restrict__ picks,
                         float* __restrict__ weights9, i64 rows) {
    __shared__ float warp_sum[8];
    const i64 r = blockIdx.x;
    const int t = threadIdx.x;
    if (r >= rows) return;
    const bool used = r < live[0];
    float s = 0.f;
    for (int i = t; i < CORAL_HIDDEN; i += 256)
        s = fmaf(__bfloat162float(x[r * CORAL_HIDDEN + i]), __bfloat162float(gate[i]), s);
    for (int d = 16; d > 0; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
    if (t % 32 == 0) warp_sum[t / 32] = s;
    __syncthreads();
    const i64 row = r * (CORAL_TOP_K + 1);
    if (t < CORAL_TOP_K) {
        picks[row + t] = used ? ids[r * CORAL_TOP_K + t] : -1;
        weights9[row + t] = weights[r * CORAL_TOP_K + t];
    }
    if (t == 0) {
        float g = 0.f;
        for (int w = 0; w < 8; ++w) g += warp_sum[w];
        picks[row + CORAL_TOP_K] = used || CORAL_SHARED_KEPT ? CORAL_EXPERTS : -1;
        weights9[row + CORAL_TOP_K] = 1.f / (1.f + expf(-g));
    }
}
