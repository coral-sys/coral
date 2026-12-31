// The eight expert picks of a row of DeepSeek-V2-Lite that a request has, and none for a row without one (own; sm_90 library entry
// moe_pick8_live_e64_k6). It is sm90-qwen's moe_pick9_live.cu without the gate of the shared expert, which this model does not
// have: its shared expert is two experts wide, stands behind the routed ones as two more, and has the weight 1. Per row r:
//   picks[r][j] = ids[r][j],            shares[r][j] = weights[r][j]    for the router's j = 0 .. TOP_K - 1, the same 32 bits
//   picks[r][TOP_K + s] = EXPERTS + s,  shares[r][TOP_K + s] = 1        for s = 0 .. SHARED - 1
// and from row live[0] on, the number of rows that requests have, -1 for all picks, with the same shares. vLLM's expert kernels
// take -1 for no expert: the count and the order leave the entry out (moe_align_sum_kernels.cu, get_local_expert_id). Every row of
// the grid is written whole. An id of a row that a request has is copied unchecked.
// Grid: (rows), block 32.

typedef long long i64;

#ifndef CORAL_TOP_K
#define CORAL_TOP_K 6
#endif
#ifndef CORAL_EXPERTS
#define CORAL_EXPERTS 64
#endif
#ifndef CORAL_SHARED
#define CORAL_SHARED 2
#endif

extern "C" __global__ void __launch_bounds__(32)
    coral_moe_pick8_live(const int* __restrict__ ids, const float* __restrict__ weights, const int* __restrict__ live,
                         int* __restrict__ picks, float* __restrict__ shares, i64 rows) {
    const i64 r = blockIdx.x;
    const int t = threadIdx.x;
    if (r >= rows || t >= CORAL_TOP_K + CORAL_SHARED) return;
    const i64 to = r * (CORAL_TOP_K + CORAL_SHARED) + t;
    const bool routed = t < CORAL_TOP_K;
    const int pick = routed ? ids[r * CORAL_TOP_K + t] : CORAL_EXPERTS + (t - CORAL_TOP_K);
    picks[to] = r < live[0] ? pick : -1;
    shares[to] = routed ? weights[r * CORAL_TOP_K + t] : 1.f;
}
