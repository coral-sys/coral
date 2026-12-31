// DeepSeek-V2-Lite's choice of experts in a step of answers, and its entries by expert, in one launch (own; sm_90), behind the library's product of the router: in place of vLLM's top 6 (topk_softmax), our lists of the
// live rows (moe_pick8_live), vLLM's count by expert and its sort. For steps of up to CORAL_MOST_ROWS rows. The FP8 sibling is sm90-qwen's routed_order.cu.
//
// NO WAIT: one block, grid (1), 512 threads; every loop's bound is a number of rows, experts or places known at the launch.
//   ids[6 r + j] = the row's j-th largest of its 64 scores, of each of the `rows` rows. Of equal scores the smaller number goes first. A score that is no finite number is the least.
//     The six are different and in range whatever the scores are: a pick is taken by its rank, and no two ranks are equal. No launch behind reads them: a plan has to show each choice it makes.
//   shares[8 r + j] = exp(score) over the sum of all 64: the softmax over all, as vLLM's, not divided by the sum of the six. A score that is not finite has 0 and adds nothing to the sum, where in vLLM's text it spoils the
//     sum and with it every share of the row. shares[8 r + 6] and [8 r + 7] = 1, those of the shared expert's two halves.
//   the entries by expert, 8 r + j for the row's j-th, 8 r + 6 and 8 r + 7 for the halves, which are the experts 64 and 65: tiles of `block` places of ONE expert, the experts in order, inside an expert by row;
//     order[place] = the entry, or 8 rows where none is; block_expert[tile] = its expert; padded[0] = the places of all tiles. Rows from live[0] on have no entry.
//     Each place up to `places` is written, those behind the last tile too, and each tile's expert. It is the same at every run: no atomic makes an order here.
#ifndef CORAL_ON_A_PROCESSOR
typedef long long i64;
typedef unsigned int u32;
typedef unsigned char u8;
__device__ __forceinline__ u32 most_of(u32 v) { return __reduce_max_sync(0xffffffffu, v); }
__device__ __forceinline__ u32 sum_before(u32 v, int d) { return __shfl_up_sync(0xffffffffu, v, d); }
__device__ __forceinline__ float across(float v, int d) { return __shfl_xor_sync(0xffffffffu, v, d); }
#endif

// the sizes come from the recipe, so a contract can hold its own to them
#define EXPERTS CORAL_EXPERTS
#define SHARED CORAL_SHARED
#define TOP_K CORAL_TOP_K
#define PICKS (TOP_K + SHARED)
#define MOST_ROWS CORAL_MOST_ROWS
#define THREADS 512
#define WARPS (THREADS / 32)
#define ROUNDS ((MOST_ROWS + WARPS - 1) / WARPS)
#define WORDS ((MOST_ROWS + 31) / 32)
static_assert(EXPERTS == 64 && SHARED == 2, "a lane has two scores, the scan goes over two warps, the shared expert has two halves");

__device__ __forceinline__ bool finite_(float x) { return (__float_as_uint(x) & 0x7f800000u) != 0x7f800000u; }
// a number that rises with the score; 0 for a score that is not finite, and for no other; -0 is 0
__device__ __forceinline__ u32 key(float x) {
    if (!finite_(x)) return 0u;
    const u32 u = __float_as_uint(x + 0.f);
    return u & 0x80000000u ? ~u : u | 0x80000000u;
}
__device__ __forceinline__ float score_of(u32 k) { return __uint_as_float(k & 0x80000000u ? k & 0x7fffffffu : ~k); }

extern "C" __global__ void __launch_bounds__(THREADS)
    coral_chosen_order(const float* __restrict__ scores, const int* __restrict__ live, int* __restrict__ ids, float* __restrict__ shares, int* __restrict__ order, int* __restrict__ block_expert,
                       int* __restrict__ padded, i64 rows, i64 block, i64 places) {
    __shared__ u32 bits[EXPERTS][WORDS];               // which rows an expert has
    __shared__ int count[EXPERTS], tiles[EXPERTS], first[EXPERTS + 1], ends[EXPERTS / 32];
    __shared__ u8 pick[MOST_ROWS][TOP_K];
    const int t = threadIdx.x, lane = t % 32, warp = t / 32, R = (int)rows;
    if (rows > MOST_ROWS) return;  // no such launch is made; its lists would have no room here
    // all scores first: one wait for the memory
    float2 v[ROUNDS];
    for (int q = 0; q < ROUNDS; q++) v[q] = q * WARPS + warp < R ? ((const float2*)scores)[(q * WARPS + warp) * (EXPERTS / 2) + lane] : float2{0.f, 0.f};
    const int there = live[0] < R ? live[0] : R;
    if (t < EXPERTS) for (int q = 0; q < WORDS; q++) bits[t][q] = 0u;
    __syncthreads();
#pragma unroll 1  // a launch runs this text once in one block: a short text is fetched sooner than a long one
    for (int q = 0; q < ROUNDS; q++) {
        const int r = q * WARPS + warp;
        if (r >= R) break;  // a warp has one row at a time, so all its lanes go
        // a lane's two, the larger first; a number below 256 beside each that is larger for a smaller expert, 0 for a place that was taken
        const u32 a = key(v[q].x), b = key(v[q].y), na = 255u - 2 * lane, nb = 254u - 2 * lane;
        u32 k0 = b > a ? b : a, k1 = b > a ? a : b, n0 = b > a ? nb : na, n1 = b > a ? na : nb;
        u32 top0 = 0u, mine = 0u, taken = 0u;
        for (int j = 0; j < TOP_K; j++) {
            const u32 m = most_of(k0), n = most_of(k0 == m ? n0 : 0u);
            if (j == 0) top0 = m;
            if (j == lane) { mine = m; taken = n; }
            if (k0 == m && n0 == n) { k0 = k1; n0 = n1; k1 = 0u; n1 = 0u; }
        }
        const float most = score_of(top0);
        float sum = 0.f;
        if (finite_(v[q].x)) sum += expf(v[q].x - most);
        if (finite_(v[q].y)) sum += expf(v[q].y - most);
        for (int d = 16; d > 0; d >>= 1) sum += across(sum, d);
        if (lane < TOP_K) {
            const int e = 255 - (int)taken;
            ids[(i64)r * TOP_K + lane] = e;
            shares[(i64)r * PICKS + lane] = mine ? expf(score_of(mine) - most) / sum : 0.f;
            pick[r][lane] = (u8)e;
            if (r < there) atomicOr(&bits[e][r / 32], 1u << (r % 32));
        } else if (lane < PICKS) {
            shares[(i64)r * PICKS + lane] = 1.f;
        }
    }
    __syncthreads();
    const int B = (int)block, S = 31 - __clz(B), P = (int)places, N = R * PICKS;  // a tile has 2^S places
    if (t < EXPERTS) {
        int n = 0;
        for (int q = 0; q < WORDS; q++) n += __popc(bits[t][q]);
        const int own = (n + B - 1) >> S;
        int s = own;
        for (int d = 1; d < 32; d <<= 1) { const int o = (int)sum_before((u32)s, d); if (lane >= d) s += o; }
        count[t] = n;
        tiles[t] = own;
        first[t] = s - own;
        if (lane == 31) ends[warp] = s;
    }
    __syncthreads();
    if (t < EXPERTS) {
        if (warp == 1) first[t] += ends[0];
        if (t == EXPERTS - 1) first[EXPERTS] = ends[0] + ends[1];
    }
    __syncthreads();
    const int routed = first[EXPERTS], half = (there + B - 1) >> S;  // the two halves' tiles stand last, one after the other
#pragma unroll 1
    for (int i = t; i < R * TOP_K; i += THREADS) {
        const int r = i / TOP_K, j = i % TOP_K;
        if (r < there) {
            const int e = pick[r][j];
            int before = __popc(bits[e][r / 32] & ((1u << (r % 32)) - 1u));
#pragma unroll 1
            for (int q = 0; q < r / 32; q++) before += __popc(bits[e][q]);
            order[(first[e] << S) + before] = r * PICKS + j;
        }
    }
#pragma unroll 1
    for (int i = t; i < EXPERTS << S; i += THREADS) {  // the empty places of each expert's last tile
        const int e = i >> S, at = count[e] + (i & (B - 1));
        if (at < tiles[e] << S) order[(first[e] << S) + at] = N;
    }
    if (t < EXPERTS) {
#pragma unroll 1
        for (int q = 0; q < tiles[t]; q++) block_expert[first[t] + q] = t;
    }
#pragma unroll 1
    for (int i = t; i < P - (routed << S); i += THREADS) {  // the two halves' rows, their empty places, those behind the last tile
        const int s = i >= half << S ? 1 : 0, r = i - s * (half << S);
        order[(routed << S) + i] = r < there ? r * PICKS + TOP_K + s : N;
    }
#pragma unroll 1
    for (int i = t; i < (P >> S) - routed; i += THREADS) block_expert[routed + i] = i < half ? EXPERTS : EXPERTS + 1;
    if (t == 0) padded[0] = (routed + 2 * half) << S;
}
