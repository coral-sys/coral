// The place of the largest number of each row, the first of equals (own; sm_90 library entry first_largest_bf16). vLLM's pick (greedy_argmax.py) is two launches of a build for one size of the
// vocabulary each; this one is told the size.
//
//   out[t] = the least e with x[t * width + e] = the largest number of row t      a NaN counts as minus infinity, -0 as 0
// A number goes by an integer of 16 bits that has the same order, so no float is compared. Each of 32 warps takes the largest of its numbers and the least place that has it; then the first warp
// does the same with the 32. Grid (rows), block 1024, `width` from 1 on.

typedef unsigned int u32;

// The order of bf16 numbers as unsigned integers: 0 is minus infinity's, and a NaN's.
__device__ __forceinline__ u32 rank(u32 h) {
    if ((h & 0x7fffu) >= 0x7f80u && h != 0x7f80u) return 0;
    if (h == 0x8000u) h = 0;
    return h & 0x8000u ? 0xffffu - h : h + 0x8000u;
}

extern "C" __global__ void __launch_bounds__(1024)
    coral_first_largest(const unsigned short* __restrict__ x, long long* __restrict__ out, int width) {
    __shared__ u32 ranks[32], places[32];
    const long long t = blockIdx.x;
    const int thread = threadIdx.x, lane = thread % 32, warp = thread / 32;
    const unsigned short* row = x + t * width;
    u32 best = 0, place = 0xffffffffu;
    for (int e = thread; e < width; e += 1024) {
        const u32 r = rank(row[e]);
        if (r > best || place == 0xffffffffu) best = r, place = e;
    }
    u32 most = __reduce_max_sync(0xffffffffu, best);
    u32 first = __reduce_min_sync(0xffffffffu, best == most ? place : 0xffffffffu);
    if (lane == 0) ranks[warp] = most, places[warp] = first;
    __syncthreads();
    if (warp == 0) {
        const u32 r = ranks[lane], p = places[lane];
        most = __reduce_max_sync(0xffffffffu, r);
        first = __reduce_min_sync(0xffffffffu, r == most ? p : 0xffffffffu);
        if (lane == 0) out[t] = first;
    }
}
