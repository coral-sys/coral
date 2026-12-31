// Seeded sampling by the Gumbel-Max rule, temperature only, in integers. sample_dump.cu compares its tokens with a CPU
// sampler's. No serving path launches it. Every quantity is an integer:
//   q_j    = round(logit_j * 65536), half away from zero (fixed point);
//   noise  = G_GUMBEL[mix64(key + (j + 1) * 0x9e3779b97f4a7c15) >> 56] (splitmix64; no RNG state);
//   s_j    = floor(q_j * 1000 / temp) + noise when temp > 0 (thousandths), else q_j (greedy);
// and the token is the first index with the largest s_j. `params` holds per lane (key, temp) as two 64-bit words.
// A lane with a non-finite logit or one of magnitude >= 2^37 (G_LOGIT_LIMIT: q_j * 1000 stays exact in 64 bits below
// it) gets token -1, so that the caller can tell and refuse the row.
//
// sample_part: grid (parts, lanes), 256 threads; block (p, l) writes the best (score, index) of its part to
// part[l * parts + p]. sample_pick: grid (1, lanes), 32 threads; st[2l] = the best index of lane l.
__constant__ long long G_GUMBEL[256] = {
    -119978, -107282, -100422, -95476, -91522, -88184, -85270, -82666, -80300, -78123, -76101, -74207,
    -72422, -70730, -69119, -67579, -66101, -64679, -63308, -61981, -60696, -59448, -58234, -57051,
    -55897, -54770, -53668, -52589, -51531, -50494, -49475, -48473, -47488, -46519, -45564, -44623,
    -43695, -42779, -41875, -40982, -40099, -39227, -38363, -37509, -36663, -35826, -34996, -34173,
    -33357, -32548, -31746, -30949, -30159, -29373, -28594, -27819, -27049, -26283, -25522, -24765,
    -24012, -23263, -22518, -21776, -21037, -20302, -19569, -18840, -18113, -17388, -16666, -15946,
    -15229, -14513, -13800, -13088, -12378, -11669, -10963, -10257, -9553, -8850, -8147, -7446,
    -6746, -6047, -5348, -4650, -3953, -3256, -2560, -1863, -1167, -471, 225, 921,
    1617, 2313, 3009, 3706, 4403, 5101, 5799, 6498, 7198, 7898, 8599, 9301,
    10004, 10708, 11414, 12120, 12828, 13537, 14248, 14960, 15674, 16389, 17106, 17825,
    18546, 19269, 19994, 20720, 21450, 22181, 22915, 23651, 24389, 25131, 25875, 26621,
    27371, 28123, 28879, 29638, 30399, 31165, 31933, 32705, 33481, 34260, 35043, 35830,
    36621, 37416, 38216, 39019, 39827, 40640, 41457, 42280, 43107, 43939, 44776, 45619,
    46467, 47321, 48180, 49046, 49917, 50795, 51679, 52570, 53467, 54371, 55283, 56201,
    57127, 58061, 59003, 59953, 60911, 61878, 62853, 63838, 64831, 65835, 66848, 67871,
    68905, 69949, 71005, 72072, 73150, 74241, 75344, 76460, 77589, 78732, 79888, 81060,
    82246, 83449, 84667, 85901, 87154, 88423, 89712, 91019, 92347, 93695, 95064, 96456,
    97871, 99310, 100774, 102264, 103782, 105328, 106903, 108510, 110149, 111822, 113532, 115278,
    117064, 118891, 120762, 122679, 124645, 126662, 128734, 130864, 133055, 135312, 137638, 140040,
    142522, 145090, 147751, 150512, 153382, 156370, 159487, 162746, 166161, 169747, 173525, 177517,
    181749, 186254, 191072, 196249, 201847, 207941, 214633, 222054, 230388, 239897, 250976, 264257,
    280857, 303037, 336644, 408771};

__device__ __forceinline__ unsigned long long g_mix64(unsigned long long z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

// floor(a / t) for t > 0.
__device__ __forceinline__ long long g_floor_div(long long a, long long t) {
    long long q = a / t;
    return (a % t != 0 && a < 0) ? q - 1 : q;
}

__device__ __forceinline__ void g_best(long long& bv, long long& bi) {
    for (int o = 16; o > 0; o >>= 1) {
        const long long ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const long long oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
}

// 2^37: below it q_j * 1000 is exact in 64 bits.
#define G_LOGIT_LIMIT 137438953472.0f
#define G_NONE (-0x7fffffffffffffffll - 1)
#define G_BAD 0x7fffffffffffffffll

extern "C" __global__ void __launch_bounds__(256) sample_part(TAG, const float* logits, i64 vocab, const i64* params,
                                                              longlong2* part) {
    __shared__ long long sv[32];
    __shared__ long long si[32];
    const int parts = (int)gridDim.x, p = blockIdx.x, ln = blockIdx.y;
    const i64 c = (vocab + parts - 1) / parts, lo = (i64)p * c, hi = min(vocab, lo + c);
    const float* lg = logits + (i64)ln * vocab;
    const unsigned long long key = (unsigned long long)params[2 * ln];
    const long long temp = params[2 * ln + 1];
    long long bv = G_NONE, bi = G_BAD;
    bool bad = false;
    for (i64 i = lo + threadIdx.x; i < hi; i += blockDim.x) {
        const float x = lg[i];
        if (!(fabsf(x) < G_LOGIT_LIMIT)) { bad = true; continue; }  // also catches NaN
        const long long q = llround((double)x * 65536.0);
        long long s = q;
        if (temp > 0) s = g_floor_div(q * 1000, temp) + G_GUMBEL[g_mix64(key + (unsigned long long)(i + 1) * 0x9e3779b97f4a7c15ull) >> 56];
        if (s > bv || (s == bv && i < bi)) { bv = s; bi = i; }
    }
    if (__any_sync(0xffffffffu, bad)) { bv = G_BAD; bi = -1; }
    g_best(bv, bi);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) { sv[w] = bv; si[w] = bi; }
    __syncthreads();
    if (w == 0) {
        const int nw = (int)(blockDim.x >> 5);
        bv = l < nw ? sv[l] : G_NONE;
        bi = l < nw ? si[l] : G_BAD;
        g_best(bv, bi);
        if (l == 0) part[(i64)ln * parts + p] = make_longlong2(bv, bi);
    }
}

extern "C" __global__ void __launch_bounds__(32) sample_pick(TAG, const longlong2* part, i64 parts, i64* st) {
    const int l = threadIdx.x, ln = blockIdx.y;
    long long bv = G_NONE, bi = G_BAD;
    bool bad = false;
    for (i64 p = l; p < parts; p += 32) {
        const longlong2 v = part[(i64)ln * parts + p];
        if (v.y < 0) bad = true;
        else if (v.x > bv || (v.x == bv && v.y < bi)) { bv = v.x; bi = v.y; }
    }
    bad = __any_sync(0xffffffffu, bad);
    g_best(bv, bi);
    if (l == 0) st[2 * ln] = bad ? -1 : bi;
}
