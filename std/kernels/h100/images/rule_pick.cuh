// The rule pick: each logits row's token by the seeded sampling rule below, computed on the device
// in integers, so that the pick is exact,
// ties included. A model's kernel source includes this header after defining `i64`, `u64` and `TAG`.
//
// Every quantity is an integer:
//   q_j     = round(logit_j * 65536), half away from zero (the fixed point); a row holding a NaN, an infinity or a
//             value of magnitude >= 2^37 anywhere has no pick (-1);
//   ok_j    = token j is allowed: every token when the row has no mask, else bit j of the row's allow bitset;
//   top     = the first allowed token with the largest q (rank 0, always a candidate);
//   d_j     = q_top - q_j (ascending d, then ascending index, is the rank order);
//   w_j     = exp_neg(floor(d_j * 1000 / temp)), the token's weight relative to the top;
//   score_j = floor(q_j * 1000 / temp) + GUMBEL[mix64(key + (j + 1) * 0x9e3779b97f4a7c15) >> 56].
// Greedy settings (temperature <= 0 or top-k 1) pick the top. Otherwise the pick is the first allowed token with the
// largest score among the candidates, chosen in vLLM's order: min-p and top-k first, then top-p over
// what they keep. A survivor is the top, or an allowed token whose rank (among allowed tokens) is below top-k and
// whose weight times 1000 is at least min-p times 65536 (min-p is tested per token because exp_neg is not monotone;
// the weight depends on d only, so a tie group passes or fails min-p whole). The kept total is the survivors' weight.
// A candidate is a survivor whose survivors' mass ranked above it, times 1000, is below top-p times the kept total.
// Top-k keeps a prefix of the rank order and top-p a prefix of the survivors' order.
//
// Three entries, launched in this order with the same grid (parts, rows, 1), 256 threads, and the same arguments
//   (TAG, const float* logits, i64 vocab, const u64* sw, i64 sw_stride, const unsigned* mask, i64 mask_stride,
//    unsigned char* scratch, i64* st, u64* dig,
//    const unsigned short* logits_bf, const i64* ptok, const i64* plen, i64* out, i64 max_ctx):
//   rule_pick_top    per part: the allowed top (value, first index), the smallest allowed value, the fail-stop flag,
//                    and for temperature-only rows the best score; it also resets the row's counters and histogram.
//   rule_pick_mass   combines the parts; greedy, temperature-only and fail-stop rows are decided here. For a row with
//                    top-k or top-p, a 256-bin histogram over d of count and of the min-p passers' weight; its last
//                    block finds the boundary bins: from the first bin that can hold the top-p boundary to the bin
//                    holding the top-k boundary (the kept total is known only within that range here).
//   rule_pick_select per part: tokens in bins before the boundary bins are candidates (scored at once, min-p tested);
//                    tokens in the boundary bins go to the row's list. Its last block finds, inside the list, the
//                    exact top-k boundary (radix over d, then over the index within the boundary value's tie group),
//                    the kept total, then the exact top-p boundary over the survivors the same way, scores the list's
//                    candidates, combines every part's best and writes the pick and the digest.
// The parts count is the grid's x (any value from 1); rows is
// the grid's y. Row r's logits are logits[r * vocab ...], or, when logits_bf is non-null, the bf16 values
// logits_bf[r * vocab ...] converted to fp32 (exactly: the bits shifted up 16, so the rule is unchanged), and
// logits is not read. Its sample words are sw[r * sw_stride + 0..6]: 0 the random key, 1 temperature in thousandths
// (<= 0 greedy), 2 top-k (<= 0 off), 3 top-p in thousandths (>= 1000 off), 4 min-p in thousandths (<= 0 off), 5 the
// mask: 0 none, else 1 + the row's mask slot s, whose allow bitset is mask[s * mask_stride ...] (bit j % 32 of word
// j / 32 allows token j). The pick is -1 on fail-stop or with no allowed token.
// Two words carry it. The host word, `out`, is required (a null `out` traps): with plen null (no fed rows; ptok and
// max_ctx unread) out[r] = pick; with plen non-null (fed rows, a prompt caught up one position per
// step), out[r * max_ctx + pos], pos the row's position (the low 32 bits of st[2r + 1]).
// The host reads the pick, and a no pick as -1, there. The device word, st[2r], is what the next step's kernels read
// as the row's input token, so it is always inside the vocabulary: the pick, or 0 on no pick (a no-pick row's request
// ends at its step's read-back, before any later row of it is settled); with fed rows, ptok[r * max_ctx + pos + 1]
// while pos + 1 < plen[r]. Either way the position advances by one (the host reads
// the position the step used back as that word minus one); the high 32 bits are kept. dig[r] is the digest of the six
// words (below).
//
// Digest: every entry folds the six words of each of its rows, h = 0; for i in 0..6: h = mix64(h ^ w[i] ^
// 0x9e3779b97f4a7c15 * (i + 1)) (wrapping), and the first two store h in the row's scratch. The last entry compares
// both with its own fold: dig[r] = mix64(h ^ 0xd1b54a32d192ed03) when all three agree, else its complement, which
// differs from the digest that the host computes from the words it wrote.
//
// Scratch: rows * (RP_ROW_BYTES + parts * (RP_PART_A_BYTES + RP_PART_C_BYTES) + RP_HIST_BYTES + 4 * vocab) bytes,
// 16-byte aligned. No initial contents are needed:
// rule_pick_top resets what the later entries accumulate into, so one captured graph replays with no host writes.
//
// Planted controls (perturbed builds that a test of the pick must refuse): -DRULE_PICK_MUT_DROP_BOUNDARY_BIN drops the boundary
// bins' candidates (a top-k / top-p threshold off by one bin); -DRULE_PICK_MUT_TIES_LARGER_INDEX breaks ties by the
// larger index; -DRULE_PICK_MUT_TOPP_FULL_MASS measures top-p over every allowed token's weight
// (top-p not renormalized over the min-p and top-k survivors).

#include "coral_greedy.cuh"  // the fixed-point key, the out-of-range test and the merge rule, shared

// Wave width. CUDA warps are 32 lanes and every macro below expands to the plain CUDA operation;
// a HIP build (gfx90a, 64-lane wavefronts) gets the 64-lane forms. One kernel text serves both devices.
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#define RP_WAVE 64
#define RP_HALF_WAVE 32
#define RP_WAVE_SHIFT 6
#define RP_LANE_MASK 63
#define RP_MAX_WAVES 16
#define RP_VOTE_T unsigned long long
#define rp_shfl_xor(v, o) __shfl_xor((v), (o), 64)
#define rp_shfl_up(v, o) __shfl_up((v), (o), 64)
#define rp_shfl(v, l) __shfl((v), (l), 64)
#define rp_ballot(x) __ballot(x)
#define rp_vote_count(m) __popcll(m)
#define rp_lane_prefix(m, lane) __popcll((m) & ((1ull << (lane)) - 1ull))
#define rp_trap() __builtin_trap()
// A load that sees other blocks' writes after their fence: an agent-scope atomic load bypasses the CU's L1.
template <typename T>
__device__ __forceinline__ T rp_ldcg(const T* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ longlong2 rp_ldcg(const longlong2* p) {
    return make_longlong2(rp_ldcg(&p->x), rp_ldcg(&p->y));
}
#else
#define RP_WAVE 32
#define RP_HALF_WAVE 16
#define RP_WAVE_SHIFT 5
#define RP_LANE_MASK 31
#define RP_MAX_WAVES 32
#define RP_VOTE_T unsigned
#define rp_shfl_xor(v, o) __shfl_xor_sync(0xffffffffu, v, o)
#define rp_shfl_up(v, o) __shfl_up_sync(0xffffffffu, v, o)
#define rp_shfl(v, l) __shfl_sync(0xffffffffu, v, l)
#define rp_ballot(x) __ballot_sync(0xffffffffu, x)
#define rp_vote_count(m) __popc(m)
#define rp_lane_prefix(m, lane) __popc(m & ((1u << lane) - 1u))
#define rp_ldcg(p) __ldcg(p)
#define rp_trap() __trap()
#endif

#define RP_BINS 256
#define RP_ROW_BYTES 128
#define RP_PART_A_BYTES 48
#define RP_PART_C_BYTES 16
#define RP_HIST_BYTES 3072
#define RP_LCAP 1024
#define RP_DONE 0u
#define RP_FILTER 1u
#define RP_LN2_FX 45426ull
#define RP_SCALE 1000ll
// 16 * LN2_FX + 1: exp_neg(x) is 0 for every x >= RP_XZ (x / LN2_FX >= 16, and the Taylor value is below 2^16 for a
// nonzero remainder and at most 2^16 always, so the shift by the halvings leaves 0).
#define RP_XZ 726817ull
#define RP_GAMMA 0x9e3779b97f4a7c15ull
#define RP_DIGEST_FINAL 0xd1b54a32d192ed03ull
#define RP_NONE (-0x7fffffffffffffffll - 1)
#define RP_IDX_NONE 0x7fffffffffffffffll

__constant__ long long RP_GUMBEL[256] = {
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

// One part of rule_pick_top's result.
struct RpPartA {
    long long topq, minq, bs;
    long long topi, bi;
    int bad, any;
};
static_assert(sizeof(RpPartA) == RP_PART_A_BYTES, "RP_PART_A_BYTES is the part record's size");

// A row's state between the entries.
struct RpRow {
    unsigned int done_b, done_c, list_n, mode;  // reset by rule_pick_top
    u64 h0, h1;                                 // the first two entries' digest folds
    long long pick, top, topi;                  // decided pick (RP_DONE rows); the top's value and index
    u64 dz;                                     // d >= dz has weight 0
    u64 lo1, hi1, c1, m1, total;                // the boundary bins [lo1, hi1) of d; count and mass before them; total
    u64 pad[3];
};
static_assert(sizeof(RpRow) == RP_ROW_BYTES, "RP_ROW_BYTES is the row record's size");

// The scratch regions (see the file comment): row records, then rule_pick_top's parts, rule_pick_select's parts,
// the histograms (masses, then counts) and the lists.
struct RpScratch {
    RpRow* row;
    RpPartA* pa;
    longlong2* pc;
    u64* hm;
    unsigned* hc;
    unsigned* list;
};

__device__ __forceinline__ RpScratch rp_scratch(unsigned char* b, i64 rows, i64 parts) {
    RpScratch s;
    s.row = reinterpret_cast<RpRow*>(b);
    b += rows * RP_ROW_BYTES;
    s.pa = reinterpret_cast<RpPartA*>(b);
    b += rows * parts * RP_PART_A_BYTES;
    s.pc = reinterpret_cast<longlong2*>(b);
    b += rows * parts * RP_PART_C_BYTES;
    s.hm = reinterpret_cast<u64*>(b);
    b += rows * RP_BINS * 8;
    s.hc = reinterpret_cast<unsigned*>(b);
    b += rows * RP_BINS * 4;
    s.list = reinterpret_cast<unsigned*>(b);
    return s;
}

__device__ __forceinline__ u64 rp_mix64(u64 z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

// The digest fold of a row's six sample words.
__device__ __forceinline__ u64 rp_fold(const u64* w) {
    u64 h = 0;
    for (int i = 0; i < 6; i++) h = rp_mix64(h ^ w[i] ^ (RP_GAMMA * (u64)(i + 1)));
    return h;
}

// The digest the last entry writes: its own fold finalized, complemented unless the first two entries folded the same.
__device__ __forceinline__ u64 rp_digest(const u64* w, u64 h0, u64 h1) {
    const u64 h = rp_fold(w);
    const u64 d = rp_mix64(h ^ RP_DIGEST_FINAL);
    return (h == h0 && h == h1) ? d : ~d;
}

// floor(n / t) for t > 0. Below 2^52 and 2^32 the double quotient is within one of the floor, and the remainder
// check corrects it; otherwise the exact integer division.
__device__ __forceinline__ long long rp_floor_div(long long n, long long t) {
    if (t < (1ll << 32) && n > -(1ll << 52) && n < (1ll << 52)) {
        long long x = (long long)floor((double)n / (double)t);
        const long long r = n - x * t;
        if (r < 0) x -= 1;
        else if (r >= t) x += 1;
        return x;
    }
    const long long q = n / t;
    return (n % t != 0 && n < 0) ? q - 1 : q;
}

// floor(n / t) for unsigned n and t > 0.
__device__ __forceinline__ u64 rp_udiv(u64 n, long long t) {
    if (n < (1ull << 52) && t < (1ll << 32)) return (u64)rp_floor_div((long long)n, t);
    return n / (u64)t;
}

// exp_neg of the file comment: e^(-x) in fixed point, the fourth-power Taylor value of the remainder halved q times.
__device__ __forceinline__ u64 rp_exp_neg(u64 x) {
    const u64 q = x / RP_LN2_FX, r = x % RP_LN2_FX;
    if (q >= 63) return 0;
    const u64 t2 = r * r / 131072ull;
    const u64 t3 = r * r * r / 25769803776ull;            // 6 * 2^32
    const u64 t4 = r * r * r * r / 6755399441055744ull;   // 24 * 2^48
    const u64 p = 65536ull + t2 + t4 - r - t3;
    return p >> q;
}

// A row's settings, from its sample words.
struct RpSet {
    u64 key;
    long long temp, topk, topp;
    u64 wmin;     // min-p as a weight floor: w * 1000 >= minp * 65536 iff w >= wmin (0: off)
    u64 dz;       // the smallest d of weight 0 for every larger d (RP_XZ in d units)
    const unsigned* mask;
    bool greedy, unfiltered, kon, pon;
};

__device__ __forceinline__ RpSet rp_settings(const u64* w, const unsigned* mask, i64 mask_stride) {
    RpSet s;
    s.key = w[0];
    s.temp = (long long)w[1];
    s.topk = (long long)w[2];
    s.topp = (long long)w[3];
    const long long minp = (long long)w[4];
    // A null mask buffer means no row is masked: neither the buffer nor word 5 selects anything (any word 5 is safe).
    s.mask = (w[5] == 0 || mask == nullptr) ? nullptr : mask + (i64)(w[5] - 1) * mask_stride;
    s.greedy = s.temp <= 0 || s.topk == 1;
    s.kon = s.topk > 0;
    s.pon = s.topp < RP_SCALE;
    s.unfiltered = !s.greedy && !s.kon && !s.pon && minp <= 0;
    s.wmin = minp <= 0 ? 0 : minp > RP_SCALE ? 65537ull : (u64)((minp * 65536 + RP_SCALE - 1) / RP_SCALE);
    if (s.temp > 0) {
        const unsigned __int128 z = ((unsigned __int128)RP_XZ * (u64)s.temp + (RP_SCALE - 1)) / RP_SCALE;
        s.dz = z > ((unsigned __int128)1 << 62) ? (1ull << 62) : (u64)z;
    } else {
        s.dz = 0;
    }
    return s;
}

__device__ __forceinline__ bool rp_ok(const unsigned* m, i64 j) {
    return m == nullptr || ((m[j >> 5] >> (j & 31)) & 1u);
}

// Row r's logits: fp32 (`f`), or bf16 (`b`, when non-null), whose value in fp32 is exact: its bits shifted up 16.
struct RpLg {
    const float* f;
    const unsigned short* b;
    __device__ __forceinline__ float operator[](i64 i) const {
        return b != nullptr ? __uint_as_float((unsigned)b[i] << 16) : f[i];
    }
};

__device__ __forceinline__ RpLg rp_lg(const float* logits, const unsigned short* logits_bf, i64 r, i64 vocab) {
    RpLg l;
    l.f = logits_bf != nullptr ? nullptr : logits + r * vocab;
    l.b = logits_bf != nullptr ? logits_bf + r * vocab : nullptr;
    return l;
}

__device__ __forceinline__ u64 rp_weight(u64 d, const RpSet& s) {
    return d >= s.dz ? 0 : rp_exp_neg(rp_udiv(d * 1000ull, s.temp));
}

__device__ __forceinline__ long long rp_score(long long q, i64 j, const RpSet& s) {
    return rp_floor_div(q * RP_SCALE, s.temp) + RP_GUMBEL[rp_mix64(s.key + (u64)(j + 1) * RP_GAMMA) >> 56];
}

// (v, i) ranks before (bv, bi): the shared merge rule (`coral_outranks`: larger value, then the smaller index). The
// planted control breaks ties by the larger index instead.
__device__ __forceinline__ bool rp_better(long long v, long long i, long long bv, long long bi) {
#ifdef RULE_PICK_MUT_TIES_LARGER_INDEX
    return v > bv || (v == bv && (bi == RP_IDX_NONE || (i != RP_IDX_NONE && i > bi)));
#else
    return coral_outranks(v, i, bv, bi);
#endif
}

// The block's best (value, index) into every thread's (v, i); `sv`, `si` hold RP_MAX_WAVES entries.
__device__ __forceinline__ void rp_block_best(long long& v, long long& i, long long* sv, long long* si) {
    for (int o = RP_HALF_WAVE; o > 0; o >>= 1) {
        const long long ov = rp_shfl_xor(v, o), oi = rp_shfl_xor(i, o);
        if (rp_better(ov, oi, v, i)) { v = ov; i = oi; }
    }
    const int w = threadIdx.x >> RP_WAVE_SHIFT, l = threadIdx.x & RP_LANE_MASK, nw = (int)(blockDim.x >> RP_WAVE_SHIFT);
    __syncthreads();
    if (l == 0) { sv[w] = v; si[w] = i; }
    __syncthreads();
    if (w == 0) {
        v = l < nw ? sv[l] : RP_NONE;
        i = l < nw ? si[l] : RP_IDX_NONE;
        for (int o = RP_HALF_WAVE; o > 0; o >>= 1) {
            const long long ov = rp_shfl_xor(v, o), oi = rp_shfl_xor(i, o);
            if (rp_better(ov, oi, v, i)) { v = ov; i = oi; }
        }
        if (l == 0) { sv[0] = v; si[0] = i; }
    }
    __syncthreads();
    v = sv[0];
    i = si[0];
    __syncthreads();
}

__device__ __forceinline__ long long rp_block_min(long long v, long long* sv) {
    for (int o = RP_HALF_WAVE; o > 0; o >>= 1) v = min(v, rp_shfl_xor(v, o));
    const int w = threadIdx.x >> RP_WAVE_SHIFT, l = threadIdx.x & RP_LANE_MASK, nw = (int)(blockDim.x >> RP_WAVE_SHIFT);
    __syncthreads();
    if (l == 0) sv[w] = v;
    __syncthreads();
    if (w == 0) {
        v = l < nw ? sv[l] : 0x7fffffffffffffffll;
        for (int o = RP_HALF_WAVE; o > 0; o >>= 1) v = min(v, rp_shfl_xor(v, o));
        if (l == 0) sv[0] = v;
    }
    __syncthreads();
    v = sv[0];
    __syncthreads();
    return v;
}

// The exclusive prefix sum of one value per thread, and the block total; `sh` holds RP_MAX_WAVES + 1 entries.
__device__ __forceinline__ u64 rp_scan(u64 v, u64* sh, u64& total) {
    const int w = threadIdx.x >> RP_WAVE_SHIFT, l = threadIdx.x & RP_LANE_MASK, nw = (int)(blockDim.x >> RP_WAVE_SHIFT);
    u64 x = v;
    for (int o = 1; o < RP_WAVE; o <<= 1) {
        const u64 y = rp_shfl_up(x, o);
        if (l >= o) x += y;
    }
    __syncthreads();
    if (l == RP_LANE_MASK) sh[w] = x;
    __syncthreads();
    if (threadIdx.x == 0) {
        u64 a = 0;
        for (int k = 0; k < nw; k++) { const u64 t = sh[k]; sh[k] = a; a += t; }
        sh[RP_MAX_WAVES] = a;
    }
    __syncthreads();
    const u64 ex = sh[w] + x - v;
    total = sh[RP_MAX_WAVES];
    __syncthreads();
    return ex;
}

// The number of bits of x (0 for 0).
__device__ __forceinline__ int rp_bits(u64 x) { return x == 0 ? 0 : 64 - __clzll((long long)x); }

// The bin shift that maps [0, width) onto at most RP_BINS bins.
__device__ __forceinline__ int rp_shift(u64 width) {
    const int b = rp_bits(width - 1) - 8;
    return b < 0 ? 0 : b;
}

// Row r's pick (see the file comment): the host word out (-1 on no pick) and the device word st[2r] (always inside the
// vocabulary: 0 on no pick). With no fed rows (plen null) out[r] = pick and st[2r] = the device word; with fed rows,
// out[r * max_ctx + pos] = pick and st[2r] is the prompt's next token while one is left, else the device word. Either
// way the position (pos, the low 32 bits of st[2r + 1]) advances by one and the high 32 bits are kept.
__device__ __forceinline__ void rp_write_pick(i64* st, i64 r, long long pick, const i64* ptok, const i64* plen,
                                              i64* out, i64 max_ctx) {
    const i64 pos = st[2 * r + 1] & 0xffffffffLL;
    const i64 dev = pick < 0 ? 0 : pick;
    if (plen) {
        out[r * max_ctx + pos] = pick;
        st[2 * r] = pos + 1 < plen[r] ? ptok[r * max_ctx + pos + 1] : dev;
    } else {
        out[r] = pick;
        st[2 * r] = dev;
    }
    st[2 * r + 1] = (st[2 * r + 1] & ~0xffffffffLL) | ((pos + 1) & 0xffffffffLL);
}

extern "C" __global__ void __launch_bounds__(256) rule_pick_top(TAG, const float* logits, i64 vocab, const u64* sw,
                                                                i64 sw_stride, const unsigned* mask, i64 mask_stride,
                                                                unsigned char* scratch, i64* st, u64* dig,
                                                                const unsigned short* logits_bf, const i64* ptok,
                                                                const i64* plen, i64* out, i64 max_ctx) {
    __shared__ long long sv[RP_MAX_WAVES], si[RP_MAX_WAVES];
    const i64 parts = gridDim.x, p = blockIdx.x, r = blockIdx.y;
    const RpScratch sc = rp_scratch(scratch, gridDim.y, parts);
    const u64* w = sw + r * sw_stride;
    const RpSet s = rp_settings(w, mask, mask_stride);
    RpRow* row = sc.row + r;
    if (p == 0) {
        if (threadIdx.x == 0) {
            row->done_b = 0;
            row->done_c = 0;
            row->list_n = 0;
            row->h0 = rp_fold(w);
        }
        for (int k = threadIdx.x; k < RP_BINS; k += blockDim.x) {
            sc.hm[r * RP_BINS + k] = 0;
            sc.hc[r * RP_BINS + k] = 0;
        }
    }
    const i64 c = (vocab + parts - 1) / parts, lo = p * c, hi = min(vocab, lo + c);
    const RpLg lg = rp_lg(logits, logits_bf, r, vocab);
    long long tq = RP_NONE, ti = RP_IDX_NONE, mq = 0x7fffffffffffffffll, bs = RP_NONE, bi = RP_IDX_NONE;
    bool bad = false, any = false;
    for (i64 i = lo + threadIdx.x; i < hi; i += blockDim.x) {
        const float x = lg[i];
        if (coral_is_bottom(x)) { bad = true; continue; }  // also NaN
        if (!rp_ok(s.mask, i)) continue;
        const long long q = coral_to_fixed_key(x);
        any = true;
        if (rp_better(q, i, tq, ti)) { tq = q; ti = i; }
        mq = min(mq, q);
        if (s.unfiltered) {
            const long long v = rp_score(q, i, s);
            if (rp_better(v, i, bs, bi)) { bs = v; bi = i; }
        }
    }
    bad = __syncthreads_or(bad);
    any = __syncthreads_or(any);
    rp_block_best(tq, ti, sv, si);
    // A block is one row, so these branches are uniform: only a filtered row reads the smallest value (its histogram
    // range) and only a temperature-only row the best score; a greedy row needs neither.
    if (!s.greedy && !s.unfiltered) mq = rp_block_min(mq, sv);
    if (s.unfiltered) rp_block_best(bs, bi, sv, si);
    if (threadIdx.x == 0) {
        RpPartA a;
        a.topq = tq;
        a.topi = ti;
        a.minq = mq;
        a.bs = bs;
        a.bi = bi;
        a.bad = bad;
        a.any = any;
        sc.pa[r * parts + p] = a;
    }
}

extern "C" __global__ void __launch_bounds__(256) rule_pick_mass(TAG, const float* logits, i64 vocab, const u64* sw,
                                                                 i64 sw_stride, const unsigned* mask, i64 mask_stride,
                                                                 unsigned char* scratch, i64* st, u64* dig,
                                                                 const unsigned short* logits_bf, const i64* ptok,
                                                                 const i64* plen, i64* out, i64 max_ctx) {
    __shared__ long long sv[RP_MAX_WAVES], si[RP_MAX_WAVES];
    __shared__ u64 sh[RP_MAX_WAVES + 1];
    __shared__ unsigned hc[RP_BINS];
    __shared__ u64 hm[RP_BINS];
    __shared__ int s_last, s_bin, s_kb;
    __shared__ u64 s_klo;
    const i64 parts = gridDim.x, p = blockIdx.x, r = blockIdx.y;
    const RpScratch sc = rp_scratch(scratch, gridDim.y, parts);
    const u64* w = sw + r * sw_stride;
    const RpSet s = rp_settings(w, mask, mask_stride);
    RpRow* row = sc.row + r;
    if (p == 0 && threadIdx.x == 0) row->h1 = rp_fold(w);
    const bool filtered = !s.greedy && !s.unfiltered;
    if (!filtered && p != 0) return;  // greedy and temperature-only rows: block 0 decides
    // Combine rule_pick_top's parts.
    long long tq = RP_NONE, ti = RP_IDX_NONE, mq = 0x7fffffffffffffffll, bs = RP_NONE, bi = RP_IDX_NONE;
    bool bad = false, any = false;
    for (i64 k = threadIdx.x; k < parts; k += blockDim.x) {
        const RpPartA a = sc.pa[r * parts + k];
        if (rp_better(a.topq, a.topi, tq, ti)) { tq = a.topq; ti = a.topi; }
        mq = min(mq, a.minq);
        if (rp_better(a.bs, a.bi, bs, bi)) { bs = a.bs; bi = a.bi; }
        bad = bad || a.bad;
        any = any || a.any;
    }
    bad = __syncthreads_or(bad);
    any = __syncthreads_or(any);
    rp_block_best(tq, ti, sv, si);
    // A block is one row, so these branches are uniform: only a filtered row reads the smallest value (its histogram
    // range) and only a temperature-only row the best score; a greedy row needs neither.
    if (!s.greedy && !s.unfiltered) mq = rp_block_min(mq, sv);
    if (s.unfiltered) rp_block_best(bs, bi, sv, si);
    long long pick = -1;
    bool done = true;
    if (bad || !any) pick = -1;
    else if (s.greedy) pick = ti;
    else if (s.unfiltered) pick = bi;
    else if (s.pon && s.topp <= 0) pick = ti;  // no mass is below a top-p share of 0: only the top
    else done = false;
    if (done) {
        if (p == 0 && threadIdx.x == 0) {
            row->mode = RP_DONE;
            row->pick = pick;
        }
        return;
    }
    const bool hist = s.kon || s.pon;
    if (p == 0 && threadIdx.x == 0) {
        row->mode = RP_FILTER;
        row->top = tq;
        row->topi = ti;
        row->dz = s.dz;
        if (!hist) {  // min-p only: every allowed token passes the prefix test
            row->lo1 = ~0ull;
            row->hi1 = ~0ull;
        }
    }
    if (!hist) return;
    // Bins over d in [0, range): with top-p on, a token of d >= dz has the whole total ranked above it, so it fails.
    const u64 maxd = (u64)(tq - mq);
    const u64 range = s.pon ? min(maxd + 1, s.dz) : maxd + 1;
    const int shift = rp_shift(range);
    for (int k = threadIdx.x; k < RP_BINS; k += blockDim.x) { hc[k] = 0; hm[k] = 0; }
    __syncthreads();
    const i64 c = (vocab + parts - 1) / parts, lo = p * c, hi = min(vocab, lo + c);
    const RpLg lg = rp_lg(logits, logits_bf, r, vocab);
    for (i64 i = lo + threadIdx.x; i < hi; i += blockDim.x) {
        if (!rp_ok(s.mask, i)) continue;
        const u64 d = (u64)(tq - coral_to_fixed_key(lg[i]));
        if (d >= range) continue;
        const int b = (int)(d >> shift);
        atomicAdd(&hc[b], 1u);
        if (s.pon && d < s.dz) {  // the min-p passers' weight (the top's always), which top-p measures
            const u64 wt = rp_weight(d, s);
#ifdef RULE_PICK_MUT_TOPP_FULL_MASS
            if (wt) atomicAdd(&hm[b], (unsigned long long)wt);
#else
            if (wt && (wt >= s.wmin || i == ti)) atomicAdd(&hm[b], (unsigned long long)wt);
#endif
        }
    }
    __syncthreads();
    for (int k = threadIdx.x; k < RP_BINS; k += blockDim.x) {
        if (hc[k]) atomicAdd(&sc.hc[r * RP_BINS + k], hc[k]);
        if (hm[k]) atomicAdd((unsigned long long*)&sc.hm[r * RP_BINS + k], (unsigned long long)hm[k]);
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) s_last = atomicAdd(&row->done_b, 1u) == (unsigned)(parts - 1);
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    // The last block. kb: the last nonempty bin whose first token's rank is below top-k (with top-k off, the last
    // nonempty bin); every survivor is in kb or before it. The kept total KT is the survivors' weight: the min-p
    // passers' total with top-k off, else at least the mass before kb (klo). pb: the last nonempty bin up to kb whose
    // first token passes top-p for a share of klo, so for the exact KT too: every survivor before pb is a candidate.
    // The list is [pb, kb] (with top-k off, [pb, pb]: KT is exact and the tokens after pb fail).
    const int t = threadIdx.x;  // blockDim.x == RP_BINS
    const u64 cnt = rp_ldcg(&sc.hc[r * RP_BINS + t]);
    const u64 ms = rp_ldcg(&sc.hm[r * RP_BINS + t]);
    u64 total_c, total;
    const u64 ec = rp_scan(cnt, sh, total_c);
    const u64 em = rp_scan(ms, sh, total);
    if (t == 0) { s_bin = -1; s_kb = -1; s_klo = total; }
    __syncthreads();
    if (cnt > 0 && !(s.kon && (long long)ec >= s.topk)) atomicMax(&s_kb, t);
    __syncthreads();
    const int kb = s_kb;
    // The kept total is at least the mass before kb and at least the top's own weight (2^16): with kb the first bin the
    // mass before it is 0, which would fail every bin's test.
    if (s.kon && t == kb) s_klo = em > 65536ull ? em : 65536ull;
    __syncthreads();
    const u64 thr = s.pon ? (u64)s.topp * s_klo : 0;
    if (cnt > 0 && t <= kb && !(s.pon && em * 1000ull >= thr)) atomicMax(&s_bin, t);
    __syncthreads();
    if (t == s_bin) {
        const int ub = s.kon ? kb : t;
        row->lo1 = (u64)t << shift;
        row->hi1 = min(range, (u64)(ub + 1) << shift);
        row->c1 = ec;
        row->m1 = em;
        row->total = total;
    }
    if (t == 0 && s_bin < 0) {  // unreachable: the top's bin passes; refuse rather than guess
        row->mode = RP_DONE;
        row->pick = -1;
    }
}

// One entry of the boundary bin's list: its d, index and weight.
__device__ __forceinline__ void rp_entry(i64 k, bool cached, const u64* cd, const unsigned* ci, const unsigned* cw,
                                         const unsigned* list, const RpLg& lg, long long top, const RpSet& s,
                                         bool need_w, u64& d, i64& i, u64& wt) {
    if (cached) {
        d = cd[k];
        i = ci[k];
        wt = cw[k];
    } else {
        i = rp_ldcg(&list[k]);
        d = (u64)(top - coral_to_fixed_key(lg[i]));
        wt = need_w ? rp_weight(d, s) : 0;
    }
}

// The list's boundary value of d among the entries `keep` admits, by radix inside [lo, hi): the last nonempty sub-bin
// whose first kept entry passes (`fails(count, mass)` is false for the kept entries ranked above it, counting c0, m0
// before lo), until one value is left. Writes vb and the count and mass of kept entries before it; false when no
// sub-bin passes (unreachable when the range's first kept value passes: the caller refuses). Every thread calls it.
template <class E, class K, class F>
__device__ bool rp_cut_d(i64 n, E ent, K keep, F fails, u64 lo, u64 hi, u64 c0, u64 m0, unsigned* hc, u64* hm,
                         u64* sh, u64& s_lo, u64& s_hi, u64& s_c, u64& s_m, int& s_bin, u64& vb, u64& cb, u64& mb) {
    const int t = threadIdx.x;
    if (t == 0) { s_lo = lo; s_hi = hi; s_c = c0; s_m = m0; }
    __syncthreads();
    while (s_hi - s_lo > 1) {
        const u64 blo = s_lo, bhi = s_hi, bc = s_c, bm = s_m;
        const int shift = rp_shift(bhi - blo);
        for (int k = t; k < RP_BINS; k += blockDim.x) { hc[k] = 0; hm[k] = 0; }
        __syncthreads();
        for (i64 k = t; k < n; k += blockDim.x) {
            u64 d, wt;
            i64 i;
            ent(k, d, i, wt);
            if (d < blo || d >= bhi || !keep(d, i, wt)) continue;
            const int b = (int)((d - blo) >> shift);
            atomicAdd(&hc[b], 1u);
            if (wt) atomicAdd((unsigned long long*)&hm[b], (unsigned long long)wt);
        }
        __syncthreads();
        const u64 cnt = hc[t], ms = hm[t];
        u64 tc, tm;
        const u64 ec = rp_scan(cnt, sh, tc), em = rp_scan(ms, sh, tm);
        if (t == 0) s_bin = -1;
        __syncthreads();
        if (cnt > 0 && !fails(bc + ec, bm + em)) atomicMax(&s_bin, t);
        __syncthreads();
        if (s_bin < 0) return false;
        if (t == s_bin) {
            s_lo = blo + ((u64)t << shift);
            s_hi = min(bhi, blo + ((u64)(t + 1) << shift));
            s_c = bc + ec;
            s_m = bm + em;
        }
        __syncthreads();
    }
    vb = s_lo;
    cb = s_c;
    mb = s_m;
    __syncthreads();
    return true;
}

// The number of kept list entries of d == vb. Every thread calls it.
template <class E, class K>
__device__ u64 rp_group(i64 n, E ent, K keep, u64 vb, u64* sh) {
    u64 g = 0;
    for (i64 k = threadIdx.x; k < n; k += blockDim.x) {
        u64 d, wt;
        i64 i;
        ent(k, d, i, wt);
        g += d == vb && keep(d, i, wt);
    }
    u64 gt;
    rp_scan(g, sh, gt);
    return gt;
}

// The index bound of the first ts kept entries of d == vb (g of them): RP_IDX_NONE when ts >= g, else the index of
// the kept member with exactly ts kept members before it (radix over the index). Every thread calls it.
template <class E, class K>
__device__ long long rp_quota(i64 n, i64 vocab, E ent, K keep, u64 vb, u64 ts, u64 g, unsigned* hc, u64* sh, u64& s_lo,
                              u64& s_hi, u64& s_c) {
    if (ts >= g) return RP_IDX_NONE;
    if (ts == 0) return 0;
    const int t = threadIdx.x;
    if (t == 0) { s_lo = 0; s_hi = (u64)vocab; s_c = ts; }
    __syncthreads();
    while (s_hi - s_lo > 1) {
        const u64 blo = s_lo, bhi = s_hi, need = s_c;
        const int shift = rp_shift(bhi - blo);
        for (int k = t; k < RP_BINS; k += blockDim.x) hc[k] = 0;
        __syncthreads();
        for (i64 k = t; k < n; k += blockDim.x) {
            u64 d, wt;
            i64 i;
            ent(k, d, i, wt);
            if (d != vb || (u64)i < blo || (u64)i >= bhi || !keep(d, i, wt)) continue;
            atomicAdd(&hc[((u64)i - blo) >> shift], 1u);
        }
        __syncthreads();
        const u64 cnt = hc[t];
        u64 tc;
        const u64 ec = rp_scan(cnt, sh, tc);
        if (ec <= need && need < ec + cnt) {
            s_lo = blo + ((u64)t << shift);
            s_hi = min(bhi, blo + ((u64)(t + 1) << shift));
            s_c = need - ec;
        }
        __syncthreads();
    }
    const long long r = (long long)s_lo;
    __syncthreads();
    return r;
}

extern "C" __global__ void __launch_bounds__(256) rule_pick_select(TAG, const float* logits, i64 vocab,
                                                                   const u64* sw, i64 sw_stride, const unsigned* mask,
                                                                   i64 mask_stride, unsigned char* scratch, i64* st,
                                                                   u64* dig, const unsigned short* logits_bf,
                                                                   const i64* ptok, const i64* plen, i64* out,
                                                                   i64 max_ctx) {
    __shared__ long long sv[RP_MAX_WAVES], si[RP_MAX_WAVES];
    __shared__ u64 sh[RP_MAX_WAVES + 1];
    __shared__ unsigned hc[RP_BINS];
    __shared__ u64 hm[RP_BINS];
    __shared__ u64 cd[RP_LCAP];
    __shared__ unsigned ci[RP_LCAP], cw[RP_LCAP];
    __shared__ int s_last, s_bin;
    __shared__ u64 s_lo, s_hi, s_c, s_m;
    if (!out) rp_trap();  // the host word is required: a binding without it could not tell a no pick from token 0
    const i64 parts = gridDim.x, p = blockIdx.x, r = blockIdx.y;
    const RpScratch sc = rp_scratch(scratch, gridDim.y, parts);
    const u64* w = sw + r * sw_stride;
    const RpSet s = rp_settings(w, mask, mask_stride);
    RpRow* row = sc.row + r;
    if (row->mode == RP_DONE) {
        if (p == 0 && threadIdx.x == 0) {
            rp_write_pick(st, r, row->pick, ptok, plen, out, max_ctx);
            dig[r] = rp_digest(w, row->h0, row->h1);
        }
        return;
    }
    const long long top = row->top, topi = row->topi;
    const u64 lo1 = row->lo1, hi1 = row->hi1;
    const RpLg lg = rp_lg(logits, logits_bf, r, vocab);
    unsigned* list = sc.list + r * vocab;
    const i64 c = (vocab + parts - 1) / parts, lo = p * c, hi = min(vocab, lo + c);
    const int lane = threadIdx.x & RP_LANE_MASK;
    long long bs = RP_NONE, bi = RP_IDX_NONE;
    // Every thread runs the same trip count, so the wave vote below sees all RP_WAVE lanes.
    for (i64 b0 = lo; b0 < hi; b0 += blockDim.x) {
        const i64 i = b0 + threadIdx.x;
        bool listed = false;
        if (i < hi && rp_ok(s.mask, i)) {
            const long long q = coral_to_fixed_key(lg[i]);
            const u64 d = (u64)(top - q);
            bool cand = i == topi;
            if (!cand && d < lo1) cand = s.wmin == 0 || (d < s.dz && rp_weight(d, s) >= s.wmin);
            if (cand) {
                const long long v = rp_score(q, i, s);
                if (rp_better(v, i, bs, bi)) { bs = v; bi = i; }
            }
            listed = d >= lo1 && d < hi1;
        }
        const RP_VOTE_T vote = rp_ballot(listed);
        if (vote) {
            unsigned base = 0;
            if (lane == 0) base = atomicAdd(&row->list_n, (unsigned)rp_vote_count(vote));
            base = rp_shfl(base, 0);
            if (listed) list[base + rp_lane_prefix(vote, lane)] = (unsigned)i;
        }
    }
    rp_block_best(bs, bi, sv, si);
    if (threadIdx.x == 0) sc.pc[r * parts + p] = make_longlong2(bs, bi);
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) s_last = atomicAdd(&row->done_c, 1u) == (unsigned)(parts - 1);
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    // The last block: the exact boundary inside the list, the list's candidates, every part's best.
    const int t = threadIdx.x;
    const i64 n = (i64)atomicAdd(&row->list_n, 0u);
    const bool need_w = s.pon || s.wmin > 0;
    const bool cached = n <= RP_LCAP;
    if (cached) {
        for (i64 k = t; k < n; k += blockDim.x) {
            const unsigned i = rp_ldcg(&list[k]);
            const u64 d = (u64)(top - coral_to_fixed_key(lg[i]));
            cd[k] = d;
            ci[k] = i;
            cw[k] = need_w ? (unsigned)rp_weight(d, s) : 0u;
        }
    }
    __syncthreads();
    const auto ent = [&](i64 k, u64& d, i64& i, u64& wt) {
        rp_entry(k, cached, cd, ci, cw, list, lg, top, s, need_w, d, i, wt);
    };
    bool fail = false;
    // Top-k: tokens of d < vk rank below it, and of d == vk when their index is below ik (rank among allowed tokens).
    u64 vk = ~0ull;
    long long ik = RP_IDX_NONE;
    if (s.kon && n > 0) {
        const auto all = [&](u64, i64, u64) { return true; };
        const auto rank = [&](u64 c, u64) { return (long long)c >= s.topk; };
        u64 cb, mb;
        fail = !rp_cut_d(n, ent, all, rank, lo1, hi1, row->c1, 0, hc, hm, sh, s_lo, s_hi, s_c, s_m, s_bin, vk, cb, mb);
        if (!fail) {
            const u64 g = rp_group(n, ent, all, vk, sh);
            ik = rp_quota(n, vocab, ent, all, vk, min(g, (u64)s.topk - cb), g, hc, sh, s_lo, s_hi, s_c);
        }
    }
    // A survivor: the top, or a min-p passer whose rank is below top-k.
    const auto surv = [&](u64 d, i64 i, u64 wt) {
        return i == topi || ((s.wmin == 0 || wt >= s.wmin) && (d < vk || (d == vk && i < ik)));
    };
    // Top-p over the survivors: tokens of d < vb pass, and of d == vb when their index is below ip.
    u64 vb = ~0ull;
    long long ip = RP_IDX_NONE;
    if (s.pon && n > 0 && !fail) {
        // The kept total: the survivors' weight before the list (m1) and in it.
        u64 kt = row->total;
#ifndef RULE_PICK_MUT_TOPP_FULL_MASS
        if (s.kon) {
            u64 x = 0;
            for (i64 k = t; k < n; k += blockDim.x) {
                u64 d, wt;
                i64 i;
                ent(k, d, i, wt);
                if (surv(d, i, wt)) x += wt;
            }
            u64 xt;
            rp_scan(x, sh, xt);
            kt = row->m1 + xt;
        }
#endif
        const u64 thr = (u64)s.topp * kt;
        u64 ns = 0;
        for (i64 k = t; k < n; k += blockDim.x) {
            u64 d, wt;
            i64 i;
            ent(k, d, i, wt);
            ns += surv(d, i, wt);
        }
        u64 nst;
        rp_scan(ns, sh, nst);
        if (nst > 0) {  // else every survivor is before the list, and passes
            const auto mass = [&](u64, u64 m) { return m * 1000ull >= thr; };
            u64 cb, mb;
            fail = !rp_cut_d(n, ent, surv, mass, lo1, hi1, row->c1, row->m1, hc, hm, sh, s_lo, s_hi, s_c, s_m, s_bin,
                             vb, cb, mb);
            if (!fail) {
                // The survivors of d == vb weigh wv each; the first ts pass (mass before them below the share).
                const u64 g = rp_group(n, ent, surv, vb, sh);
                u64 ts = g;
                const u64 wv = rp_weight(vb, s);
                if (wv > 0) {
                    const u64 need = thr - 1000ull * mb, step = 1000ull * wv;
                    ts = min(ts, (need + step - 1) / step);
                }
                ip = rp_quota(n, vocab, ent, surv, vb, ts, g, hc, sh, s_lo, s_hi, s_c);
            }
        }
    }
    // The list's candidates.
    for (i64 k = t; k < n && !fail; k += blockDim.x) {
        u64 d, wt;
        i64 i;
        ent(k, d, i, wt);
#ifdef RULE_PICK_MUT_DROP_BOUNDARY_BIN
        const bool pass = false;
        (void)ip;
#else
        const bool pass = surv(d, i, wt) && (d < vb || (d == vb && i < ip));
#endif
        if (i == topi || pass) {
            const long long v = rp_score(top - (long long)d, i, s);
            if (rp_better(v, i, bs, bi)) { bs = v; bi = i; }
        }
    }
    for (i64 k = t; k < parts; k += blockDim.x) {
        const longlong2 e = rp_ldcg(&sc.pc[r * parts + k]);
        if (rp_better(e.x, e.y, bs, bi)) { bs = e.x; bi = e.y; }
    }
    rp_block_best(bs, bi, sv, si);
    if (t == 0) {
        const long long pick = (fail || bi == RP_IDX_NONE) ? -1 : bi;
        rp_write_pick(st, r, pick, ptok, plen, out, max_ctx);
        dig[r] = rp_digest(w, row->h0, row->h1);
    }
}
