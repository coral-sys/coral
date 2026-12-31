// The greedy pick, the parts every device greedy kernel shares: the key a logit is compared by, the
// test for a logit with no key, and the merge of two partial results. One copy for every kernel source (CUDA .cu, and
// HIP .hip through the same relative include): plain __device__ functions, no warp intrinsics (a kernel reduces across
// its warp or wavefront with its own vendor's shuffle, merging with coral_merge).
//
// The rule (greedy, with every token allowed) ranks a row's
// tokens by their logits in fixed point:
//   key_j = round(logit_j * 65536), half away from zero; exact in double, since |logit_j| < 2^37 gives |key_j| < 2^53;
// and picks the lowest index with the largest key. Two logits closer than one fixed-point step have one key and tie;
// the lower index wins. A logit with no key (NaN, +-inf, magnitude >= 2^37: coral_is_bottom) is an
// error value, and a row holding one has no pick: the kernel writes -1 (coral_pick_of), which is no token:
// the host has to refuse it.
//
// A partial result is (key, index), two 64-bit integers (a `longlong2` in scratch: 16 bytes). Its states:
//   (CORAL_KEY_NONE, CORAL_IDX_NONE)  no entry yet (an empty range);
//   (key, j)                          the largest key so far and its lowest index;
//   (CORAL_KEY_BAD, -1)               an entry with no key was seen: it outranks every other partial under
//                                     coral_merge (no key is larger, and no index is below -1), so it absorbs.
// A real key lies in (-2^53, 2^53), so it never equals either sentinel key.
#ifndef CORAL_GREEDY_CUH
#define CORAL_GREEDY_CUH

// 2^37: exactly representable in f32.
#define CORAL_LOGIT_LIMIT 137438953472.0f
#define CORAL_KEY_NONE (-0x7fffffffffffffffll - 1)
#define CORAL_KEY_BAD 0x7fffffffffffffffll
#define CORAL_IDX_NONE 0x7fffffffffffffffll

// The logit has no fixed point: NaN (every compare is false), +-inf, or magnitude 2^37 or more.
__device__ __forceinline__ bool coral_is_bottom(float x) { return !(fabsf(x) < CORAL_LOGIT_LIMIT); }

// The fixed point of a logit that is not bottom: round(x * 65536), half away from zero (llround), computed exactly in
// double.
__device__ __forceinline__ long long coral_to_fixed_key(float x) { return llround((double)x * 65536.0); }

// Partial (k, i) ranks above (bk, bi): a larger key, or an equal key and a lower index.
__device__ __forceinline__ bool coral_outranks(long long k, long long i, long long bk, long long bi) {
    return k > bk || (k == bk && i < bi);
}

// Merge partial (k, i) into (bk, bi). Commutative and associative, so any reduction order gives the same result.
__device__ __forceinline__ void coral_merge(long long& bk, long long& bi, long long k, long long i) {
    if (coral_outranks(k, i, bk, bi)) { bk = k; bi = i; }
}

// Fold logit x at index j into (bk, bi).
__device__ __forceinline__ void coral_take(long long& bk, long long& bi, float x, long long j) {
    if (coral_is_bottom(x)) coral_merge(bk, bi, CORAL_KEY_BAD, -1);
    else coral_merge(bk, bi, coral_to_fixed_key(x), j);
}

// The pick a lane's final partial gives: its index, or -1 when the row held a bottom entry or no entry.
__device__ __forceinline__ long long coral_pick_of(long long bk, long long bi) {
    return (bk == CORAL_KEY_BAD || bk == CORAL_KEY_NONE) ? -1 : bi;
}

#endif  // CORAL_GREEDY_CUH
