// The device sampler: the sampling op (`coral_op_dense::sample`) over bf16 logits rows, one workgroup of
// SAMPLE_THREADS threads per row, every value in f32 (no fixed-point logits, no lookup tables). This project's own
// kernel, vendor-neutral: it uses only barriers, warp shuffles and shared memory, and the including file defines the
// runtime (sample.hip on gfx90a, sample.cu on sm_90). `coral-oracle` judges this kernel's token by the op's relation
// (`oracle::sample`: the tokens that the settings allow), never bit for bit, and does not check the random draw.
//
// Per row, with the row's settings words w[0..7] (temperature, top-k, top-p and min-p as f32
// bits and i32, the stream's low and high halves, the seeded flag) and its absolute position pos:
// - A non-finite logit anywhere: -2. A setting whose f32 bits are infinite or NaN reads as 0.
// - Greedy (temperature at most 0, or top-k 1): the first index of the row's largest logit, compared exactly.
// - Otherwise the exponential race over the candidates: with z_j = (l_j - max l) / T and weights w_j = e^z_j, min-p
//   keeps w_j >= min_p, top-k keeps the first top_k of those in rank order (logit descending, ties by the lower
//   index), top-p keeps the survivors whose mass ranked above them is below top_p of the survivors' total. Token j
//   draws word j mod 4 of the Philox4x32-10 block at counter (j / 4, pos low, pos high, seeded) under key (stream low,
//   stream high), V = (word + 1/2) 2^-32 and E = -ln(1 - V) (log1p for V < 1/2, the log of 1 - V's own digits
//   above), and the token is the first candidate with the largest z_j - ln E_j. No candidate: -1.
//
// How the candidates are found: they are a prefix of the rank order, cut at (theta, iota): every token whose
// order-preserving 16-bit key is above theta, and those at theta with index at most iota. Min-p's cut is a key
// threshold (a binary search over the weight of a key, one thread). Top-k's and top-p's cuts are each found by a
// search over the key range (16 sub-ranges a pass: counts, or masses as fixed-point integers at 2^-40, so every sum is
// exact and the result does not depend on the order threads add), then the tie group at the cut is split by index
// (each thread's contiguous chunk counted, a block scan). The race reads the row once more, one Philox block per four
// candidates. Every reduction is integer or in a fixed order, so the kernel is deterministic.
//
// Planted controls (receipt controls, never deployed): SAMPLE_MUT_TEMPERATURE_IGNORED (T = 1 for every sampled
// row), SAMPLE_MUT_TIES_LARGER_INDEX (ties by the larger index, in the greedy pick, the rank order and the race),
// SAMPLE_MUT_TOP_P_DROPPED, SAMPLE_MUT_WRONG_KEY (the key's halves swapped), SAMPLE_MUT_LOG_NOT_LOG1P (E = -ln(1 - V)
// taken as logf of the rounded 1 - V, which is 1 for V below 2^-25).
#include <stdint.h>

#ifndef SAMPLE_THREADS
#define SAMPLE_THREADS 1024
#endif
#ifndef SAMPLE_WARP
#error "the including file defines SAMPLE_WARP and SAMPLE_SHFL_DOWN / SAMPLE_SHFL_UP for its runtime"
#endif
#define SAMPLE_WAVES (SAMPLE_THREADS / SAMPLE_WARP)
// A search pass splits its key range in SAMPLE_BOUNDS + 1 parts.
#define SAMPLE_BOUNDS 15
// One past the largest 16-bit key.
#define SAMPLE_KEY_END 0x10000u
// A weight's fixed-point unit: 2^-40.
#define SAMPLE_FIX 1099511627776.0f
// 2^-32.
#define SAMPLE_INV32 2.3283064365386963e-10f

#ifdef SAMPLE_MUT_TIES_LARGER_INDEX
#define SAMPLE_TIE_LOW 0
#else
#define SAMPLE_TIE_LOW 1
#endif

// The row's settings, decoded once.
struct SampleSet {
  float t;        // the temperature (0 for a non-finite one)
  int top_k;      // top-k (at most 0: off)
  float top_p;    // top-p (1 or more: off)
  float min_p;    // min-p (at most 0: off)
  uint32_t k0;    // the key's low half
  uint32_t k1;    // the key's high half
  uint32_t c1;    // counter word 1: pos mod 2^32
  uint32_t c2;    // counter word 2: pos / 2^32
  uint32_t c3;    // counter word 3: the seeded flag
};

// The workgroup's shared state.
struct SampleShared {
  unsigned long long part[SAMPLE_WAVES][SAMPLE_BOUNDS];
  unsigned long long meas[SAMPLE_BOUNDS];
  float best_v[SAMPLE_WAVES];
  long long best_j[SAMPLE_WAVES];
  uint32_t scan[SAMPLE_WAVES];
  long long found;
  uint32_t lambda;
};

__device__ __forceinline__ float sample_bits_f32(uint32_t b) {
  union {
    uint32_t u;
    float f;
  } x;
  x.u = b;
  return x.f;
}

// A setting's f32 value, 0 for infinity or NaN.
__device__ __forceinline__ float sample_setting(uint32_t b) {
  float x = sample_bits_f32(b);
  return isfinite(x) ? x : 0.0f;
}

// A bf16 value.
__device__ __forceinline__ float sample_bf16(uint16_t b) { return sample_bits_f32((uint32_t)b << 16); }

// Whether bf16 bits are infinite or NaN.
__device__ __forceinline__ bool sample_nonfinite(uint16_t b) { return (b & 0x7F80u) == 0x7F80u; }

// The order-preserving key of finite bf16 bits (-0 keyed as +0: the two are one value).
__device__ __forceinline__ uint32_t sample_key(uint16_t b) {
  uint32_t x = b == 0x8000u ? 0u : (uint32_t)b;
  return (x & 0x8000u) ? (~x & 0xFFFFu) : (x | 0x8000u);
}

// The value of a key.
__device__ __forceinline__ float sample_key_val(uint32_t k) {
  uint32_t b = (k & 0x8000u) ? (k & 0x7FFFu) : (~k & 0xFFFFu);
  return sample_bf16((uint16_t)b);
}

// A key's weight e^((l - lmax) / T).
__device__ __forceinline__ float sample_weight(uint32_t k, float lmax, float t) {
  return expf((sample_key_val(k) - lmax) / t);
}

// A key's weight as a fixed-point integer at 2^-40 (weights are at most 1).
__device__ __forceinline__ unsigned long long sample_weight_fix(uint32_t k, float lmax, float t) {
  return (unsigned long long)(sample_weight(k, lmax, t) * SAMPLE_FIX);
}

// Philox4x32-10 of counter c under key (k0, k1), in place.
__device__ __forceinline__ void sample_philox(uint32_t c[4], uint32_t k0, uint32_t k1) {
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    const uint64_t p0 = (uint64_t)0xD2511F53u * c[0];
    const uint64_t p1 = (uint64_t)0xCD9E8D57u * c[2];
    const uint32_t n0 = (uint32_t)(p1 >> 32) ^ c[1] ^ k0;
    const uint32_t n2 = (uint32_t)(p0 >> 32) ^ c[3] ^ k1;
    c[0] = n0;
    c[1] = (uint32_t)p1;
    c[2] = n2;
    c[3] = (uint32_t)p0;
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
}

// -ln E of random word w: E = -ln(1 - V), V = (w + 1/2) 2^-32.
__device__ __forceinline__ float sample_neg_log_e(uint32_t w) {
#ifdef SAMPLE_MUT_LOG_NOT_LOG1P
  const float e = -logf(1.0f - ((float)w + 0.5f) * SAMPLE_INV32);
#else
  // Below 1/2, log1p keeps a tiny V's digits; above, 1 - V = (~w + 1/2) 2^-32 is formed exactly and its log taken.
  const float e = w < 0x80000000u ? -log1pf(-(((float)w + 0.5f) * SAMPLE_INV32))
                                  : -logf(((float)(~w) + 0.5f) * SAMPLE_INV32);
#endif
  return -logf(e);
}

// (v, j) is better than (bv, bj): a larger value, or an equal one and the lower index (an index below 0 is none).
__device__ __forceinline__ bool sample_better(float v, long long j, float bv, long long bj) {
  if (j < 0) return false;
  if (bj < 0) return true;
#if SAMPLE_TIE_LOW
  return v > bv || (v == bv && j < bj);
#else
  return v > bv || (v == bv && j > bj);
#endif
}

// The workgroup's best (v, j) into every thread's (v, j).
__device__ void sample_reduce_best(float& v, long long& j, SampleShared& sh) {
  for (int d = SAMPLE_WARP / 2; d > 0; d >>= 1) {
    const float ov = SAMPLE_SHFL_DOWN(v, d);
    const long long oj = SAMPLE_SHFL_DOWN(j, d);
    if (sample_better(ov, oj, v, j)) {
      v = ov;
      j = oj;
    }
  }
  const int wave = threadIdx.x / SAMPLE_WARP;
  if (threadIdx.x % SAMPLE_WARP == 0) {
    sh.best_v[wave] = v;
    sh.best_j[wave] = j;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float bv = sh.best_v[0];
    long long bj = sh.best_j[0];
    for (int w = 1; w < SAMPLE_WAVES; ++w) {
      if (sample_better(sh.best_v[w], sh.best_j[w], bv, bj)) {
        bv = sh.best_v[w];
        bj = sh.best_j[w];
      }
    }
    sh.best_v[0] = bv;
    sh.best_j[0] = bj;
  }
  __syncthreads();
  v = sh.best_v[0];
  j = sh.best_j[0];
  __syncthreads();
}

// The workgroup's sums of acc[0..N) into sh.meas[0..N) (integers, so in any order the same).
template <int N>
__device__ void sample_reduce_sums(unsigned long long (&acc)[N], SampleShared& sh) {
#pragma unroll
  for (int i = 0; i < N; ++i) {
    for (int d = SAMPLE_WARP / 2; d > 0; d >>= 1) acc[i] += SAMPLE_SHFL_DOWN(acc[i], d);
  }
  const int wave = threadIdx.x / SAMPLE_WARP;
  if (threadIdx.x % SAMPLE_WARP == 0) {
#pragma unroll
    for (int i = 0; i < N; ++i) sh.part[wave][i] = acc[i];
  }
  __syncthreads();
  if (threadIdx.x < N) {
    unsigned long long s = 0;
    for (int w = 0; w < SAMPLE_WAVES; ++w) s += sh.part[w][threadIdx.x];
    sh.meas[threadIdx.x] = s;
  }
  __syncthreads();
}

// **The smallest key u in (lo, hi] whose measure is below target**, given measure(lo) >= target and measure(hi) =
// hi_meas < target: measure(u) is the count (MASS false) or the fixed-point mass of the row's tokens with key >= u.
// Each pass measures SAMPLE_BOUNDS keys spread over (lo, hi) and keeps the sub-range where the measure crosses the
// target. On return hi is that key and hi_meas its measure.
template <bool MASS>
__device__ void sample_search(const uint16_t* __restrict__ row, long long vocab, float lmax, float t, double target,
                              uint32_t lo, uint32_t& hi, unsigned long long& hi_meas, SampleShared& sh) {
  while (hi - lo > 1) {
    const uint32_t span = hi - lo;
    uint32_t b[SAMPLE_BOUNDS];
#pragma unroll
    for (int i = 0; i < SAMPLE_BOUNDS; ++i) b[i] = lo + (uint32_t)(((uint64_t)span * (i + 1) + SAMPLE_BOUNDS) / (SAMPLE_BOUNDS + 1));
    unsigned long long acc[SAMPLE_BOUNDS];
#pragma unroll
    for (int i = 0; i < SAMPLE_BOUNDS; ++i) acc[i] = 0;
    unsigned long long above = 0;
    for (long long j = threadIdx.x; j < vocab; j += SAMPLE_THREADS) {
      const uint32_t k = sample_key(row[j]);
      if (k <= lo) continue;
      const unsigned long long m = MASS ? sample_weight_fix(k, lmax, t) : 1ull;
      if (k >= hi) {
        above += m;
        continue;
      }
#pragma unroll
      for (int i = 0; i < SAMPLE_BOUNDS; ++i) acc[i] += k >= b[i] ? m : 0;
    }
#pragma unroll
    for (int i = 0; i < SAMPLE_BOUNDS; ++i) acc[i] += above;
    sample_reduce_sums<SAMPLE_BOUNDS>(acc, sh);
    int first = SAMPLE_BOUNDS;
    for (int i = 0; i < SAMPLE_BOUNDS; ++i) {
      if ((double)sh.meas[i] < target) {
        first = i;
        break;
      }
    }
    const uint32_t nlo = first > 0 ? b[first - 1] : lo;
    if (first < SAMPLE_BOUNDS) {
      hi = b[first];
      hi_meas = sh.meas[first];
    }
    lo = nlo;
    __syncthreads();
  }
}

// Whether token j is in the rank-order prefix cut at (theta, iota).
__device__ __forceinline__ bool sample_in_cut(uint32_t k, long long j, uint32_t theta, long long iota) {
#if SAMPLE_TIE_LOW
  return k > theta || (k == theta && j <= iota);
#else
  return k > theta || (k == theta && j >= iota);
#endif
}

// **The tie group at key theta** inside the cut (theta, iota): each thread counts its contiguous chunk's members, a
// block scan gives each its offset. Returns the group's size; `first` and `count` are this thread's.
__device__ uint32_t sample_group_count(const uint16_t* __restrict__ row, long long vocab, uint32_t theta,
                                       long long iota, uint32_t& first, uint32_t& count, SampleShared& sh) {
  const long long chunk = (vocab + SAMPLE_THREADS - 1) / SAMPLE_THREADS;
  const long long s = threadIdx.x * chunk;
  const long long e = s + chunk < vocab ? s + chunk : vocab;
  uint32_t c = 0;
  for (long long j = s; j < e; ++j) {
    const uint32_t k = sample_key(row[j]);
    c += (k == theta && sample_in_cut(k, j, theta, iota)) ? 1u : 0u;
  }
  // Inclusive scan in the wave, then across waves.
  uint32_t incl = c;
  const int lane = threadIdx.x % SAMPLE_WARP;
  for (int d = 1; d < SAMPLE_WARP; d <<= 1) {
    const uint32_t o = SAMPLE_SHFL_UP(incl, d);
    if (lane >= d) incl += o;
  }
  const int wave = threadIdx.x / SAMPLE_WARP;
  if (lane == SAMPLE_WARP - 1) sh.scan[wave] = incl;
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t run = 0;
    for (int w = 0; w < SAMPLE_WAVES; ++w) {
      const uint32_t x = sh.scan[w];
      sh.scan[w] = run;
      run += x;
    }
    sh.meas[0] = run;
  }
  __syncthreads();
  first = sh.scan[wave] + incl - c;
  count = c;
  const uint32_t total = (uint32_t)sh.meas[0];
  __syncthreads();
  return total;
}

// **The index of the n-th member (from 1) of the tie group** sample_group_count measured, in index order (in the
// larger-index control, from the top).
__device__ long long sample_group_find(const uint16_t* __restrict__ row, long long vocab, uint32_t theta,
                                       long long iota, uint32_t first, uint32_t count, uint32_t g, uint32_t n,
                                       SampleShared& sh) {
#if !SAMPLE_TIE_LOW
  n = g - n + 1;
#endif
  if (threadIdx.x == 0) sh.found = -1;
  __syncthreads();
  if (n > first && n <= first + count) {
    const long long chunk = (vocab + SAMPLE_THREADS - 1) / SAMPLE_THREADS;
    const long long s = threadIdx.x * chunk;
    uint32_t seen = first;
    for (long long j = s;; ++j) {
      const uint32_t k = sample_key(row[j]);
      if (k == theta && sample_in_cut(k, j, theta, iota) && ++seen == n) {
        sh.found = j;
        break;
      }
    }
  }
  __syncthreads();
  const long long j = sh.found;
  __syncthreads();
  return j;
}

// **The token of one row** into *out (every thread calls it; thread 0 writes).
__device__ void sample_row_bf16(const uint16_t* __restrict__ row, long long vocab, const uint32_t* __restrict__ w,
                                long long pos, long long* __restrict__ out, SampleShared& sh) {
  SampleSet s;
  s.t = sample_setting(w[0]);
  s.top_k = (int)w[1];
  s.top_p = sample_setting(w[2]);
  s.min_p = sample_setting(w[3]);
  s.k0 = w[4];
  s.k1 = w[5];
  s.c1 = (uint32_t)pos;
  s.c2 = (uint32_t)((unsigned long long)pos >> 32);
  s.c3 = w[6];
#ifdef SAMPLE_MUT_WRONG_KEY
  s.k0 = w[5];
  s.k1 = w[4];
#endif
#ifdef SAMPLE_MUT_TOP_P_DROPPED
  s.top_p = 1.0f;
#endif
  const bool greedy = s.t <= 0.0f || s.top_k == 1;
#ifdef SAMPLE_MUT_TEMPERATURE_IGNORED
  s.t = 1.0f;
#endif

  // The row's largest logit, its first index, and whether any logit is non-finite.
  float bv = 0.0f;
  long long bj = -1;
  bool bad = false;
  for (long long j = threadIdx.x; j < vocab; j += SAMPLE_THREADS) {
    const uint16_t b = row[j];
    bad |= sample_nonfinite(b);
    const float v = sample_bf16(b);
#if SAMPLE_TIE_LOW
    if (bj < 0 || v > bv) {
#else
    if (bj < 0 || v >= bv) {
#endif
      bv = v;
      bj = j;
    }
  }
  {
    // A non-finite row outranks every finite one: its index -2 is folded in as value +inf at index 0.
    float rv = bad ? INFINITY : bv;
    long long rj = bad ? 0 : bj;
    sample_reduce_best(rv, rj, sh);
    if (rv == INFINITY) {
      if (threadIdx.x == 0) *out = -2;
      return;
    }
    bv = rv;
    bj = rj;
  }
  if (greedy || bj < 0) {
    if (threadIdx.x == 0) *out = bj;
    return;
  }
  const float lmax = bv;
  const uint32_t kmax = sample_key(row[bj]);
  if (!(s.top_p > 0.0f)) {
    if (threadIdx.x == 0) *out = -1;
    return;
  }

  // Min-p: the smallest key whose weight is at least min_p (none above kmax, whose weight is 1).
  uint32_t theta = 0;
  if (s.min_p > 0.0f) {
    if (threadIdx.x == 0) {
      uint32_t lo = 0x7Fu, hi = kmax;  // keys up to 0x7F are no finite value
      if (sample_weight(kmax, lmax, s.t) < s.min_p) {
        hi = SAMPLE_KEY_END;
      } else {
        while (hi - lo > 1) {
          const uint32_t mid = lo + (hi - lo) / 2;
          if (sample_weight(mid, lmax, s.t) >= s.min_p) hi = mid;
          else lo = mid;
        }
      }
      sh.lambda = hi;
    }
    __syncthreads();
    theta = sh.lambda;
    __syncthreads();
    if (theta == SAMPLE_KEY_END) {
      if (threadIdx.x == 0) *out = -1;
      return;
    }
  }
#if SAMPLE_TIE_LOW
  long long iota = vocab - 1;
#else
  long long iota = 0;
#endif

  // Top-k: the cut after the top_k-th min-p survivor in rank order, when more than top_k survive.
  if (s.top_k > 0) {
    unsigned long long acc[1] = {0};
    for (long long j = threadIdx.x; j < vocab; j += SAMPLE_THREADS) acc[0] += sample_key(row[j]) >= theta ? 1 : 0;
    sample_reduce_sums<1>(acc, sh);
    const unsigned long long survivors = sh.meas[0];
    __syncthreads();
    if (survivors > (unsigned long long)s.top_k) {
      uint32_t hi = SAMPLE_KEY_END;
      unsigned long long hi_meas = 0;
      sample_search<false>(row, vocab, lmax, s.t, (double)s.top_k, theta, hi, hi_meas, sh);
      const uint32_t cut = hi - 1;  // the top_k-th survivor's key
      uint32_t first, count;
      const uint32_t g = sample_group_count(row, vocab, cut, iota, first, count, sh);
      const uint32_t n = (uint32_t)((unsigned long long)s.top_k - hi_meas);
      iota = sample_group_find(row, vocab, cut, iota, first, count, g, n, sh);
      theta = cut;
    }
  }

  // Top-p: over the survivors, the cut after the last one whose mass ranked above it is below top_p of their total.
  if (s.top_p < 1.0f) {
    unsigned long long acc[1] = {0};
    for (long long j = threadIdx.x; j < vocab; j += SAMPLE_THREADS) {
      const uint32_t k = sample_key(row[j]);
      acc[0] += sample_in_cut(k, j, theta, iota) ? sample_weight_fix(k, lmax, s.t) : 0ull;
    }
    sample_reduce_sums<1>(acc, sh);
    const double target = (double)s.top_p * (double)sh.meas[0];
    __syncthreads();
    uint32_t hi = SAMPLE_KEY_END;
    unsigned long long hi_meas = 0;
    sample_search<true>(row, vocab, lmax, s.t, target, theta, hi, hi_meas, sh);
    const uint32_t cut = hi - 1;  // the last candidate's key; the mass above its tie group is hi_meas
    uint32_t first, count;
    const long long lim = cut == theta ? iota : (SAMPLE_TIE_LOW ? vocab - 1 : 0);
    const uint32_t g = sample_group_count(row, vocab, cut, lim, first, count, sh);
    // Member i of the group (from 0) has mass hi_meas + i * wg above it: it is a candidate while that is below target.
    const double wg = (double)sample_weight_fix(cut, lmax, s.t);
    const double room = target - (double)hi_meas;
    double nc = wg > 0.0 ? ceil(room / wg) : (double)g;
    nc = nc < 1.0 ? 1.0 : (nc > (double)g ? (double)g : nc);
    iota = sample_group_find(row, vocab, cut, lim, first, count, g, (uint32_t)nc, sh);
    theta = cut;
  }

  // The race: the first candidate with the largest z - ln E, one Philox block per four tokens.
  float best = 0.0f;
  long long bt = -1;
  const long long quads = (vocab + 3) / 4;
  for (long long q = threadIdx.x; q < quads; q += SAMPLE_THREADS) {
    uint32_t keys[4];
    bool any = false;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const long long j = 4 * q + i;
      keys[i] = j < vocab ? sample_key(row[j]) : 0u;
      any |= j < vocab && sample_in_cut(keys[i], j, theta, iota);
    }
    if (!any) continue;
    uint32_t c[4] = {(uint32_t)q, s.c1, s.c2, s.c3};
    sample_philox(c, s.k0, s.k1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const long long j = 4 * q + i;
      if (j >= vocab || !sample_in_cut(keys[i], j, theta, iota)) continue;
      const float score = (sample_key_val(keys[i]) - lmax) / s.t + sample_neg_log_e(c[i]);
#if SAMPLE_TIE_LOW
      if (bt < 0 || score > best) {
#else
      if (bt < 0 || score >= best) {
#endif
        best = score;
        bt = j;
      }
    }
  }
  sample_reduce_best(best, bt, sh);
  if (threadIdx.x == 0) *out = bt;
}
