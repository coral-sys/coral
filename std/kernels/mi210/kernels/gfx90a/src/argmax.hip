// Greedy pick over a vocabulary-sharded fp32 logit row (gfx90a).
//
// Key of logit x at global column c: (ord(x) << 32) | ~c, where ord maps finite fp32
// to u32 monotonically (-0 counts as +0). The u64 maximum of keys is the largest logit and,
// among equal logits, the smallest column: the first-index rule. A non-finite logit (NaN,
// +inf or -inf) has the key FAIL_KEY = 2^64 - 1, above every finite key (a finite ord is
// below 0xFF800000), so a row with any non-finite lane reduces to FAIL_KEY, and the pick
// writes NO_PICK = 0xFFFFFFFF for it. That is no token: whoever reads the picks has to
// refuse it.
// The combine is the u64 max, which is associative and commutative, so the result does not
// depend on the reduction order or on how the vocabulary is split across ranks.
//
// CORAL_ENTRY=1, coral_argmax_pack: one thread array per row; key[row] is
//   the maximum key over this rank's v columns, global column = column + offset.
//   LOGIT_BYTES selects the logit type: 4 = fp32, 2 = BF16 (a Coral addition: the
//   LM-head GEMV writes BF16; a BF16 value widens to fp32 exactly, so its key is
//   the key of that fp32 value).
// CORAL_ENTRY=2, coral_argmax_pick: m = max(a[row], b[row]); out[row] = 0xFFFFFFFF (NO_PICK)
//   when m is FAIL_KEY, else ~low32(m), the global column of the larger of two ranks' keys;
//   as int64.
#include <hip/hip_runtime.h>
#include <stdint.h>

#define CORAL_FAIL_KEY 0xFFFFFFFFFFFFFFFFull
#define CORAL_NO_PICK 0xFFFFFFFFu

#ifndef CORAL_ENTRY
#error "CORAL_ENTRY must be 1 or 2"
#endif

#if CORAL_ENTRY == 1
#if LOGIT_BYTES == 4
typedef float logit_t;
__device__ __forceinline__ float widen(float x) { return x; }
#elif LOGIT_BYTES == 2
typedef unsigned short logit_t;
__device__ __forceinline__ float widen(unsigned short h) {
  return __uint_as_float((uint32_t)h << 16);
}
#else
#error "LOGIT_BYTES must be 4 or 2"
#endif

__device__ __forceinline__ uint64_t key_of(float x, int64_t col) {
  uint32_t u = __float_as_uint(x);
  if ((u & 0x7F800000u) == 0x7F800000u) return CORAL_FAIL_KEY;
  if (x == 0.0f) u = 0u;
  const uint32_t ord = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  return ((uint64_t)ord << 32) | (uint64_t)(~(uint32_t)col);
}

// Pack: CORAL_PACK_THREADS threads per row (default 256). With 1024 the row is read in
// 16-byte vectors (16 / LOGIT_BYTES logits per load) when the row start is 16-byte aligned
// (stride and the base), the rest by scalar loads; the max is order independent, so the key is
// the same for every split of the work.
#ifndef CORAL_PACK_THREADS
#define CORAL_PACK_THREADS 256
#endif
#define CORAL_PACK_WAVES (CORAL_PACK_THREADS / 64)

__device__ __forceinline__ uint64_t umax64(uint64_t a, uint64_t b) { return a > b ? a : b; }

extern "C" __global__ __launch_bounds__(CORAL_PACK_THREADS) void coral_argmax_pack(
    const logit_t* __restrict__ logits, uint64_t* __restrict__ key, int64_t rows,
    int64_t v, int64_t stride, int64_t offset) {
  __shared__ uint64_t part[CORAL_PACK_WAVES];
  const int64_t row = blockIdx.x;
  if (row >= rows) return;
  const int t = threadIdx.x;
  const logit_t* l = logits + row * stride;
  uint64_t best = 0;
  int64_t done = 0;
#if CORAL_PACK_THREADS > 256
  constexpr int VEC = 16 / LOGIT_BYTES;
  if ((((uintptr_t)l) & 15u) == 0) {
    const int64_t nv = v / VEC;
    const uint4* lv = (const uint4*)l;
    for (int64_t i = t; i < nv; i += CORAL_PACK_THREADS) {
      const uint4 q = lv[i];
      const logit_t* e = (const logit_t*)&q;
#pragma unroll
      for (int j = 0; j < VEC; ++j) best = umax64(best, key_of(widen(e[j]), i * VEC + j + offset));
    }
    done = nv * VEC;
  }
#endif
  for (int64_t c = done + t; c < v; c += CORAL_PACK_THREADS) {
    best = umax64(best, key_of(widen(l[c]), c + offset));
  }
  for (int off = 32; off >= 1; off >>= 1) best = umax64(best, __shfl_xor(best, off, 64));
  if ((t & 63) == 0) part[t >> 6] = best;
  __syncthreads();
  if (t == 0) {
    uint64_t m = part[0];
    for (int i = 1; i < CORAL_PACK_WAVES; ++i) m = umax64(m, part[i]);
    key[row] = m;
  }
}
#elif CORAL_ENTRY == 2
extern "C" __global__ __launch_bounds__(256) void coral_argmax_pick(
    const uint64_t* __restrict__ a, const uint64_t* __restrict__ b,
    int64_t* __restrict__ out, int64_t rows) {
  const int64_t r = (int64_t)blockIdx.x * 256 + threadIdx.x;
  if (r >= rows) return;
  const uint64_t m = a[r] > b[r] ? a[r] : b[r];
  out[r] = m == CORAL_FAIL_KEY ? (int64_t)CORAL_NO_PICK : (int64_t)(uint32_t)~(uint32_t)m;
}
#else
#error "CORAL_ENTRY must be 1 or 2"
#endif
