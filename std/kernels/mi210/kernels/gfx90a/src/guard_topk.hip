// Guard of the router's top-k (gfx90a). Per row, the CORAL_K ids
// `idx[row]` the top-k kernel chose over the first CORAL_E lanes of the BF16 router row
// (`r + row * CORAL_STRIDE`: E logits, then the shared-expert lanes)
// pass when:
//   - every one of the E logits is finite;
//   - every id is in [0, E);
//   - the ids are in strict rank order: id[a] ranks above id[a + 1], where lane j ranks above lane i when
//     x[j] > x[i], or x[j] == x[i] and j < i (a strict total order, so the consecutive pairs imply every pair
//     and distinct ids);
//   - no unchosen lane ranks above the last chosen id.
// Values are compared as the reals the BF16 bits denote (BF16 widens to fp32 exactly; -0 equals +0). A row that
// fails sets bit 1 of the sticky error word (atomic or, never cleared by a kernel). The guard reads its operands
// only and writes nothing but the error word.
//
// One 64-thread array per row; grid = rows. Each thread loads its lanes of the row before the ids, so those loads do
// not wait on the ids' load; the condition evaluated per lane is unchanged.
#include <hip/hip_runtime.h>
#include <stdint.h>

#ifndef CORAL_E
#error "CORAL_E (experts) must be defined"
#endif
#ifndef CORAL_K
#error "CORAL_K (ids per row) must be defined"
#endif
#ifndef CORAL_STRIDE
#error "CORAL_STRIDE (router row length) must be defined"
#endif

#define CORAL_GUARD_TOPK_BIT 2u

__device__ __forceinline__ float bf16_value(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }

__device__ __forceinline__ bool finite_bits(uint16_t h) { return (h & 0x7F80u) != 0x7F80u; }

// Lane j ranks above lane i.
__device__ __forceinline__ bool ranks_above(float xj, int j, float xi, int i) {
  return xj > xi || (xj == xi && j < i);
}

extern "C" __global__ __launch_bounds__(64) void guard_topk(
    const uint16_t* __restrict__ r, const int32_t* __restrict__ idx, uint32_t* __restrict__ err, int64_t rows) {
  const int64_t row = blockIdx.x;
  if (row >= rows) return;
  const int t = threadIdx.x;
  const uint16_t* x = r + row * (int64_t)CORAL_STRIDE;
  const int32_t* ids = idx + row * (int64_t)CORAL_K;
  __shared__ int bad;
  if (t == 0) bad = 0;
  __syncthreads();
  int mine = 0;
  // This thread's lanes j = t, t + 64, ... below E, loaded first.
  constexpr int LANES = (CORAL_E + 63) / 64;
  uint16_t hs[LANES];
#pragma unroll
  for (int u = 0; u < LANES; ++u) {
    const int j = t + 64 * u;
    hs[u] = j < CORAL_E ? x[j] : (uint16_t)0;
  }
  // The chosen ids, read by every thread.
  int id[CORAL_K];
  for (int a = 0; a < CORAL_K; ++a) {
    id[a] = ids[a];
    if (id[a] < 0 || id[a] >= CORAL_E) mine = 1;
  }
  if (!mine) {
    if (t < CORAL_K - 1) {
      const int a = id[t], b = id[t + 1];
      if (!ranks_above(bf16_value(x[a]), a, bf16_value(x[b]), b)) mine = 1;
    }
    const int last = id[CORAL_K - 1];
    const float xl = bf16_value(x[last]);
#pragma unroll
    for (int u = 0; u < LANES; ++u) {
      const int j = t + 64 * u;
      if (j >= CORAL_E) continue;
      const uint16_t h = hs[u];
      if (!finite_bits(h)) {
        mine = 1;
        continue;
      }
      bool chosen = false;
      for (int a = 0; a < CORAL_K; ++a) chosen = chosen || id[a] == j;
      if (!chosen && ranks_above(bf16_value(h), j, xl, last)) mine = 1;
    }
  }
  if (mine) atomicOr(&bad, 1);
  __syncthreads();
  if (t == 0 && bad) atomicOr(err, CORAL_GUARD_TOPK_BIT);
}
