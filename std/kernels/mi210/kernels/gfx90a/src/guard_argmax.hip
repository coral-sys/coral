// Guard of the greedy pick (gfx90a). Per row, the pick
// `picks[row]` (a token id, or NO_PICK = 0xFFFFFFFF from coral_argmax_pick) over the BF16 logit row
// `logits + row * CORAL_V` passes when:
//   - every logit of the row is finite;
//   - the pick is in [0, V);
//   - no other lane ranks above the pick: no j with x[j] > x[pick], or x[j] == x[pick] and j < pick (the lowest
//     maximal index).
// Values are compared as the reals the BF16 bits denote (BF16 widens to fp32 exactly; -0 equals +0). A row that
// fails, a no-pick row included, sets bit 2 of the sticky error word (atomic or, never cleared by a kernel). The
// guard reads its operands only and writes nothing but the error word.
//
// One 1024-thread array per row; grid = rows. The row is read in 16-byte words (8 lanes each), eight words in
// flight per thread per round, when the row's address is 16-byte aligned and V is a multiple of 8; otherwise lane
// by lane. Both paths evaluate the same per-lane condition over every lane of the row.
#include <hip/hip_runtime.h>
#include <stdint.h>

#ifndef CORAL_V
#error "CORAL_V (vocabulary) must be defined"
#endif

#define CORAL_GUARD_ARGMAX_BIT 4u
#define CORAL_GUARD_ARGMAX_THREADS 1024
#define CORAL_GUARD_ARGMAX_UNROLL 8

__device__ __forceinline__ float bf16_value(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }

__device__ __forceinline__ bool finite_bits(uint16_t h) { return (h & 0x7F80u) != 0x7F80u; }

// Lane j (bits h) fails against the pick p (value xp): it is non-finite, or another lane that ranks above the pick.
__device__ __forceinline__ int lane_bad(uint16_t h, int64_t j, int64_t p, float xp) {
  if (!finite_bits(h)) return 1;
  const float xj = bf16_value(h);
  return (j != p && (xj > xp || (xj == xp && j < p))) ? 1 : 0;
}

// The two lanes of a 32-bit word (lane j0 in the low half, little-endian).
__device__ __forceinline__ int pair_bad(uint32_t w, int64_t j0, int64_t p, float xp) {
  return lane_bad((uint16_t)(w & 0xFFFFu), j0, p, xp) | lane_bad((uint16_t)(w >> 16), j0 + 1, p, xp);
}

extern "C" __global__ __launch_bounds__(CORAL_GUARD_ARGMAX_THREADS) void guard_argmax(
    const uint16_t* __restrict__ logits, const int64_t* __restrict__ picks, uint32_t* __restrict__ err,
    int64_t rows) {
  const int64_t row = blockIdx.x;
  if (row >= rows) return;
  const int t = threadIdx.x;
  const uint16_t* x = logits + row * (int64_t)CORAL_V;
  const int64_t p = picks[row];
  __shared__ int bad;
  if (t == 0) bad = 0;
  __syncthreads();
  int mine = 0;
  if (p < 0 || p >= CORAL_V) {
    mine = 1;
  } else {
    const float xp = bf16_value(x[p]);
#if (CORAL_V % 8) == 0
    if ((((uintptr_t)x) & 15u) == 0) {
      const uint4* xv = reinterpret_cast<const uint4*>(x);
      const int64_t nw = CORAL_V / 8;
      for (int64_t base = t; base < nw; base += (int64_t)CORAL_GUARD_ARGMAX_THREADS * CORAL_GUARD_ARGMAX_UNROLL) {
        uint4 w[CORAL_GUARD_ARGMAX_UNROLL];
#pragma unroll
        for (int u = 0; u < CORAL_GUARD_ARGMAX_UNROLL; ++u) {
          const int64_t c = base + (int64_t)u * CORAL_GUARD_ARGMAX_THREADS;
          if (c < nw) w[u] = xv[c];
        }
#pragma unroll
        for (int u = 0; u < CORAL_GUARD_ARGMAX_UNROLL; ++u) {
          const int64_t c = base + (int64_t)u * CORAL_GUARD_ARGMAX_THREADS;
          if (c < nw) {
            const int64_t j = c * 8;
            mine |= pair_bad(w[u].x, j, p, xp) | pair_bad(w[u].y, j + 2, p, xp) | pair_bad(w[u].z, j + 4, p, xp) |
                    pair_bad(w[u].w, j + 6, p, xp);
          }
        }
      }
    } else
#endif
    {
      for (int64_t j = t; j < CORAL_V; j += CORAL_GUARD_ARGMAX_THREADS) mine |= lane_bad(x[j], j, p, xp);
    }
  }
  if (mine) atomicOr(&bad, 1);
  __syncthreads();
  if (t == 0 && bad) atomicOr(err, CORAL_GUARD_ARGMAX_BIT);
}
