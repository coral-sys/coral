// Router-id pack (gfx90a): copies of the router ids ride the step's last all-reduce. That all-reduce's buffer is the
// hidden matrix [R, H] followed by one contiguous id region [R, CORAL_WORLD * CORAL_PER] of BF16 lanes: per row,
// CORAL_WORLD slots of CORAL_PER lanes, lane l * CORAL_K + j of a slot being layer l's choice j. One launch packs every
// layer: `ids` is the step's router ids as one contiguous [L, R, K] i32 value (L = CORAL_PER / CORAL_K), `out` the id
// region's first lane. Rank `rank` writes each id as BF16 into its own slot and zeros into every other slot. After
// the sum each slot holds one rank's ids exactly: each lane adds one id to zeros (x + 0 = x in any order), and BF16
// holds every integer up to 256, so the ids of up to 256 experts, 0..255, are exact.
//
// One CORAL_PER-thread array per row; grid = rows; thread t handles lane t of every slot.
#include <hip/hip_runtime.h>
#include <stdint.h>

#ifndef CORAL_K
#error "CORAL_K (ids per row and layer) must be defined"
#endif
#ifndef CORAL_PER
#error "CORAL_PER (id lanes per slot: layers x ids) must be defined"
#endif
#ifndef CORAL_WORLD
#error "CORAL_WORLD (ranks) must be defined"
#endif

// BF16 bits of a small non-negative integer (exact: at most 8 significant bits).
__device__ __forceinline__ uint16_t bf16_of_index(int32_t v) {
  return (uint16_t)(__float_as_uint((float)v) >> 16);
}

extern "C" __global__ __launch_bounds__(CORAL_PER) void ids_pack(
    const int32_t* __restrict__ ids, uint16_t* __restrict__ out, int64_t rows, int32_t rank) {
  const int64_t row = blockIdx.x;
  if (row >= rows) return;
  const int t = threadIdx.x;
  if (t >= CORAL_PER) return;
  const int l = t / CORAL_K, j = t % CORAL_K;
  const uint16_t v = bf16_of_index(ids[((int64_t)l * rows + row) * CORAL_K + j]);
  uint16_t* lane = out + row * (int64_t)(CORAL_WORLD * CORAL_PER) + t;
  for (int s = 0; s < CORAL_WORLD; ++s) lane[(int64_t)s * CORAL_PER] = s == rank ? v : (uint16_t)0;
}
