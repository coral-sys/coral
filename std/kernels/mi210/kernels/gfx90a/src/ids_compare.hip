// Router-id compare (gfx90a): after the step's last all-reduce, every slot of a row in the id region (see
// ids_pack.hip: [R, CORAL_WORLD * CORAL_PER] BF16 lanes, `ids` its first lane) holds one rank's router ids. A row
// passes when every slot's CORAL_PER lanes are bit-equal to slot 0's; a row that differs sets bit 3 of the sticky
// error word (atomic or, never cleared by a kernel). Every rank runs it on the same summed buffer, so a mismatch is
// caught on every rank. Reads the region once and writes nothing but the error word.
//
// One 64-thread array per row; grid = rows.
#include <hip/hip_runtime.h>
#include <stdint.h>

#ifndef CORAL_PER
#error "CORAL_PER (id lanes per slot) must be defined"
#endif
#ifndef CORAL_WORLD
#error "CORAL_WORLD (ranks) must be defined"
#endif

#define CORAL_IDS_BIT 8u

extern "C" __global__ __launch_bounds__(64) void ids_compare(
    const uint16_t* __restrict__ ids, uint32_t* __restrict__ err, int64_t rows) {
  const int64_t row = blockIdx.x;
  if (row >= rows) return;
  const int t = threadIdx.x;
  const uint16_t* lanes = ids + row * (int64_t)(CORAL_WORLD * CORAL_PER);
  __shared__ int bad;
  if (t == 0) bad = 0;
  __syncthreads();
  int mine = 0;
  for (int i = t; i < CORAL_PER; i += 64) {
    const uint16_t v0 = lanes[i];
    for (int s = 1; s < CORAL_WORLD; ++s) mine |= lanes[(int64_t)s * CORAL_PER + i] != v0;
  }
  if (mine) atomicOr(&bad, 1);
  __syncthreads();
  if (t == 0 && bad) atomicOr(err, CORAL_IDS_BIT);
}
