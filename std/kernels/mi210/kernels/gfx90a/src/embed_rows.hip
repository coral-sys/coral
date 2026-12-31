// The part of an embedding gather that one of several cards computes (gfx90a, own): out[r, :] = held[tok[r] - first, :] where
// the card holds that row of the table, and a row of zeros where another card does. `held` are the rows first .. first + rows_held
// of the whole table, rows of n BF16 values. The sum over the cards is the gather of embed.hip on the whole table.
//
// One 256-thread array per row. A token whose row the card does not hold never reads the table, so the read footprint stays inside
// `held` for any token values. Bit for bit: no value is changed.
#include <hip/hip_runtime.h>
#include <stdint.h>

extern "C" __global__ __launch_bounds__(256) void coral_embed_rows(
    const int32_t* __restrict__ tok, const uint16_t* __restrict__ held, uint16_t* __restrict__ out, int64_t rows, int64_t n,
    int64_t first, int64_t rows_held) {
  const int64_t row = blockIdx.x;
  if (row >= rows) return;
  const int t = threadIdx.x;
  const int64_t id = static_cast<int64_t>(tok[row]) - first;
  const bool here = id >= 0 && id < rows_held;
  if (n % 8 == 0) {
    uint4* dst = reinterpret_cast<uint4*>(out + row * n);
    const uint4* src = reinterpret_cast<const uint4*>(held + (here ? id : 0) * n);
    for (int64_t c = t; c < n / 8; c += 256) dst[c] = here ? src[c] : make_uint4(0, 0, 0, 0);
  } else {
    for (int64_t c = t; c < n; c += 256) out[row * n + c] = here ? held[id * n + c] : (uint16_t)0;
  }
}
