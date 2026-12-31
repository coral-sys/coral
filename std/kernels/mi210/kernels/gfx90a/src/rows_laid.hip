// Rows of 16-bit numbers laid at other places, or taken back from there (gfx90a, own), bit for bit: with `back` 0 to[places[t], :] = from[t, :], else to[t, :] = from[places[t], :], for each row t whose places[t] is not negative. The
// others are left as they are. A row has `width` numbers, a multiple of 8. One block of 256 threads a row; it writes no other place.
#include <hip/hip_runtime.h>
#include <stdint.h>

extern "C" __global__ __launch_bounds__(256) void coral_rows_laid(const uint16_t* __restrict__ from, uint16_t* __restrict__ to, const int32_t* __restrict__ places, int64_t rows, int64_t width, int32_t back) {
  const int64_t t = blockIdx.x;
  if (t >= rows) return;
  const int64_t there = places[t];
  if (there < 0) return;
  const uint4* src = reinterpret_cast<const uint4*>(from + (back ? there : t) * width);
  uint4* dst = reinterpret_cast<uint4*>(to + (back ? t : there) * width);
  for (int64_t c = threadIdx.x; c < width / 8; c += 256) dst[c] = src[c];
}
