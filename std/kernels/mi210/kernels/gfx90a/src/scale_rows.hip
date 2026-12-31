// Rows of BF16 values times a model's embedding scale, in place (gfx90a, own): x[r, c] = bf16(x[r, c] * SCALE_Q16 / 65536).
// SCALE_Q16 is a compile-time constant (16.16 fixed point; Gemma 3 27B's 4816896 is 73.5, sqrt(5376) rounded to BF16). It is the
// second half of embed_scaled.hip, for a table that is split over the cards: the scale is behind the sum of their parts there.
//
// One 256-thread array per row. The product is exact in f32 for a scale of at most 16 significant bits, so the one rounding is the
// store to BF16 (to nearest, ties to even; a NaN stays a NaN).
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "bf16_rne.h"

#ifndef SCALE_Q16
#error "SCALE_Q16: the embedding scale in 16.16 fixed point"
#endif

extern "C" __global__ __launch_bounds__(256) void coral_scale_rows(uint16_t* __restrict__ x, int64_t rows, int64_t n) {
  const int64_t row = blockIdx.x;
  if (row >= rows) return;
  constexpr float scale = static_cast<float>(SCALE_Q16) / 65536.0f;
  uint16_t* at = x + row * n;
  for (int64_t c = threadIdx.x; c < n; c += 256) at[c] = bf16_rne(__uint_as_float(static_cast<uint32_t>(at[c]) << 16) * scale);
}
