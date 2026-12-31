// Scaled embedding gather (gfx90a): out[r, :] = bf16(table[tok[r], :] * SCALE_Q16 / 65536) for BF16 rows of n values: the
// gather of embed.hip with the model's embedding scale applied to each value read. SCALE_Q16 is a compile-time constant
// (16.16 fixed point; Gemma 3 27B's 4816896 is 73.5, sqrt(5376) rounded to BF16). Token ids are int32, as embed.hip's.
//
// One 256-thread array per row. A token outside [0, vocab) never reads the table: its output row is zeroed and thread 0
// sets bit 0 of the sticky error word (atomic or, never cleared by the kernel), so the read footprint stays inside the
// table for any token values. The product is exact in f32 for a scale of at most 16 significant bits, so the one
// rounding is the store to BF16 (to nearest, ties to even; a NaN stays a NaN).
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "bf16_rne.h"

#ifndef SCALE_Q16
#error "SCALE_Q16: the embedding scale in 16.16 fixed point"
#endif

extern "C" __global__ __launch_bounds__(256) void coral_embed_gather_scaled(
    const int32_t* __restrict__ tok, const uint16_t* __restrict__ table,
    uint16_t* __restrict__ out, uint32_t* __restrict__ err, int64_t rows,
    int64_t n, int64_t vocab) {
  const int64_t row = blockIdx.x;
  if (row >= rows) return;
  const int t = threadIdx.x;
  const int64_t id = tok[row];  // widened in the register: the bounds check and row offset stay 64-bit
  const bool ok = id >= 0 && id < vocab;
  if (!ok && t == 0) atomicOr(err, 1u);
  constexpr float scale = static_cast<float>(SCALE_Q16) / 65536.0f;
  const uint16_t* src = table + (ok ? id : 0) * n;
  uint16_t* dst = out + row * n;
  for (int64_t c = t; c < n; c += 256) {
    dst[c] = ok ? bf16_rne(__uint_as_float(static_cast<uint32_t>(src[c]) << 16) * scale) : static_cast<uint16_t>(0);
  }
}
