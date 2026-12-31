// RoPE cosine and sine rows gathered by position (gfx90a): for row r and column k < 2 half, with p = positions[r],
// cos_out[r][k] = table[p][k % half] and sin_out[r][k] = table[p][half + k % half], bf16 bits copied. The table holds
// one RoPE table row per position, half cosines then half sines (vLLM's cos_sin_cache layout); the outputs repeat each
// half over a whole row, the form the rotate-half kernels read.
//
// One 128-thread array per row. A position outside [0, table_rows) never reads the table: its cos and sin rows are
// zeroed and thread 0 sets bit 5 (32) of the sticky error word (atomic or, never cleared by the kernel), so the read
// footprint stays inside the table for any position values. Every access is one bf16 value: no alignment is assumed.
// The parameters are the inputs (positions, table, the error word), then the outputs, then the launch words.
//
// Planted controls (never declared or deployed; specs/rope_rows_gather_bf16_mut_*.json, one define each):
// ROPE_MUT_NEXT_ROW reads the next position's row (the last row stays), ROPE_MUT_SWAP writes the sines as cos and the
// cosines as sin, ROPE_MUT_NO_REPEAT reads column k of the table row unrepeated (cos column k is table[p][k], so cos
// holds the sines in its second half; sin is the row turned by half), ROPE_MUT_CLAMP reads the last row for a
// position past the table and sets no error bit, ROPE_MUT_ERR_CLEAR stores 0 into the error word (it clears every
// other kernel's bit; a check that sets a bit before the launch must refuse it).
#include <hip/hip_runtime.h>
#include <stdint.h>

#define CORAL_ROPE_ROWS_BIT 32u

extern "C" __global__ __launch_bounds__(128) void coral_rope_rows_gather(
    const int64_t* __restrict__ positions, const uint16_t* __restrict__ table, uint32_t* __restrict__ err,
    uint16_t* __restrict__ cos_out, uint16_t* __restrict__ sin_out, int64_t rows, int64_t half, int64_t table_rows) {
  const int64_t row = blockIdx.x;
  if (row >= rows) return;
  const int t = threadIdx.x;
  int64_t p = positions[row];
#ifdef ROPE_MUT_CLAMP
  if (p >= table_rows) p = table_rows - 1;
#endif
  const bool ok = p >= 0 && p < table_rows;
#ifdef ROPE_MUT_ERR_CLEAR
  if (t == 0) *err = 0u;
#endif
  if (!ok && t == 0) atomicOr(err, CORAL_ROPE_ROWS_BIT);
#ifdef ROPE_MUT_NEXT_ROW
  if (ok && p + 1 < table_rows) p += 1;
#endif
  const int64_t width = 2 * half;
  const uint16_t* src = table + (ok ? p : 0) * width;
  for (int64_t k = t; k < width; k += 128) {
#ifdef ROPE_MUT_NO_REPEAT
    const int64_t c = k, s = (half + k) % width;
#elif defined(ROPE_MUT_SWAP)
    const int64_t c = half + k % half, s = k % half;
#else
    const int64_t c = k % half, s = half + k % half;
#endif
    cos_out[row * width + k] = ok ? src[c] : (uint16_t)0;
    sin_out[row * width + k] = ok ? src[s] : (uint16_t)0;
  }
}
