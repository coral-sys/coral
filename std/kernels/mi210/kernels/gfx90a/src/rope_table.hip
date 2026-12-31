// Rotary table (gfx90a, own): the one table attention's prep reads, [L][rd] BF16 in vLLM's cos|sin cache layout:
// row p holds cos at p * rd + j and sin at p * rd + HALF + j, for positions p < L and lanes j < HALF (HALF = rd / 2):
// angle = p * inv_freq(j), inv_freq(j) = 1 / theta^(2j / rd).
//
// The arithmetic follows vLLM's RotaryEmbedding cache in f32, step for step (_compute_inv_freq,
// _compute_cos_sin_cache): the exponent 2j / rd in f32, powf, the reciprocal, the position as f32 times inv_freq,
// then cosf and sinf, each rounded once to BF16 (nearest even). So the tables equal what vLLM serves.
//
// One thread per (p, j); 256 threads per block; grid = ceil(L * HALF / 256). Writes only the table.
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "bf16_rne.h"

#ifndef CORAL_HALF
#error "CORAL_HALF (rotary lanes per position, rd / 2) must be defined"
#endif

extern "C" __global__ __launch_bounds__(256) void coral_rope_table(
    uint16_t* __restrict__ table, int64_t positions, float theta) {
#pragma clang fp contract(off)
  const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
  if (i >= positions * CORAL_HALF) return;
  const int64_t p = i / CORAL_HALF;
  const int j = (int)(i % CORAL_HALF);
  const float expo = (float)(2 * j) / (float)(2 * CORAL_HALF);
  const float inv_freq = 1.0f / powf(theta, expo);
  const float angle = (float)p * inv_freq;
  table[p * (2 * CORAL_HALF) + j] = bf16_rne(cosf(angle));
  table[p * (2 * CORAL_HALF) + CORAL_HALF + j] = bf16_rne(sinf(angle));
}
