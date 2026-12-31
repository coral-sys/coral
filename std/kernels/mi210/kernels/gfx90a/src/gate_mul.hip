// Attention output gate (gfx90a, own): out = attn * sigmoid(gate) per element, for the attention rows vLLM's unified
// attention writes (prefill and mixed steps; the decode path's combine applies the same gate itself).
//
// Layouts: attn and out are [R][QH * D] BF16 (head h at h * D); the gate is in the fused projection row [R][ROW] BF16,
// q head h's gate at h * 2D + D (each q head's D query lanes, then its D gate lanes).
//
// The arithmetic follows vLLM's Qwen3-Next attention step for step (gate = torch.sigmoid(gate); out = attn * gate on
// BF16 tensors): sigmoid in f32 as 1 / (1 + exp(-g)), rounded to BF16, then the product in f32, rounded to BF16
// (nearest even both times).
//
// One thread per element; 256 threads per block; grid = rows * QH * D / 256. Writes only out.
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "bf16_rne.h"

#if !defined(CORAL_QH) || !defined(CORAL_D) || !defined(CORAL_ROW)
#error "CORAL_QH (query heads), CORAL_D (head dimension) and CORAL_ROW (projection row width) must be defined"
#endif

static __device__ __forceinline__ float bf16_f32(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }

extern "C" __global__ __launch_bounds__(256) void coral_gate_mul(
    const uint16_t* __restrict__ attn, const uint16_t* __restrict__ qkv, uint16_t* __restrict__ out, int64_t rows) {
#pragma clang fp contract(off)
  const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
  if (i >= rows * (CORAL_QH * CORAL_D)) return;
  const int64_t r = i / (CORAL_QH * CORAL_D);
  const int c = (int)(i % (CORAL_QH * CORAL_D));
  const int h = c / CORAL_D;
  const int d = c % CORAL_D;
  const float g = bf16_f32(qkv[r * CORAL_ROW + h * 2 * CORAL_D + CORAL_D + d]);
  const float s = bf16_f32(bf16_rne(1.0f / (1.0f + expf(-g))));
  out[i] = bf16_rne(bf16_f32(attn[i]) * s);
}
