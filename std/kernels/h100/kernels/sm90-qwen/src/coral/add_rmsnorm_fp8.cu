// A residual sum, its RMS norm and the norm rounded to FP8, in one launch (own; sm_90 library entry add_rmsnorm_fp8_bf16_h2048).
// It leaves the bits of two launches one behind the other:
//   1. FlashInfer 0.7.3's fused_add_rmsnorm (flashinfer/norm/kernels/fused_add_rmsnorm.py, Apache-2.0): residual = x + residual, and
//      x = h / rms(h) * (bias + w) of the unrounded sum h;
//   2. vLLM 0.34.0's per_token_group_quant (csrc/quantization/w8a8/fp8/per_token_group_quant.cu, Apache-2.0) of the x that was stored:
//      for each 128 numbers scale = max(largest, 1e-10) / 448, and codes = x * (1 / scale), to the nearest, even on a tie, cut at 448.
// Two published kernels do the three with a scale for each 128 numbers, and Qwen3.6 can take neither: FlashInfer 0.7.3's FusedAddRMSNormFP8BlockQuant (norm.cuh:694) and vLLM 0.34.0's
// rms_norm_per_block_quant (csrc/quantization/fused_kernels/fused_layernorm_dynamic_per_token_quant.cu). Both multiply by w, and this model's norm by 1 + w, which 16 bits do not hold. FlashInfer's stores
// the scales group by group alone; vLLM's does not store the norm itself, which the router and the recurrent rates read.
//
// The sum of squares is added in the first one's order, for another order gives other last bits. There a warp has a row, and lane l has the numbers
// 256 v + 8 l + j: it adds their squares one after the other, v before j, each by a fused multiply and add; then the lanes are joined over 1, 2,
// 4, 8 and 16. Here a block has a row, warp v the numbers 256 v .. 256 v + 255, so that no thread has more than eight numbers and one scale to make;
// the warps lay their sums into shared memory, and the first one adds the squares.
// The scale of group g of row m goes to scales[g * step_g + m * step_m]: the FP8 products read them group by group, the experts row by row.
// Grid: (rows), block 256: a row a block, and nothing past the grid is read or written.
#include <cuda_bf16.h>
#include <stdint.h>
typedef __nv_bfloat16 bf16;
// The width of a row, and what is added to a weight: 1 where a norm stores its distance from 1. FlashInfer has 32 lanes a row up to a width of
// 3,072 and more beyond, so there the order of the sum is another one.
#ifndef CORAL_HIDDEN
#define CORAL_HIDDEN 2048
#endif
#ifndef CORAL_WEIGHT_BIAS
#define CORAL_WEIGHT_BIAS 1
#endif

__device__ __forceinline__ uint8_t e4m3(float x) {  // to the nearest code, even on a tie, cut at 448: the card's own conversion
  uint16_t r;
  asm volatile("{ .reg .b16 q; cvt.rn.satfinite.e4m3x2.f32 q, %1, %1; mov.u16 %0, q; }" : "=h"(r) : "f"(x));
  return (uint8_t)(r & 0xff);
}

extern "C" __global__ void __launch_bounds__(CORAL_HIDDEN / 8)
    coral_add_rmsnorm_fp8(bf16* __restrict__ x, bf16* __restrict__ residual, const bf16* __restrict__ w, uint8_t* __restrict__ codes, float* __restrict__ scales,
                          int64_t step_g, int64_t step_m, float eps) {
  static_assert(CORAL_HIDDEN % 256 == 0 && CORAL_HIDDEN <= 3072);
  constexpr int D = CORAL_HIDDEN, J = 8, V = D / (32 * J);
  const int lane = threadIdx.x & 31, v = threadIdx.x >> 5;
  const int64_t m = blockIdx.x, at = m * D + threadIdx.x * J;
  __shared__ __align__(16) float all[V][32][J];
  __shared__ float root;
  union Vec { uint4 u; bf16 b[J]; };
  union Wide { float4 f[J / 4]; float n[J]; };
  Vec a, r, g;
  a.u = *reinterpret_cast<const uint4*>(x + at);
  r.u = *reinterpret_cast<const uint4*>(residual + at);
  g.u = *reinterpret_cast<const uint4*>(w + threadIdx.x * J);
  Wide h;
#pragma unroll
  for (int j = 0; j < J; ++j) {
    h.n[j] = __bfloat162float(a.b[j]) + __bfloat162float(r.b[j]);
    r.b[j] = __float2bfloat16(h.n[j]);
  }
  *reinterpret_cast<uint4*>(residual + at) = r.u;
#pragma unroll
  for (int i = 0; i < J / 4; ++i) reinterpret_cast<float4*>(all[v][lane])[i] = h.f[i];
  __syncthreads();
  if (v == 0) {
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < V; ++k) {
      Wide t;
#pragma unroll
      for (int i = 0; i < J / 4; ++i) t.f[i] = reinterpret_cast<const float4*>(all[k][lane])[i];
#pragma unroll
      for (int j = 0; j < J; ++j) s = fmaf(t.n[j], t.n[j], s);
    }
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) root = rsqrtf(fmaf(s, 1.f / D, eps));
  }
  __syncthreads();
  const float rms = root;
  float y[J], top = 1e-10f;  // the least that a group's largest number counts, vLLM's eps
#pragma unroll
  for (int j = 0; j < J; ++j) {
    a.b[j] = __float2bfloat16(h.n[j] * rms * (__bfloat162float(g.b[j]) + (float)CORAL_WEIGHT_BIAS));
    y[j] = __bfloat162float(a.b[j]);  // the rounding reads what was written
    top = fmaxf(top, fabsf(y[j]));
  }
  *reinterpret_cast<uint4*>(x + at) = a.u;
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));  // the 16 lanes of a group
  const float scale = top / 448.f, inv = 1.f / scale;
  if ((lane & 15) == 0) scales[(threadIdx.x >> 4) * step_g + m * step_m] = scale;
  union { uint2 u; uint8_t b[J]; } q;
#pragma unroll
  for (int j = 0; j < J; ++j) q.b[j] = e4m3(fminf(fmaxf(y[j] * inv, -448.f), 448.f));
  *reinterpret_cast<uint2*>(codes + at) = q.u;
}
