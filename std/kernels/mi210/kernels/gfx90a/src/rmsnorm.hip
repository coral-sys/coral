// Zero-centered RMSNorm over rows, optionally after a residual add (gfx90a).
//
// One 256-thread array (four 64-lane waves) per row. With CORAL_RESID_F32=0 (BF16 residual):
// with CORAL_ADD=1
//   s = bf16(x + h)              (fp32 add, one rounding: the BF16 tensor add)
//   sum := s
// otherwise s = x. With CORAL_RESID_F32=1 (fp32 residual stream): with CORAL_ADD=1, x (the
// block's fp32 output) and h (the residual) are fp32 and
//   s = x + h                    (fp32 add, no rounding)
//   sum := s                     (fp32)
// otherwise x is BF16, s = x and sum := s in fp32 (seeding the residual stream from the BF16
// embedding). Then
//   out = bf16((s * r) * (1 + w)),  r = 1 / sqrt(mean(s^2) + eps)
// with every product and sum rounded in fp32 (contraction off), sqrt and the
// divisions correctly rounded (hipcc's default for fp32), and this fixed order
// for the sum of squares: thread t accumulates columns t, t + 256, ... in
// increasing order with acc = fma(s, s, acc); each wave combines its 64 lanes
// by the xor butterfly at offsets 32, 16, 8, 4, 2, 1; the four wave totals are
// added as ((w0 + w1) + w2) + w3. The CPU oracle evaluates the same order, so
// the output is bitwise equal to it.
#include <hip/hip_runtime.h>
#include <stdint.h>

#ifndef CORAL_ADD
#error "CORAL_ADD must be 0 or 1"
#endif
#ifndef CORAL_RESID_F32
#error "CORAL_RESID_F32 must be 0 or 1"
#endif
#if CORAL_RESID_F32 && CORAL_ADD
typedef float xin_t;
#else
typedef uint16_t xin_t;
#endif
#if CORAL_RESID_F32
typedef float res_t;
#else
typedef uint16_t res_t;
#endif

#include "bf16_rne.h"

__device__ __forceinline__ float bf16_f32(uint16_t h) {
  return __uint_as_float(((uint32_t)h) << 16);
}

__device__ __forceinline__ float val(uint16_t h) { return bf16_f32(h); }
__device__ __forceinline__ float val(float f) { return f; }

// The norm's input value s at column c (and, for the add forms, its residual-sum bits).
__device__ __forceinline__ float input(const xin_t* x, const res_t* h, int64_t i) {
#if CORAL_ADD && CORAL_RESID_F32
  return x[i] + h[i];
#elif CORAL_ADD
  return bf16_f32(bf16_rne(bf16_f32(x[i]) + bf16_f32(h[i])));
#else
  (void)h;
  return val(x[i]);
#endif
}

extern "C" __global__ __launch_bounds__(256) void coral_rmsnorm(
    const xin_t* __restrict__ x,
#if CORAL_ADD
    const res_t* __restrict__ h,
#endif
    const uint16_t* __restrict__ w,
#if CORAL_ADD || CORAL_RESID_F32
    res_t* __restrict__ sum,
#endif
    uint16_t* __restrict__ out, int64_t rows, int64_t n, float eps) {
#pragma clang fp contract(off)
  __shared__ float part[4];
  const int64_t row = blockIdx.x;
  if (row >= rows) return;
  const int t = threadIdx.x;
  const int64_t base = row * n;
  float acc = 0.0f;
#if !CORAL_ADD
  const res_t* h = nullptr;
#endif
  for (int64_t c = t; c < n; c += 256) {
    const float s = input(x, h, base + c);
#if CORAL_RESID_F32
    sum[base + c] = s;
#elif CORAL_ADD
    sum[base + c] = bf16_rne(s);
#endif
    acc = __fmaf_rn(s, s, acc);
  }
  for (int off = 32; off >= 1; off >>= 1) acc = acc + __shfl_xor(acc, off, 64);
  if ((t & 63) == 0) part[t >> 6] = acc;
  __syncthreads();
  const float total = ((part[0] + part[1]) + part[2]) + part[3];
  const float r = 1.0f / sqrtf(total / (float)n + eps);
  for (int64_t c = t; c < n; c += 256) {
    const float s = input(x, h, base + c);
    out[base + c] = bf16_rne((s * r) * (1.0f + bf16_f32(w[c])));
  }
}
