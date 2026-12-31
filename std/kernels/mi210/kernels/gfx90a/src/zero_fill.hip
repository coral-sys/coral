// Zero fill (gfx90a, own): writes zeros over n 16-byte units at dst. vLLM's solve_tril allocates its output with
// torch.zeros before merge_16x16_to_64x64_inverse_kernel, which writes only the lower blocks; this kernel is that
// zeroing, over the prefill's inverse-matrix workspace region.
//
// One thread per 16-byte unit; 256 threads per block; grid = ceil(n / 256). Writes only [dst, dst + 16 n).
#include <hip/hip_runtime.h>
#include <stdint.h>

extern "C" __global__ __launch_bounds__(256) void coral_zero_fill(float4* __restrict__ dst, int64_t n) {
  const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
  if (i < n) dst[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}
