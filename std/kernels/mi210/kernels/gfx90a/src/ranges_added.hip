// The second launch behind few_rows_by_input.hip (gfx90a, own): y[r][m] is the sum of its `parts` shares, added in the order of the ranges and rounded once.
//
// shares: parts x held x M, of which the first `rows` rows of each part are read; y: rows x M. A thread writes one number, BLOCK of them a group; the grid is rows * M / BLOCK groups, rounded up.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

extern "C" __global__ void __launch_bounds__(BLOCK) coral_ranges_added(const float* __restrict__ shares, __hip_bfloat16* __restrict__ y, int rows, int held, int M, int parts) {
  const long at = (long)blockIdx.x * BLOCK + threadIdx.x;
  if (at >= (long)rows * M) return;
  float s = shares[at];
  for (int p = 1; p < parts; p++) s += shares[(long)p * held * M + at];
  y[at] = __float2bfloat16(s);
}
