// The first launch of a sum of two cards (sum_two.c): this card's part goes into its stage, 16 bytes a thread and turn.
#include <hip/hip_runtime.h>
extern "C" __global__ __launch_bounds__(256) void coral_sum_copy(const float4* from, float4* to, int n) {
  const int step = gridDim.x * 256;
  for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += step) to[i] = from[i];
}
