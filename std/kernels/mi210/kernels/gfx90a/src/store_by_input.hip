// A product's weights stored anew, a row for each input (gfx90a, own): to[k * outputs + o] = from[o * inputs + k] for 16-bit
// numbers, bit for bit. The library's product reads weights stored so in less time at few rows. This is the copy that
// PyTorch makes of a transposed tensor (a strided copy, which has no object to adopt).
//
// One thread a number; BLOCK threads a block (the build's); grid = ceil(outputs * inputs / BLOCK). Writes only the first outputs * inputs
// numbers of `to`, each once. The two places share no byte.
#include <hip/hip_runtime.h>
#include <stdint.h>

extern "C" __global__ __launch_bounds__(BLOCK) void coral_store_by_input(
    const uint16_t* __restrict__ from, uint16_t* __restrict__ to, int64_t outputs, int64_t inputs) {
  const int64_t i = (int64_t)blockIdx.x * BLOCK + threadIdx.x;
  if (i < outputs * inputs) to[i] = from[(i % outputs) * inputs + i / outputs];
}
