// Fills the 64 KB of local memory that a work group may have with one word, in every group (gfx90a). `fill_local` of card.rs launches it before a unit, so that a kernel
// that reads local memory before it writes it follows the word. No kernel of a plan.
// Build: hipcc --genco --offload-arch=gfx90a --no-gpu-bundle-output -cuid=local_fill -O3 -o local_fill.hsaco local_fill.hip
#include <hip/hip_runtime.h>

extern "C" __global__ __launch_bounds__(256) void lds_fill(unsigned x) {
  __shared__ unsigned local[16384];
  // The address goes into the assembler text, so the compiler keeps the 64 KB and drops no store that nothing reads.
  for (unsigned i = threadIdx.x; i < 16384; i += 256) {
    const unsigned at = (unsigned)(size_t)(__attribute__((address_space(3))) unsigned*)&local[i];
    asm volatile("ds_write_b32 %0, %1" :: "v"(at), "v"(x));
  }
  asm volatile("s_waitcnt lgkmcnt(0)");
}
