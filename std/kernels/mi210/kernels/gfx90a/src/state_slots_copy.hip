// State slot copies (own; one source for gfx90a and, through the include/hip shim, sm_90):
// state[dst[r]] = state[src[r]] for every row r, bytes unchanged. It is for two
// places: the copy of a conv lane's read slot into its write slot before the vendored conv runs in place on the write
// slot, and the copy of a lane's last kept
// draft state into its ring.
//
// Layout: the pool is [slots][CORAL_STATE] F32 words (a slot's bytes, copied as words); src and dst are the rows' slot
// indices (int32, every one a pool slot: nothing checks it here). A row whose source equals its
// destination copies nothing (the prompt-run exception writes its own read slot). For the others the caller keeps the
// destinations distinct and none of them a source: the rows' copies are then independent, and their order is free.
//
// Each thread copies one float4; 256 threads per block; grid = (CORAL_STATE / 1024, rows). Writes only the named
// destination slots.
#include <hip/hip_runtime.h>
#include <stdint.h>
#if !defined(CORAL_STATE)
#error "CORAL_STATE (F32 words per slot, a multiple of 1024) must be defined"
#endif
#if CORAL_STATE % 1024 != 0
#error "CORAL_STATE must be a multiple of 1024"
#endif
extern "C" __global__ __launch_bounds__(256) void coral_state_slots_copy(
    const int32_t* __restrict__ src, const int32_t* __restrict__ dst, float* __restrict__ state, int64_t rows) {
  const int64_t r = blockIdx.y;
  if (r >= rows) return;
  const int64_t s = src[r], d = dst[r];
  if (s == d) return;
  const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;  // float4 index within one slot
  const float4* from = reinterpret_cast<const float4*>(state + s * (int64_t)CORAL_STATE) + i;
  float4* to = reinterpret_cast<float4*>(state + d * (int64_t)CORAL_STATE) + i;
  *to = *from;
}
