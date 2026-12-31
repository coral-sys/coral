// The three small tables that vLLM's fused GDN decode kernel (fused_gdn_decode_kernel.cu, gdn_decode_post_conv_mtp_kernel) wants beside a step's own
// words (own). It takes the heads' log rates as f32, where every other kernel of the layer takes the checkpoint's bf16; and it takes a
// request's units from one table of its own form: the units of the new states and then the unit of the old one, which it finds by a count, at place
// `count - 1`. A store of ours names the two in tables apart.
//
// wide[h] is a_log[h] as f32 for the CORAL_HEADS heads: each bf16 is the upper half of the f32 of the same value, so this is exact, for NaN too.
// places[r] has CORAL_STEP + 1 words, for every r < n: to[r]'s CORAL_STEP words in their order, and from[r].
// asked[r] is CORAL_STEP + 1 for every r < n: the old state's word is the last of them.
//
// Grid = (1), 256 threads. Each word is written by one thread, and nothing else is.
#include <hip/hip_runtime.h>
#include <stdint.h>

#if !defined(CORAL_HEADS) || !defined(CORAL_STEP)
#error "CORAL_HEADS (value heads) and CORAL_STEP (rows of the longest run) must be defined"
#endif

extern "C" __global__ __launch_bounds__(256) void coral_gdn_guess_tables(
    const uint16_t* __restrict__ a_log, const int32_t* __restrict__ from, const int32_t* __restrict__ to,
    uint32_t* __restrict__ wide, int32_t* __restrict__ places, int32_t* __restrict__ asked, int64_t n) {
  if (blockIdx.x != 0) return;
  for (int64_t h = threadIdx.x; h < CORAL_HEADS; h += 256) {
    wide[h] = static_cast<uint32_t>(a_log[h]) << 16;
  }
  for (int64_t r = threadIdx.x; r < n; r += 256) {
    for (int64_t j = 0; j < CORAL_STEP; ++j) {
      places[r * (CORAL_STEP + 1) + j] = to[r * CORAL_STEP + j];
    }
    places[r * (CORAL_STEP + 1) + CORAL_STEP] = from[r];
    asked[r] = CORAL_STEP + 1;
  }
}
