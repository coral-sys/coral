// GDN state gather and scatter (gfx90a, own): vLLM's GDN prefill moves each sequence's recurrent state between the
// pool and a contiguous per-sequence buffer with PyTorch indexing (initial_state = ssm_state[indices] before the
// chunk kernels, ssm_state[indices] = final_state after); these two kernels are those
// copies.
//
// Layouts: the pool is [entries][CORAL_STATE] F32 (entry 0 the null entry); the buffer is [seqs][CORAL_STATE] F32;
// entries[s] is sequence s's pool entry (0 for an empty or skipped sequence). Gather (CORAL_SCATTER 0) copies
// pool[entries[s]] to buf[s], or zeros for entry 0 (the chunk kernels then read a zero state, never a stale one);
// scatter (CORAL_SCATTER 1) copies buf[s] to pool[entries[s]] and skips entry 0. Bytes are copied unchanged.
//
// Each thread copies one float4; 256 threads per block; grid = (CORAL_STATE / 1024, seqs). Writes only the
// destination entries named.
#include <hip/hip_runtime.h>
#include <stdint.h>

#if !defined(CORAL_STATE) || !defined(CORAL_SCATTER)
#error "CORAL_STATE (F32 elements per state entry, a multiple of 1024) and CORAL_SCATTER (0 gather, 1 scatter) must be defined"
#endif
#if CORAL_STATE % 1024 != 0
#error "CORAL_STATE must be a multiple of 1024"
#endif

extern "C" __global__ __launch_bounds__(256) void coral_gdn_state_copy(
    float* __restrict__ pool, float* __restrict__ buf, const int64_t* __restrict__ entries, int64_t seqs) {
  const int64_t s = blockIdx.y;
  if (s >= seqs) return;
  const int64_t e = entries[s];
  const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;  // float4 index within one entry
  float4* b = reinterpret_cast<float4*>(buf + s * (int64_t)CORAL_STATE) + i;
#if CORAL_SCATTER
  if (e == 0) return;
  float4* p = reinterpret_cast<float4*>(pool + e * (int64_t)CORAL_STATE) + i;
  *p = *b;
#else
  if (e == 0) {
    *b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return;
  }
  const float4* p = reinterpret_cast<const float4*>(pool + e * (int64_t)CORAL_STATE) + i;
  *b = *p;
#endif
}
