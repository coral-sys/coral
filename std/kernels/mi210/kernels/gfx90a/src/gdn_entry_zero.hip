// GDN entry zero (gfx90a, own): the first launch of the GDN decode-row peel. vLLM's GDN layer starts a
// sequence that has no context from a zero recurrent state (its prefill path gathers no state for it; its packed decode
// kernel reads whatever the entry holds). In the peel, a one-row prompt with no context can sit among the decode rows,
// whose packed decode reads its own state entry; this kernel zeros that entry first, so the decode starts from zero.
//
// Layouts: the pool is [entries][CORAL_HV][v][k] F32, CORAL_STATE floats per entry (entry 0 the null entry). For each
// decode row i < n: entries[i] is its sequence's pool entry (0 for a padding row), masked[i] is the same entry, or 0
// when the sequence has no context, and cu holds the call's query starts (I32, the compact cu_seqlens_ext words: row
// i's sequence spans rows [cu[i], cu[i + 1])). When entries[i] != 0, masked[i] == 0 and cu[i + 1] - cu[i] == 1 (a
// one-row sequence, as the peel requires of every decode-part sequence), entry
// entries[i] is set to +0.0 in every float; otherwise nothing is written. Writes only the entries so named.
//
// Grid = (n, CORAL_HV): block (i, h) zeros value head h of row i's entry, 256 threads, one float4 per thread per
// round. No synchronization: blocks write disjoint floats or the same zeros.
#include <hip/hip_runtime.h>
#include <stdint.h>

#if !defined(CORAL_STATE) || !defined(CORAL_HV)
#error "CORAL_STATE (F32 elements per state entry) and CORAL_HV (value heads per entry) must be defined"
#endif
#if CORAL_STATE % (CORAL_HV * 1024) != 0
#error "CORAL_STATE must be a multiple of CORAL_HV * 1024"
#endif

#define CORAL_HEAD4 (CORAL_STATE / CORAL_HV / 4)  // float4s per value head

extern "C" __global__ __launch_bounds__(256) void coral_gdn_entry_zero(
    float* __restrict__ state, const int64_t* __restrict__ entries, const int64_t* __restrict__ masked,
    const int32_t* __restrict__ cu, int64_t n) {
  const int64_t i = blockIdx.x;
  const int64_t h = blockIdx.y;
  if (i >= n || h >= CORAL_HV) return;
  const int64_t e = entries[i];
  if (e == 0 || masked[i] != 0 || cu[i + 1] - cu[i] != 1) return;
  float4* p = reinterpret_cast<float4*>(state + e * (int64_t)CORAL_STATE) + h * (int64_t)CORAL_HEAD4;
  for (int64_t j = threadIdx.x; j < CORAL_HEAD4; j += 256) {
    p[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
}
