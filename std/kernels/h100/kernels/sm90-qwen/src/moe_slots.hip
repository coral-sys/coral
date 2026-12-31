// MoE pair slots (gfx90a, this project's own): the slot of every MoE pair as vLLM's moe_align_block_size reads its
// topk_ids at num_experts = CORAL_E + 1 (vllm_moe_align_e257_i32, vllm_moe_sort_e257_i32). Pairs are the R rows'
// CORAL_K routed pairs (p = row * CORAL_K + j, slot idx[p]), then the R shared-expert pairs (p = CORAL_K * R + row,
// slot CORAL_E), the pair ids the fused-MoE GEMMs read (fused_moe.py: PX = R TOPK + R).
//
//   slots[p] = clamp(idx[p], 0, CORAL_E - 1) for p < CORAL_K R, CORAL_E for CORAL_K R <= p < (CORAL_K + 1) R.
//
// A routed id outside [0, CORAL_E) sets bit 0 of the sticky error word (the bit of an index check that
// fails) and is clamped. vLLM's align at a2bcb5657 skips an out-of-range
// id (get_local_expert_id gives -1), so without the clamp its pair would be dropped: that pair's GEMM rows would stay
// unwritten and the sum would read stale workspace. The clamp keeps every pair placed. Nothing else is written.
//
// Grid ceil((CORAL_K + 1) R / 256), block 256, one pair per thread.
#include <hip/hip_runtime.h>
#include <stdint.h>

#ifndef CORAL_E
#error "CORAL_E (routed experts) must be defined"
#endif
#ifndef CORAL_K
#error "CORAL_K (ids per row) must be defined"
#endif

extern "C" __global__ __launch_bounds__(256) void moe_slots(const int32_t* __restrict__ idx,
                                                           int32_t* __restrict__ slots,
                                                           uint32_t* __restrict__ err, int64_t rows) {
  const int64_t p = (int64_t)blockIdx.x * 256 + threadIdx.x;
  const int64_t routed = (int64_t)CORAL_K * rows;
  if (p < routed) {
    int32_t e = idx[p];
    if (e < 0 || e >= CORAL_E) {
      atomicOr(err, 1u);
      e = e < 0 ? 0 : CORAL_E - 1;
    }
    slots[p] = e;
  } else if (p < routed + rows) {
    slots[p] = CORAL_E;
  }
}
