// GDN gate compaction (gfx90a, own): copies the gate z of each of `rows` tokens from the fused GDN projection row into
// contiguous rows of CORAL_W bf16 lanes at dst. vLLM's Qwen3-Next GDN layer makes this copy with z.reshape(-1, head_v_dim)
// on its non-contiguous z (layernorm_guard.py _layer_norm_fn_impl) before the gated RMS norm; no vendored kernel of that
// copy exists for this layout, so this is the copy alone: bytes in, the same bytes out, no arithmetic.
//
// src's row stride is the compile-time constant stride_src_row (bf16 lanes): whoever launches this binds src to rows
// of just that width, the fused projection row's. One block per token row, 256 threads,
// each thread copies 16-byte units (8 lanes; src and dst 16-byte aligned) j, j + 256, ... of the row. Reads only
// [src + r * 2 * stride_src_row, + 2 * CORAL_W) bytes for r < rows; writes only [dst, dst + 2 * CORAL_W * rows) bytes.
#include <hip/hip_runtime.h>
#include <stdint.h>

static_assert(stride_src_row % 8 == 0 && CORAL_W % 8 == 0 && CORAL_W <= stride_src_row, "16-byte rows");

// src and dst are bf16 lanes, passed as their 16-bit patterns (the copy never reads a value).
extern "C" __global__ __launch_bounds__(256) void coral_gdn_z_compact(const uint16_t* __restrict__ src,
                                                                     uint16_t* __restrict__ dst, int64_t rows) {
  const int64_t r = blockIdx.x;
  if (r >= rows) return;
  const uint4* s = reinterpret_cast<const uint4*>(src + r * stride_src_row);
  uint4* d = reinterpret_cast<uint4*>(dst + r * CORAL_W);
  for (int64_t j = threadIdx.x; j < CORAL_W / 8; j += 256) {
    d[j] = s[j];
  }
}
