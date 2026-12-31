// Embedding gather (gfx90a): out[r, :] = table[tok[r], :] for BF16 rows of n values. Token ids are int32, as vLLM's
// model runner holds them (its input_ids buffer is torch.int32) and as the program's token-id input is typed.
//
// One 256-thread array per row. A token outside [0, vocab) never reads the
// table: its output row is zeroed and thread 0 sets bit 0 of the sticky error
// word (atomic or, never cleared by the kernel), so the read footprint stays
// inside the table for any token values. When n % 8 == 0 the row is copied in
// 16-byte units (the operands are 16-byte aligned), otherwise per value; both
// paths write the same bits.
#include <hip/hip_runtime.h>
#include <stdint.h>

extern "C" __global__ __launch_bounds__(256) void coral_embed_gather(
    const int32_t* __restrict__ tok, const uint16_t* __restrict__ table,
    uint16_t* __restrict__ out, uint32_t* __restrict__ err, int64_t rows,
    int64_t n, int64_t vocab) {
  const int64_t row = blockIdx.x;
  if (row >= rows) return;
  const int t = threadIdx.x;
  const int64_t id = tok[row];  // widened in the register: the bounds check and row offset stay 64-bit
  const bool ok = id >= 0 && id < vocab;
  if (!ok && t == 0) atomicOr(err, 1u);
  if (n % 8 == 0) {
    uint4* dst = reinterpret_cast<uint4*>(out + row * n);
    const uint4* src = reinterpret_cast<const uint4*>(table + (ok ? id : 0) * n);
    for (int64_t c = t; c < n / 8; c += 256) dst[c] = ok ? src[c] : make_uint4(0, 0, 0, 0);
  } else {
    for (int64_t c = t; c < n; c += 256) out[row * n + c] = ok ? table[id * n + c] : (uint16_t)0;
  }
}
