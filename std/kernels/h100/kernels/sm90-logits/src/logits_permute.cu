// Logits permute after the vocabulary all-gather (sm_90): out[r, q * vh + j] = in[q, r, j] for BF16 values, from the
// rank-grouped layout NCCL's all-gather writes ([world][rows][vh]: member q's [rows, vh] logits block at offset
// q * rows * vh) to the row-major [rows, world * vh] logits the pick reads. This is the copy vLLM's
// tensor_model_parallel_all_gather makes after all_gather_into_tensor (reshape to (world,) + size, movedim(0, -1),
// reshape: PyTorch's strided copy kernel, which has no AOT object to adopt). Pure data movement: every output value
// is one input value, bit for bit.
//
// The CUDA build of the MI210 kernel (std/kernels/mi210/kernels/gfx90a/src/logits_permute.hip): the same body, only
// the runtime header differs. One 256-thread block per (row, member) block: blockIdx.x the row, blockIdx.y the
// member. When vh % 8 == 0 the block is copied in 16-byte units (the operands are 16-byte aligned and vh * 2 bytes is
// a multiple of 16), otherwise per value; both paths write the same bits.
#include <stdint.h>

extern "C" __global__ __launch_bounds__(256) void coral_logits_permute(
    const uint16_t* __restrict__ in, uint16_t* __restrict__ out, int64_t rows, int64_t vh, int64_t world) {
  const int64_t r = blockIdx.x;
  const int64_t q = blockIdx.y;
  if (r >= rows || q >= world) return;
  const int t = threadIdx.x;
  const uint16_t* src = in + (q * rows + r) * vh;
  uint16_t* dst = out + r * (world * vh) + q * vh;
  if (vh % 8 == 0) {
    const uint4* s = reinterpret_cast<const uint4*>(src);
    uint4* d = reinterpret_cast<uint4*>(dst);
    for (int64_t c = t; c < vh / 8; c += 256) d[c] = s[c];
  } else {
    for (int64_t c = t; c < vh; c += 256) dst[c] = src[c];
  }
}
