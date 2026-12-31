// The device sampler on sm_90 (H100): sample.cuh's row function, one 1024-thread block per row, with CUDA's 32-lane
// warp shuffles. The CUDA front end of the vendor-neutral sampler; sample.hip is the gfx90a one, and the two differ
// only in the runtime header and the warp width. Every reduction in sample.cuh is an integer sum or a total order, so
// the warp width does not change a token. Built by the H100 specs (std/kernels/h100/kernels/sm90-sampler/specs/
// sample_bf16*.json, nvcc); the source sits beside sample.cuh because the pinned nvcc build mounts the source's
// directory.
//
// coral_sample_bf16(logits, words, pos, out, rows, vocab): for each row r < rows, out[r] is the token of bf16 logits
// row logits[r * vocab .. (r + 1) * vocab) under the row's seven u32 settings words words[7 r .. 7 r + 7) (the
// sampling op's settings words) at absolute position pos[r] (i64): the pick, -1 for no candidate, -2 for a non-finite
// logit. Grid (rows, 1, 1), block 1024; a block past rows returns at once. The planted controls
// (specs/sample_bf16_mut_*.json) are the same source under one SAMPLE_MUT_* define each.
#include <cuda_runtime.h>
#include <stdint.h>

#define SAMPLE_WARP 32
#define SAMPLE_SHFL_DOWN(v, d) __shfl_down_sync(0xffffffffu, (v), (d))
#define SAMPLE_SHFL_UP(v, d) __shfl_up_sync(0xffffffffu, (v), (d))

#include "sample.cuh"

extern "C" __global__ __launch_bounds__(SAMPLE_THREADS) void coral_sample_bf16(
    const uint16_t* __restrict__ logits, const uint32_t* __restrict__ words, const int64_t* __restrict__ pos,
    int64_t* __restrict__ out, int64_t rows, int64_t vocab) {
  __shared__ SampleShared sh;
  const int64_t r = blockIdx.x;
  if (r >= rows) return;
  sample_row_bf16(logits + r * vocab, vocab, words + 7 * r, pos[r], reinterpret_cast<long long*>(out + r), sh);
}
