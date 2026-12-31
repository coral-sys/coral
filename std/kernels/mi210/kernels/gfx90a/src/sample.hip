// The device sampler on gfx90a (MI210): sample.cuh's row function, one 1024-thread workgroup per row, with the HIP
// runtime's 64-lane wave shuffles. This project's own kernel (no vLLM kernel to adopt: vLLM samples with PyTorch ops).
//
// coral_sample_bf16(logits, words, pos, out, rows, vocab): for each row r < rows, out[r] is the token of bf16 logits
// row logits[r * vocab .. (r + 1) * vocab) under the row's seven u32 settings words words[7 r .. 7 r + 7) (the
// sampling op's settings words) at absolute position pos[r] (i64): the pick, -1 for no candidate, -2 for a non-finite
// logit. Grid (rows, 1, 1), block 1024; a workgroup past rows returns at once. Built by specs/sample_bf16.json; the
// planted controls (specs/sample_bf16_mut_*.json) are the same source under one SAMPLE_MUT_* define each.
#include <hip/hip_runtime.h>
#include <stdint.h>

#define SAMPLE_WARP 64
#define SAMPLE_SHFL_DOWN(v, d) __shfl_down((v), (d))
#define SAMPLE_SHFL_UP(v, d) __shfl_up((v), (d))

#include "sample.cuh"

extern "C" __global__ __launch_bounds__(SAMPLE_THREADS) void coral_sample_bf16(
    const uint16_t* __restrict__ logits, const uint32_t* __restrict__ words, const int64_t* __restrict__ pos,
    int64_t* __restrict__ out, int64_t rows, int64_t vocab) {
  __shared__ SampleShared sh;
  const int64_t r = blockIdx.x;
  if (r >= rows) return;
  sample_row_bf16(logits + r * vocab, vocab, words + 7 * r, pos[r], reinterpret_cast<long long*>(out + r), sh);
}
