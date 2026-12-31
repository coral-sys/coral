// DeepSeek-V2-Lite's MLA prompt keys, rotary columns (sm_90, own): the copy vLLM v0.34 does with PyTorch for 16 heads
// (`MLACommonImpl._concat_k_nope_k_pe`, model_executor/layers/attention/mla_attention.py:3139-3172: FlashInfer's
// `concat_mla_k` only at 128 heads, mla_attention.py:3593-3598, else `k[..., 128:] = k_pe` broadcast over the heads),
// so there is no kernel to adopt.
//
// What it computes, for every key row t < rows (blockIdx.x): each of the `heads` key heads' rotary columns,
// k[t][h][128..192] of the bf16 key [rows][heads][192], from the row's rotated latent key, kv[t][512..576] of a bf16
// latent row [rows][576] (the step's rotated kv_a rows for new tokens, or the gathered cache rows for context). The
// no-position columns k[t][h][0..128] are ds_mla_knope's; nothing else is written. A pure copy: bit-exact.
//
// Grid (rows), block 128; each thread moves one 16-byte chunk (8 bf16): heads * 8 chunks a row (128 at 16 heads).
// Alignment: kv and k 16-byte aligned (the rotary part then starts on a 16-byte boundary in both).
//
// Build: nvcc -cubin -arch=sm_90 -O3, one code object.

#include <stdint.h>

typedef unsigned short bf16;

#define HEAD 192
#define NOPE 128
#define ROPE 64
#define LATENT 576
#define KV_RANK 512
#define CHUNKS (ROPE / 8)

extern "C" __global__ void __launch_bounds__(128) ds_mla_kpe(const bf16* kv, bf16* k, int64_t heads) {
    const int64_t t = blockIdx.x;
    const uint4* src = reinterpret_cast<const uint4*>(kv + t * LATENT + KV_RANK);
    for (int64_t u = threadIdx.x; u < heads * CHUNKS; u += blockDim.x) {
        const int64_t h = u / CHUNKS, j = u % CHUNKS;
        reinterpret_cast<uint4*>(k + (t * heads + h) * HEAD + NOPE)[j] = src[j];
    }
}
