// The MoE combine without a shared-expert gate (own; sm_90 library entry moe_shared_add_bf16_h2048): what vLLM 0.34's
// fused-MoE runner computes with one eager PyTorch op after the fused experts, for a model whose shared experts are
// ungated (DeepSeek-V2-Lite). Per token t and column i:
//   out[t][i] = bf16(shared[t][i] + routed[t][i])  result = shared_output + fused_output (fused_moe/runner/
//                                                   moe_runner.py l.804)
// The add computes in f32 and rounds once to bf16, as PyTorch's eager CUDA add does (opmath f32). routed is the fused
// experts' moe_sum ([T][hidden] bf16), shared the shared experts' down output ([T][hidden] bf16), out [T][hidden] bf16.
// Neither input is written. Grid: (rows), block 256: each thread every 256th column of one row.
#include <cuda_bf16.h>

typedef __nv_bfloat16 bf16;
typedef long long i64;

#ifndef CORAL_HIDDEN
#define CORAL_HIDDEN 2048
#endif

__device__ __forceinline__ float b2f(bf16 x) { return __bfloat162float(x); }

extern "C" __global__ void __launch_bounds__(256)
    coral_moe_shared_add(const bf16* __restrict__ routed, const bf16* __restrict__ shared, bf16* __restrict__ out,
                         i64 rows) {
    const i64 t = blockIdx.x;
    if (t >= rows) return;
    const i64 base = t * CORAL_HIDDEN;
    for (int i = threadIdx.x; i < CORAL_HIDDEN; i += 256) {
        out[base + i] = __float2bfloat16(b2f(shared[base + i]) + b2f(routed[base + i]));
    }
}
