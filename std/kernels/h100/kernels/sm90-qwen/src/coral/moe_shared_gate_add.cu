// The expert-split MoE's partial sum (own; sm_90 library entry moe_shared_gate_add_bf16_h2048): what vLLM 0.34's
// Qwen3.5/3.6 MoE block computes with eager PyTorch ops after the fused experts, before its one all-reduce. Per token t
// and column i (the model runs eagerly: vllm/models/qwen3_5/nvidia/model.py's model has no torch.compile):
//   g   = bf16(logits[t])                          the shared expert gate's logit (vLLM's ReplicatedLinear emits bf16)
//   s   = bf16(1 / (1 + exp(-g)))                  F.sigmoid on bf16 (qwen2_moe.py Qwen2MoeMLP.forward, l.122)
//   sh  = bf16(s * shared[t][i])                   * out (l.122; the shared expert's partial, RowParallel unreduced)
//   out[t][i] = bf16(sh + routed[t][i])            result = shared_output + fused_output (fused_moe/runner/
//                                                  moe_runner.py l.804), then the all-reduce
// Each op computes in f32 and rounds once to bf16, as PyTorch's eager CUDA kernels do (opmath f32; sigmoid with expf).
// routed is the fused experts' moe_sum ([T][hidden] bf16), shared the shared expert's down output ([T][hidden] bf16),
// logits an f32 [T][1] row (the gate's library GEMM output), out [T][hidden] bf16 (may alias routed).
// Grid: (rows), block 256: each thread 8 columns of one row.
#include <cuda_bf16.h>

typedef __nv_bfloat16 bf16;
typedef long long i64;

#ifndef CORAL_HIDDEN
#define CORAL_HIDDEN 2048
#endif

__device__ __forceinline__ float b2f(bf16 x) { return __bfloat162float(x); }
// Round to the nearest bf16 and back: where the reference stores a bf16 tensor.
__device__ __forceinline__ float rb(float x) { return __bfloat162float(__float2bfloat16(x)); }

extern "C" __global__ void __launch_bounds__(256)
    coral_moe_shared_gate_add(const bf16* __restrict__ routed, const bf16* __restrict__ shared,
                              const float* __restrict__ logits, bf16* __restrict__ out, i64 rows) {
    const i64 t = blockIdx.x;
    if (t >= rows) return;
    const float g = rb(logits[t]);
    const float s = rb(1.f / (1.f + expf(-g)));
    const i64 base = t * CORAL_HIDDEN;
    for (int i = threadIdx.x; i < CORAL_HIDDEN; i += 256) {
        const float sh = rb(s * b2f(shared[base + i]));
        out[base + i] = __float2bfloat16(sh + b2f(routed[base + i]));
    }
}
