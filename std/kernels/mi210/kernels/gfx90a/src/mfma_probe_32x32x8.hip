// The MFMA accumulation probe for v_mfma_f32_32x32x8bf16_1k (own; the 32x32 twin of mfma_probe.hip): one wavefront
// accumulates `steps` k-steps of the instruction the gfx90a prefill attention objects (pfx_fwd_*) issue into an f32
// 32x32 accumulator, from operands stored in the instruction's register order, and stores the accumulator in register
// order. The host maps registers to matrix positions and compares each
// output with the exact sum, to MEASURE the per-add unit of the instruction's f32
// accumulation.
//
// Register order (AMD Instinct MI200 ISA guide, dense matrix layouts; the AMD matrix instruction calculator for
// v_mfma_f32_32x32x8bf16_1k on CDNA2, one block), lane l in 0..64, element e in 0..4, register r in 0..16:
//   A (32 x 8, M x K, bf16): lane l holds A[l % 32][4 * (l / 32) + e] as the 16-bit element e of its 64-bit operand;
//   B (8 x 32, K x N, bf16): lane l holds B[4 * (l / 32) + e][l % 32] as element e;
//   D (32 x 32, M x N, f32): lane l's accumulator register r is D[8 * (r / 4) + 4 * (l / 32) + r % 4][l % 32].
// Each step computes D = A * B + D over its 8 k values.
//
// a: steps x 64 lanes x 4 bf16, b: steps x 64 lanes x 4 bf16, c: 64 lanes x 16 floats. Grid (1, 1, 1), block 64.
#include <hip/hip_runtime.h>

typedef short coral_bf16x4 __attribute__((ext_vector_type(4)));
typedef float coral_f32x16 __attribute__((ext_vector_type(16)));

extern "C" __global__ void __launch_bounds__(64)
    mfma_probe_bf16_32x32x8(const coral_bf16x4* a, const coral_bf16x4* b, coral_f32x16* c, int steps) {
    const int lane = threadIdx.x;
    coral_f32x16 acc = {};
    for (int s = 0; s < steps; s++) {
        const long at = (long)s * 64 + lane;
        acc = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(a[at], b[at], acc, 0, 0, 0);
    }
    c[lane] = acc;
}
