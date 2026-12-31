// The MFMA accumulation probe (MI210 twin of sm90-probe's tc_probe; own): one wavefront accumulates `steps` k-steps of
// v_mfma_f32_16x16x16bf16_1k, the instruction the gfx90a attention objects issue, into an f32 16x16 accumulator, from
// operands stored in the instruction's register order, and stores the accumulator in register order. The host
// maps registers to matrix positions and compares each output with the
// exact sum, to MEASURE the per-add unit of the instruction's f32
// accumulation.
//
// Register order (AMD Instinct MI200 ISA guide, dense matrix layouts; the AMD matrix instruction calculator for
// v_mfma_f32_16x16x16bf16_1k on CDNA2), lane l in 0..64, element or register e in 0..4:
//   A (16 x 16, M x K, bf16): lane l holds A[l % 16][4 * (l / 16) + e] as the 16-bit element e of its 64-bit operand;
//   B (16 x 16, K x N, bf16): lane l holds B[4 * (l / 16) + e][l % 16] as element e;
//   D (16 x 16, M x N, f32):  lane l's accumulator register e is D[4 * (l / 16) + e][l % 16].
// Each step computes D = A * B + D over its 16 k values.
//
// a: steps x 64 lanes x 4 bf16, b: steps x 64 lanes x 4 bf16, c: 64 lanes x 4 floats. Grid (1, 1, 1), block 64.
#include <hip/hip_runtime.h>

typedef short coral_bf16x4 __attribute__((ext_vector_type(4)));
typedef float coral_f32x4 __attribute__((ext_vector_type(4)));

extern "C" __global__ void __launch_bounds__(64)
    mfma_probe_bf16_16x16x16(const coral_bf16x4* a, const coral_bf16x4* b, coral_f32x4* c, int steps) {
    const int lane = threadIdx.x;
    coral_f32x4 acc = {0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < steps; s++) {
        const long at = (long)s * 64 + lane;
        acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a[at], b[at], acc, 0, 0, 0);
    }
    c[lane] = acc;
}
