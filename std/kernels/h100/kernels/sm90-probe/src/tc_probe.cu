// The tensor-core accumulation probe: one warp accumulates `steps` k-steps of exactly the mma instructions that the
// H100 model programs issue (std/kernels/h100/images/{gemma3,deepseek,qwen36}.cu use the same inline asm)
// into f32 accumulators, from operands stored in each instruction's register-fragment order, and stores the
// accumulators in fragment order. The host maps fragments to matrix positions by the PTX ISA's layouts and compares
// each output with the exact f64 sum, to MEASURE the per-add unit of f32 accumulation on the H100 (the
// provisional bound is 2^-23).
//
// a: steps x 32 lanes x 4 words, b: steps x 32 lanes x 2 words, c: 32 lanes x 4 floats. Grid (1, 1, 1), block 32.

__device__ __forceinline__ void mma_bf16(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_tf32(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_e4m3(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

#define PROBE(name, MMA)                                                                                               \
    extern "C" __global__ void __launch_bounds__(32) name(const unsigned* a, const unsigned* b, float* c, int steps) { \
        const int lane = threadIdx.x;                                                                                  \
        float acc[4] = {0.f, 0.f, 0.f, 0.f};                                                                           \
        for (int s = 0; s < steps; s++) {                                                                              \
            const unsigned* pa = a + ((long)s * 32 + lane) * 4;                                                        \
            const unsigned* pb = b + ((long)s * 32 + lane) * 2;                                                        \
            MMA(acc, pa[0], pa[1], pa[2], pa[3], pb[0], pb[1]);                                                        \
        }                                                                                                              \
        for (int i = 0; i < 4; i++) c[lane * 4 + i] = acc[i];                                                          \
    }

PROBE(tc_probe_bf16, mma_bf16)
PROBE(tc_probe_tf32, mma_tf32)
PROBE(tc_probe_e4m3, mma_e4m3)

